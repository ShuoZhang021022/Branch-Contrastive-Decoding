import math
from dataclasses import replace
import pytest
import torch
from transformers.generation.logits_process import TemperatureLogitsWarper,TopKLogitsWarper,TopPLogitsWarper

from bcd.backend import Backend,Forward
from bcd.cache import KV
from bcd.decoder import decode,run_queue
from bcd.policy import Policy,raw_logprobs,candidates,choose,sample,generator


def drive(backend,co):
    operations=next(co)
    while True:
        result=[]
        for op in operations:
            result.extend(backend.forward([op]))
        try:
            operations=co.send(result)
        except StopIteration as stop:
            return stop.value


@torch.no_grad()
def test_cache_ragged_fork_and_commit(model):
    backend=Backend(model)
    prefixes=[[1,2,3,4],[6,7]]
    roots=[]
    for index,prefix in enumerate(prefixes):
        cache=KV()
        backend.forward([Forward(cache,prefix,'prefill',str(index))])
        roots.append(cache)
    forks=[r.fork() for r in roots]
    before=[r.snapshot() for r in roots]
    tails=[[8,9],[10,11]]
    outputs=backend.forward([Forward(k,t,'cross',str(i)) for i,(k,t) in enumerate(zip(forks,tails))])
    for i in range(2):
        direct=model(torch.tensor([prefixes[i]+tails[i]]),use_cache=False).logits[0,-2:]
        torch.testing.assert_close(outputs[i],direct,atol=2e-6,rtol=2e-6)
        assert roots[i].length==len(prefixes[i])
        for j,parts in enumerate(before[i].layers):
            torch.testing.assert_close(parts[0][0],roots[i].snapshot().layers[j][0][0])
        roots[i].commit_from(forks[i])
        out=backend.forward([Forward(roots[i],[12],'winner_finalize',str(i))])[0][-1]
        direct=model(torch.tensor([prefixes[i]+tails[i]+[12]]),use_cache=False).logits[0,-1]
        torch.testing.assert_close(out,direct,atol=2e-6,rtol=2e-6)


@pytest.mark.parametrize('method,expected_positions',[('R',79),('J',31),('C',31),('G',11)])
@torch.no_grad()
def test_scores_full_block_and_actual_work(model,method,expected_positions):
    backend=Backend(model)
    prompt=[1,2,3]
    result=drive(backend,decode('q',prompt,method,0,[100],torch.device('cpu'),
                 replace(Policy(),max_output=12),threshold=-1))
    assert len(result['output_ids'])==12
    if method!='G':
        assert result['stats']['branch_events']==2
    for event in result['trace']:
        prefix=prompt+result['output_ids'][:event['output_offset']]
        for j,root in enumerate(event['roots']):
            for i,future in enumerate(event['futures']):
                if method!='R' and i!=j:
                    assert event['ell'][j][i] is None
                    continue
                inputs=prefix+[root]+future[:-1]
                logits=model(torch.tensor([inputs]),use_cache=False).logits[0,len(prefix):]
                logp=torch.log_softmax(logits.float(),-1)
                expected=sum(float(logp[t,token]) for t,token in enumerate(future))
                assert event['ell'][j][i]==pytest.approx(expected,abs=2e-5)
        chosen,scores=choose(method,event['root_logprobs'],event['ell'])
        assert event['selected']==chosen
        emitted=[event['roots'][chosen]]+event['futures'][chosen]
        assert result['output_ids'][event['output_offset']:event['output_offset']+len(emitted)]==emitted
    positions=sum(r['processed_positions'] for r in backend.ledger if r['kinds'][0]!='prefill')
    assert positions==expected_positions
    assert any('cross' in r['kinds'] for r in backend.ledger)==(method=='R')


def test_prior_free_maximin_orientation_and_ties():
    ell=[[-2,-10,-5],[-3,-3,-5],[-4,-9,-2]]
    assert choose('R',[-.1,-.2,-10],ell)[0]==1
    assert choose('J',[-.1,-.2,-10],ell)[0]==0
    assert choose('R',[0,0],[[0,-1],[-1,0]])[0]==0
    assert candidates(torch.tensor([0.,1.,1.,1.,-1.]),3)==[1,2,3]


def test_sampling_matches_hf_warpers():
    p=Policy()
    logits=torch.linspace(-2,2,32)
    warped=logits[None,:]
    for warper in (TemperatureLogitsWarper(p.temperature),TopKLogitsWarper(p.top_k),TopPLogitsWarper(p.top_p)):
        warped=warper(torch.zeros(1,1,dtype=torch.long),warped)
    expected=set(torch.where(torch.isfinite(warped[0]))[0].tolist())
    rng=generator('cpu','test')
    draws=[sample(logits,p,rng) for _ in range(1000)]
    assert set(draws)==expected
    assert [sample(logits,p,generator('cpu','q','R',1)) for _ in range(3)]==[sample(logits,p,generator('cpu','q','R',1))]*3


@torch.no_grad()
def test_eos_guard_budget_guard_and_clean_G(model,monkeypatch):
    import bcd.decoder as module
    p=replace(Policy(),max_output=5)
    backend=Backend(model)
    out=drive(backend,decode('short',[1,2],'R',0,[100],torch.device('cpu'),p,threshold=-1))
    assert out['stats']['branch_events']==0
    assert out['stats']['budget_guards']==5
    root=candidates(raw_logprobs(model(torch.tensor([[1,2]])).logits[0,-1]),3)[0]
    monkeypatch.setattr(module,'sample',lambda logits,policy,rng:root)
    out=drive(backend,decode('eos',[1,2],'R',0,[root],torch.device('cpu'),Policy(),threshold=-1))
    assert out['output_ids']==[root]
    assert out['stats']['eos_candidate_guards']==1
    assert not out['trace']
    monkeypatch.setattr(module,'raw_logprobs',lambda *args:(_ for _ in ()).throw(AssertionError('G scored entropy')))
    out=drive(backend,decode('g',[1,2],'G',0,[root],torch.device('cpu'),p))
    assert out['ended_by_eos']


@torch.no_grad()
def test_rollout_eos_scores_actual_length_and_commits_whole_block(model,monkeypatch):
    import bcd.decoder as module
    prompt=[1,2]
    roots=candidates(raw_logprobs(model(torch.tensor([prompt])).logits[0,-1]),3)
    eos=next(i for i in range(32) if i not in roots)
    monkeypatch.setattr(module,'sample',lambda logits,policy,rng:eos)
    backend=Backend(model)
    out=drive(backend,decode('eosroll',prompt,'R',0,[eos],torch.device('cpu'),Policy(),threshold=-1))
    assert len(out['output_ids'])==2 and out['ended_by_eos']
    assert all(z==[eos] for z in out['trace'][0]['futures'])
    assert all('cross' not in row['kinds'] for row in backend.ledger)
    assert out['stats']['sampled_rollout_tokens']==3


class TinyTokenizer:
    def apply_chat_template(self,messages,**kwargs):
        assert kwargs['enable_thinking']
        return [1,2,3] if 'first' in messages[0]['content'] else [6,7]
    def decode(self,ids,**kwargs):
        return ' '.join(map(str,ids))


@torch.no_grad()
def test_real_concurrent_batching_independent_streams(model):
    policy=replace(Policy(),max_output=12)
    records=[dict(id='one',problem='first'),dict(id='two',problem='second')]
    q=dict(id='test',method='R',seed=0,stage='main',dataset='fake',concurrency=1,eos_ids=[100])
    b1=Backend(model)
    serial,_,_=run_queue(b1,TinyTokenizer(),records,q,-1,policy,'suffix')
    q['concurrency']=2
    b2=Backend(model)
    parallel,metrics,ledger=run_queue(b2,TinyTokenizer(),records,q,-1,policy,'suffix')
    assert {r['question_id']:r['output_ids'] for r in serial}=={r['question_id']:r['output_ids'] for r in parallel}
    assert any(len(set(row['requests']))==2 for row in ledger)
    assert metrics['requests']==2
    assert sum(x['counters']['estimated_dense_matmul_flops'] for x in parallel)==metrics['estimated_dense_matmul_flops']


@torch.no_grad()
def test_bfloat16_adapter_diagnostics(model):
    from bcd.diagnostics import short_check
    backend=Backend(model.to(dtype=torch.bfloat16))
    result,ledger=short_check(backend,.05,.01)
    assert result['passed'] and ledger

