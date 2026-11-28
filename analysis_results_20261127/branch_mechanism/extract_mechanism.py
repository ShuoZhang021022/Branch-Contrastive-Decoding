"""Read-only extraction of existing R events and predeclared blinded samples."""
from collections import Counter
import datetime
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

BASE=Path(__file__).resolve().parent
WORKSPACE=BASE.parents[1]
RUN=WORKSPACE/'experiment_data_20261127/server_snapshot/bcd-project/experiment/code/runs/main'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
write=lambda name,value:(BASE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

protocol=dict(
    status='user_confirmed_exploratory_analysis',
    confirmed_scope='All 22012 main R branch events; 25 from top decile and 25 uniform-all per dataset; 100 sample slots.',
    created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    seed=20261127,
    sampling='Within each dataset, rank all events by selected score descending with event_id tie-break; take ceil(0.1*N) as top decile. Sample 25 without replacement from this pool, then independently sample 25 without replacement from all events. Cross-stratum overlaps are allowed and identified after review.',
    inference_population='Event-weighted existing main R trajectories, not equal-weight questions or independent events.',
    blinding='Hide selected score, score stratum, event identity, reference answer and final outcome. Show dataset, problem, preceding context, 3 candidate+own-continuation blocks, selected index and same selected continuation attached to each root.',
    prior_knowledge='The assistant already knows aggregate experiment results; this is not independent human blinded annotation.',
    labels={
      'lexical':'Word/subword completion or spelling/lexical selection primarily explains incompatibility; no demonstrated mathematical route change.',
      'syntactic_expression':'Grammar, punctuation, discourse/formatting, or alternative phrasing of the same apparent step.',
      'mathematical_content':'Different numbers, expressions, local operations or mathematical facts, without clear evidence of a different multi-step strategy.',
      'reasoning_direction':'Explicit distinct approach, strategy or next substantive subgoal supported by the available prefix and short branches.',
      'uncertain':'Available short context does not support a defensible predominant label.'},
    annotation='One primary visible-difference label, optional secondary labels, confidence and concrete textual rationale. Labels are model-assisted judgments, not human ground truth or numerical attribution of log probability.',
    limits='Only summed 5-token cross-likelihoods are stored; no tokenwise attribution and no full unchosen continuations. No causal estimate of branch choice on final length. No new generation or model scoring.',
)
if (BASE/'review_blinded.json').exists():
    raise FileExistsError('Do not overwrite an existing blinded sample')
write('protocol.json',protocol)
tokenizer=AutoTokenizer.from_pretrained(BASE/'tokenizer',local_files_only=True,trust_remote_code=False)
data=read(RUN/'data.json');plan=read(RUN/'plan.json')
references={q['id']:q for ds in data['datasets'].values() for q in ds['test']}
events=[];trajectories=[]
end_think=tokenizer.convert_tokens_to_ids('</think>')
for q in plan['queues']:
    if q['stage']!='main' or q['method']!='R':continue
    with (RUN/'queues'/q['id']/'attempt-001/outputs.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            assert tokenizer.decode(row['output_ids'],skip_special_tokens=False)==row['text']
            scores=[]
            try:think_end=row['output_ids'].index(end_think)
            except ValueError:think_end=None
            for trace in row['trace']:
                i=trace['selected'];ell=trace['ell']
                strongest=max((j for j in range(3) if j!=i),key=lambda j:ell[j][i])
                score=ell[i][i]-ell[strongest][i]
                assert abs(score-trace['scores'][i])<1e-10
                offset=trace['output_offset'];prefix_ids=row['output_ids'][max(0,offset-100):offset]
                selected_future=trace['futures'][i]
                candidates=[]
                for j,(root,future) in enumerate(zip(trace['roots'],trace['futures'])):
                    candidates.append(dict(index=j,root_token_id=root,root=tokenizer.decode([root]),
                        future_token_ids=future,future=tokenizer.decode(future),
                        own_block=tokenizer.decode([root]+future),
                        selected_future_after_this_root=tokenizer.decode([root]+selected_future),
                        diagonal_logp=ell[j][j],cross_logp_for_selected_future=ell[j][i],
                        score=trace['scores'][j],root_logp=trace['root_logprobs'][j]))
                eid=f"{row['dataset']}|{row['question_id']}|s{row['seed']}|e{trace['event']}"
                ev=dict(event_id=eid,dataset=row['dataset'],question_id=row['question_id'],seed=row['seed'],
                    event_index=trace['event'],output_offset=offset,output_tokens=row['stats']['committed_tokens'],
                    output_fraction=offset/row['stats']['committed_tokens'],remaining_output_tokens=row['stats']['committed_tokens']-offset,
                    phase='thinking' if think_end is None or offset<=think_end else 'final_answer',
                    prefix=tokenizer.decode(prefix_ids),prefix_token_ids=prefix_ids,problem=references[row['question_id']]['problem'],
                    selected=i,strongest_competitor=strongest,selected_score=score,selected_diagonal_logp=ell[i][i],
                    strongest_competitor_logp=ell[strongest][i],entropy=trace['entropy'],
                    candidates=candidates,ell=ell)
                events.append(ev);scores.append(score)
            trajectories.append(dict(dataset=row['dataset'],question_id=row['question_id'],seed=row['seed'],
                output_tokens=row['stats']['committed_tokens'],events=len(scores),
                median_selected_score=float(np.median(scores)) if scores else None,
                mean_selected_score=float(np.mean(scores)) if scores else None))
assert len(events)==22012 and len(trajectories)==600
with (BASE/'events_private.jsonl').open('w',encoding='utf-8') as f:
    for event in events:f.write(json.dumps(event,ensure_ascii=False)+'\n')
write('trajectories_private.json',trajectories)
rng=np.random.default_rng(protocol['seed']);slots=[];pool_info={}
for ds in ('gsm8k','math500'):
    population=sorted([e for e in events if e['dataset']==ds],key=lambda e:e['event_id'])
    high=sorted(population,key=lambda e:(-e['selected_score'],e['event_id']))[:math.ceil(len(population)*.1)]
    pool_info[ds]=dict(events=len(population),top_pool=len(high),top_cutoff=high[-1]['selected_score'])
    for stratum,pool in [('top_decile',high),('uniform_all',population)]:
        for ix in rng.choice(len(pool),25,replace=False):slots.append((pool[int(ix)],stratum))
order=rng.permutation(len(slots));blind=[];key=[]
for number,slot_index in enumerate(order,1):
    e,stratum=slots[int(slot_index)];bid=f'B{number:03d}'
    blind.append(dict(blind_id=bid,dataset=e['dataset'],problem=e['problem'],prefix=e['prefix'],
        selected=e['selected'],candidates=[{k:c[k] for k in ('index','root','future','own_block','selected_future_after_this_root')} for c in e['candidates']],
        annotation=dict(primary=None,secondary=[],confidence=None,rationale=None)))
    key.append(dict(blind_id=bid,event_id=e['event_id'],stratum=stratum,selected_score=e['selected_score'],
                    dataset=e['dataset'],question_id=e['question_id'],seed=e['seed']))
write('review_blinded.json',blind)
write('review_key_private.json',key)
write('sample_metadata_private.json',dict(pools=pool_info,slots=len(slots),unique_events=len({e['event_id'] for e,_ in slots}),
    unique_questions=len({e['question_id'] for e,_ in slots}),blinded_file_sha256=hashlib.sha256((BASE/'review_blinded.json').read_bytes()).hexdigest()))
write('tokenizer_manifest.json',dict(model='Qwen/Qwen3-8B',revision=read(RUN/'frozen.json')['runtime']['model']['revision'],
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE/'tokenizer').iterdir() if p.is_file()},
    decoded_output_texts_verified=600,model_weights_loaded=False))
print(json.dumps({'events':len(events),'trajectories':len(trajectories),'sample_slots':len(slots),
                  'unique_sample_events':len({e['event_id'] for e,_ in slots}),
                  'blinded_sample':'review_blinded.json','model_forwards':0},indent=2))
