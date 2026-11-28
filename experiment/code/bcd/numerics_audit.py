"""Descriptive BF16 cache controls; never changes the production pass criterion.

Run separately with ``python -m bcd.numerics_audit``. Fixed synthetic tokens only;
all model forwards and the one-GPU lifetime enter a separate diagnostic ledger.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import uuid

import torch
from transformers import AutoModelForCausalLM,DynamicCache

from .backend import Backend,Forward,flop_estimate
from .cache import KV
from .data import load_prepared
from .hardware import validate_gpu,require_idle_gpu,require_one_gpu_process
from .io import write_json


def compare_logits(actual,reference,atol,rtol):
    """The original elementwise tolerance is reported, never increased."""
    a=actual.detach().cpu().float()
    b=reference.detach().cpu().float()
    if a.shape!=b.shape or a.ndim!=2:
        raise ValueError('Compare [positions, vocabulary] logits of equal shape')
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError('Nonfinite logits in numerical audit')
    delta=(a-b).abs()
    bad=~torch.isclose(a,b,atol=atol,rtol=rtol)
    logp=torch.log_softmax(a.double(),-1)
    logq=torch.log_softmax(b.double(),-1)
    p,q=logp.exp(),logq.exp()
    indices=torch.nonzero(bad.reshape(-1)).flatten()
    if indices.numel():
        indices=indices[torch.argsort(delta.reshape(-1)[indices],descending=True)[:10]]
    examples=[]
    for flat in indices.tolist():
        pos,token=divmod(flat,a.shape[-1])
        examples.append(dict(position=pos,token_id=token,actual=float(a[pos,token]),
                             reference=float(b[pos,token]),absolute_error=float(delta[pos,token]),
                             allowed_error=float(atol+rtol*b[pos,token].abs())))
    return dict(elements=a.numel(),outside_original_tolerance=int(bad.sum()),
                max_abs=float(delta.max()),mean_abs=float(delta.mean()),
                max_bad_abs=float(delta[bad].max()) if bad.any() else 0.,
                rms=float(delta.double().square().mean().sqrt()),
                top1_actual=a.argmax(-1).tolist(),top1_reference=b.argmax(-1).tolist(),
                top3_set_equal=[set(x)==set(y) for x,y in zip(a.topk(min(3,a.shape[-1]),dim=-1).indices.tolist(),
                                                            b.topk(min(3,b.shape[-1]),dim=-1).indices.tolist())],
                kl_actual_to_reference=(p*(logp-logq)).sum(-1).tolist(),
                total_variation=(.5*(p-q).abs().sum(-1)).tolist(),
                max_logprob_difference=float((logp-logq).abs().max()),examples=examples)


def cache_values(cache):
    # Clone on CPU so comparison cannot be satisfied by shared storage aliasing.
    return [torch.cat([pair[index] for pair in parts],dim=-2).detach().cpu().clone()
            for parts in cache.snapshot().layers for index in (0,1)]


def compare_cache(before,after):
    if len(before)!=len(after) or any(a.shape!=b.shape for a,b in zip(before,after)):
        raise ValueError('Selected and committed KV shapes differ')
    return dict(elements=sum(a.numel() for a in before),
                unequal_elements=sum(int((a!=b).sum()) for a,b in zip(before,after)),
                max_abs=max(float((a.float()-b.float()).abs().max()) for a,b in zip(before,after)))


class NativeForwards:
    """Use Transformers DynamicCache, optionally matching BCD's explicit mask."""
    def __init__(self,model):
        self.model=model
        self.device=next(model.parameters()).device
        self.ledger=[]

    @torch.inference_mode()
    def forward(self,tokens,cache=None,matched_mask=False,label='native'):
        ids=torch.tensor([tokens],device=self.device)
        past=0 if cache is None else cache.get_seq_length()
        n=len(tokens)
        positions=torch.arange(past,past+n,device=self.device)
        if matched_mask:
            columns=torch.arange(past+n,device=self.device)
            mask=(columns[None,:]<=positions[:,None])[None,None,:,:]
        else:
            mask=torch.ones((1,past+n),dtype=torch.long,device=self.device)
        begin=time.perf_counter()
        result=self.model(input_ids=ids,attention_mask=mask,position_ids=positions[None,:],
                          cache_position=positions,past_key_values=cache,
                          use_cache=cache is not None,logits_to_keep=0)
        elapsed=time.perf_counter()-begin
        self.ledger.append(dict(batch=1,query_positions=n,past_padded=past,real_pasts=[past],
                         kinds=[label],requests=['numerics'],processed_positions=n,kv_padding_positions=0,
                         estimated_dense_matmul_flops=flop_estimate(self.model.config,1,n,past,n),
                         host_forward_seconds=elapsed))
        return result.logits[0].detach().float()

    @torch.inference_mode()
    def ragged(self,tokens,caches):
        """Independent DynamicCache reference for unequal prefix lengths.

        Padding and causality are built from per-row validity plus a triangular
        mask, without using BCD's cache class, mask builder or commit method.
        """
        lengths=[cache.get_seq_length() for cache in caches]
        past=max(lengths)
        b=len(caches)
        n=len(tokens[0])
        if len(tokens)!=b or any(len(row)!=n for row in tokens):
            raise ValueError('Native ragged control requires equal query lengths')
        original=[cache.to_legacy_cache() for cache in caches]
        packed=[]
        for layer in range(len(original[0])):
            pair=[]
            for kind in (0,1):
                padded=[torch.nn.functional.pad(original[row][layer][kind],
                          (0,0,past-lengths[row],0)) for row in range(b)]
                pair.append(torch.cat(padded,dim=0))
            packed.append(tuple(pair))
        cache=DynamicCache.from_legacy_cache(tuple(packed))
        valid=torch.zeros((b,past+n),dtype=torch.bool,device=self.device)
        for row,length in enumerate(lengths):
            valid[row,past-length:]=True
        causal=torch.ones((past+n,past+n),dtype=torch.bool,device=self.device).tril()[-n:]
        mask=valid[:,None,None,:]&causal[None,None,:,:]
        positions=torch.stack([torch.arange(length,length+n,device=self.device) for length in lengths])
        begin=time.perf_counter()
        result=self.model(input_ids=torch.tensor(tokens,device=self.device),attention_mask=mask,
                          position_ids=positions,cache_position=torch.arange(past,past+n,device=self.device),
                          past_key_values=cache,use_cache=True,logits_to_keep=0)
        self.ledger.append(dict(batch=b,query_positions=n,past_padded=past,real_pasts=lengths,
                         kinds=['audit_hf_ragged_branch']*b,requests=['numerics']*b,processed_positions=b*n,
                         kv_padding_positions=sum(past-length for length in lengths),
                         estimated_dense_matmul_flops=flop_estimate(self.model.config,b,n,past,n),
                         host_forward_seconds=time.perf_counter()-begin))
        full=cache.to_legacy_cache()
        rows=[]
        for row,length in enumerate(lengths):
            pieces=tuple(tuple(value[row:row+1,:,past-length:,:] for value in pair) for pair in full)
            rows.append(DynamicCache.from_legacy_cache(pieces))
        return [result.logits[row].detach().float() for row in range(b)],rows


def compare_model(model,atol,rtol,backend=None,native=None):
    """Keep the real ordinary-caller context around the BCD cache commit."""
    backend=backend if backend is not None else Backend(model)
    native=native if native is not None else NativeForwards(model)
    vocab=model.config.vocab_size
    prefixes=[[x%vocab for x in seq] for seq in ([3,5,7,9],[3,6])]
    tails=[[x%vocab for x in seq] for seq in ([11,13],[12,14])]
    token=15%vocab
    roots=[]
    for i,prefix in enumerate(prefixes):
        root=KV()
        backend.forward([Forward(root,prefix,'audit_prefill',str(i))])
        roots.append(root)
    forks=[root.fork() for root in roots]
    branch=backend.forward([Forward(fork,tail,'audit_branch_batch',str(i))
                            for i,(fork,tail) in enumerate(zip(forks,tails))])
    native_roots=[]
    for prefix in prefixes:
        cache=DynamicCache(config=model.config)
        native.forward(prefix,cache,True,label='audit_hf_ragged_prefill')
        native_roots.append(cache)
    native_branch,native_rows=native.ragged(tails,native_roots)
    cases=[]
    saved={}
    for i,(prefix,tail,root,fork) in enumerate(zip(prefixes,tails,roots,forks)):
        outputs={'bcd_branch':branch[i],'hf_ragged_branch':native_branch[i]}
        outputs['bcd_full_branch']=backend.forward([Forward(KV(),prefix+tail,'audit_full_branch',str(i))])[0][-2:]
        selected=cache_values(fork)
        native_values=[value[0].detach().cpu().clone() for pair in native_rows[i].to_legacy_cache() for value in pair]
        native_cache_check=compare_cache(selected,native_values)
        outputs['hf_ragged_next']=native.forward([token],native_rows[i],True,label='audit_hf_ragged_next')
        outputs['bcd_no_commit']=backend.forward([Forward(fork.fork(),[token],'audit_no_commit',str(i))])[0]
        copied_before=root.copied_bytes
        root.commit_from(fork)
        cache_check=compare_cache(selected,cache_values(root))
        copied=root.copied_bytes-copied_before
        outputs['bcd_commit']=backend.forward([Forward(root,[token],'audit_commit_next',str(i))])[0]
        outputs['bcd_full']=backend.forward([Forward(KV(),prefix+tail+[token],'audit_full',str(i))])[0][-1:]

        serial=KV()
        backend.forward([Forward(serial,prefix,'audit_serial_prefill',str(i))])
        serial_fork=serial.fork()
        backend.forward([Forward(serial_fork,tail,'audit_serial_tail',str(i))])
        serial.commit_from(serial_fork)
        outputs['bcd_serial']=backend.forward([Forward(serial,[token],'audit_serial_next',str(i))])[0]
        outputs['hf_full_branch']=native.forward(prefix+tail,label='audit_hf_full_branch')[-2:]
        outputs['hf_full']=native.forward(prefix+tail+[token],label='audit_hf_full')[-1:]
        for matched in (False,True):
            key='hf_matched_serial' if matched else 'hf_serial'
            hf_cache=DynamicCache(config=model.config)
            native.forward(prefix,hf_cache,matched,label='audit_'+key+'_prefill')
            native.forward(tail,hf_cache,matched,label='audit_'+key+'_tail')
            outputs[key]=native.forward([token],hf_cache,matched,label='audit_'+key+'_next')
        pairs=[('bcd_branch_vs_full','bcd_branch','bcd_full_branch'),
               ('bcd_commit_vs_full','bcd_commit','bcd_full'),
               ('bcd_commit_vs_no_commit','bcd_commit','bcd_no_commit'),
               ('bcd_serial_vs_hf_matched_serial','bcd_serial','hf_matched_serial'),
               ('bcd_serial_vs_full','bcd_serial','bcd_full'),
               ('hf_serial_vs_hf_full','hf_serial','hf_full'),
               ('hf_matched_serial_vs_hf_full','hf_matched_serial','hf_full'),
               ('bcd_full_vs_hf_full','bcd_full','hf_full'),
               ('bcd_commit_vs_hf_serial','bcd_commit','hf_serial'),
               ('bcd_branch_vs_hf_full','bcd_branch','hf_full_branch'),
               ('bcd_branch_vs_hf_ragged','bcd_branch','hf_ragged_branch'),
               ('bcd_commit_vs_hf_ragged','bcd_commit','hf_ragged_next')]
        comparisons={name:compare_logits(outputs[a],outputs[b],atol,rtol) for name,a,b in pairs}
        cases.append(dict(row=i,prefix=prefix,tail=tail,next_token=token,
                          cache_commit=cache_check,native_ragged_cache=native_cache_check,
                          commit_copied_bytes=copied,comparisons=comparisons))
        saved[str(i)]={name:value.detach().cpu().clone() for name,value in outputs.items()}
    backend.sync()
    return dict(status='audit_complete_requires_review',automatic_pass=False,
                dtype=str(next(model.parameters()).dtype),attention=model.config._attn_implementation,
                original_tolerance=dict(atol=atol,rtol=rtol),cases=cases,
                interpretation='Descriptive controls only; this audit does not grant formal preflight approval or change experiment settings.'),saved


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',default='prepared/v1')
    parser.add_argument('--output',default='runs/numerics_audit')
    parser.add_argument('--gpu',type=int,default=0)
    args=parser.parse_args()
    frozen,_=load_prepared(args.prepared)
    root=Path(args.output).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Use a new audit directory; retain all previous diagnostic costs')
    root.mkdir(parents=True,exist_ok=True)
    from .runner import code_fingerprint
    fingerprint,hashes=code_fingerprint()
    write_json(root/'diagnostic_manifest.json',dict(prepared_fingerprint=frozen['prepared_fingerprint'],
               code_fingerprint=fingerprint,code_sha256=hashes,complete_benchmark_trajectories=0,
               purpose='Descriptive native/custom-cache numerical controls; not a replacement pass criterion.',
               gpu_count=1))
    launch=time.strftime('%Y%m%dT%H%M%S',time.gmtime())+'-'+uuid.uuid4().hex[:8]
    folder=root/'workers'/launch/f'gpu{args.gpu}'
    folder.mkdir(parents=True)
    started=time.time()
    backend=native=None
    began=None
    try:
        cfg=frozen['runtime']['execution']
        if torch.cuda.is_initialized():
            raise RuntimeError('CUDA already initialized before audit occupancy snapshot')
        process_query=['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits']
        before=subprocess.check_output(process_query,text=True)
        if not torch.cuda.is_available():
            raise RuntimeError('The server numerical audit requires CUDA')
        torch.cuda.set_device(args.gpu)
        device=torch.device('cuda',args.gpu)
        props=torch.cuda.get_device_properties(device)
        inventory=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total,mig.mode.current',
                                          '--format=csv,noheader,nounits'],text=True)
        physical=validate_gpu(props.name,props.total_memory,str(props.uuid),inventory,cfg['gpu_memory_gb'])
        write_json(folder/'gpu_occupancy.json',dict(before_cuda_csv=before,gpu_uuid=str(props.uuid),process_pid=os.getpid()))
        require_idle_gpu(before,str(props.uuid))
        affinity=None
        if hasattr(os,'sched_getaffinity'):
            affinity=sorted(os.sched_getaffinity(0))[0::2]
            os.sched_setaffinity(0,affinity)
        threads=min(cfg['cpu_threads_per_worker'],len(affinity)) if affinity else cfg['cpu_threads_per_worker']
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if (torch.__version__.split('+')[0]!='2.9.1' or
                importlib.metadata.version('transformers')!='4.57.1'):
            raise RuntimeError('Use pinned torch 2.9.1 and transformers 4.57.1')
        spec=frozen['runtime']['model']
        if spec['dtype']!='bfloat16' or spec['attention']!='sdpa':
            raise ValueError('This audit expects the confirmed BF16/SDPA configuration')
        model=AutoModelForCausalLM.from_pretrained(spec['repo_id'],revision=spec['revision'],
                 torch_dtype=torch.bfloat16,device_map={'':str(device)},
                 attn_implementation=spec['attention'],local_files_only=True).eval()
        torch.cuda.synchronize(device)
        after=subprocess.check_output(process_query,text=True)
        reported_pid=require_one_gpu_process(after,str(props.uuid))
        write_json(folder/'gpu_occupancy.json',dict(before_cuda_csv=before,after_load_csv=after,
                   gpu_uuid=str(props.uuid),process_pid=os.getpid(),nvidia_smi_pid=reported_pid))
        write_json(folder/'environment.json',dict(physical_gpu=physical,gpu_uuid=str(props.uuid),
                   process_pid=os.getpid(),nvidia_smi_pid=reported_pid,model_revision=spec['revision'],
                   dtype='bfloat16',attention='sdpa',torch=torch.__version__,cuda=torch.version.cuda,
                   transformers=importlib.metadata.version('transformers'),cpu_affinity=affinity,cpu_threads=threads))
        backend=Backend(model,max_batch=cfg['max_forward_microbatch'])
        native=NativeForwards(model)
        began=time.time()
        report,logits=compare_model(model,cfg['diagnostic_logit_atol'],cfg['diagnostic_logit_rtol'],backend,native)
        write_json(root/'comparison_report.json',report)
        torch.save(logits,root/'comparison_logits.pt')
        # Existing research-budget collection reads this standard diagnostic filename.
        write_json(folder/'startup_diagnostics.json',dict(status=report['status'],purpose='numerical_audit',
                   seconds=time.time()-began,ledger=backend.finish_ledger()+native.ledger))
        for case in report['cases']:
            print(f"row{case['row']} KV unequal elements: {case['cache_commit']['unequal_elements']}")
            print(f"  BCD vs native ragged KV: unequal={case['native_ragged_cache']['unequal_elements']}, max_abs={case['native_ragged_cache']['max_abs']:.6g}")
            for name,values in case['comparisons'].items():
                same_top1=values['top1_actual']==values['top1_reference']
                print(f"  {name}: max_abs={values['max_abs']:.6g}, outside_tol={values['outside_original_tolerance']}/{values['elements']}, top1_same={same_top1}, max_TV={max(values['total_variation']):.6g}")
        print(f'Audit saved: {root / "comparison_report.json"}; descriptive audit only, not formal preflight approval.')
    except BaseException as error:
        write_json(folder/'failure.json',dict(error_type=type(error).__name__,error=str(error),
                   traceback=traceback.format_exc(),finished_unix=time.time()))
        ledger=[]
        if backend is not None:
            ledger.extend({k:v for k,v in row.items() if k!='_events'} for row in backend.ledger)
        if native is not None:
            ledger.extend(native.ledger)
        write_json(folder/'failed_partial_forward_ledger.json',ledger)
        raise
    finally:
        write_json(folder/'lifetime.json',dict(start_unix=started,end_unix=time.time(),
                   note='One-GPU diagnostic lifetime; not a benchmark queue. Include separate rental intervals for both rented GPUs.'))


if __name__=='__main__':
    main()
