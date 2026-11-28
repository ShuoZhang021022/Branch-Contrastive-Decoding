from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .io import append_jsonl,write_json
from .hardware import validate_gpu,require_idle_gpu,require_one_gpu_process


def worker_main(slot,gpu,commands,replies,abort_event,frozen,data,run_dir,launch_id):
    """Exactly one process/model per GPU; all queue mutations stay in this worker."""
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from .backend import Backend
    from .decoder import run_queue
    from .diagnostics import short_check,long_check
    from .policy import Policy
    runtime=frozen['runtime']
    cfg=runtime['execution']
    root=Path(run_dir)
    worker_path=root/'workers'/launch_id/f'gpu{slot}'
    worker_path.mkdir(parents=True,exist_ok=False)
    active_attempt=None
    backend=None
    current_operation=dict(kind='startup')
    started=time.time()
    try:
        # nvidia-smi may report host PIDs while os.getpid() is container-local.
        # Capture occupancy before our CUDA context exists, then filter by UUID
        # after CUDA resolves the requested visible device index.
        if torch.cuda.is_initialized():
            raise RuntimeError('Worker CUDA was initialized before GPU occupancy could be captured')
        process_query=['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                       '--format=csv,noheader,nounits']
        occupancy=dict(process_pid=os.getpid(),cuda_initialized_before_snapshot=False,
                       before_cuda_csv=subprocess.check_output(process_query,text=True),
                       before_cuda_unix=time.time(),passed=False)
        write_json(worker_path/'gpu_occupancy.json',occupancy)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for the formal experiment')
        torch.cuda.set_device(gpu)
        device=torch.device('cuda',gpu)
        props=torch.cuda.get_device_properties(device)
        inventory=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total,mig.mode.current',
                                           '--format=csv,noheader,nounits'],text=True)
        physical=validate_gpu(props.name,props.total_memory,str(props.uuid),inventory,cfg['gpu_memory_gb'])
        occupancy['gpu_uuid']=str(props.uuid)
        write_json(worker_path/'gpu_occupancy.json',occupancy)
        require_idle_gpu(occupancy['before_cuda_csv'],str(props.uuid))
        affinity=None
        if hasattr(os,'sched_getaffinity'):
            available=sorted(os.sched_getaffinity(0))
            affinity=available[slot::2]
            if not affinity:
                raise RuntimeError('Insufficient CPU affinity for two workers')
            os.sched_setaffinity(0,affinity)
        threads=min(cfg['cpu_threads_per_worker'],len(affinity)) if affinity else cfg['cpu_threads_per_worker']
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        software={name:importlib.metadata.version(name) for name in
                  ('torch','transformers','tokenizers','numpy','datasets','math-verify')}
        if software['transformers']!='4.57.1' or software['torch'].split('+')[0]!='2.9.1':
            raise RuntimeError('Formal runner requires transformers==4.57.1 and torch==2.9.1')
        model_cfg=runtime['model']
        tokenizer=AutoTokenizer.from_pretrained(model_cfg['repo_id'],revision=model_cfg['revision'],local_files_only=True)
        load_start=time.time()
        model=AutoModelForCausalLM.from_pretrained(model_cfg['repo_id'],revision=model_cfg['revision'],
                 torch_dtype=torch.bfloat16,device_map={'':str(device)},
                 attn_implementation=model_cfg['attention'],local_files_only=True).eval()
        backend=Backend(model,max_batch=cfg['max_forward_microbatch'],component_timing=cfg['component_gpu_events'])
        backend.abort_event=abort_event
        backend.sync()
        occupancy.update(after_load_csv=subprocess.check_output(process_query,text=True),
                         after_load_unix=time.time())
        write_json(worker_path/'gpu_occupancy.json',occupancy)
        reported_pid=require_one_gpu_process(occupancy['after_load_csv'],str(props.uuid))
        occupancy.update(nvidia_smi_pid=reported_pid,passed=True)
        write_json(worker_path/'gpu_occupancy.json',occupancy)
        eos=model.generation_config.eos_token_id
        eos=eos if isinstance(eos,list) else [eos]
        if not eos or any(x is None for x in eos):
            raise ValueError('Pinned model has no valid EOS configuration')
        gpu_dump=subprocess.check_output(['nvidia-smi','-q'],text=True)
        (worker_path/'nvidia-smi.txt').write_text(gpu_dump,encoding='utf-8')
        info=dict(slot=slot,visible_gpu_index=gpu,gpu_name=props.name,
                  gpu_uuid=str(props.uuid),memory_bytes=props.total_memory,
                  expected_gpu_memory_gb=cfg['gpu_memory_gb'],physical_gpu=physical,
                  process_pid=os.getpid(),nvidia_smi_pid=reported_pid,
                  cpu_affinity=affinity,cpu_threads=threads,software=software,python=sys.version,
                  cuda_runtime=torch.version.cuda,model_revision=model_cfg['revision'],
                  model_load_seconds=time.time()-load_start,eos_ids=eos,
                  process_started_unix=started,model_device=str(device),model_replicas_in_process=1)
        write_json(worker_path/'environment.json',info)
        diag_start=time.time()
        short,ledger=short_check(backend,cfg['diagnostic_logit_atol'],cfg['diagnostic_logit_rtol'])
        short.update(seconds=time.time()-diag_start,ledger=ledger)
        write_json(worker_path/'startup_diagnostics.json',short)
        replies.put(dict(kind='ready',slot=slot,environment=info))
        by_id={r['id']:r for ds in data['datasets'].values() for split in ('development','test') for r in ds[split]}
        while True:
            command=commands.get()
            if command['kind']=='stop':
                break
            if command['kind']=='long_check':
                current_operation=dict(kind='long_check',cap=command['cap'])
                diag_start=time.time()
                all_rows=list(by_id.values())
                longest=max(len(tokenizer.apply_chat_template(
                    [{'role':'user','content':r['problem']+'\n\n'+runtime['prompt_suffix']}],
                    tokenize=True,add_generation_prompt=True,enable_thinking=True)) for r in all_rows)
                length=longest+frozen['policy']['max_output']-6
                if length+6>model.config.max_position_embeddings:
                    raise ValueError('Maximum planned input plus output exceeds model context')
                diagnostic,ledger=long_check(backend,command['cap'],length,cfg['prefill_chunk_tokens'])
                diagnostic.update(seconds=time.time()-diag_start,ledger=ledger,slot=slot,launch_id=launch_id)
                path=worker_path/f"long_check_c{command['cap']}.json"
                write_json(path,diagnostic)
                replies.put(dict(kind='long_checked',slot=slot,cap=command['cap'],path=str(path)))
                continue
            if command['kind']!='queue':
                raise ValueError(command['kind'])
            q=dict(command['queue'])
            current_operation=dict(kind='queue',queue_id=q['id'],concurrency=q['concurrency'])
            q['eos_ids']=eos
            active_attempt=Path(command['attempt_dir'])
            active_attempt.mkdir(parents=True,exist_ok=False)
            begin=dict(status='running',queue=q,slot=slot,launch_id=launch_id,
                       gpu_uuid=info['gpu_uuid'],started_unix=time.time(),
                       frozen_fingerprint=frozen['prepared_fingerprint'])
            write_json(active_attempt/'status.json',begin)
            rows=[by_id[i] for i in q['question_ids']]
            def save(result):
                append_jsonl(active_attempt/'outputs.jsonl',result)
            results,metrics,ledger=run_queue(backend,tokenizer,rows,q,command['threshold'],
                 Policy(**frozen['policy']),runtime['prompt_suffix'],cfg['prefill_chunk_tokens'],save)
            write_json(active_attempt/'forward_ledger.json',ledger)
            status=dict(begin,status='complete',metrics=metrics,finished_unix=time.time())
            write_json(active_attempt/'status.json',status)
            replies.put(dict(kind='queue_complete',slot=slot,queue_id=q['id'],status=status))
            active_attempt=None
            backend.reset_ledger()
            current_operation=dict(kind='idle')
    except BaseException as error:
        if hasattr(error,'diagnostic_report'):
            write_json(worker_path/'failed_numerical_comparisons.json',error.diagnostic_report)
        failure=dict(status='failed',slot=slot,error_type=type(error).__name__,error=str(error),
                     traceback=traceback.format_exc(),finished_unix=time.time(),operation=current_operation)
        if backend is not None:
            # Preserve partial model-work accounting even if CUDA is no longer usable.
            partial=[{k:v for k,v in row.items() if k!='_events'} for row in backend.ledger]
            write_json(worker_path/'failed_partial_forward_ledger.json',partial)
        if active_attempt:
            from .io import read_json
            prior=read_json(active_attempt/'status.json')
            failure=dict(prior,**failure)
            failure['elapsed_until_failure_seconds']=failure['finished_unix']-prior['started_unix']
            write_json(active_attempt/'status.json',failure)
        write_json(worker_path/'failure.json',failure)
        replies.put(dict(kind='error',slot=slot,failure=failure))
    finally:
        write_json(worker_path/'lifetime.json',dict(start_unix=started,end_unix=time.time(),
                   note='Worker lifetime includes load, diagnostics and idle; rental interval must be entered separately.'))

