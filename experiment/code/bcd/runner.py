from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
import queue as queue_module
import time
import uuid

import numpy as np

from .data import load_prepared
from .io import read_json,write_json,jsonl,digest,file_hash,append_jsonl
from .plan import make_plan,select_concurrency,STAGES


def code_fingerprint():
    root=Path(__file__).parent
    files={p.name:file_hash(p) for p in sorted(root.glob('*.py'))}
    return digest(files),files


def queue_attempts(root,qid):
    return sorted((Path(root)/'queues'/qid).glob('attempt-*'))


def statuses(root):
    result={}
    for directory in (Path(root)/'queues').glob('*'):
        attempts=queue_attempts(root,directory.name)
        if attempts:
            path=attempts[-1]/'status.json'
            result[directory.name]=read_json(path) if path.exists() else dict(status='incomplete')
    return result


def successful_outputs(root,qid):
    attempts=queue_attempts(root,qid)
    if not attempts or read_json(attempts[-1]/'status.json')['status']!='complete':
        raise ValueError(f'Queue not complete: {qid}')
    return jsonl(attempts[-1]/'outputs.jsonl')


def verify_outputs(q,rows):
    if len(rows)!=len(q['question_ids']) or {x['question_id'] for x in rows}!=set(q['question_ids']):
        raise ValueError(f'Missing/duplicate output in {q["id"]}')
    for row in rows:
        if (row['method'],row['seed'],row['stage'])!=(q['method'],q['seed'],q['stage']):
            raise ValueError('Output queue identity mismatch')


def freeze_threshold(root,plan):
    qs=[q for q in plan['queues'] if q['stage']=='calibration']
    samples=[]
    count=0
    for q in qs:
        rows=successful_outputs(root,q['id'])
        verify_outputs(q,rows)
        for row in rows:
            values=row['entropy_samples']
            if len(values)!=row['stats']['committed_tokens']:
                raise ValueError('Calibration must pool every generated G token position')
            samples.extend(values)
            count+=1
    if count!=200 or not samples or not np.isfinite(samples).all():
        raise ValueError('Calibration requires exactly 200 finite full trajectories')
    value=dict(threshold_nats=float(np.quantile(samples,0.99,method='linear')),
               quantile=0.99,interpolation='linear',pooled_token_positions=len(samples),
               complete_trajectories=count,scope='global_both_datasets_and_gpus',
               calibration_queues=[q['id'] for q in qs])
    path=Path(root)/'threshold.json'
    if path.exists() and read_json(path)!=value:
        raise ValueError('Frozen threshold changed')
    write_json(path,value)
    return value['threshold_nats']


class Workers:
    def __init__(self,gpus,frozen,data,root):
        from .worker import worker_main
        self.root=Path(root)
        self.launch_id=time.strftime('%Y%m%dT%H%M%S',time.gmtime())+'-'+uuid.uuid4().hex[:8]
        context=mp.get_context('spawn')
        self.replies=context.Queue()
        self.abort=context.Event()
        self.commands=[context.Queue() for _ in gpus]
        self.processes=[context.Process(target=worker_main,args=(slot,gpu,self.commands[slot],self.replies,
                      self.abort,frozen,data,str(root),self.launch_id),name=f'bcd-gpu-{slot}')
                        for slot,gpu in enumerate(gpus)]
        self.start=time.time()
        for process in self.processes:
            process.start()
        try:
            environments={}
            while len(environments)<2:
                message=self.receive()
                if message['kind']!='ready':
                    raise RuntimeError(message)
                environments[str(message['slot'])]=message['environment']
            previous=self.root/'hardware_binding.json'
            binding={slot:{k:env[k] for k in ('gpu_uuid','gpu_name','software','cpu_affinity','cpu_threads')}
                     for slot,env in environments.items()}
            if previous.exists() and read_json(previous)!=binding:
                raise RuntimeError('Hardware/software binding changed on resume; start a separate run')
            write_json(previous,binding)
        except BaseException:
            self.close(failed=True)
            raise

    def receive(self):
        while True:
            try:
                message=self.replies.get(timeout=1)
                if message['kind']=='error':
                    self.abort.set()
                    raise RuntimeError(f"Worker {message['slot']} failed: {message['failure']['error']}")
                return message
            except queue_module.Empty:
                dead=[p.name for p in self.processes if not p.is_alive()]
                if dead:
                    self.abort.set()
                    raise RuntimeError(f'Worker exited without completing queue: {dead}')

    def dispatch(self,queues,threshold,actions):
        by_slot={slot:iter([q for q in queues if q['gpu_slot']==slot]) for slot in (0,1)}
        busy=set()
        def send_next(slot):
            q=next(by_slot[slot],None)
            if q is None:
                return
            attempts=queue_attempts(self.root,q['id'])
            if attempts:
                prior=read_json(attempts[-1]/'status.json') if (attempts[-1]/'status.json').exists() else dict(status='incomplete')
                authorization=actions.get('retry_queues',{}).get(q['id'])
                if not authorization or authorization['after_attempt']!=len(attempts):
                    raise RuntimeError(f"{q['id']} has an unfinished/failed attempt; explicit retry authorization required")
            directory=self.root/'queues'/q['id']/f'attempt-{len(attempts)+1:03d}'
            self.commands[slot].put(dict(kind='queue',queue=q,threshold=threshold,attempt_dir=str(directory)))
            busy.add(slot)
        for slot in (0,1):
            send_next(slot)
        while busy:
            message=self.receive()
            if message['kind']!='queue_complete':
                raise RuntimeError(message)
            slot=message['slot']
            busy.remove(slot)
            print(f"completed {message['queue_id']} on GPU slot {slot}: {message['status']['metrics']['queue_seconds']:.2f}s",flush=True)
            send_next(slot)

    def check_selected(self,cap):
        for slot in (0,1):
            self.commands[slot].put(dict(kind='long_check',cap=cap))
        results=[]
        while len(results)<2:
            message=self.receive()
            if message['kind']!='long_checked':
                raise RuntimeError(message)
            results.append(message)
        return results

    def close(self,failed=False):
        if failed:
            self.abort.set()
        for commands in self.commands:
            commands.put(dict(kind='stop'))
        forced=[]
        for process in self.processes:
            process.join(timeout=15)
            if process.is_alive():
                forced.append(process.name)
                process.terminate()
                process.join(timeout=5)
        write_json(self.root/'launches'/f'{self.launch_id}.json',dict(start_unix=self.start,end_unix=time.time(),
                   failed=failed,forced_terminations=forced,
                   note='Process allocation interval, not rental billing. Interrupted attempts remain incomplete.'))


def run(prepared,root,gpus=(0,1),stage='all',resume=False):
    from filelock import FileLock
    root=Path(root).resolve()
    root.parent.mkdir(parents=True,exist_ok=True)
    # OS-backed lock releases after a crash; never launch two managers on one run.
    with FileLock(str(root.parent/(root.name+'.runner.lock')),timeout=0):
        return _run(prepared,root,gpus,stage,resume)


def _run(prepared,root,gpus=(0,1),stage='all',resume=False):
    frozen,data=load_prepared(prepared)
    root=Path(root).resolve()
    if len(gpus)!=2 or len(set(gpus))!=2:
        raise ValueError('Select two distinct visible A100 40GB device indices in the same instance')
    fingerprint,source_hashes=code_fingerprint()
    identity=dict(prepared_fingerprint=frozen['prepared_fingerprint'],code_fingerprint=fingerprint,
                  code_sha256=source_hashes,gpus=list(gpus))
    manifest=root/'run.json'
    if manifest.exists():
        if not resume:
            raise FileExistsError('Run exists; --resume explicitly continues only completed, identical queues')
        if read_json(manifest)!=identity:
            raise ValueError('Run inputs or source code changed; do not mix implementations')
    else:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError('Nonempty directory is not a valid existing run')
        root.mkdir(parents=True,exist_ok=True)
        write_json(manifest,identity)
        write_json(root/'frozen.json',frozen)
        write_json(root/'data.json',data)
        write_json(root/'plan.json',make_plan(data))
        write_json(root/'actions.json',dict(excluded_caps={},retry_queues={}))
    plan=read_json(root/'plan.json')
    if plan!=make_plan(data):
        raise ValueError('Queue assignment changed after preregistration')
    actions=read_json(root/'actions.json')
    excluded={int(c) for c in actions['excluded_caps']}
    workers=None
    failed=True
    try:
        chosen_stages=STAGES if stage=='all' else (stage,)
        for current in chosen_stages:
            state=statuses(root)
            threshold=None
            if current!='calibration':
                threshold=freeze_threshold(root,plan)
            if current in ('sweep','main','latency'):
                required=[q for q in plan['queues'] if q['stage']=='development']
                if any(state.get(q['id'],{}).get('status')!='complete' for q in required):
                    raise ValueError('Complete the 600 J/C/R development trajectories first')
            if current=='latency':
                required=[q for q in plan['queues'] if q['stage']=='main']
                if any(state.get(q['id'],{}).get('status')!='complete' for q in required):
                    raise ValueError('Complete all 2400 main-test trajectories before isolated latency')
            selection=None
            if current in ('main','latency'):
                outstanding=[q for q in plan['queues'] if q['stage']=='sweep' and q['concurrency'] not in excluded
                             and state.get(q['id'],{}).get('status')!='complete']
                if outstanding:
                    raise ValueError('Finish every non-excluded sweep cell before selection')
                candidate=select_concurrency(plan,state,excluded)
                selection_path=root/'selection.json'
                if selection_path.exists():
                    selection=read_json(selection_path)
                    if selection['selection']!=candidate:
                        raise ValueError('Frozen concurrency changed')
                else:
                    write_json(root/'selection_proposal.json',candidate)
                    if workers is None:
                        workers=Workers(gpus,frozen,data,root)
                    checks=workers.check_selected(candidate['concurrency'])
                    selection=dict(selection=candidate,two_gpu_long_checks=checks,
                                   frozen_before_test=True)
                    write_json(selection_path,selection)
            qs=[]
            for q in plan['queues']:
                if q['stage']!=current:
                    continue
                if current=='sweep' and q['concurrency'] in excluded:
                    continue  # Only an explicit, logged exclusion authorizes this.
                if state.get(q['id'],{}).get('status')=='complete':
                    verify_outputs(q,successful_outputs(root,q['id']))
                    continue
                q=dict(q)
                if current=='main':
                    q['concurrency']=selection['selection']['concurrency']
                qs.append(q)
            if qs:
                if workers is None:
                    workers=Workers(gpus,frozen,data,root)
                workers.dispatch(qs,threshold,actions)
            if current=='calibration':
                freeze_threshold(root,plan)
        failed=False
    finally:
        if workers:
            workers.close(failed)


def authorize_retry(root,qid,reason):
    root=Path(root)
    if not reason.strip():
        raise ValueError('A reason is required')
    plan=read_json(root/'plan.json')
    if qid not in {q['id'] for q in plan['queues']}:
        raise ValueError('Unknown queue')
    attempts=queue_attempts(root,qid)
    if not attempts or statuses(root)[qid]['status']=='complete':
        raise ValueError('Only a failed/incomplete queue can be retried')
    actions=read_json(root/'actions.json')
    action=dict(after_attempt=len(attempts),reason=reason,time_unix=time.time())
    actions['retry_queues'][qid]=action
    append_jsonl(root/'action_history.jsonl',dict(kind='retry',queue=qid,**action))
    write_json(root/'actions.json',actions)


def exclude_cap(root,cap,reason):
    root=Path(root)
    if cap not in (1,2,4,8) or not reason.strip():
        raise ValueError('Provide a tested cap and a reason')
    if (root/'selection.json').exists():
        raise ValueError('Cannot change exclusions after concurrency freezes')
    state=statuses(root)
    failed=[v for v in state.values() if v.get('queue',{}).get('stage')=='sweep'
            and v.get('queue',{}).get('concurrency')==cap and v['status']=='failed'
            and v.get('error_type') not in ('InterruptedError','KeyboardInterrupt')]
    diag_failed=[p for p in (root/'workers').glob('*/gpu*/failure.json')
                 if read_json(p).get('operation',{}).get('kind')=='long_check'
                 and read_json(p).get('operation',{}).get('cap')==cap]
    if not failed and not diag_failed:
        raise ValueError('Exclusion requires recorded failure evidence; do not tune by accuracy')
    action=dict(reason=reason,time_unix=time.time())
    actions=read_json(root/'actions.json')
    actions['excluded_caps'][str(cap)]=action
    append_jsonl(root/'action_history.jsonl',dict(kind='exclude_cap',cap=cap,**action))
    write_json(root/'actions.json',actions)


def diagnose(prepared,root,gpus=(0,1),long_cap=None):
    frozen,data=load_prepared(prepared)
    root=Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Use a new diagnostics directory; all extra costs are retained')
    root.mkdir(parents=True,exist_ok=True)
    write_json(root/'diagnostic_manifest.json',dict(prepared_fingerprint=frozen['prepared_fingerprint'],
               complete_benchmark_trajectories=0,long_cap=long_cap,
               note='Extra diagnostics; include this directory in research cost accounting.'))
    workers=Workers(gpus,frozen,data,root)
    failed=True
    try:
        if long_cap is not None:
            workers.check_selected(long_cap)
        failed=False
    finally:
        workers.close(failed)

