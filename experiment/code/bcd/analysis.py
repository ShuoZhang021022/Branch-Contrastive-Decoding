from __future__ import annotations

import csv
import importlib.metadata
import random
import time
import traceback
from pathlib import Path

import numpy as np

from .grading import grade
from .io import read_json,write_json,jsonl,append_jsonl
from .plan import DATASETS,METHODS
from .runner import statuses,successful_outputs,verify_outputs,queue_attempts


def interval(values):
    values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite statistic; do not silently discard bootstrap replicates')
    lo,hi=np.percentile(values,[2.5,97.5])
    return dict(low=float(lo),high=float(hi),degenerate=bool(lo==hi))


def paired_stats(values,baseline,indices):
    # Equal-weight questions, with all repetitions kept together.
    means=np.asarray(values,dtype=float).mean(axis=1)
    base=np.asarray(baseline,dtype=float).mean(axis=1)
    draws=means[indices].mean(axis=1)
    base_draws=base[indices].mean(axis=1)
    result=dict(mean=float(means.mean()),ci95=interval(draws),
                difference_vs_G=float((means-base).mean()),difference_ci95=interval(draws-base_draws))
    if (base_draws>0).all() and base.mean()>0:
        result.update(ratio_vs_G=float(means.mean()/base.mean()),ratio_ci95=interval(draws/base_draws))
    return result


def collect(root,plan,stage):
    rows=[]
    for q in plan['queues']:
        if q['stage']!=stage:
            continue
        batch=successful_outputs(root,q['id'])
        verify_outputs(q,batch)
        rows.extend(batch)
    return rows


def budget(root,plan):
    root=Path(root)
    records=[]
    for q in plan['queues']:
        for attempt in queue_attempts(root,q['id']):
            status=read_json(attempt/'status.json') if (attempt/'status.json').exists() else dict(status='incomplete')
            outputs=jsonl(attempt/'outputs.jsonl') if (attempt/'outputs.jsonl').exists() else []
            record=dict(queue=q['id'],stage=q['stage'],attempt=attempt.name,status=status['status'],
                        completed_trajectories=len(outputs),slot=q['gpu_slot'])
            metrics=status.get('metrics',{})
            record.update(queue_seconds=metrics.get('queue_seconds'),
                          failed_elapsed_seconds=status.get('elapsed_until_failure_seconds'),
                          estimated_dense_matmul_flops=metrics.get('estimated_dense_matmul_flops'))
            if metrics:
                record.update(start_unix=metrics['start_unix'],end_unix=metrics['end_unix'])
            records.append(record)
    complete=[r for r in records if r['status']=='complete']
    allocated_seconds=sum(r['queue_seconds'] or r['failed_elapsed_seconds'] or 0 for r in records)
    makespan=max((r['end_unix'] for r in complete),default=0)-min((r['start_unix'] for r in complete),default=0)
    diagnostics=[]
    for path in sorted((root/'workers').glob('*/gpu*/*.json')):
        if path.name not in ('startup_diagnostics.json',) and not path.name.startswith(('long_check','failed_partial_forward_ledger')):
            continue
        value=read_json(path)
        ledger=value if isinstance(value,list) else value.get('ledger',[])
        diagnostics.append(dict(path=str(path.relative_to(root)),
                     estimated_dense_matmul_flops=sum(x['estimated_dense_matmul_flops'] for x in ledger),
                     processed_positions=sum(x['processed_positions'] for x in ledger),
                     seconds=value.get('seconds') if isinstance(value,dict) else None,
                     kind='partial_failure_work' if 'failed_partial' in path.name else 'diagnostic'))
    lifetimes=[read_json(p) for p in (root/'workers').glob('*/gpu*/lifetime.json')]
    rental_path=root/'rental_intervals.json'
    rental=read_json(rental_path) if rental_path.exists() else None
    return dict(planned_complete_trajectories=plan.get('total',4320),attempts=records,
                planned_queues_without_attempts=[q['id'] for q in plan['queues'] if not queue_attempts(root,q['id'])],
                actual_completed_trajectories_including_retries=sum(r['completed_trajectories'] for r in records),
                successful_queue_gpu_hours=sum(r['queue_seconds'] for r in complete)/3600,
                known_queue_and_failed_gpu_hours=allocated_seconds/3600,
                wall_seconds_first_completed_queue_start_to_last_finish=makespan,
                worker_allocation_gpu_hours=sum(x['end_unix']-x['start_unix'] for x in lifetimes)/3600,
                actual_rental_gpu_hours=None if rental is None else sum(x['end_unix']-x['start_unix'] for x in rental)/3600,
                rental_intervals=rental,diagnostic_and_partial_work=diagnostics,
                known_forward_flops=sum(r['estimated_dense_matmul_flops'] or 0 for r in records)+sum(x['estimated_dense_matmul_flops'] for x in diagnostics),
                missing_failed_costs=any(r['status']!='complete' and r['failed_elapsed_seconds'] is None for r in records),
                note='No GPU-hour division by two. Failed partial ledgers are added once. Warmup/long checks, reloads, idle and billing are distinct. Dense matmul estimates exclude non-matmul operations and may overestimate masked attention work.')


def analyze(root,extra_diagnostics=()):
    root=Path(root)
    if importlib.metadata.version('math-verify')!='0.8.0':
        raise RuntimeError('Use the pinned math-verify==0.8.0 checker')
    frozen=read_json(root/'frozen.json')
    data=read_json(root/'data.json')
    plan=read_json(root/'plan.json')
    state=statuses(root)
    rows=collect(root,plan,'main')
    latency=collect(root,plan,'latency')
    destination=root/'analysis'
    destination.mkdir(exist_ok=True)
    references={r['id']:r for ds in data['datasets'].values() for r in ds['test']}
    graded=[]
    for row in rows:
        try:
            result=grade(row['dataset'],references[row['question_id']]['answer'],row['text'],frozen['runtime']['answer_checking'])
        except BaseException as error:
            failure=dict(status='failed',time_unix=time.time(),question_id=row['question_id'],
                         method=row['method'],seed=row['seed'],error_type=type(error).__name__,
                         error=str(error),traceback=traceback.format_exc(),already_graded=len(graded))
            write_json(destination/'checker_status.json',failure)
            append_jsonl(destination/'checker_history.jsonl',failure)
            raise
        graded.append(dict(question_id=row['question_id'],dataset=row['dataset'],method=row['method'],seed=row['seed'],**result))
    checker_status=dict(status='complete',graded=len(graded),time_unix=time.time())
    write_json(destination/'checker_status.json',checker_status)
    append_jsonl(destination/'checker_history.jsonl',checker_status)
    checks={(g['question_id'],g['method'],g['seed']):g for g in graded}
    lookup={(r['question_id'],r['method'],r['seed']):r for r in rows}
    latency_lookup={(r['question_id'],r['method'],r['seed']):r for r in latency}
    report=dict(scope='100 fixed test questions per dataset, 3 repetitions; not full benchmark',
                bootstrap=dict(unit='paired_question_all_three_repetitions',replicates=10000,seed=271828),datasets={})
    for dataset in DATASETS:
        ids=[r['id'] for r in data['datasets'][dataset]['test']]
        lid=data['datasets'][dataset]['latency_ids']
        rng=np.random.default_rng(271828)
        indices=rng.integers(0,len(ids),(10000,len(ids)))
        latency_indices=rng.integers(0,len(lid),(10000,len(lid)))
        accuracy={m:np.array([[checks[(i,m,s)]['correct'] for s in range(3)] for i in ids],dtype=float) for m in METHODS}
        length={m:np.array([[lookup[(i,m,s)]['stats']['committed_tokens'] for s in range(3)] for i in ids]) for m in METHODS}
        delay={m:np.array([[latency_lookup[(i,m,s)]['request_seconds'] for s in range(3)] for i in lid]) for m in METHODS}
        metrics={}
        for method in METHODS:
            queues=[state[q['id']] for q in plan['queues'] if q['stage']=='main' and q['dataset']==dataset and q['method']==method]
            observations=[dict(seed=q['queue']['seed'],gpu_slot=q['slot'],gpu_uuid=q['gpu_uuid'],
                              queue_seconds=q['metrics']['queue_seconds'],
                              requests_per_second=q['metrics']['requests_per_second'],
                              committed_tokens_per_second=q['metrics']['committed_tokens_per_second'],
                              peak_allocated_bytes=q['metrics']['peak_allocated_bytes'],
                              peak_reserved_bytes=q['metrics']['peak_reserved_bytes'],
                              estimated_dense_matmul_flops=q['metrics']['estimated_dense_matmul_flops']) for q in queues]
            total=sum(q['queue_seconds'] for q in observations)
            grouped={}
            for q in observations:
                grouped.setdefault(q['gpu_uuid'],[]).append(q)
            per_gpu={gpu:dict(queues=len(qs),requests=100*len(qs),queue_seconds=sum(q['queue_seconds'] for q in qs),
                            requests_per_second=100*len(qs)/sum(q['queue_seconds'] for q in qs)) for gpu,qs in grouped.items()}
            selected=[lookup[(i,method,s)] for i in ids for s in range(3)]
            both=accuracy[method].astype(bool)&accuracy['G'].astype(bool)
            metrics[method]=dict(accuracy=paired_stats(accuracy[method],accuracy['G'],indices),
                                length=paired_stats(length[method],length['G'],indices),
                                isolated_latency=paired_stats(delay[method],delay['G'],latency_indices),
                                queue_observations=observations,cumulative_single_gpu_queue_seconds=total,
                                single_gpu_equivalent_requests_per_second=300/total,
                                amortized_seconds_per_request=total/300,per_gpu=per_gpu,
                                queue_range_seconds=[min(q['queue_seconds'] for q in observations),max(q['queue_seconds'] for q in observations)],
                                model_dense_matmul_flops_estimate=sum(q['estimated_dense_matmul_flops'] for q in observations),
                                truncation_rate=sum(r['truncated'] for r in selected)/len(selected),
                                branches=sum(r['stats']['branch_events'] for r in selected),
                                committed_tokens=sum(r['stats']['committed_tokens'] for r in selected),
                                actual_processed_positions=sum(r['counters']['processed_positions'] for r in selected),
                                both_correct_pairs=int(both.sum()),
                                both_correct_mean_token_difference=float((length[method]-length['G'])[both].mean()) if both.any() else None)
        report['datasets'][dataset]=metrics
    write_json(destination/'graded_main_outputs.json',graded)
    from .runner import code_fingerprint
    write_json(destination/'analysis_provenance.json',dict(code_fingerprint=code_fingerprint()[0],
               checking_configuration=frozen['runtime']['answer_checking'],
               math_verify_version=importlib.metadata.version('math-verify'),
               numpy_version=np.__version__,formal_noninferiority_test=False))
    write_json(destination/'report.json',report)
    ledger=budget(root,plan)
    extras=[]
    for extra in extra_diagnostics:
        extra=Path(extra)
        manifest=read_json(extra/'diagnostic_manifest.json')
        if manifest['prepared_fingerprint']!=frozen['prepared_fingerprint']:
            raise ValueError('Extra diagnostic run used different frozen inputs')
        extras.append(dict(path=str(extra.resolve()),budget=budget(extra,dict(queues=[],total=0))))
    ledger['separate_diagnostic_runs']=extras
    ledger['known_forward_flops_including_separate_diagnostics']=ledger['known_forward_flops']+sum(x['budget']['known_forward_flops'] for x in extras)
    ledger['worker_gpu_hours_including_separate_diagnostics']=ledger['worker_allocation_gpu_hours']+sum(x['budget']['worker_allocation_gpu_hours'] for x in extras)
    write_json(destination/'research_budget.json',ledger)
    plot(report,destination)
    export_manual(root,data,lookup,destination)
    return report


def plot(report,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for dataset,metrics in report['datasets'].items():
        fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
        panels=[('accuracy','mean','ci95','Accuracy',1),
                ('accuracy','difference_vs_G','difference_ci95','Accuracy difference vs G (pp)',100),
                ('length','mean','ci95','Committed output tokens',1),
                ('length','ratio_vs_G','ratio_ci95','Length ratio vs G',1),
                ('isolated_latency','mean','ci95','Isolated request seconds (20-question subset)',1),
                ('isolated_latency','difference_vs_G','difference_ci95','Paired isolated latency difference (s)',1)]
        for ax,(key,field,ci,title,scale) in zip(axes.flat,panels):
            for i,m in enumerate(METHODS):
                value=metrics[m][key][field]*scale
                bounds=metrics[m][key][ci]
                ax.plot(i,value,'o',color='C'+str(i))
                ax.vlines(i,bounds['low']*scale,bounds['high']*scale,color='C'+str(i))
            ax.set_xticks(range(4),METHODS)
            ax.set_title(title)
            ax.grid(alpha=.25)
            if key=='accuracy' and field=='mean':
                ax.set_ylim(-.02,1.02)
        fig.suptitle(dataset+' — paired question bootstrap, 95% intervals')
        fig.savefig(destination/f'{dataset}_effects.png',dpi=180)
        fig.savefig(destination/f'{dataset}_effects.pdf')
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
        for index,m in enumerate(METHODS):
            v=metrics[m]
            accuracy=v['accuracy']['mean']
            for repeat,q in enumerate(v['queue_observations']):
                axes[0].scatter(q['queue_seconds'],accuracy,alpha=.65,color=f'C{index}',
                                marker=('o','s','^')[repeat],label=m if repeat==0 else None)
            axes[1].scatter(v['model_dense_matmul_flops_estimate'],accuracy,label=m,color=f'C{index}')
        axes[0].set_xlabel('Single-GPU 100-request queue seconds (3 observations)')
        axes[1].set_xlabel('Total estimated dense matmul FLOPs (300 requests)')
        for ax in axes:
            ax.set_ylabel('Accuracy')
            ax.set_ylim(-.02,1.02)
            ax.grid(alpha=.25)
            ax.legend()
        fig.savefig(destination/f'{dataset}_cost.png',dpi=180)
        fig.savefig(destination/f'{dataset}_cost.pdf')
        plt.close(fig)


def export_manual(root,data,lookup,destination):
    rng=random.Random(43)
    public,private=[],[]
    for dataset in DATASETS:
        for index,qid in enumerate(data['datasets'][dataset]['manual_ids']):
            order=['G','R']
            rng.shuffle(order)
            pair=f'{dataset}-{index+1:03d}'
            records={r['id']:r for r in data['datasets'][dataset]['test']}
            public.append(dict(pair_id=pair,problem=records[qid]['problem'],
                               output_A=lookup[(qid,order[0],0)]['text'],output_B=lookup[(qid,order[1],0)]['text'],
                               repeated_derivation_A='',repeated_derivation_B='',generic_transition_A='',
                               generic_transition_B='',useful_checking_notes='',reviewer_notes=''))
            private.append(dict(pair_id=pair,question_id=qid,seed=0,A=order[0],B=order[1]))
    if len(public)!=100:
        raise ValueError('Manual review must contain 100 pairs')
    write_json(destination/'manual_review_blinded.json',public)
    write_json(destination/'manual_review_key_private.json',private)
    with (destination/'manual_review_blinded.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(public[0]))
        writer.writeheader()
        writer.writerows(public)

