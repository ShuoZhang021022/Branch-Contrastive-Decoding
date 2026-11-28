from __future__ import annotations

from collections import Counter

METHODS=('G','J','C','R')
DATASETS=('gsm8k','math500')
CAPS=(1,2,4,8)
STAGES=('calibration','development','sweep','main','latency')


def make_plan(data):
    queues=[]
    def add(stage,dataset,method,seed,concurrency,gpu,ids):
        qid=f'{stage}.{dataset}.{method}.s{seed}'
        if stage=='sweep':
            qid+=f'.c{concurrency}'
        queues.append(dict(id=qid,stage=stage,dataset=dataset,method=method,seed=seed,
                           concurrency=concurrency,gpu_slot=gpu,question_ids=ids))
    for d,dataset in enumerate(DATASETS):
        ds=data['datasets'][dataset]
        dev_ids=[x['id'] for x in ds['development']]
        test_ids=[x['id'] for x in ds['test']]
        add('calibration',dataset,'G',314159,1,d,dev_ids)
        for method in METHODS[1:]:
            add('development',dataset,method,314159,1,d,dev_ids)
        for cap in CAPS:
            # Rotate method order across caps, identically predeclared for both cards.
            start=CAPS.index(cap)
            for method in METHODS[start:]+METHODS[:start]:
                add('sweep',dataset,method,314159,cap,d,ds['sweep_ids'])
        for seed in range(3):
            gpu=(d+seed)%2
            order=METHODS[seed:]+METHODS[:seed]
            for method in order:
                add('main',dataset,method,seed,None,gpu,test_ids)
                add('latency',dataset,method,seed,1,gpu,ds['latency_ids'])
    queues.sort(key=lambda q:STAGES.index(q['stage']))  # Stable within-stage order.
    counts=Counter()
    for q in queues:
        counts[q['stage']]+=len(q['question_ids'])
    if dict(counts)!=dict(calibration=200,development=600,sweep=640,main=2400,latency=480):
        raise ValueError(f'Plan count mismatch: {counts}')
    if len({q['id'] for q in queues})!=len(queues):
        raise ValueError('Duplicate queue')
    return dict(queues=queues,counts=dict(counts),total=sum(counts.values()),
                unit='whole_queue_on_one_gpu',gpu_count=2,selected_concurrency=None)


def select_concurrency(plan,statuses,excluded_caps=()):
    totals={}
    for cap in CAPS:
        if cap in excluded_caps:
            continue
        qs=[q for q in plan['queues'] if q['stage']=='sweep' and q['concurrency']==cap]
        if len(qs)!=8:
            raise ValueError('Incomplete sweep plan')
        if any(q['id'] not in statuses or statuses[q['id']]['status']!='complete' for q in qs):
            continue
        totals[cap]=sum(statuses[q['id']]['metrics']['queue_seconds'] for q in qs)
    if not totals:
        raise ValueError('No fully feasible concurrency; formal test is blocked')
    selected=min(totals,key=lambda c:(totals[c],c))
    return dict(concurrency=selected,queue_seconds_by_cap={str(c):v for c,v in totals.items()},
                excluded_caps=sorted(excluded_caps),rule='minimum_sum_of_single_gpu_queue_seconds')

