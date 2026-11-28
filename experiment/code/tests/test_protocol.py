import copy
from pathlib import Path
import pytest
import numpy as np

from bcd.config import load_config
from bcd.data import split_manifest
from bcd.plan import make_plan,select_concurrency
from bcd.io import seed_for
from bcd.analysis import paired_stats
from bcd.grading import last_box,final_box,rational,grade


def synthetic_data():
    def rows(label,n):
        return [dict(id=f'{label}/{i}',problem=f'{label} {i}',answer='1') for i in range(n)]
    data,_=split_manifest(rows('gtrain',150),rows('gtest',150),rows('mtrain',150),rows('mtest',150))
    return dict(datasets=data)


def test_plan_budget_and_whole_queue_pairing():
    data=synthetic_data()
    plan=make_plan(data)
    assert plan['total']==4320
    assert len(plan['queues'])==88
    for dataset in ('gsm8k','math500'):
        for seed in range(3):
            qs=[q for q in plan['queues'] if q['stage']=='main' and q['dataset']==dataset and q['seed']==seed]
            assert len(qs)==4 and len({q['gpu_slot'] for q in qs})==1
            assert all(len(q['question_ids'])==100 and q['concurrency'] is None for q in qs)
        assert len({q['gpu_slot'] for q in plan['queues'] if q['stage']=='sweep' and q['dataset']==dataset})==1
    assert seed_for('question','R',0,'fork',1,2)==seed_for('question','R',0,'fork',1,2)
    assert seed_for('question','R',0)!=seed_for('question','R',1)


def test_concurrency_selection_requires_all_methods_tasks_and_no_accuracy():
    plan=make_plan(synthetic_data())
    state={q['id']:dict(status='complete',metrics=dict(queue_seconds=100/q['concurrency']))
           for q in plan['queues'] if q['stage']=='sweep'}
    assert select_concurrency(plan,state)['concurrency']==8
    q=next(q for q in plan['queues'] if q['stage']=='sweep' and q['concurrency']==8)
    state[q['id']]['status']='failed'
    assert select_concurrency(plan,state)['concurrency']==4
    for value in state.values():
        value['status']='complete'
        value['metrics']['queue_seconds']=10
    assert select_concurrency(plan,state)['concurrency']==1


def test_config_matches_approved_protocol():
    cfg=load_config(Path(__file__).parents[1]/'configs/runtime.json')
    assert cfg['runtime']['measured']['entropy_threshold_nats'] is None
    assert cfg['policy']['top_k']==8 and cfg['policy']['k']==3
    assert cfg['runtime']['execution']['gpu_count']==2
    assert cfg['runtime']['execution']['gpu_memory_gb']==40
    assert cfg['runtime']['execution']['same_instance'] is True
    assert cfg['protocol']['confirmed']['hardware']['gpu_memory_gb']==40


def test_final_box_is_after_think_and_last_complete_only():
    assert final_box(r'<think>\boxed{99}</think> answer \boxed{\frac{1}{2}}')==r'\frac{1}{2}'
    assert final_box(r'<think>\boxed{99}') is None
    assert last_box(r'\boxed{1} then \boxed{2')=='1'
    assert rational('1,000,000')==1000000
    assert rational(r'\frac{1}{2}')==rational('0.5')
    assert not grade('gsm8k','1','<think>\\boxed{1}',{})['correct']
    assert grade('gsm8k','2','</think>\\boxed{2.0}',{})['correct']
    assert not grade('gsm8k','2','</think>\\boxed{2.00000001}',{})['correct']


def test_math_verify_symbolic_and_parse_failure():
    cfg=load_config(Path(__file__).parents[1]/'configs/runtime.json')['runtime']['answer_checking']
    # No subprocess alarm in Windows unit tests. Production uses the frozen 5-second timeout.
    assert grade('math500',r'\frac{1}{2}',r'</think>\boxed{0.5}',cfg,timeout_override=None)['correct']
    assert grade('math500','x+x',r'</think>\boxed{2x}',cfg,timeout_override=None)['correct']
    assert not grade('math500','2',r'</think>\boxed{3}',cfg,timeout_override=None)['correct']


def test_bootstrap_keeps_all_repetitions_together():
    values=np.array([[1,1,1],[0,0,0]])
    base=np.zeros((2,3))
    indices=np.array([[0,0],[1,1],[0,1]])
    result=paired_stats(values,base,indices)
    assert result['mean']==.5
    assert result['difference_vs_G']==.5
    assert 'ratio_vs_G' not in result

