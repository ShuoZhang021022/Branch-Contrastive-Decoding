"""Synthetic orchestration/analysis checks, never benchmark or GPU measurements."""
from pathlib import Path
import queue
import threading

import pytest

from bcd.io import write_json,read_json,file_hash,digest,append_jsonl
from bcd.config import load_config
from bcd.runner import run,statuses,authorize_retry,exclude_cap,Workers
from bcd.analysis import analyze
from test_protocol import synthetic_data


class FakeWorkers:
    calls=[]
    def __init__(self,gpus,frozen,data,root):
        self.root=Path(root)
    def dispatch(self,queues,threshold,actions):
        for q in queues:
            assert q['concurrency'] in (1,2,4,8)
            if q['stage']!='calibration':
                assert threshold is not None
            self.calls.append(q['id'])
            path=self.root/'queues'/q['id']/'attempt-001'
            path.mkdir(parents=True)
            length=10 if q['method']=='G' else 8
            for i in q['question_ids']:
                append_jsonl(path/'outputs.jsonl',dict(question_id=i,method=q['method'],seed=q['seed'],
                    dataset=q['dataset'],stage=q['stage'],queue_id=q['id'],text=r'</think>\boxed{1}',
                    output_ids=[1]*length,stats=dict(committed_tokens=length,branch_events=int(q['method']!='G')),
                    entropy_samples=[.5,1.0]*5 if q['stage']=='calibration' else [],
                    truncated=False,request_seconds=2.,
                    counters=dict(processed_positions=length,estimated_dense_matmul_flops=length*100)))
            seconds=100/q['concurrency']
            write_json(path/'status.json',dict(status='complete',queue=q,slot=q['gpu_slot'],gpu_uuid=f"TEST-ONLY-{q['gpu_slot']}",
                metrics=dict(queue_seconds=seconds,start_unix=100,end_unix=100+seconds,
                    requests_per_second=len(q['question_ids'])/seconds,
                    committed_tokens_per_second=length*len(q['question_ids'])/seconds,
                    peak_allocated_bytes=0,peak_reserved_bytes=0,
                    estimated_dense_matmul_flops=length*len(q['question_ids'])*100)))
    def check_selected(self,cap):
        return [dict(slot=slot,cap=cap,synthetic=True) for slot in (0,1)]
    def close(self,failed=False):
        assert not failed


def prepared_fixture(path):
    path.mkdir()
    data=synthetic_data()
    write_json(path/'data.json',data)
    frozen=load_config(Path(__file__).parents[1]/'configs/runtime.json')
    frozen['data_sha256']=file_hash(path/'data.json')
    frozen['prepared_fingerprint']=digest(frozen)
    write_json(path/'frozen.json',frozen)


def test_full_protocol_pipeline_resume_analysis_and_manual_pairs(tmp_path,monkeypatch):
    import bcd.runner as runner
    import bcd.analysis as analysis
    from bcd.grading import grade
    monkeypatch.setattr(runner,'Workers',FakeWorkers)
    monkeypatch.setattr(analysis,'grade',lambda d,r,t,c:grade(d,r,t,c,timeout_override=None))
    prepared=tmp_path/'prepared'
    prepared_fixture(prepared)
    root=tmp_path/'run'
    FakeWorkers.calls=[]
    run(prepared,root)
    assert len(FakeWorkers.calls)==88
    assert len(statuses(root))==88
    assert read_json(root/'threshold.json')['complete_trajectories']==200
    assert read_json(root/'selection.json')['selection']['concurrency']==8
    run(prepared,root,resume=True)
    assert len(FakeWorkers.calls)==88  # No duplicate generation on explicit resume.
    report=analyze(root)
    for dataset in ('gsm8k','math500'):
        assert report['datasets'][dataset]['G']['accuracy']['mean']==1
        assert report['datasets'][dataset]['R']['length']['ratio_vs_G']==.8
    ledger=read_json(root/'analysis/research_budget.json')
    assert ledger['actual_completed_trajectories_including_retries']==4320
    assert ledger['actual_rental_gpu_hours'] is None
    public=read_json(root/'analysis/manual_review_blinded.json')
    assert len(public)==100 and not any('method' in p for p in public)
    assert len(list((root/'analysis').glob('*.pdf')))==4
    with pytest.raises(ValueError,match='after concurrency freezes'):
        exclude_cap(root,8,'test')


def test_retry_requires_failed_attempt_and_keeps_history(tmp_path):
    write_json(tmp_path/'plan.json',dict(queues=[dict(id='q')]))
    write_json(tmp_path/'actions.json',dict(retry_queues={},excluded_caps={}))
    attempt=tmp_path/'queues/q/attempt-001'
    write_json(attempt/'status.json',dict(status='failed'))
    authorize_retry(tmp_path,'q','Hardware interruption diagnosed; explicit repeat')
    assert read_json(tmp_path/'actions.json')['retry_queues']['q']['after_attempt']==1
    assert read_json(attempt/'status.json')['status']=='failed'
    assert (tmp_path/'action_history.jsonl').exists()


def test_peer_failure_sets_abort_instead_of_continuing():
    workers=Workers.__new__(Workers)
    workers.replies=queue.Queue()
    workers.abort=threading.Event()
    workers.replies.put(dict(kind='error',slot=0,failure=dict(error='OOM')))
    with pytest.raises(RuntimeError,match='OOM'):
        workers.receive()
    assert workers.abort.is_set()

