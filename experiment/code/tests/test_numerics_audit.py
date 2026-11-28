import pytest
import torch
from bcd.backend import Backend
from bcd.numerics_audit import NativeForwards,compare_logits,compare_model


def test_audit_reports_original_tolerance_without_changing_it():
    result=compare_logits(torch.tensor([[1.,2.,3.2]]),torch.tensor([[1.,2.,3.]]),.05,.01)
    assert result['outside_original_tolerance']==1
    assert result['top1_actual']==result['top1_reference']==[2]
    assert result['examples'][0]['token_id']==2
    assert result['max_abs']==pytest.approx(.2,abs=1e-6)
    assert result['total_variation'][0]>0


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_native_controls_and_budget(model,dtype,tmp_path):
    model.to(dtype=dtype)
    backend=Backend(model)
    native=NativeForwards(model)
    report,outputs=compare_model(model,.05,.01,backend,native)
    assert not report['automatic_pass']
    assert report['original_tolerance']=={'atol':.05,'rtol':.01}
    assert len(report['cases'])==2
    for case in report['cases']:
        assert case['cache_commit']['unequal_elements']==0
        values=case['comparisons']['bcd_serial_vs_hf_matched_serial']
        assert values['outside_original_tolerance']==0
        values=case['comparisons']['bcd_full_vs_hf_full']
        assert values['outside_original_tolerance']==0
        for name in ('bcd_branch_vs_hf_ragged','bcd_commit_vs_hf_ragged'):
            assert case['comparisons'][name]['outside_original_tolerance']==0
        assert case['native_ragged_cache']['max_abs']<=(2e-6 if dtype==torch.float32 else .01)
        values=outputs[str(case['row'])]
        atol,rtol=(2e-6,2e-6) if dtype==torch.float32 else (.05,.01)
        torch.testing.assert_close(values['hf_ragged_branch'],values['hf_full_branch'],atol=atol,rtol=rtol)
        torch.testing.assert_close(values['hf_ragged_next'],values['hf_full'],atol=atol,rtol=rtol)
    assert set(outputs)=={'0','1'}
    assert len(backend.ledger)+len(native.ledger)==38
    assert sum(r['processed_positions'] for r in backend.ledger+native.ledger)==106
    assert sum(r['estimated_dense_matmul_flops'] for r in backend.ledger+native.ledger)>0
    from bcd.io import write_json
    from bcd.analysis import budget
    folder=tmp_path/'workers/audit/gpu0'
    write_json(folder/'startup_diagnostics.json',dict(status='audit_complete_requires_review',
               ledger=backend.ledger+native.ledger,seconds=3.))
    write_json(folder/'lifetime.json',dict(start_unix=10.,end_unix=14.))
    costs=budget(tmp_path,dict(queues=[],total=0))
    assert costs['actual_completed_trajectories_including_retries']==0
    assert costs['diagnostic_and_partial_work'][0]['processed_positions']==106
    assert costs['known_forward_flops']==sum(r['estimated_dense_matmul_flops'] for r in backend.ledger+native.ledger)
    assert costs['worker_allocation_gpu_hours']==4/3600
