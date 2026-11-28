"""Check the approved acceptance rules by injecting errors into real forwards."""
import pytest
import torch

from bcd.backend import Backend
from bcd.cache import KV
from bcd.diagnostics import NumericalDiagnosticError,short_check
from bcd.numerics_audit import NativeForwards


def test_cross_shape_errors_are_reported_with_unchanged_tolerance(model,monkeypatch):
    original=NativeForwards.forward
    def shifted_full(self,*args,**kwargs):
        value=original(self,*args,**kwargs)
        return value+1 if kwargs.get('label')=='audit_hf_full' else value
    monkeypatch.setattr(NativeForwards,'forward',shifted_full)
    report,ledger=short_check(Backend(model),.05,.01)
    assert report['passed'] and report['gate']=='matched_native_v1'
    assert report['original_tolerance']==dict(atol=.05,rtol=.01)
    assert all(case['comparisons']['bcd_full_vs_hf_full']['outside_original_tolerance']>0
               for case in report['cases'])
    assert len(ledger)==38 and sum(row['processed_positions'] for row in ledger)==106


@pytest.mark.parametrize('fault',['ragged','continuation','serial','no_commit','commit_kv'])
def test_matched_or_commit_errors_block_startup_and_preserve_costs(model,monkeypatch,fault):
    backend=Backend(model)
    if fault=='ragged':
        original=NativeForwards.ragged
        def corrupt(self,*args,**kwargs):
            logits,caches=original(self,*args,**kwargs)
            return [value+1 for value in logits],caches
        monkeypatch.setattr(NativeForwards,'ragged',corrupt)
    elif fault in ('continuation','serial'):
        original=NativeForwards.forward
        label='audit_hf_ragged_next' if fault=='continuation' else 'audit_hf_matched_serial_next'
        def corrupt(self,*args,**kwargs):
            value=original(self,*args,**kwargs)
            return value+1 if kwargs.get('label')==label else value
        monkeypatch.setattr(NativeForwards,'forward',corrupt)
    elif fault=='no_commit':
        original=backend.forward
        def corrupt(ops):
            values=original(ops)
            return [value+1 for value in values] if ops[0].kind=='audit_no_commit' else values
        monkeypatch.setattr(backend,'forward',corrupt)
    else:
        original=KV.commit_from
        @torch.inference_mode()
        def corrupt(self,selected):
            original(self,selected)
            self.buffers[0][0][0,0,0]+=1
        monkeypatch.setattr(KV,'commit_from',corrupt)
    with pytest.raises(NumericalDiagnosticError) as failure:
        short_check(backend,.05,.01)
    assert not failure.value.diagnostic_report['passed']
    assert failure.value.diagnostic_report['status']=='failed'
    assert len(backend.ledger)==38
    assert sum(row['processed_positions'] for row in backend.ledger)==106
    assert any('audit_hf_ragged_branch' in row['kinds'] for row in backend.ledger)


def test_nonfinite_reference_blocks_startup_with_partial_ledger(model,monkeypatch):
    original=NativeForwards.forward
    def nonfinite(self,*args,**kwargs):
        value=original(self,*args,**kwargs)
        return value*float('nan') if kwargs.get('label')=='audit_hf_full' else value
    monkeypatch.setattr(NativeForwards,'forward',nonfinite)
    backend=Backend(model)
    with pytest.raises(ValueError,match='Nonfinite'):
        short_check(backend,.05,.01)
    assert any('audit_hf_full' in row['kinds'] for row in backend.ledger)


def test_native_exception_keeps_completed_reference_work(model,monkeypatch):
    original=NativeForwards.forward
    def fail(self,*args,**kwargs):
        original(self,*args,**kwargs)
        raise RuntimeError('injected native failure')
    monkeypatch.setattr(NativeForwards,'forward',fail)
    backend=Backend(model)
    with pytest.raises(RuntimeError,match='injected native failure'):
        short_check(backend,.05,.01)
    assert len(backend.ledger)==4
    assert backend.ledger[-1]['kinds']==['audit_hf_ragged_prefill']
