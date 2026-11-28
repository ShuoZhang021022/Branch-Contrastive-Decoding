from __future__ import annotations

import torch
from .backend import Forward
from .cache import KV
from .numerics_audit import NativeForwards,compare_model


class NumericalDiagnosticError(AssertionError):
    def __init__(self,message,report):
        super().__init__(message)
        self.diagnostic_report=report


def execute(backend,ops):
    results=[]
    for start in range(0,len(ops),backend.max_batch):
        results.extend(backend.forward(ops[start:start+backend.max_batch]))
    return results


def short_check(backend,atol,rtol):
    """User-approved matched-native gate; cross-shape errors remain reported."""
    backend.reset_ledger()
    native=NativeForwards(backend.model)
    try:
        report,_=compare_model(backend.model,atol,rtol,backend,native)
    finally:
        # Preserve every completed reference forward even when a later control
        # fails. Worker failure handling writes this same partial ledger.
        backend.ledger.extend(native.ledger)
    checks=('bcd_commit_vs_no_commit','bcd_serial_vs_hf_matched_serial',
            'bcd_branch_vs_hf_ragged','bcd_commit_vs_hf_ragged')
    report.update(passed=False,status='checking',automatic_pass=False,
                  gate='matched_native_v1',gated_logit_comparisons=list(checks),
                  interpretation='Exact commit KV and matched-shape logits gate startup. '
                  'Cross-shape comparisons remain descriptive; tolerances are unchanged.')
    for case in report['cases']:
        reason=None
        if case['cache_commit']['unequal_elements']:
            reason=f"row{case['row']}: cache commit changed KV values"
        else:
            for name in checks:
                values=case['comparisons'][name]
                if values['outside_original_tolerance']:
                    reason=(f"row{case['row']}: {name} failed existing atol={atol}, rtol={rtol}; "
                            f"max_abs={values['max_abs']}, "
                            f"outside_tolerance={values['outside_original_tolerance']}/{values['elements']}")
                    break
        if reason:
            report.update(status='failed',failure_reason=reason)
            raise NumericalDiagnosticError(reason,report)
    report.update(passed=True,status='passed',automatic_pass=True)
    return report,backend.finish_ledger()


def long_check(backend,cap,length,chunk):
    """Worst-length active KV plus all three roots and six cross continuations.

    Synthetic fixed tokens only; records every real forward and its padded shape.
    No sampled full answer is produced or counted in the 4320 trajectory budget.
    """
    backend.reset_ledger()
    caches=[KV() for _ in range(cap)]
    token=3%backend.config.vocab_size
    for start in range(0,length,chunk):
        block=[token]*min(chunk,length-start)
        execute(backend,[Forward(k,block,'diagnostic_long_prefill',f'long{i}',True) for i,k in enumerate(caches)])
    roots=[[k.fork() for _ in range(3)] for k in caches]
    execute(backend,[Forward(k,[(token+j)%backend.config.vocab_size],'diagnostic_roots',f'long{i}')
                     for i,row in enumerate(roots) for j,k in enumerate(row)])
    tails=[[k.fork() for k in row] for row in roots]
    execute(backend,[Forward(k,[token]*4,'diagnostic_rollout',f'long{i}') for i,row in enumerate(tails) for k in row])
    cross=[Forward(roots[i][j].fork(),[(token+z)%backend.config.vocab_size]*4,'diagnostic_cross',f'long{i}')
           for i in range(cap) for j in range(3) for z in range(3) if j!=z]
    execute(backend,cross)
    for main,row in zip(caches,tails):
        main.commit_from(row[0])
    execute(backend,[Forward(k,[token],'diagnostic_finalize',f'long{i}') for i,k in enumerate(caches)])
    return dict(passed=True,concurrency=cap,prefix_length=length),backend.finish_ledger()

