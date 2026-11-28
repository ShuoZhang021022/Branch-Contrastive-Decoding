"""Production callers do not wrap decoding/diagnostics in inference_mode."""
import pytest
import torch

from bcd.backend import Backend,Forward
from bcd.cache import KV
from bcd.diagnostics import short_check,long_check


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('allocation_block',[2,256])
def test_commit_in_normal_context_preserves_values_and_copy_accounting(model,dtype,allocation_block):
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
    backend=Backend(model.to(dtype=dtype))
    root=KV(allocation_block=allocation_block)
    prefix=[1,2,3]
    tail=[4,5,6,7]
    backend.forward([Forward(root,prefix,'prefill','q')])
    prefix_values=[tuple(x[:,:len(prefix)].clone() for x in pair) for pair in root.buffers]
    pointers=[pair[0].data_ptr() for pair in root.buffers]
    assert all(torch.is_inference(t) for pair in root.buffers for t in pair)
    before_capacity=root.capacity
    before_bytes=root.copied_bytes
    fork=root.fork()
    backend.forward([Forward(fork,tail,'rollout','q')])

    # No enclosing inference_mode: this is the server's actual call pattern.
    root.commit_from(fork)
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
    assert root.length==len(prefix)+len(tail)
    grew=len(prefix)+len(tail)>before_capacity
    byte_per_position=sum(pair[0].shape[0]*pair[0].shape[2]*2*pair[0].element_size()
                          for pair in root.buffers)
    assert root.copied_bytes-before_bytes==byte_per_position*(len(tail)+(len(prefix) if grew else 0))
    for i,(pair,original) in enumerate(zip(root.buffers,prefix_values)):
        assert (pair[0].data_ptr()!=pointers[i])==grew
        for actual,expected in zip(pair,original):
            torch.testing.assert_close(actual[:,:len(prefix)],expected,atol=0,rtol=0)
            assert torch.is_inference(actual) and not actual.requires_grad
    actual=backend.forward([Forward(root,[8],'winner_finalize','q')])[0][-1]
    with torch.no_grad():
        expected=model(torch.tensor([prefix+tail+[8]]),use_cache=False).logits[0,-1].float()
    tol=(2e-6,2e-6) if dtype==torch.float32 else (.05,.01)
    torch.testing.assert_close(actual,expected,atol=tol[0],rtol=tol[1])


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_diagnostics_from_normal_context(model,dtype):
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
    backend=Backend(model.to(dtype=dtype))
    short,short_ledger=short_check(backend,.05,.01)
    assert short['passed'] and short_ledger
    long,long_ledger=long_check(backend,cap=2,length=8,chunk=4)
    assert long['passed'] and long_ledger
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
