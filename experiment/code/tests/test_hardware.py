import pytest
from bcd.hardware import validate_gpu,gpu_process_ids,require_idle_gpu,require_one_gpu_process


@pytest.mark.parametrize('mib',[40000,40536,40960])
def test_accept_full_a100_40gb(mib):
    result=validate_gpu('NVIDIA A100-SXM4-40GB',mib*1024**2,'abc',
                        f'GPU-abc, NVIDIA A100-SXM4-40GB, {mib}, Disabled\n')
    assert result['physical_gpu_uuid']=='GPU-abc'


@pytest.mark.parametrize('name,gib,uuid,inventory',[
    ('NVIDIA A100-SXM4-80GB',80,'abc','GPU-abc, NVIDIA A100-SXM4-80GB, 81920, Disabled'),
    ('NVIDIA A100-SXM4-40GB MIG 3g.20gb',20,'abc','GPU-abc, NVIDIA A100-SXM4-40GB, 40960, Enabled'),
    ('NVIDIA A100-SXM4-40GB',40,'abc','GPU-abc, NVIDIA A100-SXM4-40GB, 40960, Enabled'),
    ('NVIDIA A100-SXM4-40GB',40,'partition','GPU-physical, NVIDIA A100-SXM4-40GB, 40960, Disabled'),
    ('NVIDIA A40',40,'abc','GPU-abc, NVIDIA A40, 40960, Disabled'),
])
def test_reject_wrong_memory_model_or_partition(name,gib,uuid,inventory):
    with pytest.raises(RuntimeError):
        validate_gpu(name,gib*1024**3,uuid,inventory)


def test_process_inventory_uses_uuid_not_device_order_or_local_pid():
    inventory=' GPU-BBB , 10\n GPU-AAA , 117782\n'
    assert gpu_process_ids(inventory,'aaa')==[117782]
    assert require_one_gpu_process(inventory,'GPU-aaa')==117782
    require_idle_gpu(inventory,'ccc')
    with pytest.raises(RuntimeError,match='occupied before'):
        require_idle_gpu(inventory,'aaa')


@pytest.mark.parametrize('inventory',['garbled','GPU-a, N/A','GPU-a, 0','GPU-a, -3','GPU-a, 3, extra',', 3'])
def test_malformed_process_inventory_is_not_treated_as_idle(inventory):
    with pytest.raises(RuntimeError):
        require_idle_gpu(inventory,'a')
