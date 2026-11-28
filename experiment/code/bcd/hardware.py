"""Validate the user-confirmed two full A100 40GB GPUs, not MIG partitions."""
import csv
import io


def normalized_uuid(value):
    return str(value).removeprefix('GPU-').lower()


def gpu_process_ids(inventory_csv, gpu_uuid):
    """Read NVML process IDs without interpreting them as container-local PIDs."""
    result=[]
    for row in csv.reader(io.StringIO(inventory_csv)):
        if not row:
            continue
        if len(row)!=2 or not row[0].strip() or not row[1].strip().isdigit():
            raise RuntimeError('Cannot validate GPU occupancy: malformed nvidia-smi process inventory')
        pid=int(row[1].strip())
        if pid<=0:
            raise RuntimeError('Cannot validate GPU occupancy: invalid nvidia-smi process ID')
        if normalized_uuid(row[0].strip())==normalized_uuid(gpu_uuid):
            result.append(pid)
    return result


def require_idle_gpu(inventory_csv, gpu_uuid):
    """The inventory must have been captured before this worker initialized CUDA."""
    pids=gpu_process_ids(inventory_csv,gpu_uuid)
    if pids:
        raise RuntimeError(f'Assigned GPU was occupied before worker CUDA initialization: nvidia-smi PIDs {pids}')


def require_one_gpu_process(inventory_csv, gpu_uuid):
    """After loading, one compute process is expected on this worker's GPU.

    A pre-CUDA idle check precedes this check. Together they avoid comparing
    host/NVML PIDs to os.getpid(), which may be in a different PID namespace.
    This is a startup check, not an exclusive reservation against future work.
    """
    pids=gpu_process_ids(inventory_csv,gpu_uuid)
    if len(pids)!=1:
        raise RuntimeError(f'Expected one compute process on assigned GPU after model load; nvidia-smi PIDs {pids}')
    return pids[0]


def validate_gpu(name, memory_bytes, gpu_uuid, inventory_csv, expected_memory_gb=40):
    if expected_memory_gb != 40:
        raise ValueError('This protocol revision requires A100 40GB')
    # Product capacity is nominal. Allow driver-reserved memory and GB/GiB reporting;
    # deliberately reject the 80GB product so performance results cannot be mixed.
    if ('A100' not in name or 'MIG' in name.upper() or '80GB' in name.upper()
            or not 37*1024**3 <= memory_bytes <= 45*1024**3):
        raise RuntimeError(f'Expected full A100 40GB, found {name}, {memory_bytes} bytes')
    rows=list(csv.reader(io.StringIO(inventory_csv)))
    matches=[row for row in rows if len(row)==4 and normalized_uuid(row[0].strip())==normalized_uuid(gpu_uuid)]
    # A MIG device UUID is not a physical GPU UUID. Require an unambiguous full card.
    if len(matches)!=1:
        raise RuntimeError('CUDA UUID must match exactly one physical GPU in nvidia-smi')
    uuid,name_smi,memory_mib,mig=[v.strip() for v in matches[0]]
    if ('A100' not in name_smi or not 37*1024 <= float(memory_mib) <= 45*1024
            or mig not in ('Disabled','N/A','[N/A]')):
        raise RuntimeError('Expected a physical A100 40GB with MIG disabled')
    return dict(physical_gpu_uuid=uuid,name=name_smi,memory_mib=float(memory_mib),mig_mode=mig)

