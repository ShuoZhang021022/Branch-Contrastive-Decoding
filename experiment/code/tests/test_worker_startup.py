"""Exercise the real worker startup flow with synthetic CUDA/NVML inventories.

No physical GPU or model weights are used. The process-ID mismatch regression
models a container whose os.getpid() differs from nvidia-smi's host PID.
"""
import os
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers

from bcd.config import load_config
from bcd.io import read_json
from bcd.worker import worker_main


@pytest.mark.parametrize('case',[
    'container_pid_differs',
    'peer_on_other_gpu',
    'preexisting_external',
    'preexisting_pid_equals_container_pid',
    'additional_process_after_load',
    'missing_process_after_load',
    'malformed_before',
    'malformed_after',
    'cuda_initialized_too_early',
    'inventory_query_fails',
])
def test_worker_container_occupancy(case,tmp_path,monkeypatch):
    import bcd.worker as worker
    import bcd.backend as backend_module
    import bcd.diagnostics as diagnostics

    host_pid=os.getpid()+100000
    before=''
    after=f'GPU-self, {host_pid}\n'
    if case=='peer_on_other_gpu':
        before='GPU-peer, 7654321\n'
        after+='GPU-peer, 7654321\n'
    elif case=='preexisting_external':
        before='GPU-self, 7654321\n'
    elif case=='preexisting_pid_equals_container_pid':
        before=f'GPU-self, {os.getpid()}\n'
    elif case=='additional_process_after_load':
        after+='GPU-self, 7654321\n'
    elif case=='missing_process_after_load':
        after=''
    elif case=='malformed_before':
        before='unreadable inventory\n'
    elif case=='malformed_after':
        after='GPU-self, N/A\n'

    events=[]
    state={'cuda':case=='cuda_initialized_too_early','loaded':False,'queries':0}
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:state['cuda'])
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    def set_device(gpu):
        assert state['queries']==1, 'Occupancy must be captured before CUDA initialization'
        state['cuda']=True
        events.append('cuda')
    monkeypatch.setattr(torch.cuda,'set_device',set_device)
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda device:SimpleNamespace(
        name='NVIDIA A100-PCIE-40GB',total_memory=40*1024**3,uuid='self'))
    monkeypatch.setattr(torch,'set_num_threads',lambda count:None)
    monkeypatch.setattr(torch,'set_num_interop_threads',lambda count:None)
    monkeypatch.setattr(worker.os,'sched_getaffinity',lambda pid:{0,1},raising=False)
    monkeypatch.setattr(worker.os,'sched_setaffinity',lambda pid,cores:None,raising=False)
    versions={'torch':'2.9.1+cu126','transformers':'4.57.1','tokenizers':'0.22.2',
              'numpy':'2.2.6','datasets':'4.4.1','math-verify':'0.8.0'}
    monkeypatch.setattr(worker.importlib.metadata,'version',lambda name:versions[name])

    def check_output(command,**kwargs):
        if '--query-compute-apps=gpu_uuid,pid' in command:
            if state['queries']==0:
                assert not state['cuda']
                if case=='inventory_query_fails':
                    raise RuntimeError('inventory unavailable')
                state['queries']+=1
                events.append('before')
                return before
            assert state['loaded'], 'Second occupancy check must follow model loading'
            state['queries']+=1
            events.append('after')
            return after
        if '--query-gpu=uuid,name,memory.total,mig.mode.current' in command:
            return 'GPU-self, NVIDIA A100-PCIE-40GB, 40960, Disabled\n'
        assert command==['nvidia-smi','-q']
        return 'synthetic test only'
    monkeypatch.setattr(worker.subprocess,'check_output',check_output)

    model=SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=2))
    model.eval=lambda:model
    def load_model(*args,**kwargs):
        state['loaded']=True
        events.append('model')
        assert kwargs['device_map']=={'':'cuda:0'}
        assert kwargs['torch_dtype']==torch.bfloat16
        assert kwargs['local_files_only'] is True
        return model
    monkeypatch.setattr(transformers.AutoModelForCausalLM,'from_pretrained',load_model)
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda *a,**kw:object())
    class FakeBackend:
        def __init__(self,*args,**kwargs):
            self.ledger=[]
        def sync(self):
            pass
    monkeypatch.setattr(backend_module,'Backend',FakeBackend)
    def short_check(*args):
        events.append('diagnostic')
        return {'passed':True},[]
    monkeypatch.setattr(diagnostics,'short_check',short_check)

    commands=queue.Queue()
    commands.put({'kind':'stop'})
    replies=queue.Queue()
    frozen=load_config(Path(__file__).parents[1]/'configs/runtime.json')
    worker_main(0,0,commands,replies,threading.Event(),frozen,{'datasets':{}},tmp_path,'test')
    message=replies.get_nowait()
    folder=tmp_path/'workers/test/gpu0'
    assert (folder/'lifetime.json').exists()
    success=case in ('container_pid_differs','peer_on_other_gpu')
    if success:
        assert message['kind']=='ready'
        assert events==['before','cuda','model','after','diagnostic']
        info=read_json(folder/'environment.json')
        assert info['process_pid']==os.getpid()
        assert info['nvidia_smi_pid']==host_pid!=os.getpid()
        assert read_json(folder/'gpu_occupancy.json')['passed'] is True
        assert read_json(folder/'startup_diagnostics.json')['passed'] is True
    else:
        assert message['kind']=='error'
        assert (folder/'failure.json').exists()
        assert 'diagnostic' not in events
        if case in ('preexisting_external','preexisting_pid_equals_container_pid',
                    'malformed_before','cuda_initialized_too_early','inventory_query_fails'):
            assert not state['loaded']
        if (folder/'gpu_occupancy.json').exists():
            assert read_json(folder/'gpu_occupancy.json')['passed'] is False
