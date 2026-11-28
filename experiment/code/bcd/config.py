from pathlib import Path
from dataclasses import asdict
from .io import read_json,file_hash
from .policy import Policy


def load_config(path):
    path = Path(path).resolve()
    runtime = read_json(path)
    protocol_path = (path.parent/runtime['protocol_path']).resolve()
    protocol = read_json(protocol_path)
    c = protocol['confirmed']
    p = Policy()
    expected = [
        (c['branch_candidates']['count'],p.k),
        (c['rollout_length_after_candidate'],p.horizon),
        (c['generation_and_scoring']['temperature'],p.temperature),
        (c['generation_and_scoring']['top_p'],p.top_p),
        (c['generation_and_scoring']['top_k'],p.top_k),
        (c['generation_and_scoring']['min_p'],0.0),
        (c['generation_and_scoring']['additional_repetition_penalties'],False),
        (c['termination_and_boundaries']['max_committed_output_tokens'],p.max_output),
        (c['hardware']['gpu_count'],2),
        (c['hardware']['gpu_memory_gb'],40),
        (c['hardware']['same_instance'],True),
        (c['hardware']['model_replicas_per_gpu'],1),
        (c['primary_model']['model_id'],runtime['model']['repo_id']),
        (c['entropy_trigger']['calibration_quantile'],0.99),
        (c['experiment_design']['planned_complete_generations_including_timing'],4320),
        (runtime['execution']['gpu_count'],2),
        (runtime['execution']['gpu_memory_gb'],40),
        (runtime['execution']['same_instance'],True),
        (runtime['execution']['model_replicas'],2),
        (runtime['execution']['tensor_parallel'],1),
        (runtime['execution']['pipeline_parallel'],1),
        (runtime['model']['dtype'],'bfloat16'),
        (runtime['system_prompt'],None),
        (runtime['enable_thinking'],True),
    ]
    if any(a!=b for a,b in expected):
        raise ValueError('Runtime disagrees with the confirmed protocol; resolve explicitly')
    if any(v is not None for v in runtime['measured'].values()):
        raise ValueError('Do not insert guessed measurements into runtime.json')
    if not runtime['answer_checking']['approved_by_user']:
        raise ValueError('Unconfirmed answer checker')
    if min(runtime['execution']['max_forward_microbatch'],runtime['execution']['prefill_chunk_tokens'],
           runtime['execution']['cpu_threads_per_worker'])<1:
        raise ValueError('Invalid engineering batch/thread sizes')
    return dict(runtime=runtime,protocol=protocol,protocol_sha256=file_hash(protocol_path),policy=asdict(p))

