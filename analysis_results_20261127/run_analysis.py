"""Run the frozen analysis code on read-only inputs in Linux, with progress logs."""
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time

source = Path('/source/bcd-project/experiment/code')
results = Path('/results')
sys.path.insert(0, str(source))
sys.dont_write_bytecode = True

from bcd import analysis
from bcd.grading import grade
from bcd.io import read_json, write_json
from bcd.runner import code_fingerprint

original_run = source / 'runs/main'
recorded = read_json(original_run / 'run.json')
actual_fingerprint, source_hashes = code_fingerprint()
if actual_fingerprint != recorded['code_fingerprint']:
    raise RuntimeError('Analysis source differs from the source frozen with generation')
if source_hashes != recorded['code_sha256']:
    raise RuntimeError('Frozen source hash map mismatch')
if os.name != 'posix' or not hasattr(signal, 'SIGALRM'):
    raise RuntimeError('Use Linux with the original signal-based timeout')

configuration = read_json(original_run / 'frozen.json')['runtime']['answer_checking']
assert configuration['timeout_seconds'] == 5
# Fixed synthetic environment checks; not benchmark outputs, no timeout override.
assert grade('gsm8k', '0.5', r'</think>\boxed{\frac{1}{2}}', configuration)['correct']
assert grade('math500', r'\frac{1}{2}', r'</think>\boxed{0.5}', configuration)['correct']
assert not grade('math500', '2', r'</think>\boxed{3}', configuration)['correct']
assert not grade('math500', '2', r'\boxed{2}', configuration)['correct']
print('Frozen source verified; original 5-second checker environment checks passed.', flush=True)

# Only this temporary directory and /results are writable. Inputs remain read-only.
# Symlinks redirect the unchanged analyzer's conventional analysis/ destination.
stage = Path('/tmp/bcd-analysis-inputs')
stage.mkdir(exist_ok=False)
for item in original_run.iterdir():
    if item.name == 'analysis':
        raise RuntimeError('Unexpected prior analysis inside immutable source backup')
    (stage / item.name).symlink_to(item, target_is_directory=item.is_dir())
destination = results / 'analysis'
destination.mkdir(exist_ok=False)
(stage / 'analysis').symlink_to(destination, target_is_directory=True)

started = time.time()
environment = dict(
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    python=sys.version, platform=platform.platform(), source_fingerprint=actual_fingerprint,
    source_read_only=True, timeout_override='not_used',
    timeout_implementation='Unmodified math-verify 0.8.0 POSIX SIGALRM, configured 5 seconds',
    packages=sorted([dict(name=d.metadata['Name'], version=d.version)
                     for d in importlib.metadata.distributions()], key=lambda d: d['name'].lower()),
    mounts=dict(source='/source (read-only)', output='/results'),
    image='python:3.11-slim@sha256:61e01f72680f86a5279ad510818ab7b2ee9f049822589d4e34e33e044360356c',
)
write_json(results / 'analysis_environment.json', environment)
graded = 0
original_grade = analysis.grade


def progress_grade(*args, **kwargs):
    global graded
    result = original_grade(*args, **kwargs)
    graded += 1
    if graded % 100 == 0:
        print(f'Graded {graded}/2400 main outputs ({time.time()-started:.1f}s).', flush=True)
    return result


analysis.grade = progress_grade
extras = [source / 'runs' / name for name in (
    'numerics_audit_ragged', 'numerics_audit_ragged_gpu1', 'preflight_native_gate')]
report = analysis.analyze(stage, extras)
write_json(results / 'analysis_execution.json', dict(
    status='complete', graded=graded, elapsed_seconds=time.time()-started,
    finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_fingerprint=actual_fingerprint,
    modifications_to_frozen_code=False, generation_rerun=False,
    progress_wrapper='Delegates unchanged grading calls; prints a counter every 100 successes',
    temporary_input_directory=str(stage), output_directory='analysis',
    extra_diagnostic_directories=[str(p) for p in extras],
))
print(json.dumps({'status': 'complete', 'graded': graded,
                  'seconds': time.time()-started, 'output': str(destination)}), flush=True)
