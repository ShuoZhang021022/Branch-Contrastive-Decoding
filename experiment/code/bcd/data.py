from __future__ import annotations

import random
import re
from pathlib import Path

from .config import load_config
from .grading import last_box,rational
from .io import digest,write_json,read_json,file_hash

SUBJECTS=('algebra','counting_and_probability','geometry','intermediate_algebra',
          'number_theory','prealgebra','precalculus')


def select(rows,n,seed):
    # Canonical source ordering + stdlib Random, with IDs persisted immediately.
    return random.Random(seed).sample(rows,n)


def norm_problem(text):
    return re.sub(r'\s+',' ',text).strip()


def split_manifest(gsm_train,gsm_test,math_train,math_test):
    manifest={}
    exclusions={}
    for dataset,train,test in [('gsm8k',gsm_train,gsm_test),('math500',math_train,math_test)]:
        test_text={norm_problem(x['problem']) for x in test}
        eligible=[r for r in train if norm_problem(r['problem']) not in test_text]
        exclusions[dataset]=len(train)-len(eligible)
        dev=select(eligible,100,42)
        final=select(test,100,44)
        manifest[dataset]=dict(development=dev,test=final,
            sweep_ids=[r['id'] for r in select(dev,20,45)],
            latency_ids=[r['id'] for r in select(final,20,46)],
            manual_ids=[r['id'] for r in select(final,50,43)])
        assert not ({norm_problem(r['problem']) for r in dev}&{norm_problem(r['problem']) for r in final})
    return manifest,exclusions


def prepare(config_path,destination,download_model=True):
    from huggingface_hub import HfApi,snapshot_download
    from datasets import load_dataset
    bundle=load_config(config_path)
    runtime=bundle['runtime']
    destination=Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Prepared destination must be empty; never resample in place')
    destination.mkdir(parents=True,exist_ok=True)
    api=HfApi()
    model=runtime['model']
    model['revision']=api.model_info(model['repo_id'],revision=model['revision'] or 'main').sha
    for spec in runtime['datasets'].values():
        spec['revision']=api.dataset_info(spec['repo_id'],revision=spec['revision'] or 'main').sha
    # Save resolved sources before network/data work, so interruptions remain inspectable.
    write_json(destination/'resolved_sources.json',runtime)
    def load(key,subset,split):
        spec=runtime['datasets'][key]
        return load_dataset(spec['repo_id'],subset,split=split,revision=spec['revision'])
    gsm={}
    for split in ('train','test'):
        rows=[]
        for i,row in enumerate(load('gsm8k','main',split)):
            if '####' not in row['answer']:
                raise ValueError('GSM8K reference delimiter missing')
            answer=row['answer'].rsplit('####',1)[1].strip()
            rational(answer)
            rows.append(dict(id=f'gsm8k/{split}/{i}',problem=row['question'],answer=answer))
        gsm[split]=rows
    math_train=[]
    for subject in SUBJECTS:
        for i,row in enumerate(load('math_train',subject,'train')):
            answer=last_box(row['solution'])
            # Development decoding uses only the problem. Preserve malformed/unbraced
            # source boxes rather than altering the approved sampling population.
            math_train.append(dict(id=f'math/train/{subject}/{i}',problem=row['problem'],answer=answer,
                                   reference_solution=row['solution']))
    math_test=[dict(id='math500/'+row['unique_id'],problem=row['problem'],answer=row['answer'])
               for row in load('math500','default','test')]
    expected=(len(gsm['train']),len(gsm['test']),len(math_train),len(math_test))
    if expected!=(7473,1319,7500,500):
        raise ValueError(f'Unexpected dataset sizes {expected}; inspect pinned source')
    splits,excluded=split_manifest(gsm['train'],gsm['test'],math_train,math_test)
    records=dict(datasets=splits,excluded_exact_test_overlaps=excluded,
                 selection_seeds=dict(development=42,test=44,sweep=45,latency=46,manual=43),
                 source_counts=list(expected),
                 math_train_missing_braced_reference_ids=[r['id'] for r in math_train if r['answer'] is None])
    write_json(destination/'data.json',records)
    if download_model:
        snapshot_download(model['repo_id'],revision=model['revision'],
                          allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'])
    bundle['data_sha256']=file_hash(destination/'data.json')
    bundle['model_weights_prefetched']=download_model
    bundle['prepared_fingerprint']=digest({k:v for k,v in bundle.items() if k!='prepared_fingerprint'})
    write_json(destination/'frozen.json',bundle)
    return bundle


def load_prepared(path):
    path=Path(path)
    frozen=read_json(path/'frozen.json')
    if file_hash(path/'data.json')!=frozen['data_sha256']:
        raise ValueError('Frozen data changed')
    check={k:v for k,v in frozen.items() if k!='prepared_fingerprint'}
    if digest(check)!=frozen['prepared_fingerprint']:
        raise ValueError('Frozen configuration changed')
    return frozen,read_json(path/'data.json')


def download_frozen_model(path):
    from huggingface_hub import snapshot_download
    frozen,_=load_prepared(path)
    spec=frozen['runtime']['model']
    return snapshot_download(spec['repo_id'],revision=spec['revision'],
                             allow_patterns=['*.json','*.safetensors','*.model','*.jinja','*.txt'])

