from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .io import read_json,write_json


def main():
    parser=argparse.ArgumentParser(description='Confirmed Branch Contrastive Decoding experiment')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare',help='Pin revisions, sample and freeze data, download model weights')
    p.add_argument('--config',default='configs/runtime.json')
    p.add_argument('--output',default='prepared/v1')
    p.add_argument('--skip-model-download',action='store_true')
    p=sub.add_parser('download-model',help='Download exactly the revision in already frozen data/config')
    p.add_argument('--prepared',default='prepared/v1')
    p=sub.add_parser('plan',help='Validate frozen inputs and display/write the 4320-trajectory queue plan')
    p.add_argument('--prepared',default='prepared/v1')
    p.add_argument('--output')
    p=sub.add_parser('run',help='Two persistent GPU workers; whole queues; explicit phase barriers')
    p.add_argument('--prepared',default='prepared/v1')
    p.add_argument('--output',default='runs/main')
    p.add_argument('--gpus',default='0,1',help='Visible CUDA device indices, not GPU count')
    p.add_argument('--stage',choices=('all','calibration','development','sweep','main','latency'),default='all')
    p.add_argument('--resume',action='store_true')
    p=sub.add_parser('diagnose',help='Extra two-GPU fixed-prefix checks; no full benchmark generation')
    p.add_argument('--prepared',default='prepared/v1')
    p.add_argument('--output',default='runs/preflight')
    p.add_argument('--gpus',default='0,1')
    p.add_argument('--long-cap',type=int,choices=(1,2,4,8))
    p=sub.add_parser('status')
    p.add_argument('--run',default='runs/main')
    p=sub.add_parser('analyze',help='Offline answer checking, paired CIs, plots and blinded manual pairs')
    p.add_argument('--run',default='runs/main')
    p.add_argument('--extra-diagnostics',action='append',default=[],help='Add each separately run preflight directory to research costs')
    p=sub.add_parser('retry-queue',help='Explicitly authorize an additional complete queue attempt; retains old costs')
    p.add_argument('--run',default='runs/main')
    p.add_argument('--queue',required=True)
    p.add_argument('--reason',required=True)
    p=sub.add_parser('exclude-cap',help='Explicitly exclude a failed development concurrency cap')
    p.add_argument('--run',default='runs/main')
    p.add_argument('--cap',type=int,choices=(1,2,4,8),required=True)
    p.add_argument('--reason',required=True)
    p=sub.add_parser('rental',help='Record actual billed GPU intervals from the rental provider')
    p.add_argument('--run',default='runs/main')
    p.add_argument('--intervals',required=True,help='JSON list of gpu_uuid/start_unix/end_unix')
    args=parser.parse_args()
    if args.command=='prepare':
        from .data import prepare
        frozen=prepare(args.config,args.output,not args.skip_model_download)
        print(json.dumps({'prepared':args.output,'fingerprint':frozen['prepared_fingerprint']},indent=2))
    elif args.command=='plan':
        from .data import load_prepared
        from .plan import make_plan
        frozen,data=load_prepared(args.prepared)
        plan=make_plan(data)
        if args.output:
            write_json(args.output,plan)
        print(json.dumps({k:v for k,v in plan.items() if k!='queues'},indent=2))
    elif args.command=='download-model':
        from .data import download_frozen_model
        print(download_frozen_model(args.prepared))
    elif args.command=='run':
        from .runner import run
        run(args.prepared,args.output,tuple(int(x) for x in args.gpus.split(',')),args.stage,args.resume)
    elif args.command=='status':
        from .runner import statuses
        state=statuses(args.run)
        print(json.dumps({k:v['status'] for k,v in state.items()},indent=2))
    elif args.command=='diagnose':
        from .runner import diagnose
        diagnose(args.prepared,args.output,tuple(int(x) for x in args.gpus.split(',')),args.long_cap)
    elif args.command=='analyze':
        from .analysis import analyze
        analyze(args.run,args.extra_diagnostics)
        print(str(Path(args.run).resolve()/'analysis'))
    elif args.command=='retry-queue':
        from .runner import authorize_retry
        authorize_retry(args.run,args.queue,args.reason)
    elif args.command=='exclude-cap':
        from .runner import exclude_cap
        exclude_cap(args.run,args.cap,args.reason)
    elif args.command=='rental':
        intervals=read_json(args.intervals)
        if not isinstance(intervals,list) or not intervals:
            raise ValueError('Expected a nonempty interval list')
        for row in intervals:
            if not row.get('gpu_uuid') or row['end_unix']<=row['start_unix']:
                raise ValueError('Invalid rental interval')
        target=Path(args.run)/'rental_intervals.json'
        if target.exists():
            raise FileExistsError('Rental record exists; do not overwrite billing history')
        write_json(target,intervals)


if __name__=='__main__':
    main()

