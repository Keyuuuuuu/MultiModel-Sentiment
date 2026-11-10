"""A single registered cached-fusion stage; no power, sweep or job submission."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from avemotion.research_cache import configure_cache_environment
configure_cache_environment()
from avemotion.fusion_training import evaluate_locked_fusion, fit_cached_fusion


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='stage',required=True)
    fit=sub.add_parser('fit');test=sub.add_parser('test')
    for p in (fit,test):
        for name in ('plan','plan-sha256','config','run-id','manifest','splits','output'):
            p.add_argument('--'+name,required=True)
        p.add_argument('--registry');p.add_argument('--registry-sha256');p.add_argument('--selection')
        p.add_argument('--device',default='cuda')
        p.add_argument('--preload-limit-bytes',type=int,default=16*1024**3)
        p.add_argument('--lease');p.add_argument('--lease-sha256')
        p.add_argument('--source-seal');p.add_argument('--source-seal-sha256')
    fit.add_argument('--train-cache',required=True);fit.add_argument('--val-cache',required=True)
    fit.add_argument('--resume-from');fit.add_argument('--max-seconds',type=float,required=True)
    test.add_argument('--test-cache',required=True);test.add_argument('--checkpoint',required=True)
    test.add_argument('--checkpoint-sha256',required=True)
    args=parser.parse_args()
    allowance=None
    if args.device=='cuda':
        try:
            from avemotion.research_runtime import lease_allowance
            from avemotion.weekly_budget import active_budget_policy
            from avemotion.research_readiness import verify_sources
        except ModuleNotFoundError as exc:
            if exc.name not in {'avemotion.research_runtime', 'avemotion.weekly_budget',
                                'avemotion.research_readiness'}:
                raise
            parser.error('CUDA stages require the local lease verification modules; use --device cpu for offline execution')
        from avemotion.frozen_features import digest_file,read
        root=Path(__file__).resolve().parents[1]
        if not all((args.lease,args.lease_sha256,args.source_seal,args.source_seal_sha256)):
            parser.error('CUDA stages require the exact paid lease and accepted public-source seal')
        if digest_file(args.source_seal)!=args.source_seal_sha256:raise ValueError('Source-seal bytes changed')
        verify_sources(root,read(args.source_seal))
        allowance=lease_allowance(args.lease,args.lease_sha256,args.plan_sha256,digest_file(active_budget_policy(root)))
        if args.stage=='test' and allowance<300:raise TimeoutError('Do not start once-only test without five minutes of compute allowance')
    common=dict(plan_path=args.plan,plan_sha256=args.plan_sha256,config_path=args.config,run_id=args.run_id,
        manifest_path=args.manifest,split_path=args.splits,output_dir=args.output,device=args.device,
        run_registry=args.registry,registry_sha256=args.registry_sha256,selection=args.selection,
        preload_limit_bytes=args.preload_limit_bytes)
    if args.stage=='fit':
        if allowance is not None:args.max_seconds=min(args.max_seconds,allowance)
        result=fit_cached_fusion(**common,train_cache=args.train_cache,val_cache=args.val_cache,
            resume_from=args.resume_from,max_seconds=args.max_seconds)
    else:
        result=evaluate_locked_fusion(**common,test_cache=args.test_cache,checkpoint=args.checkpoint,
            checkpoint_sha256=args.checkpoint_sha256)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
