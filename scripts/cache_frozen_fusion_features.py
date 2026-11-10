"""Explicit registered feature extraction only; never power on or submit jobs."""
import argparse
import hashlib
import json
from pathlib import Path

from avemotion.frozen_features import extract, read, digest_file, probe_extraction, select_inference_execution


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True);p.add_argument('--manifest', required=True);p.add_argument('--splits',required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--fold',type=int,required=True);p.add_argument('--partition',choices=['train','val','test'],required=True)
    p.add_argument('--cache-dir',required=True);p.add_argument('--selection');p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,choices=[0,2],default=0);p.add_argument('--max-seconds',type=float,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--precision',choices=['bf16','fp32'],default='bf16')
    p.add_argument('--probe-only',action='store_true');p.add_argument('--execution-receipt')
    a=p.parse_args();plan=read(a.plan)
    root=Path(__file__).resolve().parents[1]
    policy=root/'configs/ser_research_campaign_v1.json'
    if (digest_file(a.plan)!=a.plan_sha256 or plan['campaign_id']!='SER_AV_RESEARCH_20261019'
            or plan['policy_sha256']!=digest_file(policy)):
        raise ValueError('Explicit immutable research campaign required')
    for relative,expected in plan['candidate_config_sha256'].items():
        if digest_file(root/relative)!=expected: raise ValueError('Registered candidate config changed')
    if a.probe_only:
        if a.partition!='train' or a.selection or a.execution_receipt:
            raise ValueError('Throughput probe only uses train and cannot reuse another execution receipt')
        result=probe_extraction(plan,a.manifest,a.splits,a.fold,a.cache_dir,device=a.device,precision=a.precision,
            max_seconds=a.max_seconds)
        print(json.dumps(result,ensure_ascii=False));return
    if a.execution_receipt:
        receipt=read(a.execution_receipt)
        wanted_plan=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if (receipt['status']!='complete' or receipt['kind']!='train_only_frozen_parent_inference_probe'
                or receipt['partition']!='train' or receipt['fold']!=a.fold or receipt['campaign_plan_content_sha256']!=wanted_plan
                or receipt['precision']!=a.precision or receipt['device']!=a.device
                or receipt['extraction_source_sha256']!=digest_file(root/'src/avemotion/frozen_features.py')
                or receipt['selected']!=select_inference_execution(receipt['candidates'])):
            raise ValueError('Throughput receipt differs from the current train-only extraction plan/source')
        a.batch_size,a.workers=receipt['selected']['batch_size'],receipt['selected']['workers']
    result=extract(plan,a.manifest,a.splits,a.fold,a.partition,a.cache_dir,device=a.device,precision=a.precision,
        batch_size=a.batch_size,workers=a.workers,selection=a.selection,max_seconds=a.max_seconds)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
