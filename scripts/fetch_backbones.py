"""Cache pinned official pretrained files on the data disk; no weight allocation."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('HF_HOME','/root/autodl-tmp/ser-cache/huggingface')
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--branch',choices=['audio','visual','both'],default='both');args=p.parse_args()
    from huggingface_hub import snapshot_download
    for name in ['a0','v0']:
        cfg=json.loads((ROOT/f'configs/crema_{name}.json').read_text())['model']
        if args.branch!='both' and cfg['branch']!=args.branch:continue
        folder=snapshot_download(repo_id=cfg['pretrained_name'],revision=cfg['revision'],
            allow_patterns=['config.json','preprocessor_config.json','model.safetensors','model.safetensors.index.json','model-*.safetensors','pytorch_model.bin','pytorch_model.bin.index.json','pytorch_model-*.bin'],max_workers=2)
        print('Cached',cfg['pretrained_name'],'revision',cfg['revision'],'at',folder,flush=True)

if __name__=='__main__':main()
