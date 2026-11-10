"""Inspect container limits and the chosen training environment before execution."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--require-gpu',action='store_true');args=p.parse_args()
    info={'python':sys.version.split()[0],'python_path':sys.executable,'packages':{},'container_memory_limit_gb':None,'container_cpu_cores':None}
    for name in ['torch','transformers','numpy','scipy','soundfile','opencv-python-headless']:
        try:info['packages'][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:info['packages'][name]=None
    f=Path('/sys/fs/cgroup/memory.max')
    if f.is_file() and f.read_text().strip()!='max':info['container_memory_limit_gb']=round(int(f.read_text())/1024**3,2)
    f=Path('/sys/fs/cgroup/cpu.max')
    if f.is_file():
        quota,period=f.read_text().split()
        if quota!='max':info['container_cpu_cores']=int(quota)/int(period)
    info['data_disk_free_gb']=round(shutil.disk_usage('/root/autodl-tmp' if Path('/root/autodl-tmp').exists() else Path.cwd()).free/1024**3,1)
    if info['packages']['torch']:
        import torch
        info.update(cuda_available=torch.cuda.is_available(),cuda_build=torch.version.cuda,gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    print(json.dumps(info,ensure_ascii=False,indent=2))
    if args.require_gpu and (not info.get('cuda_available') or (info['container_memory_limit_gb'] is not None and info['container_memory_limit_gb']<6)):
        raise SystemExit('Full pretrained GPU validation has not met CUDA/container-memory prerequisites')

if __name__=='__main__':main()
