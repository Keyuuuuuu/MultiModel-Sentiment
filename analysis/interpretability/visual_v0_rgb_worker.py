"""Stdlib-only bootstrap for a preprocessing probe, never a neural model."""
import hashlib
import json
from pathlib import Path
import sys

def main():
    if len(sys.argv)!=3 or sys.argv[1]!='--worker':raise ValueError('New RGB scope-only worker request required')
    if any(name in sys.modules for name in ('torch','numpy','transformers','avemotion.models')):
        raise ValueError('No heavy imports before exact Job handshake')
    from analysis.interpretability.visual_v0_rgb_cpu_scope import validate_visual_v0_rgb_handshake
    authorized=validate_visual_v0_rgb_handshake(sys.argv[2])
    root=Path(__file__).resolve().parents[2]
    for name,pin in authorized['request']['source_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=pin:raise ValueError('Source changed before RGB probe import')
    from analysis.interpretability.visual_v0_rgb_lut_execution import execute_rgb_lut_probe
    result=execute_rgb_lut_probe(authorized)
    if any(name in sys.modules for name in ('transformers','avemotion.models')):
        raise ValueError('Preprocessing worker imported a forbidden neural model package')
    print(json.dumps(dict(status='RGB_preprocessing_probe_returned_not_model_execution',result=result),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
