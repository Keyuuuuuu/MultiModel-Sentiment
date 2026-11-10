"""Stdlib-only bootstrap. Heavy work starts only after exact Job handshake."""
import sys
import hashlib
from pathlib import Path

def main():
    if len(sys.argv)!=3 or sys.argv[1]!='--worker':raise ValueError('Scope-only --worker request invocation required')
    if any(name in sys.modules for name in ('torch','numpy','transformers')):
        raise ValueError('Worker bootstrap must start before heavy imports')
    from analysis.interpretability.visual_v0_cpu_scope import validate_visual_v0_handshake
    authorized=validate_visual_v0_handshake(sys.argv[2])
    root=Path(__file__).resolve().parents[2]
    sources=authorized['request']['source_sha256']
    for name in ('analysis/interpretability/visual_v0_directional_execution.py','analysis/interpretability/visual_v0_directional_readback.py'):
        if name not in sources or hashlib.sha256((root/name).read_bytes()).hexdigest()!=sources[name]:
            raise ValueError('Heavy execution and readback source pins required before imports')
    from analysis.interpretability.visual_v0_directional_execution import execute_synthetic_visual_directional
    execute_synthetic_visual_directional(authorized)

if __name__=='__main__':main()
