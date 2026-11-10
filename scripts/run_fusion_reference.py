"""Archive-ready CPU evaluation of the preregistered AV001 reference."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from avemotion.fusion_reference import evaluate_reference

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'parents-root', 'manifest', 'splits', 'diagnostic', 'output'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    evaluate_reference(json.loads(Path(a.config).read_text()), a.parents_root,
                       a.manifest, a.splits, a.diagnostic, a.output)
