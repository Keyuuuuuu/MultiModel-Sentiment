"""Evaluate one preregistered AV002 fold from exact verified parent artifacts."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "audio-dir", "audio-id", "visual-dir", "visual-id", "manifest", "splits", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--audio-job", help="Remote agent job directory with state and frozen archive plan")
    parser.add_argument("--visual-job")
    args = parser.parse_args()
    from avemotion.fixed_fusion import evaluate_fixed
    return evaluate_fixed(json.loads(Path(args.config).read_text("utf-8")), args.fold,
                          args.audio_dir, args.audio_id, args.visual_dir, args.visual_id,
                          args.manifest, args.splits, args.output, args.audio_job, args.visual_job)


if __name__ == "__main__":
    main()
