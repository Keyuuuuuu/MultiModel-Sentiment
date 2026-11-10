"""Build a self-contained interactive fragment from two verified saved traces.

No model execution, network access, training, media acquisition, or power APIs.
Real input thumbnails inherit the media's access restrictions.
"""
import argparse
import json
from pathlib import Path

from .controls_view import build_controls_comparison
from .replay_bundle import build_replay_bundle


def build_viewer(audio_trace, visual_trace, sample_id, output, *,
                 controls_directory=None, reference_trace=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Replay views are immutable; choose a new output")
    if (controls_directory is None) != (reference_trace is None):
        raise ValueError("Controls directory and its exact reference trace must be provided together")
    payload = build_replay_bundle(audio_trace, visual_trace, sample_id)
    payload["comparison"] = (None if controls_directory is None else build_controls_comparison(
        controls_directory, reference_trace=reference_trace, replay_payload=payload))
    template = Path(__file__).with_name("replay_viewer.html").read_text("utf-8")
    marker = "__REPLAY_BUNDLE__"
    if template.count(marker) != 1:
        raise ValueError("Exactly one viewer payload marker required")
    # JSON remains inert even if an identifier includes HTML/script syntax.
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).replace("<", "\\u003c")
    content = template.replace(marker, encoded).encode("utf-8")
    if len(content) >= 1_000_000:
        raise ValueError("Inline viewer must stay below one million bytes")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(content)
    if output.read_bytes() != content:
        raise ValueError("Viewer byte readback differs")
    return dict(output=str(output.resolve()), bytes=len(content),
                sample_id=sample_id, origin=payload["origin"],
                actual_trained_parent_bound=payload["actual_trained_parent_bound"],
                controls_comparison_included=payload["comparison"] is not None,
                controls_comparison_status=(payload["comparison"]["status"] if payload["comparison"] else None),
                explanation_faithfulness_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-trace", required=True)
    parser.add_argument("--visual-trace", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--controls-directory")
    parser.add_argument("--reference-trace")
    args = parser.parse_args()
    print(json.dumps(build_viewer(args.audio_trace, args.visual_trace,
                                  args.sample_id, args.output, controls_directory=args.controls_directory,
                                  reference_trace=args.reference_trace), ensure_ascii=False))
