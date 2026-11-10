"""Stdlib-only preflight for a future three-native-frame ROI review.

This module NEVER starts a worker. Passing this numerical check still requires
the shared lease, a verified PID/source/nonce handshake, a 512 MiB Windows Job,
one process and a 10-second hard deadline before importing a decoder.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from analysis.interpretability.endpoint_cohort_cpu_scope import LOCK_PATH, probe

ROOT = Path(__file__).resolve().parents[2]
GIB = 1024 ** 3


def decide(snapshot: dict) -> dict:
    reasons = []
    for key, threshold in (("physical_available_bytes", 3 * GIB // 2),
                           ("system_commit_headroom_bytes", GIB)):
        value = snapshot.get(key)
        if type(value) is not int or value <= 0:
            reasons.append(key + "_unknown_or_invalid")
        elif value < threshold:
            reasons.append(key + "_below_required")
    if (snapshot.get("platform") != "nt" or snapshot.get("physical_API") != "GlobalMemoryStatusEx"
            or snapshot.get("commit_API") != "K32GetPerformanceInfo"):
        reasons.append("observation_API_or_platform_contract_differs")
    page = snapshot.get("system_commit_page_size")
    total = snapshot.get("system_commit_total_pages")
    limit = snapshot.get("system_commit_limit_pages")
    if (type(page) is not int or page <= 0 or type(total) is not int or total < 0
            or type(limit) is not int or limit < total
            or snapshot.get("system_commit_headroom_bytes") != (limit - total) * page):
        reasons.append("commit_page_to_byte_identity_invalid")
    return {"admitted_by_numerical_preflight": not reasons, "reasons": reasons,
            "status": "eligible_for_guarded_worker_preparation_only" if not reasons else "deferred_resources",
            "worker_processes_started": 0, "decoder_imports_in_preflight": 0,
            "actual_native_frames_decoded": 0}


def create_preflight(output: Path) -> dict:
    avi = ROOT / "control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache/Ses03F_impro01.avi"
    st = avi.stat()
    snapshot = probe(output)
    return {
        "schema_version": 1, "scope_id": "F002_ROI_NATIVE3_CPU_001_20261105",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {"path": str(avi), "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
                   "prior_verified_SHA256": "759fd0a92008813403e86fcb8f70ac1e536be7ad9f73a69ec06551f762245b63",
                   "source_rehashed": False,
                   "SHA256_reference": "configs/interpretability_f002_media_time_reference_v1.json"},
        "requested_bounded_scope": {
            "decoder_python": str(ROOT / "control_web/.local/iemocap_avi_probe_venv_20261104R1/Scripts/python.exe"),
            "decoder": "installed PyAV 19.0.2; source identity must be checked before import",
            "Pillow_existing_site": str(ROOT / ".venv/Lib/site-packages"),
            "target_display_ordinals": [548, 574, 600], "maximum_native_PNGs": 3,
            "native_width_height": [720, 480], "maximum_total_native_output_bytes": 5 * 1024 ** 2,
            "hardware_acceleration": None, "decoder_threads": 1, "audio_streams_decoded": 0,
            "scan_contract": "sequential from stream start through display ordinal600 if needed; not selected-compressed-frame-only IO",
            "maximum_worker_seconds": 10, "maximum_active_processes": 1,
            "maximum_process_commit_bytes": 512 * 1024 ** 2, "kill_on_job_close": True,
            "minimum_fresh_available_physical_bytes": 3 * GIB // 2,
            "minimum_fresh_system_commit_headroom_bytes": GIB,
            "emergency_available_physical_bytes": 512 * 1024 ** 2,
            "shared_CPU_lease": str(LOCK_PATH),
            "lease_observed_exists_at_preflight": LOCK_PATH.exists(),
            "handshake_before_decoder_import": "exact PID + request/source SHA + nonce; fail closed on mismatch",
            "job_assignment_before_decoder_import": "Windows process commit512MiB, max active1, kill-on-close",
            "forbidden": ["dependency install", "model import", "GPU", "audio decoding", "full AVI hash", "large archive scan"],
        },
        "preflight_snapshot": snapshot,
        "decision": decide(snapshot),
        "launcher_status": "not implemented or invoked by this preflight; no lease or Windows Job was acquired",
        "claims": {"AV_alignment_verified": False, "target_speaker_ROI_verified": False,
                   "visual_trained_parent_bound": False},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to((ROOT / "artifacts/interpretability").resolve()):
        raise ValueError("output outside independent artifacts")
    out.mkdir(parents=True, exist_ok=True)
    report = create_preflight(out)
    with (out / "native3_preflight.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(report["decision"]))


if __name__ == "__main__":
    main()
