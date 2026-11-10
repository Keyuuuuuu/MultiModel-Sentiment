"""Bind the F007 speaker identity, frame observation, and source annotation evidence."""

import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / "F007_REAL_AV_REPLAY_20261109R1"
LOCAL = ROOT / "control_web/.local"
SOURCE_TEXT = LOCAL / "iemocap_media_preflight_local_20261104R1/source_text_review"
TRANSCRIPT = LOCAL / "iemocap_text_format_audit_20261104R1/texts/IEMOCAP_full_release/Session3/dialog/transcriptions/Ses03F_impro02.txt"
CAMERA = LOCAL / "iemocap_speaker_camera_review_20261104R1/camera_identity_review.json"


def pin(path):
    raw = path.read_bytes()
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}


def main():
    receipt = PREVIOUS / "media_preview/preview_receipt.json"
    preview = json.loads(receipt.read_bytes())
    transcript = TRANSCRIPT.read_text(encoding="utf-8")
    text_line = next(line for line in transcript.splitlines() if line.startswith("Ses03F_impro02_F007 "))
    assert "[045.3025-050.7600]" in text_line
    camera = json.loads(CAMERA.read_bytes())
    camera_review, = (row for row in camera["reviews"] if row["dialog_id"] == "Ses03F_impro02")
    assert camera_review["speaker_to_camera"] == {"Ses03F": "left", "Ses03M": "right"}
    assert camera_review["camera_identity_mapping_verified"] is True
    assert camera_review["target_speaker_ROI_verified"] is False
    audit_path = HERE / "av_check_R1.json"
    audit = json.loads(audit_path.read_bytes())
    assert audit["sample_id"] == preview["sample_id"] == "Ses03F_impro02_F007"
    assert audit["physical_lip_synchrony_verified"] is False
    observation = audit["manual_candidate"]
    frame = preview["video"]["frames"][observation["preview_frame_indices"][1]]
    assert frame["display_ordinal"] == observation["source_ordinals"][1] == 1478
    word_path = HERE / "alignment_sources/Ses03F_impro02_F007.wdseg"
    phone_path = HERE / "alignment_sources/Ses03F_impro02_F007.phseg"
    word = re.search(r"^\s*(\d+)\s+(\d+)\s+\d+\s+I\s*$", word_path.read_text(), re.M)
    phone = re.search(r"^\s*(\d+)\s+(\d+)\s+\d+\s+AY SIL SIL s\s*$", phone_path.read_text(), re.M)
    assert word.groups() == phone.groups() == ("399", "419")
    utterance_crop_start = preview["source_crop_half_open_samples"][0] / preview["source_crop_sample_rate"]
    word_start = (int(word[1]) + 2) / 100 - utterance_crop_start
    assert 2.78 < word_start < frame["preview_time_seconds"]
    assert audit["input_sha256"]["preview_receipt"] == pin(receipt)["sha256"]
    result = {
        "sample_id": preview["sample_id"],
        "source_interval_s": preview["source_interval_seconds"],
        "speaker": {"target": "Ses03F", "camera_side": "left", "other": "Ses03M",
                    "camera_identity_verified": True, "target_face_roi_verified": False,
                    "transcript_line": text_line},
        "source_audio_clock_agreement": True,
        "physical_lip_synchrony": "one_coarse_local_coincidence_full_window_inconclusive",
        "physical_lip_synchrony_verified": False,
        "global_AV_alignment_verified": False,
        "physical_offset_applied": False,
        "mouth_observation": {
            "source_display_ordinal": frame["display_ordinal"],
            "source_time_s": frame["source_time_seconds"],
            "preview_time_s": frame["preview_time_seconds"],
            "observation_interval_s": observation["frame_presentation_seconds"],
            "original_audio_onset_s_by_rms_threshold": observation["sustained_audio_onset_seconds_by_pcm_rms_threshold"],
            "forced_aligned_word": "I", "forced_aligned_phone": "AY", "forced_alignment_start_s": round(word_start, 8),
        },
        "visual_track": {"status": "pending", "trained_visual_parent_bound": False,
                         "timeline": "source AVI display ordinal and exact presentation timestamp",
                         "samples": []},
        "sources": [pin(path) for path in (receipt, TRANSCRIPT, CAMERA, SOURCE_TEXT / "source_README.txt",
                                            SOURCE_TEXT / "documentation_timeinfo.txt", audit_path, word_path, phone_path)],
    }
    (HERE / "sync_speaker_review_R1.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
