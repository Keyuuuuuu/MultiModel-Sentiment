"""New metadata/time-boundary contracts; no media, model, or old case reader."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from analysis.interpretability import f002_media_time_binding as media


def example():
    window = dict(video_start_s="911/50", audio_start_s="1/160", duration_s="2/5",
        explicit_video_offset_hypothesis_s="0", diagnostic_only=True,
        AV_alignment_verified=False, training_ready=False,
        source_images=[dict(ordinal=548, source_time="73/4", requested_time="73/4", source_coded_clock=900),
                       dict(ordinal=549, source_time="183/10", requested_time="183/10", source_coded_clock=920)])
    extracted = [dict(ordinal=548, source_pts=1000, coded_VOP_clock=900, pixel_YUV_sha256="a"*64),
                 dict(ordinal=549, source_pts=980, coded_VOP_clock=920, pixel_YUV_sha256="b"*64)]
    return window, extracted


def derive(window=None, extracted=None):
    a, b = example()
    return media.derive_rational_timeline(a if window is None else window, b if extracted is None else extracted,
        sample_rate=16000, first_source_sample=100, last_source_sample_exclusive=6500)


def test_exact_rational_crop_and_inclusive_boundary_mapping():
    timeline = derive()
    assert timeline["clip_duration_s"] == "2/5"
    assert timeline["anchors"][0]["exact_audio_sample_position"] == "480"
    assert timeline["anchors"][1]["exact_audio_sample_position"] == "1280"
    assert media.rational_audio_to_video_time(timeline, 0) == "911/50"
    assert media.rational_audio_to_video_time(timeline, 6400) == "931/50"


def test_reordered_decoder_pts_is_retained_without_becoming_display_clock():
    timeline = derive()
    assert [r["original_decoder_pts"] for r in timeline["anchors"]] == [1000, 980]
    assert [r["coded_VOP_clock"] for r in timeline["anchors"]] == [900, 920]
    assert timeline["original_decoder_pts_retained_but_not_used_as_display_clock"] is True
    assert timeline["AV_alignment_verified"] is False
    assert timeline["video_origin_verified"] is False
    assert timeline["input_or_execution_source_authenticated_by_pure_time_function"] is False


def test_half_open_audio_window_maps_exact_boundaries_and_original_crop():
    mapped = media.map_audio_window(derive(), 320, 3520)
    assert mapped["clip_start_s"] == "1/50"
    assert mapped["clip_end_s"] == "11/50"
    assert mapped["video_start_s"] == "456/25"
    assert mapped["video_end_s"] == "461/25"
    assert mapped["source_utterance_start_sample"] == 420
    assert mapped["source_utterance_end_sample_exclusive"] == 3620
    assert "unverified_offset_hypothesis" in mapped["video_time_scope"]


@pytest.mark.parametrize("mutation", ["crop_duration", "duplicate_ordinal", "outside_crop", "coded_clock", "aligned_claim", "pixel_pin"])
def test_bad_time_or_qualification_evidence_is_rejected(mutation):
    window, extracted = example()
    if mutation == "crop_duration": window["duration_s"] = "401/1000"
    if mutation == "duplicate_ordinal": window["source_images"][1]["ordinal"] = 548
    if mutation == "outside_crop": window["source_images"][1]["source_time"] = "931/50"
    if mutation == "coded_clock": extracted[1]["coded_VOP_clock"] = 921
    if mutation == "aligned_claim": window["AV_alignment_verified"] = True
    if mutation == "pixel_pin": extracted[1]["pixel_YUV_sha256"] = "unknown"
    with pytest.raises(ValueError): derive(window, extracted)


@pytest.mark.parametrize("bad", [-1, 6401, 1.0, True])
def test_sample_boundary_requires_integer_valid_support(bad):
    with pytest.raises(ValueError): media.rational_audio_to_video_time(derive(), bad)


def test_empty_or_outside_intervention_window_is_rejected():
    with pytest.raises(ValueError): media.map_audio_window(derive(), 100, 100)
    with pytest.raises(ValueError): media.map_audio_window(derive(), 0, 6401)


def closed(directory, values):
    directory.mkdir()
    for name, raw in values.items():
        path = directory / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
    files = {name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) for name, raw in values.items()}
    raw = media._canonical(dict(schema_version=1, files=files)) + b"\n"
    (directory / "manifest.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_closed_snapshot_refuses_changed_bytes_and_unlisted_file(tmp_path):
    directory = tmp_path / "snapshot"
    pin = closed(directory, {"report.json": b"{}", "sources/small.json": b"{}"})
    assert set(media._read_closed_snapshot(directory, expected_manifest_sha256=pin)) == {"report.json", "sources/small.json"}
    (directory / "report.json").write_bytes(b"[]")
    with pytest.raises(ValueError): media._read_closed_snapshot(directory, expected_manifest_sha256=pin)
    (directory / "report.json").write_bytes(b"{}")
    (directory / "unlisted.txt").write_text("unlisted", encoding="utf-8")
    with pytest.raises(ValueError): media._read_closed_snapshot(directory, expected_manifest_sha256=pin)


def test_saved_alignment_claim_cannot_override_recomputed_scope(tmp_path, monkeypatch):
    safe = dict(AV_alignment_verified=False, visual_trained_parent_bound=False)
    forged = dict(safe, AV_alignment_verified=True)
    directory = tmp_path / "forged"
    pin = closed(directory, {"report.json": media._canonical(forged), "sources/small.json": b"{}"})
    monkeypatch.setattr(media, "_derive", lambda sources: safe)
    with pytest.raises(ValueError, match="claims differ"):
        media.verify_f002_media_time_snapshot(directory, expected_manifest_sha256=pin)
