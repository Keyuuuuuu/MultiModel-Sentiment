import json
from pathlib import Path

import numpy as np
import pytest
import torch

from avemotion.datasets import CLIP_MEAN, CLIP_STD, EmotionDataset, collate_batch
from avemotion.manifest import (CLASSES, assert_media_file, build_crema, build_iemocap,
                               parse_iemocap_line, read_manifest, sha256_file, write_manifest)
from avemotion.prepare import load_offsets, load_rois, shared_window, stable_square_box
from avemotion.splits import make_splits, validate_splits


def cohort(dataset="crema"):
    records = []
    for group in range(5):
        for label, name in enumerate(CLASSES[dataset]):
            session = str(1001 + group) if dataset == "crema" else f"Session{group + 1}"
            speaker = session if dataset == "crema" else f"Ses0{group + 1}F"
            records.append({"sample_id": f"g{group}_c{label}", "dataset": dataset,
                            "label": label, "label_name": name, "speaker": speaker,
                            "session": session, "group_id": session,
                            "dialog_id": f"dialog_{group}"})
    return records


@pytest.mark.parametrize("dataset", ["crema", "iemocap"])
def test_splits_complete_disjoint_and_reproducible(dataset):
    records = cohort(dataset)
    split = make_splits(records, "manifest-hash", seed=4)
    assert split == make_splits(records, "manifest-hash", seed=4)
    assert sorted(i for fold in split["folds"] for i in fold["test"]) == sorted(r["sample_id"] for r in records)
    for fold in split["folds"]:
        assert len(fold["train"]) == len(records) * 3 // 5
        assert not set(fold["train"]) & set(fold["val"])
        assert not set(fold["test"]) & set(fold["val"])
    tampered = json.loads(json.dumps(split))
    tampered["folds"][0]["train"][0] = tampered["folds"][0]["test"][0]
    with pytest.raises(ValueError):
        validate_splits(records, tampered)


def test_splits_reject_speaker_overlap_across_sessions():
    records = cohort("iemocap")
    for row in records:
        row["speaker"] = "same_person"
    with pytest.raises(ValueError, match="leakage"):
        make_splits(records, "hash")


def test_splits_reject_absent_class():
    records = [r for r in cohort() if not (r["group_id"] == "1001" and r["label"] == 0)]
    with pytest.raises(ValueError, match="Missing classes"):
        make_splits(records, "hash")


def test_manifest_roundtrip_and_immutability(tmp_path):
    path = tmp_path / "manifest.jsonl"
    write_manifest(path, cohort())
    fingerprint = sha256_file(path)
    assert len(read_manifest(path)) == 30
    records = cohort()
    records[0]["label_name"] = "neu"
    with pytest.raises(ValueError, match="class order"):
        write_manifest(path, records)
    assert sha256_file(path) == fingerprint


def test_lfs_pointer_rejected(tmp_path):
    path = tmp_path / "fake.wav"
    path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:123\nsize 100")
    with pytest.raises(ValueError, match="Git LFS"):
        assert_media_file(path)


def test_crema_pairs_intended_labels_and_official_exclusions(tmp_path):
    (tmp_path / "AudioWAV").mkdir()
    (tmp_path / "VideoFlash").mkdir()
    for sid in ["1001_DFA_ANG_XX", "1076_MTI_SAD_XX"]:
        (tmp_path / "AudioWAV" / f"{sid}.wav").write_bytes(b"test_fixture_only")
    (tmp_path / "VideoFlash" / "1001_DFA_ANG_XX.flv").write_bytes(b"test_fixture_only")
    records, excluded = build_crema(tmp_path)
    assert records[0]["speaker"] == "1001"
    assert records[0]["label_source"] == "filename_intended_emotion"
    assert records[0]["label"] == 0
    assert excluded[0]["sample_id"] == "1076_MTI_SAD_XX"
    (tmp_path / "VideoFlash" / "1001_DFA_ANG_XX.flv").unlink()
    with pytest.raises(ValueError, match="Missing"):
        build_crema(tmp_path)


def test_iemocap_annotation_target_actor_and_merge(tmp_path):
    root = tmp_path / "Session1"
    evaluation = root / "dialog/EmoEvaluation"
    video = root / "dialog/avi/DivX"
    waves = root / "sentences/wav/Ses01F_impro01"
    for directory in [evaluation, video, waves]:
        directory.mkdir(parents=True)
    (evaluation / "Ses01F_impro01.txt").write_text(
        "[START - END] TURN_NAME EMOTION [V, A, D]\n"
        "[6.2901 - 8.2357]\tSes01F_impro01_M000\texc\t[2.5, 2.5, 2.5]\n"
        "[8.3 - 9.3]\tSes01F_impro01_F001\tfru\t[2.5, 2.5, 2.5]\n")
    (video / "Ses01F_impro01.avi").write_bytes(b"fixture_only")
    (waves / "Ses01F_impro01_M000.wav").write_bytes(b"fixture_only")
    records, excluded = build_iemocap(tmp_path)
    row = records[0]
    assert row["speaker"] == "Ses01M"  # The last utterance suffix specifies speaker.
    assert row["label_name"] == "hap" and row["original_label"] == "exc"
    assert row["audio_start_s"] == 0 and row["video_start_s"] == 6.2901
    assert row["duration_s"] == pytest.approx(8.2357 - 6.2901)
    assert len(excluded) == 1
    with pytest.raises(ValueError, match="Malformed"):
        parse_iemocap_line("[1.0 - broken] bad")


def test_target_rois_must_be_confirmed_and_normalized(tmp_path):
    path = tmp_path / "rois.csv"
    path.write_text("dialog_id,speaker,x0,y0,x1,y1,confirmed\nd1,Ses01F,0,0,.5,1,true\n")
    assert load_rois(path)[("d1", "Ses01F")] == (0, 0, .5, 1)
    path.write_text("dialog_id,speaker,x0,y0,x1,y1,confirmed\nd1,Ses01F,0,0,.5,1,false\n")
    with pytest.raises(ValueError, match="confirmed"):
        load_rois(path)
    path.write_text("dialog_id,speaker,x0,y0,x1,y1,confirmed\nd1,Ses01F,0,0,2,1,true\n")
    with pytest.raises(ValueError, match="normalized"):
        load_rois(path)


def test_offsets_need_evidence_and_unique_id(tmp_path):
    path = tmp_path / "offsets.csv"
    path.write_text("sample_id,video_offset_s,reason\nid1,.1,manual sync audit\n")
    assert load_offsets(path)["id1"]["video_offset_s"] == .1
    path.write_text("sample_id,video_offset_s,reason\nid1,.1,\n")
    with pytest.raises(ValueError, match="reason"):
        load_offsets(path)


def test_shared_center_window_and_alignment_failure():
    assert shared_window(10, 100, 10, 7) == (1.5, 7)
    assert shared_window(2, 2, None, 3) == (0, 2)
    with pytest.raises(ValueError, match="mismatch"):
        shared_window(6, 100, 10, 7)
    with pytest.raises(ValueError, match="ends before"):
        shared_window(10, 5, 10, 7)


def test_clip_crop_has_one_geometry_covering_both_detections():
    box = stable_square_box([[20, 20, 60, 60], [30, 10, 70, 50]], 100, 100)
    assert box[0] <= 20 and box[1] <= 10 and box[2] >= 70 and box[3] >= 60
    assert box[2] - box[0] == box[3] - box[1]


def prepared_sample(path, duration=1600, frames=2):
    wave = np.linspace(-.2, .4, duration, dtype=np.float32)
    images = np.zeros((frames, 224, 224, 3), dtype=np.uint8)
    images[:, :, :112, 0] = 255
    np.savez_compressed(path, audio=wave, sample_rate=np.int32(16000), frames=images,
                        frame_mask=np.ones(frames, dtype=bool),
                        frame_times_s=np.arange(frames, dtype=np.float32) / 25)
    return {"sample_id": path.stem, "label": 1, "prepared_path": str(path)}


def test_audio_normalization_precedes_padding_preserves_npz(tmp_path):
    r0 = prepared_sample(tmp_path / "a.npz", 1600)
    r1 = prepared_sample(tmp_path / "b.npz", 3200)
    ds = EmotionDataset([r0, r1], "audio")
    batch = collate_batch([ds[0], ds[1]])
    assert batch["ids"] == ["a", "b"]
    assert batch["audio_mask"].sum(1).tolist() == [1600, 3200]
    assert torch.count_nonzero(batch["audio"][0, 1600:]) == 0
    assert abs(batch["audio"][0, :1600].mean()) < 1e-6
    assert torch.allclose(batch["audio"][0, :1600], ds[0]["audio"])
    with np.load(r0["prepared_path"]) as original:
        assert original["audio"].mean() == pytest.approx(.1, abs=1e-6)


def test_visual_normalization_temporal_mask_and_consistent_flip(tmp_path):
    row = prepared_sample(tmp_path / "v.npz")
    plain = EmotionDataset([row], "visual")[0]
    ds = EmotionDataset([row], "visual", training=True)
    torch.manual_seed(0)
    flipped = ds[0]
    assert torch.equal(flipped["frames"], plain["frames"].flip(-1))
    assert torch.equal(flipped["frames"][0], flipped["frames"][1])
    expected = (1 - CLIP_MEAN[0]) / CLIP_STD[0]
    assert plain["frames"][0, 0, 0, 0] == pytest.approx(expected)
    short = dict(plain, sample_id="short", frames=plain["frames"][:1],
                 frame_mask=plain["frame_mask"][:1], frame_times_s=plain["frame_times_s"][:1])
    batch = collate_batch([plain, short])
    assert batch["frame_mask"].tolist() == [[True, True], [True, False]]
    assert batch["frames"].shape == (2, 2, 3, 224, 224)


def test_prepare_decodes_same_center_interval_and_keeps_geometry(tmp_path):
    """Exercise actual WAV/video decoding with controlled fake face detections."""
    import cv2
    import soundfile as sf
    from avemotion.prepare import prepare_record
    from avemotion.inspect_data import make_gallery

    video_path, wav_path = tmp_path / "source.avi", tmp_path / "source.wav"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
    assert writer.isOpened(), "Test fixture video codec unavailable"
    for index in range(50):
        writer.write(np.full((64, 64, 3), index * 4, dtype=np.uint8))
    writer.release()
    wave = .2 * np.sin(2 * np.pi * 200 * np.arange(32000) / 16000)
    sf.write(wav_path, wave.astype(np.float32), 16000, subtype="FLOAT")

    class FixedDetector:
        def setInputSize(self, size):
            self.size = size

        def detect(self, image):
            return 1, np.array([[12, 12, 30, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .99]], dtype=np.float32)

    row = {"sample_id": "fixture", "dataset": "crema", "label": 0, "label_name": "ang",
           "speaker": "1001", "session": "1001", "group_id": "1001", "dialog_id": "fixture",
           "audio_path": str(wav_path), "video_path": str(video_path),
           "audio_start_s": 0, "video_start_s": 0, "duration_s": None}
    prepared = prepare_record(row, tmp_path / "prepared", FixedDetector(), {}, max_seconds=1, frames=4)
    assert prepared["prepared_sha256"] == sha256_file(prepared["prepared_path"])
    with pytest.raises(ValueError, match="already exists"):
        prepare_record(row, tmp_path / "prepared", FixedDetector(), {}, max_seconds=1, frames=4)
    assert prepared["prepared_sha256"] == sha256_file(prepared["prepared_path"])
    assert prepared["preparation"]["audio_source_start_s"] == .5
    assert prepared["preparation"]["video_source_start_s"] == .5
    with np.load(prepared["prepared_path"]) as sample:
        assert sample["audio"].shape == (16000,)
        assert np.allclose(sample["audio"], wave[8000:24000], atol=1e-7)
        assert sample["frames"].shape == (4, 224, 224, 3)
        assert sample["face_boxes_xyxy"].shape == (4, 4)
        assert sample["frame_mask"].all()
        assert (sample["frame_times_s"] >= 0).all() and (sample["frame_times_s"] < 1).all()
    for name, source in [("raw", row), ("prepared", prepared)]:
        gallery = tmp_path / f"{name}.html"
        review = make_gallery([source], gallery, with_audio=True)
        assert not review["errors"]
        html = gallery.read_text(encoding="utf-8")
        assert "data:image/jpeg;base64," in html and "data:audio/wav;base64," in html
        with pytest.raises(ValueError, match="already exists"):
            make_gallery([source], gallery)
    row["dataset"] = "iemocap"
    with pytest.raises(ValueError, match="confirmed"):
        prepare_record(row, tmp_path / "missing-roi", FixedDetector(), {}, max_seconds=1, frames=4)


def test_review_subset_and_roi_template_preserve_work(tmp_path):
    from avemotion.inspect_data import review_subset, write_roi_template

    records = cohort("iemocap")
    selected = review_subset(records, 8, 3)
    assert len(selected) == 8 and selected == review_subset(records, 8, 3)
    assert len({row["session"] for row in selected}) == 5
    for row in records:
        row["video_path"] = "source.avi"
    template = tmp_path / "rois.csv"
    write_roi_template(records, template)
    text = template.read_text(encoding="utf-8")
    assert text.count("false") == 5  # All dialog/speaker pairs, not only gallery subset.
    assert "x0,y0,x1,y1,confirmed" in text
    with pytest.raises(ValueError, match="preserve"):
        write_roi_template(records, template)
