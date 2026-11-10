"""Bind the original full-utterance media to the independently reviewed anchors."""

import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def pin(path):
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    media_path = HERE / 'media/full_media_receipt_R1.json'
    anchors_path = HERE / 'anchors/replay_anchors_R1.json'
    prior_path = HERE.parent / 'F007_SYNC_SPEAKER_20261109R1/sync_speaker_review_R1.json'
    media, review, prior = (json.loads(path.read_bytes()) for path in (media_path, anchors_path, prior_path))
    assert media['sample_id'] == review['sample_id'] == prior['sample_id'] == 'Ses03F_impro02_F007'
    assert media['source_interval_seconds'] == [45.3025, 50.76]
    assert media['duration_seconds'] == review['duration_s'] == 5.4575
    assert media['video']['frame_count'] == 165 and media['audio']['samples'] == 87320
    assert media['source_audio_clock']['source_audio_clock_agreement'] is True
    assert media['physical_lip_synchrony_verified'] is review['physical_lip_synchrony_verified'] is False
    assert not media['physical_offset_applied']
    native_audit = anchors_path.parent / review['native_audit_path']
    assert pin(native_audit)['sha256'] == review['native_audit_sha256']
    assert prior['speaker']['target'] == 'Ses03F' and prior['speaker']['camera_side'] == 'left'
    assert prior['speaker']['camera_identity_verified'] is True
    frames = {frame['display_ordinal']: frame for frame in media['video']['frames']}
    end = 0
    unique = set()
    for anchor in review['anchors']:
        assert anchor['id'] not in unique and anchor['status'] in ('candidate', 'unresolved')
        unique.add(anchor['id'])
        assert end <= anchor['start_s'] <= anchor['seek_s'] < anchor['end_s'] <= review['duration_s']
        end = anchor['end_s']
        frame = frames[anchor['seek_source_display_ordinal']]
        assert math.isclose(anchor['seek_s'], frame['preview_time_seconds'], rel_tol=0, abs_tol=1e-10)
    evidence = dict(sample_id=media['sample_id'], source_start_s=media['source_interval_seconds'][0],
                    duration_s=media['duration_seconds'], audio_clock_label='整句源音轨已核验',
                    audio_sha256=media['audio']['sha256'], audio_bytes=media['audio']['bytes'],
                    video_sha256=media['video']['sha256'], model_crop_s=[1.22875, 4.22875],
                    anchors=review['anchors'], speaker=prior['speaker'], physical_lip_synchrony_verified=False,
                    trained_visual_parent_bound=False, sources=[pin(path) for path in (media_path, anchors_path, native_audit, prior_path)])
    path = HERE / 'replay_evidence_R1.json'
    path.write_text(json.dumps(evidence, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
