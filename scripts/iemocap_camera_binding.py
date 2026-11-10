"""Bind source utterance speakers to visually reviewed IEMOCAP camera panes.

This produces a camera inventory, not a train-ready manifest. Raw cohort rows
are never dropped. A constant-black target camera is recorded as unavailable;
AV origin, face crop extent and final common-cohort approval remain separate.
"""
import hashlib
import json
import re


class CameraEvidenceError(ValueError):
    pass


def read_bound_json(data, expected_sha256):
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise CameraEvidenceError('Camera evidence SHA mismatch')
    return json.loads(data)


def verified_black_dialogs(scans, video_reports):
    """Require every coded source image to have the measured black luma value.

    Do not relabel the earlier stricter all-YUV-channels predicate. Its false
    value is retained: compressed chroma may bleed across the panel boundary.
    The measured target luminance has zero spatial/temporal contrast.
    """
    result = {}
    for row in scans:
        dialog = row['dialog']
        if dialog in result or dialog not in video_reports:
            raise CameraEvidenceError('Unknown or duplicate camera scan')
        video = video_reports[dialog]
        if (row.get('uncorrupt') is not True or row.get('source_sha256') != video.get('source_sha256')
                or row.get('decoded_images') != video.get('decoded_images')
                or type(row.get('decoded_images')) is not int or row['decoded_images'] <= 0
                or row.get('right_Y_min') != 16 or row.get('right_Y_max') != 16):
            raise CameraEvidenceError('Incomplete source-bound camera luminance proof')
        result[dialog] = dict(camera='right', reason='every_coded_image_target_luminance_constant_black_16',
                              decoded_images=row['decoded_images'], source_sha256=row['source_sha256'],
                              all_YUV_channels_constant_black_verified=row.get('right_camera_all_frames_exactly_black') is True)
    return result


def camera_for_sample(sample, review):
    sample_id = sample['sample_id']
    match = re.fullmatch(r'((Ses0[1-5])([FM])_.+)_([FM])[0-9]{3}', sample_id)
    if match is None:
        raise CameraEvidenceError('Invalid target utterance ID')
    dialog, session_prefix, wearer_suffix, speaker_suffix = match.groups()
    speaker = session_prefix + speaker_suffix
    if (sample.get('dataset') != 'iemocap' or sample.get('dialog_id') != dialog
            or sample.get('speaker') != speaker or sample.get('session') != 'Session'+session_prefix[-1]):
        raise CameraEvidenceError('Utterance speaker/session identity conflict')
    wearer = session_prefix + wearer_suffix
    if (review.get('dialog_id') != dialog or review.get('camera_identity_mapping_verified') is not True
            or review.get('mocap_wearer_dataset_speaker') != wearer
            or review.get('observed_mocap_camera') != 'left'
            or len(review.get('reviewed_source_previews', [])) != 5):
        raise CameraEvidenceError('Missing exact five-preview camera identity proof')
    mapping = review.get('speaker_to_camera', {})
    expected = 'left' if wearer_suffix == speaker_suffix else 'right'
    if mapping.get(speaker) != expected:
        raise CameraEvidenceError('Review and naming-derived camera mapping disagree')
    return expected


def build_camera_inventory(samples, review_receipt, black_scans, video_reports):
    reviews = {}
    for review in review_receipt['reviews']:
        if review['dialog_id'] in reviews:
            raise CameraEvidenceError('Duplicate dialog camera review')
        reviews[review['dialog_id']] = review
    missing = verified_black_dialogs(black_scans, video_reports)
    expected_missing = set(review_receipt.get('missing_camera_preview_dialogs', []))
    if set(missing) != expected_missing:
        raise CameraEvidenceError('Preview camera exceptions need exact full-source scans')
    rows = []
    seen = set()
    for sample in samples:
        sid = sample['sample_id']; dialog = sample['dialog_id']
        if sid in seen or dialog not in reviews:
            raise CameraEvidenceError('Duplicate sample or missing camera review')
        seen.add(sid)
        side = camera_for_sample(sample, reviews[dialog])
        unavailable = dialog in missing and side == missing[dialog]['camera']
        rows.append(dict(sample_id=sid, dataset='iemocap', dialog_id=dialog, speaker=sample['speaker'],
                         session=sample['session'], label=sample['label'], label_name=sample['label_name'],
                         camera=side, camera_identity_mapping_verified=True,
                         target_camera_available_in_reviewed_source=not unavailable,
                         camera_issue=missing[dialog]['reason'] if unavailable else None,
                         eligibility='exclude_missing_target_camera_candidate' if unavailable else 'await_AV_anchor_and_face_crop_validation',
                         face_crop_extent_verified=False, AV_alignment_verified=False,
                         target_speaker_ROI_verified=False, training_ready=False))
    return dict(schema_version=1, raw_samples_preserved=len(rows),
                camera_unavailable_samples=sum(not r['target_camera_available_in_reviewed_source'] for r in rows),
                no_samples_silently_dropped=True, common_cohort_locked=False,
                contains_raw_media=True, training_ready=False, samples=rows)
