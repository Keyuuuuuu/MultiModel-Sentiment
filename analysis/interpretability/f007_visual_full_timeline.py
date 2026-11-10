"""Map authenticated F007 prepared-frame identities onto the sealed full replay.

This is a timing join. The caller still needs independent evidence that each
prepared RGB slot came from the declared original picture, and a separate
qualified trained-parent trace. No media decoding or model execution occurs.
"""

from fractions import Fraction
import hashlib
import json

from . import f007_visual_timeline_handoff as legacy


FULL_RECEIPT = 'artifacts/interpretability/F007_FULL_UTTERANCE_20261109R1/media/full_media_receipt_R1.json'
FULL_RECEIPT_SHA = '33fce1fc12f4a0da49d923b4f3d953233769d3423b674a27058eef44d4fa25d3'
FULL_START, FULL_END = Fraction('45.3025'), Fraction('50.7600')
FULL_TIME_BASE = Fraction(1, 1198800)
FIRST_ORDINAL, LAST_ORDINAL = 1357, 1521


def _full_clock():
    path = legacy.ROOT / FULL_RECEIPT
    receipt = legacy._sealed_json(path.read_bytes(), FULL_RECEIPT_SHA)
    legacy._require(
        receipt['case_id'] == legacy.CASE and receipt['sample_id'] == legacy.SAMPLE
        and receipt['source_video_member'] == legacy.MEMBER
        and receipt['source_media']['avi']['sha256'] == legacy.AVI_SHA
        and receipt['source_timeline_sha256'] == legacy.TIMELINE_SHA
        and list(map(Fraction, receipt['source_interval_rational_seconds'])) == [FULL_START, FULL_END]
        and receipt['physical_offset_applied'] is False,
        'Full replay original AVI, case or reference clock differs',
    )
    video = receipt['video']
    frames = video['frames']
    ordinals = list(range(FIRST_ORDINAL, LAST_ORDINAL + 1))
    legacy._require(
        Fraction(video['track_time_base']) == FULL_TIME_BASE
        and Fraction(video['track_duration_rational_seconds']) == FULL_END - FULL_START
        and video['frame_count'] == len(ordinals)
        and [row['display_ordinal'] for row in frames] == ordinals,
        'Full replay frame coverage or exact video clock differs',
    )
    proxy = (path.parent / video['file']).read_bytes()
    legacy._require(len(proxy) == video['bytes'] and hashlib.sha256(proxy).hexdigest() == video['sha256'],
                    'Full replay video bytes differ from the receipt')
    source = legacy._recovered_frames()
    for row in frames:
        ordinal = row['display_ordinal']
        original = source[ordinal]
        source_time = legacy._source_time(original)
        source_end = legacy._source_time(source[ordinal + 1])
        start, end = max(source_time, FULL_START), min(source_end, FULL_END)
        legacy._require(
            Fraction(row['source_time_rational_seconds']) == source_time
            and Fraction(row['unclipped_local_time_rational_seconds']) == source_time - FULL_START
            and row['coded_VOP_clock'] == original['coded_VOP_clock']
            and row['decoder_original_pts'] == original['decoder_original_pts']
            and row['preview_pts_ticks'] * FULL_TIME_BASE == start - FULL_START
            and row['preview_duration_ticks'] * FULL_TIME_BASE == end - start > 0
            and legacy._sha(row['source_YUV_sha256']),
            f'Full replay presentation span differs at source display ordinal {ordinal}',
        )
    return receipt, dict(zip(ordinals, frames))


def pending_full_plan():
    """Return the read-back full clock and the current pending visual status."""
    receipt, frames = _full_clock()
    return dict(
        schema_version=1, case_id=legacy.CASE, sample_id=legacy.SAMPLE,
        status='pending_trained_visual_parent_and_original_prepared_frames',
        source_avi_sha256=legacy.AVI_SHA, recovered_timeline_sha256=legacy.TIMELINE_SHA,
        full_replay_receipt={'path': FULL_RECEIPT, 'sha256': FULL_RECEIPT_SHA},
        full_replay_video_sha256=receipt['video']['sha256'],
        replay_source_interval_seconds=[str(FULL_START), str(FULL_END)],
        replay_duration_rational_seconds=str(FULL_END - FULL_START),
        frame_count=len(frames), track_time_base=str(FULL_TIME_BASE),
        audio_model_utterance_interval_seconds=[str(legacy.REPLAY_START - FULL_START),
                                               str(legacy.REPLAY_END - FULL_START)],
        visual_anchor_rule='Valid prepared frame identity at its actual AVI display instant in the shared half-open interval.',
        held_first_frame_is_visual_anchor=False,
        trained_visual_parent_admitted=False, visual_trace_admitted=False,
    )


def map_prepared_frames_to_full_replay(inspection, crosswalk_raw, *, expected_crosswalk_sha256):
    """Validate the existing crosswalk and attach exact utterance-time frame anchors."""
    mapped = legacy.map_prepared_frames(inspection, crosswalk_raw, expected_crosswalk_sha256=expected_crosswalk_sha256)
    receipt, full_frames = _full_clock()
    start, end = map(Fraction, mapped['prepared_source_interval_seconds'])
    left, right = max(start, FULL_START), min(end, FULL_END)
    visible = []
    for frame in mapped['frames']:
        time = Fraction(frame['source_time_rational_seconds'])
        frame['replay_time_rational_seconds'] = None
        frame['preview_pts_ticks'] = None
        frame['replay_source_yuv_sha256'] = None
        if frame['valid'] and left <= time < right:
            ordinal = frame['recovered_display_ordinal']
            legacy._require(ordinal in full_frames, 'Shared visual anchor is missing from full replay')
            display = full_frames[ordinal]
            relative = time - FULL_START
            legacy._require(display['preview_pts_ticks'] * FULL_TIME_BASE == relative,
                            'Visual anchor differs from the full replay frame time')
            frame.update(replay_time_rational_seconds=str(relative), preview_pts_ticks=display['preview_pts_ticks'],
                         replay_source_yuv_sha256=display['source_YUV_sha256'])
            visible.append(frame)
    mapped.update(
        full_replay_receipt_sha256=FULL_RECEIPT_SHA, full_replay_video_sha256=receipt['video']['sha256'],
        replay_source_interval_seconds=[str(FULL_START), str(FULL_END)], track_time_base=str(FULL_TIME_BASE),
        shared_source_interval_seconds=[str(left), str(right)] if left < right else None,
        replay_anchor_slots=len(visible),
        unique_replay_frame_anchors=len({frame['recovered_display_ordinal'] for frame in visible}),
    )
    return mapped


if __name__ == '__main__':
    print(json.dumps(pending_full_plan(), indent=2))
