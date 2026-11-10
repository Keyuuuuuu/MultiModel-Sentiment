"""Freeze the F007 native frame review before any boxes are drawn."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = HERE.parent
DECODER = ARTIFACTS / 'F007_VISUAL_FULL_TIMELINE_20261109R1/decoder/decoder_readback_R1.json'
FULL = ARTIFACTS / 'F007_FULL_UTTERANCE_20261109R1/media/full_media_receipt_R1.json'
SPEAKER = ARTIFACTS / 'F007_SYNC_SPEAKER_20261109R1/sync_speaker_review_R1.json'
OUTPUT = HERE / 'review_registration_R1.json'


def read(path, digest):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest, path.name
    return json.loads(raw), dict(path=path.relative_to(ROOT).as_posix(), sha256=digest, bytes=len(raw))


def build():
    decoder, decoder_pin = read(DECODER, 'e6009d9df3884839f1e4e7c0daf759e30b48c5aa01ee80ecc63ee9d467dfaa89')
    full, full_pin = read(FULL, '33fce1fc12f4a0da49d923b4f3d953233769d3423b674a27058eef44d4fa25d3')
    speaker, speaker_pin = read(SPEAKER, '117a6db9b4ef185c3d7837afc140d5c42626b626c437e55aba886b1d6bf52b64')
    sample = 'Ses03F_impro02_F007'
    assert full['sample_id'] == decoder['sample_id'] == speaker['sample_id'] == sample
    assert speaker['speaker']['target'] == 'Ses03F' and speaker['speaker']['camera_side'] == 'left'
    assert speaker['speaker']['camera_identity_verified'] and not speaker['speaker']['target_face_roi_verified']
    assert decoder['source_pins']['full_replay_receipt'] == full_pin
    schedule = decoder['hypothetical_schedules']['hypothetical_center_3s']
    start, end = map(Fraction, schedule['window_source_seconds_rational'])
    original_zero = Fraction(full['source_interval_rational_seconds'][0])
    assert end - start == 3 and start - original_zero == Fraction('1.22875')
    period = Fraction(decoder['frame_period_seconds_rational'])
    midpoints = [start + (end - start) * Fraction(2 * i + 1, 32) for i in range(16)]
    selected = [round(point / period) for point in midpoints]
    assert selected == schedule['requested_frame_indices'] and len(set(selected)) == 16
    by_native = {row['display_ordinal']: row for row in decoder['rows']}
    by_display = {row['display_ordinal']: row for row in full['video']['frames']}
    clock = Fraction(full['video']['track_time_base'])
    frames = []
    for idx, (ordinal, midpoint) in enumerate(zip(selected, midpoints)):
        old = by_native[ordinal]
        frame = by_display[ordinal]
        assert old['native_decoder_pts'] == frame['decoder_original_pts'] and old['native_yuv_sha256'] == frame['source_YUV_sha256']
        assert Fraction(old['source_time_seconds_rational']) == Fraction(frame['source_time_rational_seconds']) == ordinal * period
        local = frame['preview_pts_ticks'] * clock
        assert local == ordinal * period - original_zero and start <= ordinal * period < end
        frames.append(dict(slot=idx, display_ordinal=ordinal, requested_midpoint_source_seconds=str(midpoint),
            source_time_rational_seconds=frame['source_time_rational_seconds'], native_decoder_pts=old['native_decoder_pts'],
            coded_vop_clock=old['coded_vop_clock'], picture_type=old['picture_type'], native_bgr_sha256=old['native_bgr_sha256'],
            native_y_sha256=old['native_y_sha256'], native_yuv_sha256=old['native_yuv_sha256'],
            preview_pts_ticks=frame['preview_pts_ticks'], preview_duration_ticks=frame['preview_duration_ticks'], time_s=float(local)))
    return dict(schema_version=1, sample_id=sample, case_id=full['case_id'], partition='train', target_speaker='Ses03F',
        camera_side='left', native_dimensions=[720, 480], camera_pane_xyxy=[0, 120, 360, 360],
        source_avi=decoder['source_pins']['original_avi'], decoder_readback=decoder_pin, full_replay_receipt=full_pin,
        speaker_review=speaker_pin, source_model_window=[str(start), str(end)], full_playback_time_base=str(clock),
        selection_rule='16 fixed bin midpoints in the registered three-second model window, nearest source frame ties to even',
        original_preview_video_sha256=full['video']['sha256'], frames=frames,
        review_protocol=dict(coordinates='native 720x480 integer half-open [left, top, right, bottom] boxes',
            face='Visible face area from forehead to chin, excluding hair, headset and neck. Null when its extent cannot be judged.',
            mouth='clear only if upper and lower lip boundaries are separately readable, otherwise unclear or obscured',
            readers='Two separate readings of the same registered original frames',
            min_intersection_over_union='3/5', consensus='Union of both reviewed face boxes when both present and IoU >= 3/5',
            no_interpolation=True),
        production_visual_sampling_bound=False, production_roi_verified=False, physical_lip_synchrony_verified=False,
        trained_visual_parent_bound=False, model_calls=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    raw = (json.dumps(build(), sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if args.check:
        assert OUTPUT.read_bytes() == raw
    else:
        with OUTPUT.open('xb') as stream:
            stream.write(raw)
    print(hashlib.sha256(raw).hexdigest())
