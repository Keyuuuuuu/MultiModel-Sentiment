"""Join independent F021 face observations to exact source and replay frames."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys

from PIL import Image


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'F021_FROZEN_TRAIN_AV_REPLAY_20261109R1'
GEOMETRY = HERE.parent / 'F007_NATIVE_FACE_REVIEW_20261109R1/bind_roi_review.py'
PROTOCOL_SHA = 'ecd789d3bf2d204f834346670484c88c6163b4df2c1866ffe309f21d2528151d'
GEOMETRY_SHA = 'd722b0d146db22d7e2aeed61be925c5adc9877699576271092e699e6028ba5cb'
NATIVE_REGISTRATION_SHA = 'dc790a7773ca68e1df539574447c10482c32d34809d1d48686a4e1e98222aecb'


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def geometry_inputs():
    protocol, protocol_sha = read(HERE / 'review_protocol_R1.json')
    assert protocol_sha == PROTOCOL_SHA
    video, video_sha = read(BASE / 'video_receipt_R1.json')
    assert video_sha == protocol['source_video_receipt_sha256']
    native, native_sha = read(HERE / 'native/native_receipt_R1.json')
    registration, registration_sha = read(HERE / 'native/native_registration_R1.json')
    assert native['registration_sha256'] == registration_sha == NATIVE_REGISTRATION_SHA
    for key in ('case_id', 'sample_id'):
        assert video[key] == native[key] == registration[key] == protocol[key]
    assert video['reference_time_half_open'] == protocol['source_window_half_open_s']
    assert video['camera_identity_verified'] is True and video['target_camera_side'] == 'left'
    assert registration['left_pane_xyxy'] == protocol['target_camera_pane_xyxy']
    assert native['track_time_base'] == video['video']['track_time_base'] == '1/14985'
    clock = Fraction(native['track_time_base'])
    video_rows = video['video']['frames']
    native_rows = native['frames']
    start, end = map(Fraction, video['reference_time_half_open'])
    expected = []
    for slot in range(16):
        center = start + Fraction(2 * slot + 1, 32) * (end - start)
        expected.append(min(video_rows, key=lambda r: (
            abs(Fraction(r['source_time_rational_seconds']) - center), r['display_ordinal'])))
    assert [row['display_ordinal'] for row in native_rows] == [row['display_ordinal'] for row in expected] == protocol['display_ordinals']
    for slot, (frame, sealed, locked) in enumerate(zip(native_rows, expected, registration['frames'], strict=True)):
        assert frame['slot'] == slot
        for key in ('display_ordinal', 'source_time_rational_seconds', 'preview_pts_ticks', 'preview_duration_ticks'):
            assert frame[key] == sealed[key] == locked[key]
        assert frame['native_decoder_pts'] == sealed['decoder_original_pts']
        assert frame['native_yuv_sha256'] == sealed['source_YUV_sha256']
        assert frame['time_s'] == float(frame['preview_pts_ticks'] * clock)
        pin = frame['image']
        file = (HERE / 'native' / pin['path']).resolve(strict=True)
        assert file.parent == HERE / 'native' and file.suffix == '.png'
        raw = file.read_bytes()
        assert (len(raw), sha256(raw).hexdigest()) == (pin['bytes'], pin['sha256'])
        with Image.open(BytesIO(raw)) as image:
            assert image.size == tuple(protocol['native_dimensions']) == (pin['width'], pin['height'])
            bgr = image.convert('RGB').tobytes('raw', 'BGR')
            assert sha256(bgr).hexdigest() == frame['native_bgr_sha256']
        frame['image'] = dict(pin, path=file.relative_to(HERE).as_posix())
    return protocol, native_rows, native_sha


def build():
    protocol, frames, native_sha = geometry_inputs()
    assert sha256(GEOMETRY.read_bytes()).hexdigest() == GEOMETRY_SHA
    helpers = runpy.run_path(str(GEOMETRY))
    inputs = {}
    for name in ('A', 'B'):
        path = HERE / f'reader_{name}_R1.json'
        receipt, digest = read(path)
        assert receipt['native_receipt_sha256'] == native_sha
        rows, parsed_sha = helpers['reader'](path, name, frames, protocol['target_camera_pane_xyxy'])
        assert digest == parsed_sha
        inputs[name] = (rows, digest)
    first, second = inputs['A'][0], inputs['B'][0]
    threshold = Fraction(protocol['min_intersection_over_union'])
    rows = []
    for frame, a, b in zip(frames, first, second, strict=True):
        iou = helpers['overlap'](a['box_xyxy'], b['box_xyxy'])
        agrees = iou is not None and iou >= threshold
        mouth = a['mouth_visibility'] if a['mouth_visibility'] == b['mouth_visibility'] else 'unresolved'
        rows.append(dict(**frame, source_YUV_sha256=frame['native_yuv_sha256'], status='agreed' if agrees else 'unresolved',
                         consensus_box_xyxy=helpers['box_union'](a['box_xyxy'], b['box_xyxy']) if agrees else None,
                         intersection_over_union=str(iou) if iou is not None else None,
                         mouth_visibility=mouth, readers={'A': a, 'B': b}))
    mouth_counts = Counter(row['mouth_visibility'] for row in rows)
    agreed = sum(row['status'] == 'agreed' for row in rows)
    return dict(schema_version=1, case_id=protocol['case_id'], sample_id=protocol['sample_id'],
                native_dimensions=protocol['native_dimensions'], track_time_base='1/14985',
                review_protocol_sha256=PROTOCOL_SHA, native_receipt_sha256=native_sha,
                reader_A_sha256=inputs['A'][1], reader_B_sha256=inputs['B'][1], rows=rows,
                summary=dict(reviewed_frames=len(rows), agreed_frames=agreed, unresolved_face_frames=len(rows) - agreed,
                             **{f'mouth_{name}': mouth_counts[name] for name in ('clear', 'unclear', 'obscured', 'unresolved')}),
                native_png_bgr_pixel_hashes_checked=len(rows), model_calls=0, no_interpolation=True,
                trained_visual_parent_bound=False, production_roi_verified=False, physical_lip_synchrony_verified=False)


if __name__ == '__main__':
    result = build()
    raw = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    target = HERE / 'face_review_R1.json'
    if sys.argv[1:] == ['--check']:
        assert target.read_bytes() == raw
    elif not sys.argv[1:]:
        with target.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check for sealed readback.')
    print(json.dumps(result['summary']))
