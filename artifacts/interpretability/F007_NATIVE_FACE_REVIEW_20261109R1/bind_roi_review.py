"""Join two independent readings of registered F007 native frames."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct


HERE = Path(__file__).resolve().parent
REGISTERED_SHA = '47c35f79c3b75dc3c74b4fb3ac0d6fd03c4b8526217c9d6f61815d1248125ca1'
OUTPUT = HERE / 'roi_review_R1.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), sha(raw)


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def overlap(a, b):
    if a is None or b is None:
        return None
    intersection = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return Fraction(intersection, area(a) + area(b) - intersection)


def box_union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def reader(path, identifier, frames, pane):
    document, digest = read(path)
    assert document['reader'] == identifier
    rows = document['rows']
    assert [row['display_ordinal'] for row in rows] == [frame['display_ordinal'] for frame in frames]
    for row in rows:
        box = row['box_xyxy']
        if box is not None:
            assert len(box) == 4 and all(type(x) is int for x in box)
            assert pane[0] <= box[0] < box[2] <= pane[2] and pane[1] <= box[1] < box[3] <= pane[3]
        assert row['mouth_visibility'] in ('clear', 'unclear', 'obscured')
        assert type(row['note']) is str and 0 < len(row['note']) <= 180
    return rows, digest


def native_assets(registration):
    receipt, digest = read(HERE / 'native/native_receipt_R1.json')
    assert receipt['registration_sha256'] == REGISTERED_SHA and receipt['native_geometry'] == [720, 480]
    assert receipt['native_frames_materialized'] == 16 and receipt['model_calls'] == 0
    rows = receipt['frames']
    assert [row['display_ordinal'] for row in rows] == [row['display_ordinal'] for row in registration['frames']]
    for row, registered in zip(rows, registration['frames']):
        for key in ('native_decoder_pts', 'native_bgr_sha256', 'native_y_sha256', 'native_yuv_sha256'):
            assert row[key] == registered[key]
        image = row['image']
        path = (HERE / 'native' / image['path']).resolve(strict=True)
        assert path.is_relative_to(HERE / 'native') and path.suffix == '.png'
        raw = path.read_bytes()
        assert len(raw) == image['bytes'] and sha(raw) == image['sha256']
        assert raw[:16] == b'\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR' and struct.unpack('>II', raw[16:24]) == (720, 480)
        row['image'] = dict(image, path=path.relative_to(HERE).as_posix())
    return rows, digest


def build():
    registration, registration_sha = read(HERE / 'review_registration_R1.json')
    assert registration_sha == REGISTERED_SHA
    frames = registration['frames']
    assert len(frames) == 16
    pane = registration['camera_pane_xyxy']
    native, native_sha = native_assets(registration)
    first, first_sha = reader(HERE / 'reader_A_R1.json', 'A', frames, pane)
    second, second_sha = reader(HERE / 'reader_B_R1.json', 'B', frames, pane)
    threshold = Fraction(registration['review_protocol']['min_intersection_over_union'])
    rows = []
    for frame, image, a, b in zip(frames, native, first, second):
        box_a, box_b = a['box_xyxy'], b['box_xyxy']
        iou = overlap(box_a, box_b)
        agreed = iou is not None and iou >= threshold
        mouth = a['mouth_visibility'] if a['mouth_visibility'] == b['mouth_visibility'] else 'unresolved'
        rows.append(dict(**frame, status='agreed' if agreed else 'unresolved',
            consensus_box_xyxy=box_union(box_a, box_b) if agreed else None,
            intersection_over_union=str(iou) if iou is not None else None, mouth_visibility=mouth,
            reader_A=a, reader_B=b, image=image['image']))
    counts = Counter(row['mouth_visibility'] for row in rows)
    agreed = sum(row['status'] == 'agreed' for row in rows)
    return dict(schema_version=1, sample_id=registration['sample_id'], case_id=registration['case_id'],
        native_dimensions=registration['native_dimensions'], track_time_base=registration['full_playback_time_base'],
        registration_sha256=registration_sha, native_receipt_sha256=native_sha, reader_A_sha256=first_sha,
        reader_B_sha256=second_sha, rows=rows, summary=dict(reviewed_frames=len(rows), agreed_frames=agreed,
            unresolved_face_frames=len(rows) - agreed, mouth_clear=counts['clear'], mouth_unclear=counts['unclear'],
            mouth_obscured=counts['obscured'], mouth_unresolved=counts['unresolved']),
        manual_scope='two independent assistant readings on 16 exact registered frames', no_interpolation=True,
        production_roi_verified=False, trained_visual_parent_bound=False, physical_lip_synchrony_verified=False, model_calls=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    evidence = build()
    raw = (json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    if args.check:
        assert OUTPUT.read_bytes() == raw
    else:
        with OUTPUT.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(evidence['summary']))
