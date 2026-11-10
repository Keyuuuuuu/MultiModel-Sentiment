"""Freeze a local detector-only check before observing any detector output."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/interpretability/F007_NATIVE_FACE_REVIEW_20261109R1'
OUT = ROOT / 'artifacts/interpretability/F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
CASE = 'fold0:train:Ses03F_impro02_F007:hap'
SAMPLE = 'Ses03F_impro02_F007'
ORDINALS = [1397, 1403, 1409, 1414, 1420, 1425, 1431, 1437,
            1442, 1448, 1454, 1459, 1465, 1470, 1476, 1482]
PANE = [0, 120, 360, 360]


def pin(path, expected):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError(f'Input SHA-256 mismatch: {path}')
    return {'path': path.relative_to(ROOT).as_posix(), 'bytes': len(raw), 'sha256': digest}


def main():
    inputs = {
        'review_manifest': pin(BASE / 'manifest_R1.json', 'f65029e43cfb3af53b9951046262446a8beb84ef74c880e7e4978c22e59d13c2'),
        'review_registration': pin(BASE / 'review_registration_R1.json', '47c35f79c3b75dc3c74b4fb3ac0d6fd03c4b8526217c9d6f61815d1248125ca1'),
        'roi_review': pin(BASE / 'roi_review_R1.json', '1c9d4aee723823ca4ee8b938c47721a44b7b3704cc44304e4692f9a55cef321b'),
        'native_receipt': pin(BASE / 'native/native_receipt_R1.json', '7fec8826b06a668accdf07d6925afd00d049734ae7502a107344ac2954bc15e7'),
        'face_model': pin(ROOT / 'weights/face_detection_yunet_2023mar.onnx', '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'),
        'prepare_source': pin(ROOT / 'src/avemotion/prepare.py', '27ff45ff4b6578f69710b54a5c53ad195dd014367e5d83a60b437b2b47e1334f'),
    }
    review = json.loads((ROOT / inputs['roi_review']['path']).read_bytes())
    native = json.loads((ROOT / inputs['native_receipt']['path']).read_bytes())
    old_registration = json.loads((ROOT / inputs['review_registration']['path']).read_bytes())
    if (any(obj['case_id'] != CASE or obj['sample_id'] != SAMPLE for obj in (review, native, old_registration))
            or old_registration['camera_pane_xyxy'] != PANE or native['left_pane_xyxy'] != PANE
            or review['native_dimensions'] != [720, 480]):
        raise ValueError('F007 reference identity or pane changed')
    if [row['display_ordinal'] for row in review['rows']] != ORDINALS or [row['display_ordinal'] for row in native['frames']] != ORDINALS:
        raise ValueError('Expected the complete, ordered 16-frame cohort')
    fields = ('slot', 'display_ordinal', 'preview_pts_ticks', 'preview_duration_ticks', 'time_s', 'native_bgr_sha256')
    rows = []
    for a, b in zip(review['rows'], native['frames'], strict=True):
        row = {key: a[key] for key in fields}
        if any(b[k] != v for k, v in row.items()) or a['slot'] != len(rows):
            raise ValueError(f'Native receipt disagreement at {a["display_ordinal"]}')
        image = pin(BASE / a['image']['path'], a['image']['sha256'])
        if image['sha256'] != b['image']['sha256'] or image['bytes'] != a['image']['bytes'] or image['bytes'] != b['image']['bytes']:
            raise ValueError(f'Image receipt disagreement at {a["display_ordinal"]}')
        rows.append(dict(row, image=image))
    registration = {
        'schema_version': 'f007_yunet_native_diagnostic_registration.v1',
        'work_package': 'F007-YUNET-NATIVE-GEOMETRY-DIAGNOSTIC-001',
        'registered_at_utc': datetime.now(timezone.utc).isoformat(),
        'sample_id': SAMPLE, 'case_id': CASE, 'partition': 'train',
        'native_dimensions': [720, 480], 'pane_xyxy': PANE,
        'track_time_base': review['track_time_base'], 'rows': rows, 'inputs': inputs,
        'detector': {'initial_input_size': [320, 320], 'input_size': [360, 240],
                     'score_threshold': .9, 'nms_threshold': .3, 'top_k': 5000,
                     'backend_id': 3, 'target_id': 0, 'opencv_threads': 1, 'opencl': False,
                     'input_policy': 'native uint8 BGR PNG; exact half-open left pane; no resize, enhancement or padding before detect',
                     'max_calls': 16, 'hard_seconds': 55},
        'readback': {'overlap_threshold': .5, 'reference_key': 'consensus_box_xyxy',
                     'coordinate_rule': 'native half-open xyxy via pane translation; no clipping before IoU',
                     'statuses': ['qualified_overlap', 'low_overlap', 'no_detection', 'multiple_detections', 'detector_error'],
                     'qualification': 'Exactly one candidate with positive valid geometry and IoU >= 0.50; multiple candidates are never selected',
                     'denominator': 16, 'no_retries_or_threshold_tuning': True},
        'scope_limits': {'production_roi_verified': False, 'paired_prepared_rgb_bound': False,
                         'physical_lip_synchrony_verified': False, 'trained_visual_parent_bound': False,
                         'visual_emotion_model_calls': 0, 'gpu_or_remote': False},
    }
    OUT.mkdir(exist_ok=True)
    path = OUT / 'registration_R1.json'
    if any((OUT / name).exists() for name in ('detector_R1.json', 'audit_R1.json')):
        raise FileExistsError('Cannot register after observation')
    with path.open('xb') as stream:
        stream.write((json.dumps(registration, indent=2, ensure_ascii=False) + '\n').encode())
    print(sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
