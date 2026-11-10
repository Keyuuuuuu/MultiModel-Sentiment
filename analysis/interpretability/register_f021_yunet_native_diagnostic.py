"""Freeze the second native-frame detector window with the F007 settings."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / 'artifacts/interpretability'
REVIEW = ARTIFACTS / 'F021_NATIVE_FACE_READBACK_20261109R1'
REFERENCE = ARTIFACTS / 'F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
OUT = ARTIFACTS / 'F021_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
WORK = 'F021-YUNET-NATIVE-GEOMETRY-DIAGNOSTIC-001'


def pin(path, expected):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected:
        raise ValueError(f'Input SHA-256 differs: {path}')
    return {'path': path.relative_to(ROOT).as_posix(), 'bytes': len(raw), 'sha256': digest}


def read(pin_record):
    return json.loads((ROOT / pin_record['path']).read_bytes())


def register():
    inputs = {
        'review_manifest': pin(REVIEW / 'manifest_R1.json', 'ae4c764a089eb50788bacd8b2a95438c91ad6d29a18df6d93bccc2756d8fc641'),
        'review_registration': pin(REVIEW / 'native/native_registration_R1.json', 'dc790a7773ca68e1df539574447c10482c32d34809d1d48686a4e1e98222aecb'),
        'roi_review': pin(REVIEW / 'face_review_R1.json', 'bce5b5fbb31c572ac8f43fc9b3e445d7951c62f374dd161369124882b64493ed'),
        'native_receipt': pin(REVIEW / 'native/native_receipt_R1.json', '7cfeaf88f4f27b305ce5825c22e9d6c7767c8544f435b1ea303c9e0ac469c654'),
        'reference_registration': pin(REFERENCE / 'registration_R1.json', '7756a64419db54bd40fdf922bd74166829998eb04c1aab24a6d91f6aae3d21aa'),
        'reference_detector': pin(REFERENCE / 'detector_R1.json', '52643654c3b817e65c8d71011d576f134dfcd4ce78f78ab3b9d850347925b0ec'),
        'reference_audit': pin(REFERENCE / 'audit_R1.json', '3e5b1febbde4bc03daf5ea4ba130853a5a47d14479962abb0ada1b8857dc1d5a'),
    }
    reference = read(inputs['reference_registration'])
    for key in ('face_model', 'prepare_source'):
        prior = reference['inputs'][key]
        inputs[key] = pin(ROOT / prior['path'], prior['sha256'])
        if inputs[key] != prior:
            raise ValueError(f'F007 detector input differs: {key}')
    original, review, receipt = (read(inputs[k]) for k in ('review_registration', 'roi_review', 'native_receipt'))
    pane = reference['pane_xyxy']
    if (any(doc['case_id'] != CASE for doc in (original, review, receipt))
            or original['left_pane_xyxy'] != pane or receipt['registration_sha256'] != inputs['review_registration']['sha256']
            or review['native_receipt_sha256'] != inputs['native_receipt']['sha256']
            or review['summary']['agreed_frames'] != 16 or review['native_dimensions'] != reference['native_dimensions']):
        raise ValueError('F021 fixed original scope differs')
    keys = ('slot', 'display_ordinal', 'preview_pts_ticks', 'preview_duration_ticks', 'time_s')
    images = read(inputs['review_manifest'])['files']
    rows = []
    for slot, (a, b, c) in enumerate(zip(original['frames'], review['rows'], receipt['frames'], strict=True)):
        if any(a[k] != b[k] or a[k] != c[k] for k in keys) or a['slot'] != slot:
            raise ValueError(f'F021 frame identity differs for slot {slot}')
        path = b['image']['path']
        pin_record = pin(REVIEW / path, b['image']['sha256'])
        if path != 'native/' + c['image']['path'] or any(pin_record[k] != b['image'][k] or
                pin_record[k] != c['image'][k] or pin_record[k] != images[path][k] for k in ('bytes', 'sha256')):
            raise ValueError(f'F021 image receipt differs for slot {slot}')
        if b['native_bgr_sha256'] != c['native_bgr_sha256']:
            raise ValueError(f'F021 BGR pin differs for slot {slot}')
        rows.append(dict({k: b[k] for k in keys}, image=pin_record, native_bgr_sha256=b['native_bgr_sha256']))
    if len(rows) != 16 or review['track_time_base'] != '1/14985':
        raise ValueError('Expected the complete F021 cohort')
    result = dict(schema_version='f021_yunet_native_diagnostic_registration.v1', work_package=WORK,
        registered_at_utc=datetime.now(timezone.utc).isoformat(), sample_id='Ses03F_impro02_F021', case_id=CASE,
        partition='train', native_dimensions=reference['native_dimensions'], pane_xyxy=pane,
        track_time_base=review['track_time_base'], rows=rows, inputs=inputs, detector=reference['detector'],
        readback=reference['readback'], scope_limits=reference['scope_limits'],
        comparison_protocol={'metric': 'counts by frozen 16-frame window and mouth-visibility category',
                             'reference_case_id': reference['case_id'], 'same_dialogue': True, 'same_target_speaker': True,
                             'independent_population_units': False, 'no_resampling_or_threshold_search': True})
    OUT.mkdir(exist_ok=True)
    if any((OUT / name).exists() for name in ('detector_R1.json', 'audit_R1.json')):
        raise FileExistsError('Cannot register after observation')
    raw = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    with (OUT / 'registration_R1.json').open('xb') as stream:
        stream.write(raw)
    print(sha256(raw).hexdigest())


if __name__ == '__main__':
    register()
