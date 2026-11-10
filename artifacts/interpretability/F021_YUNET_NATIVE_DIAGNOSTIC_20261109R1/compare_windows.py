"""Describe F007 and F021 with their fixed detector settings and denominators."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'comparison_R1.json'
REG_SHA = '7aef767e9b3ae3426686e42b6773a56c305bb480abe3ff3c3190808515cf8360'
STATUSES = {'qualified': 'qualified_overlap', 'missed': 'no_detection', 'low_overlap': 'low_overlap',
            'multiple': 'multiple_detections', 'detector_error': 'detector_error'}
MOUTH = ('clear', 'unclear', 'obscured', 'unresolved')


def read(path, digest=None):
    raw = path.read_bytes()
    fingerprint = sha256(raw).hexdigest()
    if digest is not None and fingerprint != digest:
        raise ValueError(f'Source digest differs: {path}')
    return json.loads(raw), {'path': path.relative_to(ROOT).as_posix(), 'bytes': len(raw), 'sha256': fingerprint}


def pinned(pin):
    document, identity = read(ROOT / pin['path'], pin['sha256'])
    assert identity == pin
    return document


def counts(rows):
    actual = Counter(row['classification'] for row in rows)
    assert not (set(actual) - set(STATUSES.values()))
    return {label: actual[status] for label, status in STATUSES.items()}


def cohort(label, registration, receipt, audit, native_registration):
    rows = audit['rows']
    assert len(rows) == 16 and audit['summary']['registered_frames'] == 16
    assert [row['display_ordinal'] for row in rows] == [row['display_ordinal'] for row in registration['rows']]
    assert set(row['mouth_visibility'] for row in rows) <= set(MOUTH)
    assert registration['case_id'] == receipt['case_id'] == audit['case_id'] == native_registration['case_id']
    summary = counts(rows)
    for key, value in summary.items():
        assert value == audit['summary']['counts'][STATUSES[key]]
    by_mouth = {name: [row for row in rows if row['mouth_visibility'] == name] for name in MOUTH}
    return dict(sample=label, case_id=registration['case_id'], source_window_half_open_s=native_registration['source_model_window'],
                frames=len(rows), **summary, minimum_iou=audit['summary']['min_iou'], median_iou=audit['summary']['median_iou'],
                by_mouth_visibility={name: dict(frames=len(group), **counts(group)) for name, group in by_mouth.items()},
                qualified_frame_ordinals=[r['display_ordinal'] for r in rows if r['classification'] == 'qualified_overlap'],
                clear_but_missed_frame_ordinals=[r['display_ordinal'] for r in by_mouth['clear'] if r['classification'] == 'no_detection'],
                replay_path='../F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1/index.html' if label == 'F007' else 'index.html')


def build():
    current, current_pin = read(HERE / 'registration_R1.json', REG_SHA)
    pins = current['inputs']
    reference = pinned(pins['reference_registration'])
    previous_detector = pinned(pins['reference_detector'])
    previous_audit = pinned(pins['reference_audit'])
    detector, detector_pin = read(HERE / 'detector_R1.json')
    audit, audit_pin = read(HERE / 'audit_R1.json')
    assert audit['detector_sha256'] == detector_pin['sha256'] and audit['registration_sha256'] == REG_SHA
    assert previous_audit['detector_sha256'] == pins['reference_detector']['sha256']
    assert previous_audit['registration_sha256'] == pins['reference_registration']['sha256']
    assert detector['registration_sha256'] == REG_SHA and previous_detector['registration_sha256'] == pins['reference_registration']['sha256']
    for key in ('detector', 'readback', 'pane_xyxy', 'native_dimensions'):
        assert current[key] == reference[key], key
    assert previous_detector['detector'] == detector['detector']
    for key in ('opencv_binary_sha256', 'cv2_build_info_sha256', 'opencv_version', 'numpy_version', 'opencl', 'opencv_threads'):
        assert previous_detector['runtime'][key] == detector['runtime'][key], key
    for candidate in (previous_detector, detector):
        assert candidate['summary']['detector_completed_calls'] == candidate['summary']['detector_attempts'] == 16
        assert candidate['summary']['retries'] == 0
    old_native, new_native = (pinned(reg['inputs']['native_receipt']) for reg in (reference, current))
    assert old_native['source_avi']['sha256'] == new_native['source_avi']['sha256']
    assert old_native['target_speaker'] == new_native['target_speaker'] == 'Ses03F'
    assert old_native['source_timeline_sha256'] == new_native['source_timeline_sha256']
    old_window, new_window = (pinned(reg['inputs']['review_registration']) for reg in (reference, current))
    assert Fraction(old_window['source_model_window'][1]) <= Fraction(new_window['source_model_window'][0])
    reports = [cohort('F007', reference, previous_detector, previous_audit, old_window),
               cohort('F021', current, detector, audit, new_window)]
    return dict(schema_version=1, scope='Two preselected windows of one original dialogue with the same target speaker.',
                method=dict(fixed_calls_per_window=16, score_threshold=.9, nms_threshold=.3, top_k=5000,
                            singleton_iou_threshold=.5, pane_xyxy=current['pane_xyxy'], same_model_and_cpu_backend=True,
                            reference_face='envelope of two independently read face boxes after passing the registered reader agreement threshold'),
                cohorts=reports, combined_descriptive={key: sum(report[key] for report in reports) for key in ('frames', *STATUSES)},
                coverage_limit='Frame counts describe these two windows only. They share a speaker, dialogue and camera. The diagnostic does not establish production ROI, paired RGB, physical sync or visual emotion model readiness.',
                inputs=dict(current_registration=current_pin, current_detector=detector_pin, current_audit=audit_pin,
                            reference_registration=pins['reference_registration'], reference_detector=pins['reference_detector'],
                            reference_audit=pins['reference_audit']))


if __name__ == '__main__':
    result = build()
    raw = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if sys.argv[1:] == ['--check']:
        assert OUT.read_bytes() == raw
    elif not sys.argv[1:]:
        with OUT.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check to verify the sealed comparison.')
    print(json.dumps(result['combined_descriptive']))
