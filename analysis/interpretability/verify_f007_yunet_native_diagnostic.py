"""Independently read back the registered F007 native-frame YuNet diagnostic."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import median
import struct
import sys

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / 'artifacts/interpretability/F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
NATIVE = ROOT / 'artifacts/interpretability/F007_NATIVE_FACE_REVIEW_20261109R1'
MANIFEST_SHA = 'f65029e43cfb3af53b9951046262446a8beb84ef74c880e7e4978c22e59d13c2'
REGISTRATION_SHA = '7756a64419db54bd40fdf922bd74166829998eb04c1aab24a6d91f6aae3d21aa'
DETECTOR_SHA = '52643654c3b817e65c8d71011d576f134dfcd4ce78f78ab3b9d850347925b0ec'
MODEL_SHA = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
PREPARE_SHA = '27ff45ff4b6578f69710b54a5c53ad195dd014367e5d83a60b437b2b47e1334f'
SAMPLE_ID = 'Ses03F_impro02_F007'
CASE_ID = 'fold0:train:Ses03F_impro02_F007:hap'
DIMENSIONS = [720, 480]
PANE = [0, 120, 360, 360]
FRAME_FIELDS = ('slot', 'display_ordinal', 'preview_pts_ticks', 'preview_duration_ticks', 'time_s',
                'native_bgr_sha256')
CLASSES = ('no_detection', 'multiple_detections', 'detector_error', 'qualified_overlap', 'low_overlap')
VISIBILITIES = ('clear', 'unclear', 'obscured', 'unresolved')
THRESHOLD = Fraction(1, 2)
F32_SCORE_THRESHOLD, = struct.unpack('<f', struct.pack('<f', 0.9))


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def strict_json(raw):
    def invalid_constant(word):
        raise ValueError(f'Nonfinite JSON constant: {word}')

    def no_duplicate(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), 'Duplicate JSON object key')
        return result

    return json.loads(raw, parse_constant=invalid_constant, object_pairs_hook=no_duplicate)


def pinned(pin, expected_path=None):
    relative = pin['path']
    path = (ROOT / relative).resolve(strict=True)
    require(path.is_relative_to(ROOT) and path.relative_to(ROOT).as_posix() == relative,
            f'Path is not a canonical repository member: {relative}')
    require(expected_path is None or path == expected_path, f'Unexpected path for {relative}')
    raw = path.read_bytes()
    require(len(raw) == pin['bytes'] and sha(raw) == pin['sha256'], f'Byte pin failed for {relative}')
    return raw


def native_member(manifest, relative):
    path = NATIVE / relative
    info = manifest['files'][relative]
    return pinned(dict(info, path=path.relative_to(ROOT).as_posix()), path)


def iou(a, b):
    def area(box):
        x1, y1, x2, y2 = box
        return max(x2 - x1, 0) * max(y2 - y1, 0)

    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return Fraction(overlap, area(a) + area(b) - overlap)


def manual_geometry(first, second, saved):
    for row in (first, second):
        require(row['display_ordinal'] == saved['display_ordinal'], 'Reader ordinal differs')
        box = row['box_xyxy']
        require(len(box) == 4 and all(type(v) is int for v in box)
                and PANE[0] <= box[0] < box[2] <= PANE[2]
                and PANE[1] <= box[1] < box[3] <= PANE[3], 'Reader box must be inside the left camera')
        require(row['mouth_visibility'] in VISIBILITIES[:3], 'Invalid reader visibility')
    a, b = first['box_xyxy'], second['box_xyxy']
    manual_iou = iou(a, b)
    require(manual_iou >= Fraction(3, 5), 'Registered reference has no consensus box')
    union = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
    mouth = first['mouth_visibility'] if first['mouth_visibility'] == second['mouth_visibility'] else 'unresolved'
    require(saved['status'] == 'agreed' and saved['consensus_box_xyxy'] == union
            and saved['intersection_over_union'] == str(manual_iou) and saved['mouth_visibility'] == mouth
            and saved['reader_A'] == first and saved['reader_B'] == second, 'Manual consensus readback differs')
    return union, mouth


def native_pixels(raw, expected_sha):
    with Image.open(BytesIO(raw)) as image:
        require(image.format == 'PNG' and image.mode == 'RGB' and list(image.size) == DIMENSIONS,
                'Native image must be an unscaled 720×480 RGB PNG')
        require(sha(image.tobytes('raw', 'BGR')) == expected_sha, 'Decoded native BGR bytes differ')
        return sha(image.crop(PANE).tobytes('raw', 'BGR'))


def source_references(registration):
    pins = registration['inputs']
    require(set(pins) == {'review_manifest', 'review_registration', 'roi_review', 'native_receipt',
                          'face_model', 'prepare_source'}, 'Unexpected source binding')
    manifest = strict_json(pinned(pins['review_manifest'], NATIVE / 'manifest_R1.json'))
    require(pins['review_manifest']['sha256'] == MANIFEST_SHA, 'Frozen native manifest differs')
    bound = {}
    for key, relative in [('review_registration', 'review_registration_R1.json'),
                          ('roi_review', 'roi_review_R1.json'),
                          ('native_receipt', 'native/native_receipt_R1.json')]:
        raw = pinned(pins[key], NATIVE / relative)
        require(manifest['files'][relative] == {'bytes': len(raw), 'sha256': sha(raw)},
                f'Native manifest does not pin {relative}')
        bound[key] = strict_json(raw)
    pinned(pins['face_model'], ROOT / 'weights/face_detection_yunet_2023mar.onnx')
    pinned(pins['prepare_source'], ROOT / 'src/avemotion/prepare.py')
    require(pins['face_model']['sha256'] == MODEL_SHA and pins['prepare_source']['sha256'] == PREPARE_SHA,
            'Registered detector or comparison source differs')

    old, consensus, native = (bound[key] for key in ('review_registration', 'roi_review', 'native_receipt'))
    for source in (old, consensus, native):
        require(source['case_id'] == CASE_ID and source['sample_id'] == SAMPLE_ID, 'Source case identity differs')
    require(consensus['registration_sha256'] == native['registration_sha256'] == pins['review_registration']['sha256']
            and consensus['native_receipt_sha256'] == pins['native_receipt']['sha256']
            and native['source_avi'] == old['source_avi'] and native['native_geometry'] == DIMENSIONS
            and old['camera_pane_xyxy'] == native['left_pane_xyxy'] == PANE
            and native['source_frames_resized_or_interpolated'] is False, 'Native source chain differs')
    readers = []
    for name in ('A', 'B'):
        raw = native_member(manifest, f'reader_{name}_R1.json')
        reader = strict_json(raw)
        require(reader['reader'] == name and sha(raw) == consensus[f'reader_{name}_sha256'], 'Reader pin differs')
        readers.append(reader['rows'])
    frames = []
    cohorts = (registration['rows'], old['frames'], consensus['rows'], native['frames'], *readers)
    require(all(len(rows) == 16 for rows in cohorts), 'Expected the fixed sixteen-frame cohort')
    for slot, (row, old_row, manual, native_row, first, second) in enumerate(zip(*cohorts)):
        require(row['slot'] == slot and all(row[key] == old_row[key] == manual[key] == native_row[key]
                                          for key in FRAME_FIELDS), 'Native frame fields differ')
        require(native_row['native_decoder_pts'] == old_row['native_decoder_pts'], 'Native decoder PTS differs')
        relative = manual['image']['path']
        require(relative == 'native/' + native_row['image']['path'], 'Native image path mismatch')
        raw = pinned(row['image'], NATIVE / relative)
        require(manifest['files'][relative] == {'bytes': len(raw), 'sha256': sha(raw)}
                and all(manual['image'][key] == native_row['image'][key] == row['image'][key]
                        for key in ('bytes', 'sha256')), 'Native PNG pin differs')
        pane_sha = native_pixels(raw, row['native_bgr_sha256'])
        box, mouth = manual_geometry(first, second, manual)
        frames.append((row, pane_sha, box, mouth))
    require(len({row['display_ordinal'] for row, *_ in frames}) == 16, 'Duplicated registered frame')
    return frames


def candidate_geometry(candidate):
    word_hex = candidate['raw_f32_le_hex']
    require(type(word_hex) is str and len(word_hex) == 120, 'Expected 15 raw little-endian binary32 values')
    raw = bytes.fromhex(word_hex)
    require(raw.hex() == word_hex, 'Noncanonical float32 hex')
    values = list(struct.unpack('<15f', raw))
    decimal_values = [value if math.isfinite(value) else None for value in values]
    valid = None not in decimal_values and values[2] > 0 and values[3] > 0
    require(candidate['raw_f32'] == decimal_values and candidate['valid_geometry'] is valid
            and candidate['score'] == decimal_values[-1], 'Values disagree with raw float32')
    if not valid:
        require(candidate['box_xyxy_native'] is None and candidate['landmarks_xy_native'] is None,
                'Invalid geometry produced a native box')
        return None
    x, y, w, h = map(Fraction, values[:4])
    require(F32_SCORE_THRESHOLD <= values[-1] <= 1, 'Unexpected candidate confidence')
    x0, y0 = PANE[:2]
    box = [x + x0, y + y0, x + x0 + w, y + y0 + h]
    landmarks = [[values[i] + x0, values[i + 1] + y0] for i in range(4, 14, 2)]
    require(candidate['box_xyxy_native'] == list(map(float, box))
            and candidate['landmarks_xy_native'] == landmarks,
            'Candidate native geometry or score differs from float32 source')
    return box


def check_candidate_row(reference, raw):
    frame, pane_sha, manual_box, mouth = reference
    require(all(raw[key] == frame[key] for key in FRAME_FIELDS)
            and raw['source_image_sha256'] == frame['image']['sha256']
            and raw['native_bgr_sha256'] == frame['native_bgr_sha256']
            and raw['detector_input_bgr_sha256'] == pane_sha
            and raw['pane_xyxy'] == PANE, 'Detector frame bytes, identity or pane differ')
    candidates = [candidate_geometry(candidate) for candidate in raw['detections']]
    count = raw['detection_count']
    status = raw['status']
    require(count is None or (type(count) is int and count >= 0), 'Invalid detection count')
    overlap = None
    box = None
    selected_index = None
    if status == 'detector_error':
        require((count is None and not candidates) or (count == 1 and candidates == [None]),
                'Detector error disagrees with returned geometry')
        require(type(raw['error_type']) is str and bool(raw['error_type'])
                and type(raw['error_message']) is str and bool(raw['error_message']), 'Missing detector error detail')
        classification = status
    else:
        require(type(count) is int and count == len(candidates)
                and type(raw['engine_return_status']) is int, 'Returned candidate count or status differs')
        expected_status = 'no_detection' if count == 0 else 'single_face' if count == 1 else 'multiple_detections'
        require(status == expected_status, 'Producer status differs from raw candidate count')
        classification = expected_status
        if count == 1:
            require(candidates[0] is not None, 'A single invalid candidate cannot be selected')
            selected_index = 0
            box = list(map(float, candidates[0]))
            overlap = iou(candidates[0], manual_box)
            classification = 'qualified_overlap' if overlap >= THRESHOLD else 'low_overlap'
    require(raw['selected_index'] == selected_index and raw['selected_box_xyxy_native'] == box,
            'Detector made a different selection than the registered rule')
    return dict({key: frame[key] for key in FRAME_FIELDS}, mouth_visibility=mouth,
                manual_box_xyxy=manual_box, classification=classification, detection_count=count,
                selected_box_xyxy_native=box, iou_exact=str(overlap) if overlap is not None else None,
                iou=float(overlap) if overlap is not None else None,
                engine_return_status=raw['engine_return_status'], engine_error=raw.get('error_message'),
                detector_input_bgr_sha256=pane_sha, source_image_sha256=frame['image']['sha256'])


def summarize(rows):
    counts = Counter(row['classification'] for row in rows)
    mouths = Counter(row['mouth_visibility'] for row in rows)
    overlaps = [Fraction(row['iou_exact']) for row in rows if row['iou_exact'] is not None]
    minimum = min(overlaps) if overlaps else None
    middle = median(overlaps) if overlaps else None
    return dict(registered_frames=len(rows), counts={key: counts[key] for key in CLASSES},
                mouth_visibility_counts={key: mouths[key] for key in VISIBILITIES},
                singleton_iou_rows=len(overlaps), min_iou=float(minimum) if minimum is not None else None,
                min_iou_exact=str(minimum) if minimum is not None else None,
                median_iou=float(middle) if middle is not None else None,
                median_iou_exact=str(middle) if middle is not None else None)


def engine_provenance(registration, detector):
    require(detector['status'] == 'completed_native_YuNet_diagnostic' and detector['worker_returncode'] == 0
            and detector['worker_reaped'] is True and detector['job_assigned_before_handshake'] is True
            and detector['inputs'] == registration['inputs'] and detector['partition'] == 'train'
            and detector['native_dimensions'] == DIMENSIONS and detector['pane_xyxy'] == PANE
            and detector['native_video_decodes'] == 0
            and all(detector[key] == value for key, value in registration['scope_limits'].items()),
            'Detector run completion, input binding or scope differs')
    producer = ROOT / 'analysis/interpretability/f007_yunet_native_diagnostic.py'
    require(file_sha(producer) == detector['producer_sha256'], 'Detector producer differs')
    settings = detector['detector']
    registered = registration['detector']
    require(all(settings[key] == value for key, value in registered.items())
            and settings['model'] == registration['inputs']['face_model'] and settings['config'] == ''
            and settings['backend_name'] == 'DNN_BACKEND_OPENCV' and settings['target_name'] == 'DNN_TARGET_CPU'
            and settings['actual_input_size'] == [360, 240] and len(settings['raw_f32_fields']) == 15,
            'Detector model, settings or raw layout differs')
    run = detector['runtime']
    # Probe only package identity and build information. Do not create or call a detector.
    import cv2

    cv2_binary = ROOT / '.venv/Lib/site-packages/cv2/cv2.pyd'
    require(Path(cv2.__file__).resolve().parent == cv2_binary.parent
            and cv2.__version__ == run['opencv_version']
            and sha(cv2.getBuildInformation().encode()) == run['cv2_build_info_sha256']
            and file_sha(cv2_binary) == run['opencv_binary_sha256']
            and run['opencv_threads'] == 1 and run['opencl'] is False
            and registered['target_id'] in run['available_opencv_dnn_targets'], 'Local CPU engine provenance differs')
    base = Path(sys._base_executable).resolve()
    require(base == Path(run['python_executable']).resolve() and file_sha(base) == detector['base_python_sha256'],
            'Worker Python executable differs')
    job = detector['windows_job']
    require(0 < run['elapsed_seconds'] <= detector['cooperative_seconds'] < detector['hard_seconds']
            <= registered['hard_seconds'] and job['maximum_active_processes'] == 1 and job['kill_on_close'] is True
            and 0 < job['peak_process_commit_bytes'] <= job['peak_job_commit_bytes']
            <= job['configured_process_commit_limit_bytes'] == 512 * 1024**2,
            'Worker deadline or committed memory limit differs')
    recorded_summary = detector['summary']
    attempts, completions = (recorded_summary[key] for key in ('detector_attempts', 'detector_completed_calls'))
    counts = Counter(row['status'] for row in detector['rows'])
    require(recorded_summary['denominator'] == recorded_summary['native_png_frames_read'] == 16
            and recorded_summary['detector_creations'] == 1 and recorded_summary['retries'] == 0
            and 0 <= completions <= attempts <= registered['max_calls']
            and completions >= 16 - counts['detector_error']
            and recorded_summary['status_counts'] == {key: counts[key] for key in
                ('single_face', 'no_detection', 'multiple_detections', 'detector_error')}
            and recorded_summary['per_frame_single_face_geometry_gate_all_passed'] is (counts['single_face'] == 16),
            'Detector counts or gate summary differs')
    return dict(producer_sha256=detector['producer_sha256'], opencv_version=run['opencv_version'],
                opencv_binary_sha256=run['opencv_binary_sha256'], cv2_build_info_sha256=run['cv2_build_info_sha256'],
                base_python_sha256=detector['base_python_sha256'], backend=settings['backend_name'],
                target=settings['target_name'], opencv_threads=run['opencv_threads'], opencl=run['opencl'],
                detector_model=settings['model'], input_size=settings['actual_input_size'],
                score_threshold=settings['score_threshold'], nms_threshold=settings['nms_threshold'],
                top_k=settings['top_k'], detector_attempts=attempts, detector_completed_calls=completions,
                detector_creations=recorded_summary['detector_creations'], retries=recorded_summary['retries'],
                elapsed_seconds=run['elapsed_seconds'], cooperative_seconds=detector['cooperative_seconds'],
                hard_seconds=detector['hard_seconds'], windows_job=job)


def build():
    registration_raw = (ARTIFACT / 'registration_R1.json').read_bytes()
    require(sha(registration_raw) == REGISTRATION_SHA, 'Frozen diagnostic registration differs')
    registration = strict_json(registration_raw)
    require(registration['sample_id'] == SAMPLE_ID and registration['case_id'] == CASE_ID
            and registration['partition'] == 'train' and registration['native_dimensions'] == DIMENSIONS
            and registration['pane_xyxy'] == PANE and registration['track_time_base'] == '1/1198800'
            and registration['readback']['denominator'] == 16
            and Fraction(registration['readback']['overlap_threshold']) == THRESHOLD
            and set(registration['readback']['statuses']) == set(CLASSES), 'Diagnostic registration schema differs')
    references = source_references(registration)
    detector_raw = (ARTIFACT / 'detector_R1.json').read_bytes()
    require(sha(detector_raw) == DETECTOR_SHA, 'Sealed detector receipt differs')
    detector = strict_json(detector_raw)
    require(detector['sample_id'] == SAMPLE_ID and detector['case_id'] == CASE_ID
            and detector['registration_sha256'] == REGISTRATION_SHA and len(detector['rows']) == len(references),
            'Detector receipt has a different case or denominator')
    rows = [check_candidate_row(reference, observation)
            for reference, observation in zip(references, detector['rows'])]
    engine = engine_provenance(registration, detector)
    return dict(schema_version='f007_yunet_native_diagnostic_readback.v1', sample_id=SAMPLE_ID,
                case_id=CASE_ID, registration_sha256=REGISTRATION_SHA, detector_sha256=sha(detector_raw),
                native_dimensions=DIMENSIONS, pane_xyxy=PANE, track_time_base=registration['track_time_base'],
                overlap_threshold_exact=str(THRESHOLD), inputs=registration['inputs'], engine=engine, rows=rows,
                summary=summarize(rows), scope=dict(**registration['scope_limits'],
                    native_png_bgr_hashes_reverified=16, pane_input_bgr_hashes_reverified=16,
                    detector_calls_during_readback=0, candidate_count_used_to_select_singletons_only=True,
                    raw_boxes_clipped_before_iou=False, original_avi_decoded_during_readback=False,
                    comparison='Fixed sixteen frames, current offline detector and manual face boxes only. '
                               'IoU is measured only for uniquely detected faces and uses exact stored FP32 '
                               'coordinates. Manual mouth visibility remains a separate observation.',
                    production_difference='prepare.py requires a supplied manually confirmed target ROI, a '
                                          'single face in every selected frame, and a common stable square '
                                          'crop clipped to that ROI, then letterboxed and resized. This '
                                          'diagnostic uses an exact left camera slice from reviewed native '
                                          'PNGs and does not prepare RGB or bind a trained visual model.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare with the sealed audit without writing')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    output = ARTIFACT / 'audit_R1.json'
    if args.check:
        require(output.read_bytes() == raw, 'Independent readback differs')
    else:
        with output.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
