"""Read back frozen F021 native-frame YuNet evidence without detector calls."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys

from .verify_f007_yunet_native_diagnostic import (
    CLASSES, DETECTOR_SHA as F007_DETECTOR_SHA, DIMENSIONS, FRAME_FIELDS, MODEL_SHA, PANE, PREPARE_SHA,
    REGISTRATION_SHA as F007_REGISTRATION_SHA, ROOT, THRESHOLD, check_candidate_row, engine_provenance, file_sha,
    manual_geometry, native_pixels, pinned, require, sha, strict_json, summarize,
)


ARTIFACT = ROOT / 'artifacts/interpretability/F021_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
NATIVE = ROOT / 'artifacts/interpretability/F021_NATIVE_FACE_READBACK_20261109R1'
F007 = ROOT / 'artifacts/interpretability/F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
MANIFEST_SHA = 'ae4c764a089eb50788bacd8b2a95438c91ad6d29a18df6d93bccc2756d8fc641'
REGISTRATION_SHA = '7aef767e9b3ae3426686e42b6773a56c305bb480abe3ff3c3190808515cf8360'
DETECTOR_SHA = 'a388b4da71ce7b92e637e3ee51a678ba3a73cd8740f10aa667fccf968f7e3f62'
REFERENCE_AUDIT_SHA = '3e5b1febbde4bc03daf5ea4ba130853a5a47d14479962abb0ada1b8857dc1d5a'
EXACT_HELPERS_SHA = 'ae1af4f3d6ccf99d596faff68f0a028091ddaaec18e6d38d7b95a90264ef89d6'
SAMPLE_ID = 'Ses03F_impro02_F021'
CASE_ID = 'fold0:train:Ses03F_impro02_F021:sad'
TIME_BASE = '1/14985'


def native_member(manifest, relative):
    path = NATIVE / relative
    pin = dict(manifest['files'][relative], path=path.relative_to(ROOT).as_posix())
    return pinned(pin, path)


def source_references(registration):
    pins = registration['inputs']
    sources = {
        'review_manifest': NATIVE / 'manifest_R1.json',
        'review_registration': NATIVE / 'native/native_registration_R1.json',
        'roi_review': NATIVE / 'face_review_R1.json',
        'native_receipt': NATIVE / 'native/native_receipt_R1.json',
        'face_model': ROOT / 'weights/face_detection_yunet_2023mar.onnx',
        'prepare_source': ROOT / 'src/avemotion/prepare.py',
        'reference_registration': F007 / 'registration_R1.json',
        'reference_audit': F007 / 'audit_R1.json',
        'reference_detector': F007 / 'detector_R1.json',
    }
    require(set(pins) == set(sources), 'Unexpected F021 input binding')
    raw = {key: pinned(pins[key], path) for key, path in sources.items()}
    for key, expected in [('review_manifest', MANIFEST_SHA), ('face_model', MODEL_SHA),
                          ('prepare_source', PREPARE_SHA), ('reference_registration', F007_REGISTRATION_SHA),
                          ('reference_audit', REFERENCE_AUDIT_SHA), ('reference_detector', F007_DETECTOR_SHA)]:
        require(sha(raw[key]) == expected, f'Sealed source differs: {key}')
    reference_reg = strict_json(raw['reference_registration'])
    require(registration['detector'] == reference_reg['detector']
            and registration['readback'] == reference_reg['readback'],
            'F021 and F007 comparison rules differ')
    manifest = strict_json(raw['review_manifest'])
    for key in ('review_registration', 'roi_review', 'native_receipt'):
        require(native_member(manifest, sources[key].relative_to(NATIVE).as_posix()) == raw[key],
                f'Native manifest member differs: {key}')
    old, consensus, native = (strict_json(raw[key]) for key in ('review_registration', 'roi_review', 'native_receipt'))
    protocol_raw = native_member(manifest, 'review_protocol_R1.json')
    protocol = strict_json(protocol_raw)
    for source in (old, consensus, native, protocol):
        require(source['case_id'] == CASE_ID and source['sample_id'] == SAMPLE_ID, 'Source case differs')
    require(native['registration_sha256'] == pins['review_registration']['sha256']
            and consensus['native_receipt_sha256'] == pins['native_receipt']['sha256']
            and consensus['review_protocol_sha256'] == sha(protocol_raw)
            and native['source_avi'] == old['source_avi'] and native['native_geometry'] == DIMENSIONS
            and native['track_time_base'] == consensus['track_time_base'] == old['track_time_base'] == TIME_BASE
            and old['left_pane_xyxy'] == native['left_pane_xyxy'] == protocol['target_camera_pane_xyxy'] == PANE
            and native['source_frames_resized_or_interpolated'] is False and native['native_frames_materialized'] == 16,
            'F021 native registration, receipt and manual protocol differ')
    require(Fraction(protocol['min_intersection_over_union']) == Fraction(3, 5), 'Manual IoU threshold differs')
    readers = []
    for name in ('A', 'B'):
        reader_raw = native_member(manifest, f'reader_{name}_R1.json')
        reader = strict_json(reader_raw)
        require(reader['reader'] == name and sha(reader_raw) == consensus[f'reader_{name}_sha256']
                and reader['native_receipt_sha256'] == pins['native_receipt']['sha256'], 'Manual reader pin differs')
        readers.append(reader['rows'])

    video_pin = old['prior_F021_video_receipt']
    video = strict_json(pinned(video_pin))
    require(manifest['external_pins'][video_pin['path']] == video_pin['sha256'] == native['prior_F021_video_receipt_sha256']
            == protocol['source_video_receipt_sha256'] and video['case_id'] == CASE_ID
            and video['source_avi_sha256'] == old['source_avi']['sha256']
            and video['video']['track_time_base'] == TIME_BASE and video['camera_identity_verified'] is True
            and video['target_camera_side'] == 'left'
            and video['reference_time_half_open'] == protocol['source_window_half_open_s'] == old['source_model_window'],
            'F021 prior replay source or clock differs')
    start, stop = map(Fraction, video['reference_time_half_open'])
    video_frames = video['video']['frames']
    cohorts = (registration['rows'], old['frames'], native['frames'], consensus['rows'], *readers)
    require(all(len(rows) == 16 for rows in cohorts), 'Expected sixteen F021 frames and reader rows')
    references = []
    for slot, (row, original, captured, manual, first, second) in enumerate(zip(*cohorts, strict=True)):
        midpoint = start + Fraction(2 * slot + 1, 32) * (stop - start)
        nearest = min(video_frames, key=lambda value: (
            abs(Fraction(value['source_time_rational_seconds']) - midpoint), value['display_ordinal']))
        require(row['slot'] == original['slot'] == slot
                and row['display_ordinal'] == protocol['display_ordinals'][slot] == nearest['display_ordinal']
                and all(row[key] == captured[key] == manual[key] for key in FRAME_FIELDS)
                and all(row[key] == original[key] for key in FRAME_FIELDS if key != 'native_bgr_sha256')
                and captured['native_yuv_sha256'] == original['native_yuv_sha256'] == nearest['source_YUV_sha256']
                and captured['native_decoder_pts'] == original['native_decoder_pts'] == nearest['decoder_original_pts']
                and captured['coded_vop_clock'] == original['coded_vop_clock'] == nearest['coded_VOP_clock']
                and captured['source_time_rational_seconds'] == nearest['source_time_rational_seconds']
                and row['preview_pts_ticks'] == nearest['preview_pts_ticks']
                == (Fraction(nearest['source_time_rational_seconds']) - start) / Fraction(TIME_BASE)
                and row['preview_duration_ticks'] == nearest['preview_duration_ticks']
                and row['time_s'] == float(row['preview_pts_ticks'] * Fraction(TIME_BASE)),
                'F021 native ordinal, source clock or frame identity differs')
        relative = manual['image']['path']
        require(relative == 'native/' + captured['image']['path'] and
                all(row['image'][key] == captured['image'][key] == manual['image'][key]
                    for key in ('bytes', 'sha256')), 'F021 frame PNG pins differ')
        png = pinned(row['image'], NATIVE / relative)
        require(native_member(manifest, relative) == png, 'F021 native image manifest pin differs')
        pane_hash = native_pixels(png, row['native_bgr_sha256'])
        require(manual['readers'] == {'A': first, 'B': second}, 'F021 stored readers differ from pinned readers')
        box, mouth = manual_geometry(first, second, dict(manual, reader_A=first, reader_B=second))
        references.append((row, pane_hash, box, mouth))
    return references, strict_json(raw['reference_detector'])


def match_engine(registration, detector, reference):
    producer = ROOT / 'analysis/interpretability/f021_yunet_native_diagnostic.py'
    require(detector['schema_version'] == 'f021_yunet_native_diagnostic_detector_receipt.v1'
            and detector['producer_sha256'] == file_sha(producer)
            and detector['shared_detector_source_sha256'] == reference['producer_sha256']
            and detector['reference_detector_receipt_sha256'] == F007_DETECTOR_SHA,
            'F021 wrapper or shared F007 detector source differs')
    require(detector['detector'] == reference['detector'], 'F021 detector configuration differs from F007')
    fields = ('opencv_version', 'numpy_version', 'opencv_binary_sha256', 'cv2_build_info_sha256',
              'opencv_threads', 'opencl', 'use_optimized', 'available_opencv_dnn_targets', 'python_version')
    require(all(detector['runtime'][key] == reference['runtime'][key] for key in fields)
            and detector['base_python_sha256'] == reference['base_python_sha256'],
            'Matched OpenCV CPU execution environment differs')
    # The F007 helper checks local build identity, CPU execution and resources.
    # Its producer-file check is intentionally against the shared kernel source.
    engine = engine_provenance(registration, dict(detector, producer_sha256=reference['producer_sha256']))
    return dict(engine, producer_sha256=detector['producer_sha256'],
                shared_detector_source_sha256=reference['producer_sha256'],
                settings_match_f007=True, runtime_build_matches_f007=True)


def build():
    require(file_sha(Path(__file__).with_name('verify_f007_yunet_native_diagnostic.py')) == EXACT_HELPERS_SHA,
            'Sealed F007 exact geometry helpers differ')
    registration_raw = (ARTIFACT / 'registration_R1.json').read_bytes()
    require(sha(registration_raw) == REGISTRATION_SHA, 'Frozen F021 diagnostic registration differs')
    registration = strict_json(registration_raw)
    require(registration['sample_id'] == SAMPLE_ID and registration['case_id'] == CASE_ID
            and registration['partition'] == 'train' and registration['native_dimensions'] == DIMENSIONS
            and registration['pane_xyxy'] == PANE and registration['track_time_base'] == TIME_BASE
            and registration['readback']['denominator'] == 16
            and Fraction(registration['readback']['overlap_threshold']) == THRESHOLD
            and set(registration['readback']['statuses']) == set(CLASSES), 'F021 diagnostic registration schema differs')
    references, f007_detector = source_references(registration)
    detector_raw = (ARTIFACT / 'detector_R1.json').read_bytes()
    require(sha(detector_raw) == DETECTOR_SHA, 'Sealed F021 detector receipt differs')
    detector = strict_json(detector_raw)
    require(detector['sample_id'] == SAMPLE_ID and detector['case_id'] == CASE_ID
            and detector['registration_sha256'] == REGISTRATION_SHA and len(detector['rows']) == len(references),
            'F021 detector receipt has a different case or denominator')
    rows = [check_candidate_row(reference, observation)
            for reference, observation in zip(references, detector['rows'], strict=True)]
    engine = match_engine(registration, detector, f007_detector)
    return dict(schema_version='f021_yunet_native_diagnostic_readback.v1', sample_id=SAMPLE_ID,
                case_id=CASE_ID, registration_sha256=REGISTRATION_SHA, detector_sha256=sha(detector_raw),
                native_dimensions=DIMENSIONS, pane_xyxy=PANE, track_time_base=TIME_BASE,
                overlap_threshold_exact=str(THRESHOLD), inputs=registration['inputs'], engine=engine, rows=rows,
                summary=summarize(rows), scope=dict(**registration['scope_limits'],
                    native_png_bgr_hashes_reverified=16, pane_input_bgr_hashes_reverified=16,
                    detector_calls_during_readback=0, candidate_count_used_to_select_singletons_only=True,
                    raw_boxes_clipped_before_iou=False, original_avi_decoded_during_readback=False,
                    comparison='Fixed sixteen F021 frames, offline detector and manual face boxes only. '
                               'IoU is measured only for uniquely detected faces using the exact stored FP32 '
                               'coordinates. Manual mouth visibility remains a separate observation.',
                    production_difference='prepare.py requires a supplied manually confirmed target ROI, a '
                                          'single face in every selected frame and a common stable square '
                                          'crop clipped to that ROI, then letterboxed and resized. This '
                                          'diagnostic uses a left camera slice of reviewed native PNGs and '
                                          'does not prepare RGB or bind a trained visual model.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare with the sealed audit without writing')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    path = ARTIFACT / 'audit_R1.json'
    if args.check:
        require(path.read_bytes() == raw, 'F021 independent readback differs')
    else:
        with path.open('xb') as out:
            out.write(raw)
    print(json.dumps(result['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
