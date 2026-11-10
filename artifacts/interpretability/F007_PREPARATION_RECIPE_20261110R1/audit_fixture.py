"""Exercise the new recipe gate using sealed fixture metadata and transient NPZs."""

import ast
import hashlib
import json
from math import ceil
from pathlib import Path
import sys
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from analysis.interpretability.visual_v0_preparation_recipe import (
    AUDIT_ID, DECODER, DECODER_SHA, FRAME_COUNT, FPS, HEIGHT, PREPARE_SOURCE, PREPARE_SOURCE_SHA256, WIDTH,
    audit_f007_inspection, audit_f007_prepared_npz, pinned, require,
)
from analysis.interpretability.visual_v0_prepared_npz import inspect_visual_prepared_npz
from src.avemotion.prepare import stable_square_box


PRIOR = HERE.parent / 'F007_PREPARED_RGB_IDENTITY_20261109R1'
MANIFEST_SHA = '3be46947f43920dac2b780d3ff34c68e01241098922b410dac3504913884e636'
PRODUCER = 'integration/check_real_source_fixture_R1.py'
FIXTURE = 'integration/real_source_fixture_R2.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source_pin(file, raw):
    return dict(path=file.relative_to(ROOT).as_posix(), sha256=sha(raw), bytes=len(raw))


def recover_fixture():
    raw = pinned(PRIOR / 'manifest_R1.json', MANIFEST_SHA)
    manifest = json.loads(raw)
    pins = {'prior_manifest': source_pin(PRIOR / 'manifest_R1.json', raw)}
    documents = []
    for name in (PRODUCER, FIXTURE):
        member = manifest['files'][name]
        raw = pinned(PRIOR / name, member['sha256'])
        require(len(raw) == member['bytes'], 'Sealed fixture metadata size differs')
        pins[name] = source_pin(PRIOR / name, raw)
        documents.append(raw)
    producer, receipt = ast.parse(documents[0]), json.loads(documents[1])
    fixture_data, = (node for node in producer.body if isinstance(node, ast.FunctionDef) and node.name == 'fixture_data')
    boxes, = (node.value for node in ast.walk(fixture_data) if isinstance(node, ast.keyword) and node.arg == 'face_boxes_xyxy')
    require(ast.unparse(boxes.func) == 'np.asarray' and len(boxes.args) == 1 and
            len(boxes.keywords) == 1 and boxes.keywords[0].arg == 'dtype' and ast.literal_eval(boxes.keywords[0].value) == '<f4',
            'Archived box fixture is no longer a literal FP32 array')
    face_boxes = np.asarray(ast.literal_eval(boxes.args[0]), dtype='<f4').tolist()
    frames = receipt['positive']['crosswalk']['frames']
    indices = [row['prepared_frame_index'] for row in frames]
    metadata = receipt['fixture_metadata']
    times = np.asarray([index / FPS - metadata['video_source_start_s'] for index in indices], dtype='<f4').tolist()
    prepared_sha = receipt['fixture_exact_npz']['sha256']
    require(prepared_sha == receipt['positive']['crosswalk']['prepared_npz_sha256'] ==
            receipt['positive']['full_replay_mapping']['prepared_npz_sha256'] and receipt['decoder_receipt_sha256'] == DECODER_SHA and
            receipt['prepared_npz_is_manufactured_fixture'] is True and receipt['positive']['authenticated'] is True and
            receipt['original_parent_or_preparation_claim'] is False and indices == [1410, 1439, 1469] and
            [row['recovered_display_ordinal'] for row in frames] == indices and all(row['valid'] for row in frames),
            'Archived RGB fixture and schedule scope differs')
    inspection = dict(metadata=metadata, observed_file_sha256=prepared_sha, frame_count=len(indices),
                      frame_indices=indices, frame_times_s=times, frame_mask=[True] * len(indices),
                      face_boxes_xyxy=face_boxes, crop_box_xyxy=receipt['fixture_crop_xyxy'])
    return inspection, pins


def production_crop(boxes, roi):
    ax0, ay0, ax1, ay1 = map(int, stable_square_box(boxes, WIDTH, HEIGHT))
    rx0, ry0, rx1, ry1 = roi
    return [max(ax0, int(rx0 * WIDTH)), max(ay0, int(ry0 * HEIGHT)),
            min(ax1, ceil(rx1 * WIDTH)), min(ay1, ceil(ry1 * HEIGHT))]


def test_archived_fixture(inspection):
    result = audit_f007_inspection(inspection)
    computed = production_crop(inspection['face_boxes_xyxy'], inspection['metadata']['target_roi_normalized'])
    require(result['frame_schedule']['status'] == 'matched_nominal_schedule' and result['crop']['status'] == 'incompatible' and
            result['recipe_gate_passed'] is False and computed != inspection['crop_box_xyxy'],
            'Pixel origin success must not bypass a proven incompatible crop')
    return dict(case='sealed_real_native_RGB_with_manufactured_crop', prior_exact_RGB_origin_passed=True,
                current_prepared_payload_read=False, old_derived_provenance_reconstructed=True,
                stable_crop_from_saved_box_midpoints_xyxy=computed, audit=result)


def write_npz(path, inspection, boxes, crop, indices):
    metadata = inspection['metadata']
    count = len(indices)
    times = np.asarray([index / FPS - metadata['video_source_start_s'] for index in indices], dtype='<f4')
    with path.open('xb') as stream:
        np.savez_compressed(stream, audio=np.zeros(48000, dtype='<f4'), sample_rate=np.int32(16000),
                           frames=np.zeros((count, 224, 224, 3), dtype=np.uint8), frame_mask=np.ones(count, dtype=bool),
                           frame_times_s=times, frame_indices=np.asarray(indices, dtype='<i8'),
                           face_boxes_xyxy=np.asarray(boxes, dtype='<f4'), crop_box_xyxy=np.asarray(crop, dtype='<i4'),
                           metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    raw = path.read_bytes()
    return dict(expected_prepared_sha256=sha(raw), expected_prepared_bytes=len(raw), expected_preparation=metadata,
                expected_num_frames=count)


def test_ephemeral_archives(inspection):
    indices = inspection['frame_indices']
    boxes = [[196.25, 169.25, 263.25, 249.25] for _ in indices]
    roi = inspection['metadata']['target_roi_normalized']
    crop = production_crop(boxes, roi)
    with tempfile.TemporaryDirectory(prefix='f007_recipe_only_') as temporary:
        fixed = Path(temporary) / 'forced_recipe.npz'
        valid = write_npz(fixed, inspection, boxes, crop, indices)
        approved = audit_f007_prepared_npz(fixed, **valid)
        require(approved['recipe_gate_passed'] and approved['crop']['status'] == 'forced' and
                approved['prepared_RGB_matches_registered_native_frames'] is False and approved['trained_visual_parent_bound'] is False,
                'Forced recipe may permit later pixel binding only')
        altered = Path(temporary) / 'changed_index_and_time.npz'
        wrong_indices = [indices[0], indices[1] + 1, indices[2]]
        wrong = write_npz(altered, inspection, boxes, crop, wrong_indices)
        prior = inspect_visual_prepared_npz(altered, expected_sha256=wrong['expected_prepared_sha256'],
            expected_bytes=wrong['expected_prepared_bytes'], sample_id=inspection['metadata']['sample_id'],
            expected_preparation=wrong['expected_preparation'], expected_num_frames=wrong['expected_num_frames'])
        require(prior['header_and_small_provenance_verified'] is True and prior['frame_indices'] == wrong_indices,
                'Negative archive must be internally consistent under the previous inspection')
        rejected = audit_f007_prepared_npz(altered, **wrong)
        require(rejected['crop']['status'] == 'forced' and rejected['frame_schedule']['status'] == 'mismatch_nominal_schedule' and
                rejected['recipe_gate_passed'] is False, 'Changed nominal index and self-consistent time were accepted')
        try:
            audit_f007_prepared_npz(altered, verify_pixels=True, **wrong)
        except ValueError as error:
            require(str(error) == 'Resolve crop recipe and nominal frame schedule before pixel binding',
                    'Negative fixture did not fail at the new predecode gate')
        else:
            raise AssertionError('Recipe rejection must precede pixel binding')
    return dict(fixture_scope='synthetic frames and boxes, no native image decode', forced_geometry=approved,
                wrong_schedule=rejected, former_header_and_provenance_passed=True,
                negative_rejected_before_pixel_binding=True)


def build():
    inspection, inputs = recover_fixture()
    for role, file, sha256 in [('sealed_prepare_source', PREPARE_SOURCE, PREPARE_SOURCE_SHA256),
                               ('F007_decoder_receipt', DECODER, DECODER_SHA)]:
        inputs[role] = source_pin(file, pinned(file, sha256))
    require((WIDTH, HEIGHT, FPS, FRAME_COUNT) == (720, 480, 29.97, 9446), 'F007 source geometry differs')
    archived = test_archived_fixture(inspection)
    transient = test_ephemeral_archives(inspection)
    return dict(schema_version=1, work_package=AUDIT_ID, inputs=inputs, archived_RGB_fixture=archived,
                transient_archives=transient, all_checks_passed=True, native_decodes=0, model_calls=0,
                real_production_preparation_bound=False, training_parent_bound=False, physical_lip_synchrony_verified=False)


def main():
    result = build()
    raw = (json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + '\n').encode()
    output = HERE / 'fixture_recipe_R1.json'
    if sys.argv[1:] == ['--check']:
        require(output.read_bytes() == raw, 'Saved fixture recipe readback differs')
    elif not sys.argv[1:]:
        with output.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    crop = result['archived_RGB_fixture']['audit']['crop']
    print(json.dumps(dict(sha256=sha(raw), archived_crop_status=crop['status'],
                          coordinate_bounds=crop['coordinate_bounds_xyxy'], all_checks_passed=True)))


if __name__ == '__main__':
    main()
