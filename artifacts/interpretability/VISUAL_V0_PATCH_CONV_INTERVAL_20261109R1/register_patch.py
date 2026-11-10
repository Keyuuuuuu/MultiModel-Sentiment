"""Freeze the isolated CLIP B/16 patch-convolution comparison before execution."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SIX = HERE.parent / 'VISUAL_V0_NATIVE_SIX_20261106R1'
CAPTURE = SIX / 'candidate_R1/case'
GENERATOR = SIX / 'generator_R1/case'
PARENT = GENERATOR / 'run/R20261106-c57f20b4'
CHECKPOINT = PARENT / 'synthetic_selection.pt'
CHECKPOINT_SHA = '417adf78eac1bac4951a44054a525fa0b1176540753941e603f0358851820e26'
PIPELINE_SHA = '22a4708e3115d24082a1f862b2978d05576eeca5fa50bf824a3c357735601d01'
ORIGIN_SHA = '37984a9fea5081ac7fc8be47143c50c36eb2da88004f5b02f2c406037c1bbae3'
METADATA_SHA = '75d15d181007395a54b2910d8d31819a93c566693de503a9575137d7b71d3dd2'
OUTPUT = HERE / 'registration_R1.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_pin(path):
    raw = path.read_bytes()
    return raw, dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(raw), bytes=len(raw))


def patch_differences(original, edited):
    assert len(original) == len(edited) == 2 * 3 * 224 * 224 * 4
    changes = set()
    count = 0
    for at in range(0, len(original), 4):
        if original[at:at + 4] == edited[at:at + 4]:
            continue
        index = at // 4
        y, x = divmod(index % (224 * 224), 224)
        changes.add((index // (3 * 224 * 224), y // 16, x // 16))
        count += 1
    return sorted(map(list, changes)), count


def build():
    pipeline_raw, pipeline_pin = file_pin(CAPTURE / 'pipeline_receipt.json')
    origin_raw, origin_pin = file_pin(GENERATOR / 'origin_manifest.json')
    assert pipeline_pin['sha256'] == PIPELINE_SHA and origin_pin['sha256'] == ORIGIN_SHA
    pipeline, origin = json.loads(pipeline_raw), json.loads(origin_raw)
    assert pipeline['checkpoint']['sha256'] == origin['artifact_role_bindings']['checkpoint']['sha256'] == CHECKPOINT_SHA
    assert origin['synthetic_untrained'] and not origin['trained_parent_bound']
    assert CHECKPOINT.stat().st_size == 343298665
    with zipfile.ZipFile(CHECKPOINT) as archive:
        metadata = archive.getinfo('archive/data.pkl')
        weight = archive.getinfo('archive/data/1')
        assert (metadata.file_size, metadata.CRC, weight.file_size, weight.CRC, weight.compress_type) == (
            43428, 0x30896ffa, 2359296, 0xd9a79852, zipfile.ZIP_STORED)
        assert sha(archive.read(metadata)) == METADATA_SHA and archive.read('archive/byteorder') == b'little'
    manifests = {row['trace_id']: row['manifest_sha256'] for row in pipeline['records']}
    conditions, frames = [], {}
    for name, trace_id in (('original', 'c00'), ('target', 'c02'), ('joint_control', 'c05')):
        directory = CAPTURE / f'output/synthetic-B16-T2-six-001/traces/{trace_id}'
        m_raw, m_pin = file_pin(directory / 'manifest.json')
        t_raw, t_pin = file_pin(directory / 'trace.json')
        manifest, trace = json.loads(m_raw), json.loads(t_raw)
        assert m_pin['sha256'] == manifests[trace_id] and t_pin['sha256'] == manifest['files']['trace.json']['sha256']
        assert trace['trace_id'] == trace_id and trace['context']['origin'] == 'synthetic_fixture'
        records = {row['name']: row for row in trace['records']}
        input_info, mask_info = records['input/frames'], records['input/frame_mask']
        assert input_info['shape'] == [1, 2, 3, 224, 224] and input_info['dtype'] == 'torch.float32'
        assert mask_info['shape'] == [1, 2] and mask_info['dtype'] == 'torch.bool'
        f_raw, f_pin = file_pin(directory / input_info['key'])
        mask_raw, mask_pin = file_pin(directory / mask_info['key'])
        assert mask_raw == b'\x01\x01'
        for saved, pin in ((input_info, f_pin), (mask_info, mask_pin)):
            assert saved['sha256'] == pin['sha256'] == manifest['files'][saved['key']]['sha256']
            assert saved['bytes'] == pin['bytes'] == manifest['files'][saved['key']]['bytes']
        conditions.append(dict(name=name, trace_id=trace_id, trace=t_pin, manifest=m_pin, input_frames=f_pin, input_mask=mask_pin))
        frames[trace_id] = f_raw
    expected = {'c00': [], 'c02': [[0, 1, 1]], 'c05': [[1, 11, 12]]}
    for trace_id in ('c02', 'c05'):
        assert patch_differences(frames['c00'], frames[trace_id]) == (expected[trace_id], 768)
    positions = [(1, 1), (7, 7), (11, 12)]
    coordinates = [[frame, channel, y, x] for frame in range(2) for y, x in positions for channel in (0, 255, 511, 767)]
    python = Path(sys.executable)
    base = Path(sys._base_executable)
    executables = [dict(path=str(path), sha256=sha(path.read_bytes())) for path in (python, base)]
    return dict(schema_version=1, work_package='VISUAL-V0-PATCH-CONV-POINT-ERROR-001', synthetic_untrained=True,
        pipeline_receipt=pipeline_pin, origin_manifest=origin_pin,
        checkpoint=dict(path=CHECKPOINT.relative_to(ROOT).as_posix(), bytes=343298665, sha256=CHECKPOINT_SHA,
            weight_member='archive/data/1', weight_key='backbone.vision_model.embeddings.patch_embedding.weight',
            weight_shape=[768, 3, 16, 16], weight_bytes=2359296, weight_crc32='d9a79852',
            data_pickle_member='archive/data.pkl', data_pickle_bytes=43428, data_pickle_sha256=METADATA_SHA,
            byteorder_member='archive/byteorder'), conditions=conditions, coordinates=coordinates,
        expected_changed_patches_by_trace=expected, patch_coordinates='zero-based frame, output channel, patch y, patch x',
        operator=dict(name='torch.nn.functional.conv2d', bias=False, stride=[16, 16], padding=[0, 0], dilation=[1, 1], groups=1,
            input_shape=[2, 3, 224, 224], output_shape=[2, 768, 14, 14]),
        runtime=dict(python_executable=executables[0], python_base_executable=executables[1], device='cpu',
            torch_version='2.10.0+cpu', numpy_version='2.2.6', mkldnn_enabled=False, torch_threads=1, torch_interop_threads=1),
        limits=dict(minimum_available_physical_bytes=1024**3, minimum_system_commit_headroom_bytes=1024**3,
            maximum_worker_seconds=45, hard_seconds=55), permitted_attempts=1, maximum_operator_calls=3,
        full_model_forward_calls=0, backward_calls=0, trained_visual_parent_bound=False)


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
    print(sha(raw))
