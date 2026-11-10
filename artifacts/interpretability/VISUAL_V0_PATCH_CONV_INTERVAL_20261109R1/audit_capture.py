"""Read back isolated B/16 projection outputs and exact dyadic point errors."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from exact_patch import audit_patch_points


REGISTRATION_SHA = '08da7bf73237636ba1b7cd2147ab3bf0feecc4f3b04866bb842bc9f5dd07409c'
OUTPUT = HERE / 'point_readback_R1.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, digest, size=None):
    raw = path.read_bytes()
    assert sha(raw) == digest and (size is None or len(raw) == size), path.name
    return raw


def fraction(value):
    return int(value['coefficient']) * Fraction(2) ** value['power_of_two_exponent']


def independent_dot(frames, weights, coordinate):
    """Direct rational check using the exactly promoted binary32 scalar values."""
    frame, channel, patch_y, patch_x = coordinate
    result = Fraction()
    for rgb in range(3):
        for y in range(16):
            for x in range(16):
                pixel_at = ((frame * 3 + rgb) * 224 + 16 * patch_y + y) * 224 + 16 * patch_x + x
                weight_at = ((channel * 3 + rgb) * 16 + y) * 16 + x
                pixel = Fraction.from_float(struct.unpack_from('<f', frames, 4 * pixel_at)[0])
                weight = Fraction.from_float(struct.unpack_from('<f', weights, 4 * weight_at)[0])
                result += pixel * weight
    return result


def audit_patch_isolation(base, output, changed_patch):
    assert len(base) == len(output) == 2 * 768 * 14 * 14 * 4
    unaffected, changed_words, edited_zeros = 0, 0, 0
    for index, ((old,), (new,)) in enumerate(zip(struct.iter_unpack('<I', base), struct.iter_unpack('<I', output))):
        frame = index // (768 * 14 * 14)
        y, x = divmod(index % (14 * 14), 14)
        if [frame, y, x] == changed_patch:
            assert new & 0x7fffffff == 0, 'Zero input patch produced a nonzero projection'
            edited_zeros += 1
            changed_words += old != new
        else:
            assert old == new, 'An untouched patch changed its observed projection'
            unaffected += 1
    assert unaffected == 300288 and edited_zeros == 768
    return dict(changed_input_patch=changed_patch, untouched_output_words_bit_exact=unaffected,
                edited_patch_zero_output_words=edited_zeros, changed_output_words=changed_words)


def build():
    plan = json.loads(pinned(HERE / 'registration_R1.json', REGISTRATION_SHA))
    capture_raw = (HERE / 'capture_R1.json').read_bytes()
    capture = json.loads(capture_raw)
    assert capture['registration_sha256'] == REGISTRATION_SHA
    assert len(capture['conditions']) == len(plan['conditions']) == 3 and len(plan['coordinates']) == 24
    weight = capture['weight']
    assert weight['path'] == 'patch_weight_R1.bin' and weight['bytes'] == plan['checkpoint']['weight_bytes']
    weights = pinned(HERE / weight['path'], weight['sha256'], weight['bytes'])
    audited, outputs = [], {}
    for row, recorded in zip(plan['conditions'], capture['conditions']):
        name, trace_id = row['name'], row['trace_id']
        assert recorded['name'] == name and recorded['trace_id'] == trace_id
        frame = row['input_frames']
        frames = pinned(ROOT / frame['path'], frame['sha256'], frame['bytes'])
        assert recorded['input_frames_sha256'] == frame['sha256']
        assert recorded['input_mask_sha256'] == row['input_mask']['sha256']
        assert recorded['output_path'] == f'{trace_id}_patch_output_R1.bin'
        output = pinned(HERE / recorded['output_path'], recorded['output_sha256'], recorded['output_bytes'])
        outputs[trace_id] = output
        points = audit_patch_points(frames_raw=frames, weights_raw=weights, outputs_raw=output,
                                    coordinates=plan['coordinates'])
        assert len(points) == len(recorded['observations']) == 24
        for actual, observed in zip(points, recorded['observations']):
            assert actual['coordinate'] == observed['coordinate'] and int(actual['observed_word_hex'], 16) == int(observed['observed_word_hex'], 16)
        for point in (points[0], points[17]):
            assert independent_dot(frames, weights, point['coordinate']) == fraction(point['exact_dot'])
            assert fraction(point['signed_error_observed_minus_ideal']) == fraction(point['observed']) - fraction(point['exact_dot'])
        audited.append(dict(name=name, trace_id=trace_id, points=points))
    maximum = max(fraction(point['absolute_error']) for group in audited for point in group['points'])
    isolation = {trace_id: audit_patch_isolation(outputs['c00'], outputs[trace_id], plan['expected_changed_patches_by_trace'][trace_id][0])
                 for trace_id in ('c02', 'c05')}
    return dict(schema_version=1, registration_sha256=REGISTRATION_SHA, capture_sha256=sha(capture_raw),
                weight_sha256=weight['sha256'], cases=audited, point_count=72, independent_fraction_checks=6,
                largest_observed_absolute_error=dict(numerator=str(maximum.numerator), denominator=str(maximum.denominator),
                    approximate=float(maximum)), patch_isolation=isolation, synthetic_untrained=True,
                model_calls_in_readback=0, complete_clip_forward_error_bound=False,
                trained_visual_parent_bound=False, gradient_certificate=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = build()
    raw = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if args.check:
        assert OUTPUT.read_bytes() == raw
    else:
        with OUTPUT.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(dict(points=result['point_count'], max_abs_error=result['largest_observed_absolute_error']['approximate'],
                          isolation=result['patch_isolation'])))
