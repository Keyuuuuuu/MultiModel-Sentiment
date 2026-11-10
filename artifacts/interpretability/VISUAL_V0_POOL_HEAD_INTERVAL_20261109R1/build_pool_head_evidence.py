"""Bind an exact pooled-sequence reference to the prior CPU head capture."""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy
import struct
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HEAD = HERE.parent / 'VISUAL_V0_HEAD_INTERVAL_20261109R1'
HEAD_MANIFEST_SHA = '48f3f197d81ebee32f65044a370603639b10354d627ef985056c768631cd5bb3'
OUTPUT = HERE / 'pool_head_readback_R1.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_member(manifest, name):
    descriptor = manifest['files'][name]
    raw = (HEAD / name).read_bytes()
    assert len(raw) == descriptor['bytes'] and sha(raw) == descriptor['sha256'], name
    return raw


def exact(value):
    return Fraction(int(value['numerator']), int(value['denominator']))


def rational(value):
    return dict(numerator=str(value.numerator), denominator=str(value.denominator))


def decode_decimal(raw):
    return [Decimal.from_float(value) for (value,) in struct.iter_unpack('<f', raw)]


def decimal(ratio):
    return Decimal(ratio['numerator']) / Decimal(ratio['denominator'])


def independent_ideal(sequence, mask, parameters, eps):
    """Use a direct coordinate evaluation without the production rational code."""
    frames = [decode_decimal(sequence[index * 3072:(index + 1) * 3072])
              for index, valid in enumerate(mask) if valid]
    weights, gamma, beta, bias = (decode_decimal(parameters[key]) for key in ('weight', 'gamma', 'beta', 'bias'))
    pooled = [sum(values) / len(frames) for values in zip(*frames)]
    mean = sum(pooled) / len(pooled)
    variance = sum((value - mean) ** 2 for value in pooled) / len(pooled)
    divisor = (variance + Decimal.from_float(eps)).sqrt()
    normalized = [(value - mean) / divisor * gain + shift for value, gain, shift in zip(pooled, gamma, beta)]
    return [bias[index] + sum(value * weight for value, weight in zip(normalized, weights[index * 768:(index + 1) * 768]))
            for index in range(4)]


def contrasts(conditions, ideals):
    result = {}
    for left, right in (('original', 'target'), ('joint_control', 'target')):
        a, b = (conditions[name]['certificate']['class_rows'][1] for name in (left, right))
        low = exact(a['ideal_logit_lower']) - exact(b['ideal_logit_upper'])
        high = exact(a['ideal_logit_upper']) - exact(b['ideal_logit_lower'])
        actual = exact(a['actual_logit']) - exact(b['actual_logit'])
        error = max(abs(actual - low), abs(actual - high))
        with localcontext() as context:
            context.prec = 160
            independent = ideals[left][1] - ideals[right][1]
            assert decimal(rational(low)) <= independent <= decimal(rational(high))
        result[f'{left}_minus_{right}'] = dict(actual=rational(actual), ideal_lower=rational(low), ideal_upper=rational(high),
            absolute_error_upper=rational(error), ideal_sign='positive' if low > 0 else 'negative' if high < 0 else 'unresolved')
    return result


def build():
    sys.path.insert(0, str(ROOT))
    from analysis.interpretability.visual_v0_dyadic_directional import round_fraction_to_word, round_units_to_word, word_to_units
    from analysis.interpretability.visual_v0_pool_head_interval import certify_visual_v0_pool_head_interval

    manifest_raw = (HEAD / 'manifest_R1.json').read_bytes()
    assert sha(manifest_raw) == HEAD_MANIFEST_SHA
    manifest = json.loads(manifest_raw)
    old_core = 'analysis/interpretability/visual_v0_head_interval.py'
    assert sha((ROOT / old_core).read_bytes()) == manifest['external_pins'][old_core]
    old_source = HEAD / 'run_head_scope.py'
    read_member(manifest, old_source.name)
    previous_raw = read_member(manifest, 'head_capture_R2.json')
    previous = json.loads(previous_raw)
    assert previous['head_calls'] == 3 and previous['full_model_forwards'] == 0
    assert previous['fixture'] == 'synthetic-B16-T2-six-001' and previous['fixed_class_index'] == 1
    prior = runpy.run_path(str(old_source))
    params = {key: bytes.fromhex(value) for key, value in previous['parameter_hex'].items()}
    conditions = {}
    ideals = {}
    for name, manifest_pin, arrays in prior['sources']():
        capture = previous['conditions'][name]
        assert capture['trace_manifest_sha256'] == manifest_pin and capture['trace_sequence_sha256'] == sha(arrays['sequence'])
        assert capture['saved_trace_logits_match'] and capture['logits_hex'] == arrays['logits'].hex()
        observed_pool = bytes.fromhex(capture['pooled_hex'])
        assert arrays['mask'] == b'\x01\x01'
        words = struct.unpack('<1536I', arrays['sequence'])
        expected = []
        for a, b in zip(words[:768], words[768:]):
            summed = round_units_to_word(word_to_units(a) + word_to_units(b))
            expected.append(round_fraction_to_word(word_to_units(summed), 2 << 149))
        assert struct.pack('<768I', *expected) == observed_pool, f'Observed FP32 pool words differ for {name}'
        certificate = certify_visual_v0_pool_head_interval(sequence_raw=arrays['sequence'], mask_raw=arrays['mask'],
            pooled_raw=observed_pool, logits_raw=arrays['logits'], eps=previous['epsilon'],
            **{key + '_raw': value for key, value in params.items()})
        assert certificate['head_only'] == capture['interval'], 'Prior conditional head result differs'
        with localcontext() as context:
            context.prec = 160
            ideals[name] = independent_ideal(arrays['sequence'], arrays['mask'], params, previous['epsilon'])
            for ideal, actual, row in zip(ideals[name], decode_decimal(arrays['logits']), certificate['class_rows']):
                assert decimal(row['ideal_logit_lower']) <= ideal <= decimal(row['ideal_logit_upper'])
                assert abs(actual - ideal) <= decimal(row['absolute_error_upper'])
        conditions[name] = dict(trace_manifest_sha256=manifest_pin, sequence_sha256=sha(arrays['sequence']),
            mask_sha256=sha(arrays['mask']), observed_pool_sha256=sha(observed_pool), observed_logits_sha256=sha(arrays['logits']),
            software_two_frame_pool_words_matching=768, certificate=certificate)
    assert 'torch' not in sys.modules
    return dict(schema_version=1, status='saved_sequence_conditional_pool_and_head_interval_readback_passed',
        fixture=previous['fixture'], fixture_synthetic=True, fixed_class='hap', fixed_class_index=1,
        head_capture_sha256=sha(previous_raw), head_manifest_sha256=HEAD_MANIFEST_SHA,
        checkpoint_sha256=previous['checkpoint_sha256'], core_sha256=sha((ROOT / 'analysis/interpretability/visual_v0_pool_head_interval.py').read_bytes()),
        conditions=conditions, contrasts=contrasts(conditions, ideals),
        independent_decimal_output_intervals=12, independent_decimal_precision=160, software_pool_words_reproduced=2304,
        upstream_CLIP_error_bounded=False, trained_visual_parent_bound=False, model_calls=0, checkpoint_weight_reads=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    raw = (json.dumps(build(), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode()
    if args.check:
        assert OUTPUT.read_bytes() == raw
        print('Pool and head intervals reproduced from sealed sequence and capture bytes')
    else:
        with OUTPUT.open('xb') as stream:
            stream.write(raw)
        print(OUTPUT)
