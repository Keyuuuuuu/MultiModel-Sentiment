"""Independently check the stored intervals by direct high-precision evaluation."""

from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import struct


HERE = Path(__file__).resolve().parent


def decode(hex_words):
    return [Decimal.from_float(value) for (value,) in struct.iter_unpack('<f', bytes.fromhex(hex_words))]


def decimal(ratio):
    return Decimal(ratio['numerator']) / Decimal(ratio['denominator'])


def main():
    raw = (HERE / 'head_capture_R2.json').read_bytes()
    source = json.loads(raw)
    params = {name: decode(words) for name, words in source['parameter_hex'].items()}
    ideals = {}
    errors = []
    with localcontext() as context:
        context.prec = 160
        epsilon = Decimal.from_float(source['epsilon'])
        for name, result in source['conditions'].items():
            pooled = decode(result['pooled_hex'])
            observed = decode(result['logits_hex'])
            mean = sum(pooled) / len(pooled)
            variance = sum((value - mean) ** 2 for value in pooled) / len(pooled)
            divisor = (variance + epsilon).sqrt()
            normalized = [(value - mean) / divisor * gamma + beta
                          for value, gamma, beta in zip(pooled, params['gamma'], params['beta'])]
            outputs = []
            for label, row in enumerate(result['interval']['class_rows']):
                first = label * len(pooled)
                weights = params['weight'][first:first + len(pooled)]
                ideal = params['bias'][label] + sum(value * weight for value, weight in zip(normalized, weights))
                lower, upper = (decimal(row[key]) for key in ('ideal_logit_lower', 'ideal_logit_upper'))
                error = abs(observed[label] - ideal)
                assert lower < ideal < upper and decimal(row['actual_logit']) == observed[label]
                assert error <= decimal(row['absolute_error_upper'])
                errors.append(error)
                outputs.append(ideal)
            ideals[name] = outputs
        for left, right in (('original', 'target'), ('joint_control', 'target')):
            bound = source['contrasts'][f'{left}_minus_{right}']
            ideal = ideals[left][1] - ideals[right][1]
            assert decimal(bound['ideal_lower']) < ideal < decimal(bound['ideal_upper']) < 0
        receipt = dict(status='independent_direct_decimal_readback_passed', decimal_precision=160,
            input_sha256=hashlib.sha256(raw).hexdigest(), output_intervals=len(errors), strictly_negative_contrasts=2,
            max_observed_absolute_error_decimal=str(max(errors)), model_calls=0)
    output = (json.dumps(receipt, indent=2) + '\n').encode()
    path = HERE / 'decimal_readback_R2.json'
    if path.exists():
        assert path.read_bytes() == output
    else:
        with path.open('xb') as stream:
            stream.write(output)
    print('Direct Decimal evaluation independently falls inside all 12 recorded intervals')


if __name__ == '__main__':
    main()
