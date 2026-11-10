"""Bind the seven frozen excluded-train audio crops and direction views."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import struct
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BINDING_SHA = 'fbbdf9ecbc37ddb3782d4f43578a11d15e3512bbbbcaa580e6b3c1d86060efc8'
DIRECTIONS_SHA = '7afc7ea0116a8b60066c910202a3f53e26a7735ce013ff6079a5e876d0d5fdbe'
EXPECTED_SUMMARY = dict(cases=7, assessed_pairs=28, assessed_failures=9, diagnostic_pairs=14,
                        unstable_directions=4, unstable_cases=4)
PAIR_ROLES = {'0.0001': 'diagnostic_only', '0.00003': 'assessment', '0.00001': 'assessment'}
BIN_COUNT = 80


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def read(path, expected=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_relative_to(ROOT) and 0 < path.stat().st_size <= 4 * 1024**2, f'Unexpected input: {path}')
    data = path.read_bytes()
    require((expected is None or digest(data) == expected) and (size is None or len(data) == size),
            f'Input bytes differ: {path.name}')
    return data


def audio_scope(row, slot):
    source = row['audio']
    require(source['href'] == f'media/{slot:02}.wav', 'Frozen WAV route differs')
    raw = read(HERE / source['href'], source['sha256'], source['bytes'])
    count, rate = source['sample_count'], source['sample_rate']
    require(rate == 16000 and type(count) is int and 0 < count <= 48000 and source['duration_s'] == count / rate
            and source['source_last_sample_exclusive'] - source['source_first_sample'] == count,
            'Frozen PCM extent differs')
    with wave.open(BytesIO(raw), 'rb') as handle:
        require((handle.getnchannels(), handle.getsampwidth(), handle.getframerate(), handle.getnframes(), handle.getcomptype())
                == (1, 2, rate, count, 'NONE'), 'Expected exact original mono PCM16 WAV')
        pcm = handle.readframes(count)
    require(len(pcm) == count * 2 and digest(pcm) == source['pcm_sha256'], 'Original PCM body differs')
    values = struct.unpack(f'<{count}h', pcm)
    supports = []
    require(len(source['waveform_bins']) == BIN_COUNT, 'Waveform bin count differs')
    for i, row in enumerate(source['waveform_bins']):
        begin, end = (i * count) // BIN_COUNT, ((i + 1) * count) // BIN_COUNT
        block = values[begin:end]
        require(row == dict(first_sample=begin, last_sample_exclusive=end, min_pcm=min(block), max_pcm=max(block)),
                'Displayed waveform envelope differs from original PCM')
        supports.append(dict(start_sample=begin, end_sample=end))
    return supports


def validate(binding, directions):
    require(binding['summary'] == EXPECTED_SUMMARY and len(binding['rows']) == len(directions['rows']) == 7,
            'Frozen exclusion count differs')
    require(binding['model_calls'] == directions['model_calls'] == 0 and binding['validation_tensor_reads']
            == directions['validation_tensor_reads'] == 0 and binding['visual_model_bound'] is False,
            'Evidence scope differs')
    probes = {row['case_id']: row for row in directions['rows']}
    require(len(probes) == len({row['case_id'] for row in binding['rows']}) == 7, 'Frozen case IDs differ')
    for slot, row in enumerate(binding['rows'], start=1):
        probe = probes[row['case_id']]
        require(all(row[key] == probe[key] for key in ('sample_id', 'target_class', 'status', 'failure_reasons'))
                and probe['partition'] == 'train' and row['status'] == 'excluded_quality_gate'
                and row['controls_executed'] is row['physical_lip_synchrony_verified'] is False,
                'Frozen exclusion identity differs')
        source = row['audio']
        supports = audio_scope(row, slot)
        require(probe['bins'] == supports and probe['valid_samples'] == source['sample_count']
                and probe['sample_rate'] == source['sample_rate']
                and probe['source_samples'] == [source['source_first_sample'], source['source_last_sample_exclusive']],
                'Directional bins and original PCM have different support')
        quality = row['quality_report']
        read(HERE / quality['href'], quality['sha256'])
        pairs = {(item['direction'], item['step']): item for item in row['pairs']}
        require(len(row['pairs']) == len(pairs) == 6 and set(pairs) == {(d, h) for d in (0, 1) for h in PAIR_ROLES}
                and all(item['role'] == PAIR_ROLES[step] for (_, step), item in pairs.items()), 'Frozen step roles differ')
        require([item['direction'] for item in row['directions']] == [0, 1]
                and [item['direction'] for item in probe['directions']] == [0, 1], 'Direction coverage differs')
        for item, proof in zip(row['directions'], probe['directions'], strict=True):
            require(all(item[key] == proof[key] for key in ('direction', 'fd_difference', 'limit', 'stable'))
                    and proof['nominal_rms'] == [1.] * BIN_COUNT, 'Saved direction RMS or stability differs')
            require([step['step'] for step in proof['assessed_steps']] == ['0.00003', '0.00001'],
                    'Displayed rounding traces must be the two assessment steps')
            for step in proof['assessed_steps']:
                original = pairs[item['direction'], step['step']]
                values = step['effective_deviation_rms']
                require(all(step[key] == original[key] for key in ('fd', 'dot', 'residual', 'error', 'limit', 'agreement', 'resolved'))
                        and len(values) == BIN_COUNT and all(math.isfinite(value) and value >= 0 for value in values),
                        'Saved assessment or rounding envelope differs')


def build():
    binding = json.loads(read(HERE / 'binding_R1.json', BINDING_SHA))
    directions = json.loads(read(HERE / 'directions_R1.json', DIRECTIONS_SHA))
    validate(binding, directions)
    template = read(HERE / 'view.html').decode('utf-8')
    script = read(HERE / 'view.js').decode('utf-8')
    require(template.count('@@DATA@@') == template.count('@@SCRIPT@@') == 1, 'View anchors differ')
    data = json.dumps(dict(binding=binding, directions=directions, binding_sha256=BINDING_SHA,
                           directions_sha256=DIRECTIONS_SHA), ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).replace('<', '\\u003c')
    page = template.replace('@@DATA@@', data).replace('@@SCRIPT@@', script).encode('utf-8')
    return page, dict(index_html_sha256=digest(page), binding_sha256=BINDING_SHA,
                      directions_sha256=DIRECTIONS_SHA, bytes=len(page))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Rebuild in memory without changing the page')
    args = parser.parse_args()
    page, receipt = build()
    target = HERE / 'index.html'
    if args.check:
        require(target.read_bytes() == page, 'Saved view differs from deterministic build')
    else:
        target.write_bytes(page)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
