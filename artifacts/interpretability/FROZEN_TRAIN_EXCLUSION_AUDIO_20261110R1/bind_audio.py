"""Bind the seven frozen numerical exclusions to their exact original audio crops."""

from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = HERE.parent
WORK = 'FROZEN-A000-TRAIN-NUMERIC-EXCLUSION-AUDIO-001'
ENTRY = ('FROZEN_EVIDENCE_ENTRY_20261109R1', 'manifest_R1.json',
         '35ef879adbfa6126c111262e001e89014675ac9cd0f7cdfeb39418361327d9af', 'evidence_R1.json')
NUMERIC = ('FROZEN_AUDIO_NUMERIC_AUDIT_20261109R1', 'manifest_R1.json',
           '9309ff54bae38d0a68c0d3274112ea1ff2a1f3c50adfaa7279bc0dc857871b35', 'numeric_R1.json')
LOCALITY = ('ENDPOINT_COHORT_LOCALITY_001_20261105', 'manifest_R2.json',
            '82d1d31e25c5d8807fa2405e5fb87ace752fa7094726a34a97e4db64b98ea73d', 'input_binding_aliases_R2.json')
SOURCE_DIR = ARTIFACTS / LOCALITY[0] / 'source_audio_R1'
TARGETS = ('ang', 'hap', 'neu', 'sad')
STEPS = {'0.0001': 'diagnostic_only', '0.00003': 'assessment', '0.00001': 'assessment'}
PARENT = 'IEMO4_A000_b0dda52caf23_f0_s2026'
PARENT_SHA = '6ccbcdbab94da1ffc51623805c6e5e7638a35774fdfcc4a546dbf348d6ddcd07'
SAMPLE_RATE = 16000
BINS = 80


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pin(path, digest=None, size=None):
    path = Path(path)
    target = path.resolve(strict=True)
    require(target == path and target.is_relative_to(ARTIFACTS) and target.is_file(), f'Unexpected research source {path}')
    observed_size = path.stat().st_size
    require(0 < observed_size <= 2 * 1024**2 and (size is None or observed_size == size), f'Source size differs: {path.name}')
    raw = path.read_bytes()
    observed = sha(raw)
    require(len(raw) == observed_size and (digest is None or digest == observed), f'Source identity differs: {path.name}')
    return raw, dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=observed)


def sealed(spec):
    folder, manifest, digest, member = spec
    parent = ARTIFACTS / folder
    raw, manifest_pin = read_pin(parent / manifest, digest)
    member_pin = json.loads(raw)['files'][member]
    raw, member_pin = read_pin(parent / member, member_pin['sha256'], member_pin['bytes'])
    return json.loads(raw), dict(manifest=manifest_pin, member=member_pin)


def bound_case(row, alias, numeric):
    identity = (row['case_id'], row['sample_id'], row['partition'], row['target_class'])
    require(identity == tuple(numeric[key] for key in ('case_id', 'sample_id', 'partition', 'target_class')) ==
            tuple(alias[key] for key in ('case_id', 'sample_id', 'partition', 'fixed_target_class')) and row['partition'] == 'train' and
            row['status'] == numeric['status'] == 'excluded_quality_gate' and row['model']['status'] == 'excluded' and
            row['logit'] is row['probability'] is None, 'Excluded case identity differs across evidence')
    index = TARGETS.index(row['target_class'])
    manifest = numeric['proof']['case_manifest']
    path = ROOT / manifest['path']
    raw, manifest_pin = read_pin(path, manifest['sha256'])
    files = json.loads(raw)['files']
    proof = dict(case_manifest=manifest_pin)
    documents = []
    for role, name in [('case_report', 'case_report.json'), ('input_binding', 'parent_input_binding.json'),
                       ('quality_report', 'quality/report.json')]:
        expected = files[name]
        raw, proof[role] = read_pin(path.parent / name, expected['sha256'], expected['bytes'])
        documents.append(json.loads(raw))
    case, inputs, quality = documents
    quality_source = numeric['proof']['quality_report']
    require(proof['quality_report']['sha256'] == quality_source['sha256'] == row['numeric']['link']['sha256'] and
            proof['quality_report']['path'] == quality_source['path'], 'Numerical report locator differs')
    require(tuple(case[key] for key in ('case_id', 'sample_id', 'partition', 'target_class')) == identity and
            case['target_index'] == quality['target_index'] == alias['fixed_target_index'] == index and
            case['actual_trained_parent_bound'] is True and case['endpoint_status'] == 'excluded_quality_gate' and
            case['controls_executed'] is False and case['effects'] is None and case['sample_rate'] == SAMPLE_RATE and
            case['actual_model_forwards'] == 14 and case['actual_input_backward_calls'] == 1, 'Frozen model evidence scope differs')
    require(case['source_audio_sha256'] == inputs['identities']['source_audio_sha256'] == alias['source_audio_sha256'] and
            inputs['identities']['prepared_sha256'] == alias['prepared_file_sha256'] and
            case['normalized_input_sha256'] == alias['model_normalized_input_sha256'] and
            case['valid_samples'] == alias['valid_samples'], 'Frozen audio and prepared metadata differ')
    parent = inputs['parent_binding']
    require(parent == case['parent_binding'] and parent['run_id'] == PARENT and parent['checkpoint_sha256'] == PARENT_SHA and
            parent['classes'] == list(TARGETS) and parent['synthetic'] is False, 'A000 identity differs')
    require(quality['case_id'] == case['case_id'] and quality['target_class'] == case['target_class'] and
            quality['sample_id'] == case['sample_id'] and quality['ranking_eligible'] is False, 'Quality case identity differs')
    return proof, inputs['prepared_metadata'], quality['numerical_results']


def audio_crop(alias, metadata, number):
    path = Path(alias['source_audio_path'])
    require(path == SOURCE_DIR / (alias['sample_id'] + '.wav'), 'Expected the pinned standalone utterance WAV')
    raw, proof = read_pin(path, alias['source_audio_sha256'], metadata['source_audio_bytes'])
    with wave.open(io.BytesIO(raw), 'rb') as stream:
        params = (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes())
        require(params == (1, 2, SAMPLE_RATE, metadata['source_frames']) and
                stream.getcomptype() == 'NONE', 'Expected original 16 kHz mono 16-bit PCM')
        start, end = metadata['first_source_sample'], metadata['last_source_sample_exclusive']
        require(0 <= start < end <= params[3] and 1600 <= end - start <= 48000 and
                end - start == alias['valid_samples'] and metadata['source_audio_sha256'] == proof['sha256'] and
                metadata['source_channels'] == 1 and metadata['source_rate'] == SAMPLE_RATE and
                Fraction(metadata['crop_duration_s']) == Fraction(end - start, SAMPLE_RATE), 'Frozen PCM crop bounds differ')
        stream.setpos(start)
        pcm = stream.readframes(end - start)
    count = end - start
    samples = struct.unpack(f'<{count}h', pcm)
    # Every signed 16-bit PCM fraction here is exactly representable in FP32.
    prepared = struct.pack(f'<{count}f', *(value / 32768 for value in samples))
    require(sha(prepared) == alias['audio_array_sha256'], 'Original PCM crop differs from the saved prepared array')
    target = io.BytesIO()
    with wave.open(target, 'wb') as stream:
        stream.setparams((1, 2, SAMPLE_RATE, count, 'NONE', 'not compressed'))
        stream.writeframes(pcm)
    output = target.getvalue()
    with wave.open(io.BytesIO(output), 'rb') as stream:
        require(stream.getnframes() == count and stream.readframes(count) == pcm, 'Published audio bytes differ from the crop')
    bins = []
    for index in range(BINS):
        lo, hi = index * count // BINS, (index + 1) * count // BINS
        values = samples[lo:hi]
        bins.append(dict(first_sample=lo, last_sample_exclusive=hi, min_pcm=min(values), max_pcm=max(values)))
    data = dict(href=f'media/{number:02d}.wav', sha256=sha(output), bytes=len(output), pcm_sha256=sha(pcm),
                source_first_sample=start, source_last_sample_exclusive=end, sample_rate=SAMPLE_RATE, sample_count=count,
                duration_s=count / SAMPLE_RATE, waveform_bins=bins, prepared_pcm_fp32_sha256=sha(prepared))
    return data, output, proof


def numeric_rows(raw, sealed_row):
    checks = []
    for item in raw['pairs']:
        index, step, role = (item[key] for key in ('direction_index', 'h_decimal', 'role'))
        fd = item['finite_difference_FP64']
        dot = item['effective_gradient_dot']
        residual, error, limit = (item[key] for key in ('residual_FD_minus_effective_dot', 'absolute_error', 'absolute_error_limit'))
        agreement, resolved = (item[key] for key in ('numerical_agreement', 'resolved_above_declared_floor'))
        require(index in (0, 1) and STEPS[step] == role and item['padding_direction_zero'] is True and
                fd == (item['target_plus_logit'] - item['target_minus_logit']) / (2 * float(step)) and
                residual == fd - dot and error == abs(residual) and (error <= limit) is agreement and resolved is True,
                'Saved directional evidence does not close')
        checks.append(dict(direction=index, step=step, role=role, fd=fd, dot=dot, residual=residual, error=error,
                           limit=limit, agreement=agreement, resolved=resolved))
    require([(item['direction'], item['step']) for item in checks] == [(i, h) for i in (0, 1) for h in STEPS],
            'Expected two declared directions and three saved steps per case')
    assessment = [{key: value for key, value in item.items() if key != 'role'} for item in checks if item['role'] == 'assessment']
    directions = [dict(direction=item['direction_index'], fd_difference=item['FD_difference'],
                       limit=item['stability_limit'], stable=item['stable']) for item in raw['directions']]
    require(assessment == sealed_row['pairs'] and directions == sealed_row['directions'] and
            not all(item['agreement'] for item in assessment) and raw['admission_status'] == 'excluded_quality_gate' and
            raw['diagnostic_step_affects_acceptance'] is raw['ranking_eligible'] is False, 'Frozen gate result differs')
    return checks, directions


def build():
    entry, entry_pins = sealed(ENTRY)
    numeric, numeric_pins = sealed(NUMERIC)
    aliases, locality_pins = sealed(LOCALITY)
    require(entry['validation_execution_authorized'] is numeric['validation_execution_authorized'] is False and
            aliases['raw_WAVs_private_local_only'] is True, 'Frozen split or local media scope differs')
    ids = [row['case_id'] for row in entry['rows']]
    require(len(ids) == len(set(ids)) == 32 and ids == [row['case_id'] for row in numeric['rows']], 'Frozen roster changed')
    excluded = [row for row in entry['rows'] if row['status'] == 'excluded_quality_gate']
    require(len(excluded) == 7 and all(row['partition'] == 'train' for row in excluded), 'Expected exactly seven frozen train exclusions')
    numeric_by_id = {row['case_id']: row for row in numeric['rows'] if row['status'] == 'excluded_quality_gate'}
    alias_by_id = {row['case_id']: row for row in aliases['cases'] if row['partition'] == 'train'}
    rows, outputs = [], {}
    for number, row in enumerate(excluded, 1):
        key = row['case_id']
        alias, dossier = alias_by_id[key], numeric_by_id[key]
        proof, metadata, raw = bound_case(row, alias, dossier)
        audio, clip, proof['source_wav'] = audio_crop(alias, metadata, number)
        checks, directions = numeric_rows(raw, dossier)
        require(row['numeric']['failure_reasons'] == dossier['failure_reasons'], 'Case failure reasons differ')
        rows.append(dict(case_id=key, sample_id=row['sample_id'], target_class=row['target_class'], status=row['status'],
                         failure_reasons=dossier['failure_reasons'], audio=audio, pairs=checks, directions=directions,
                         quality_report=dict(href='../' + proof['quality_report']['path'].split('artifacts/interpretability/', 1)[1],
                                             sha256=proof['quality_report']['sha256']), proof=proof,
                         controls_executed=False, physical_lip_synchrony_verified=False))
        outputs[audio['href']] = clip
    assessed = [pair for row in rows for pair in row['pairs'] if pair['role'] == 'assessment']
    summary = dict(cases=len(rows), assessed_pairs=len(assessed), assessed_failures=sum(not pair['agreement'] for pair in assessed),
                   diagnostic_pairs=sum(pair['role'] == 'diagnostic_only' for row in rows for pair in row['pairs']),
                   unstable_directions=sum(not direction['stable'] for row in rows for direction in row['directions']),
                   unstable_cases=sum(any(not direction['stable'] for direction in row['directions']) for row in rows))
    require(list(summary.values()) == [7, 28, 9, 14, 4, 4], 'Frozen assessment counts differ')
    return dict(schema_version=1, work_package=WORK, rows=rows, summary=summary,
                source_pins=dict(entry=entry_pins, numeric=numeric_pins, audio_locality=locality_pins),
                model_calls=0, validation_tensor_reads=0, visual_model_bound=False, local_private_audio=True), outputs


def main():
    data, files = build()
    files['binding_R1.json'] = encode(data)
    check = sys.argv[1:] == ['--check']
    require(check or not sys.argv[1:], 'Use --check or no argument.')
    if not check:
        require(not any((HERE / name).exists() for name in files), 'Existing sealed file would be overwritten')
        (HERE / 'media').mkdir(exist_ok=True)
    for name, raw in files.items():
        path = HERE / name
        if check:
            require(path.read_bytes() == raw, f'Saved audio binding differs: {name}')
        else:
            with path.open('xb') as stream:
                stream.write(raw)
    print(json.dumps(dict(sha256=sha(files['binding_R1.json']), summary=data['summary'])))


if __name__ == '__main__':
    main()
