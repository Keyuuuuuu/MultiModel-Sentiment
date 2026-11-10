"""Read-only registered two-utterance source clock diagnostic."""
from fractions import Fraction
from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import re
import sys
import time

from analysis.interpretability.f002_av_stream_audit import audit_avi_headers
from analysis.interpretability.f002_source_audio_clock import Budget, extract_pcm_window, lag_curve, read_wave_window, stat

ROOT = Path.cwd()
CACHE_PARENT = ROOT / 'control_web/.local/iemocap_crop_capacity_probe_20261104R1'
CACHE = CACHE_PARENT / 'source_cache'
QUEUE_PATH = ROOT / 'artifacts/interpretability/ENDPOINT_COHORT_PROTOCOL_001_20261105/source_bound_queue_R1.json'
TEXT_ROOT = ROOT / 'control_web/.local/iemocap_text_format_audit_20261104R1/texts/IEMOCAP_full_release/Session2/dialog'
AUDIO_ROOT = ROOT / 'artifacts/interpretability/ENDPOINT_COHORT_LOCALITY_001_20261105/source_audio_R1'
PLAN = json.load(sys.stdin)

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def fraction_text(value):
    return str(value.numerator) + '/' + str(value.denominator)

def identity(path, pin, cap):
    before = stat(path)
    assert 0 < before['bytes'] <= cap and sha(path) == pin and stat(path) == before
    return dict(path=str(path), sha256=pin, **before)

def validate_metadata():
    assert sha(QUEUE_PATH) == PLAN['frozen_queue_sha256']
    cache_manifest = CACHE_PARENT / 'source_cache_manifest.json'
    assert sha(cache_manifest) == PLAN['source_cache_manifest_sha256']
    queue = json.loads(QUEUE_PATH.read_bytes())['cases']
    case_ids = {case['sample_id'] for case in PLAN['cases']}
    available = {r['sample_id'] for r in queue if (CACHE / (r['sample_id'].rsplit('_', 1)[0] + '.avi')).is_file()}
    assert available == case_ids and len(queue) == 32
    by_id = {r['sample_id']: r for r in queue}
    for case in PLAN['cases']:
        sample = case['sample_id']
        row = by_id[sample]
        assert row['partition'] == 'val'
        assert case['crop'] == [row['source_crop_first_sample'], row['source_crop_end_sample_exclusive']]
        assert row['source_audio_sha256'] == case['utterance_sha256']
        assert Path(row['source_audio_path']) == AUDIO_ROOT / (sample + '.wav')
        for folder in ('EmoEvaluation', 'transcriptions'):
            path = TEXT_ROOT / folder / (case['dialogue'] + '.txt')
            matching = [line for line in path.read_text(encoding='utf-8-sig').splitlines() if sample in line]
            assert len(matching) == 1
            bounds = re.search(r'\[\s*(\d+\.\d+)\s*[-,]\s*(\d+\.\d+)\s*\]', matching[0])
            assert bounds and [Fraction(s) for s in bounds.groups()] == [Fraction(s) for s in case['annotation']]
    return by_id

def run():
    import numpy as np
    import scipy
    from scipy.signal import resample_poly

    assert (np.__version__, scipy.__version__) == ('2.2.6', '1.15.3')
    started = time.monotonic()
    results = []
    rows = validate_metadata()
    for case in PLAN['cases']:
        sample, dialogue = case['sample_id'], case['dialogue']
        row = rows[sample]
        avi = CACHE / (dialogue + '.avi')
        wav = CACHE / (dialogue + '.wav')
        utterance = AUDIO_ROOT / (sample + '.wav')
        identities = {
            'avi': identity(avi, case['avi_sha256'], 42000000),
            'dialogue': identity(wav, case['dialogue_sha256'], 15000000),
            'utterance': identity(utterance, case['utterance_sha256'], 160000),
        }
        audio_header = audit_avi_headers(avi)
        assert audio_header['stat_unchanged']
        stream = audio_header['streams'][1]
        layout = stream['stream_format']
        assert stream['type'] == 'auds' and stream['start'] == 0 and (stream['scale'], stream['rate']) == (4, 88200)
        assert (layout['format_tag'], layout['channels'], layout['samples_per_second'], layout['block_align'], layout['bits_per_sample']) == (1, 2, 22050, 4, 16)
        first, last = case['crop']
        count = last - first
        annotation_start, annotation_end = map(Fraction, case['annotation'])
        source_start = annotation_start + Fraction(first, 16000)
        source_end = annotation_start + Fraction(last, 16000)
        center = round(source_start * 16000)
        half_start = math.floor(2 * source_start) - 1
        half_end = math.ceil(2 * source_end) + 1
        local_center = center - half_start * 8000
        threshold = PLAN['threshold']
        policy = dict(reference_samples=count, maximum_worker_seconds=PLAN['maximum_cpu_seconds'],
            maximum_total_read_bytes=3 * 1024**2, maximum_seek_operations=20000, maximum_extraction_header_bytes=262144,
            maximum_list_depth=4, maximum_chunk_headers=18000, maximum_audio_payload_bytes=512000,
            lag_min_samples=threshold['search'][0], lag_max_samples=threshold['search'][1],
            uniqueness_exclusion_radius_samples=threshold['secondary_exclusion_samples'],
            signed_peak_correlation_minimum=threshold['correlation'],
            absolute_best_lag_maximum_samples=threshold['max_lag'],
            minimum_peak_minus_secondary=threshold['minimum_peak_gap'], output_rate=16000)
        budget = Budget(policy, started)
        avi_raw, extraction = extract_pcm_window(avi, audio_header['movi_payloads'],
            start_frame=half_start * 11025, end_frame=half_end * 11025, budget=budget)
        wav_raw, _ = read_wave_window(wav, half_start * 8000, (half_end-half_start)*8000,
                                      dict(channels=2, rate=16000), budget)
        utterance_raw, utterance_format = read_wave_window(utterance, first, count, dict(channels=1, rate=16000), budget)
        avi_native = np.frombuffer(avi_raw, dtype='<i2').reshape(-1, 2).astype(np.float64)
        avi_aligned = resample_poly(avi_native, 320, 441, axis=0, window=('kaiser', 5.0), padtype='constant', cval=0)
        wav_aligned = np.frombuffer(wav_raw, dtype='<i2').reshape(-1, 2).astype(np.float64)
        utterance_ref = np.frombuffer(utterance_raw, dtype='<i2').astype(np.float64)
        assert avi_aligned.shape == wav_aligned.shape
        pairs = {}
        direct_error = 0.0

        def compare(name, candidate, reference):
            nonlocal direct_error
            metric, _, _ = lag_curve(candidate, reference, local_center, policy)
            for lag_key, score_key in (('best_lag_samples','signed_peak_correlation'),
                                       ('secondary_best_lag_samples','secondary_peak_correlation')):
                lag = metric.get(lag_key)
                if lag is None:
                    continue
                candidate_segment = candidate[local_center+lag:local_center+lag+count]
                a = candidate_segment - candidate_segment.mean()
                b = reference - reference.mean()
                direct = float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b)))
                error = abs(direct - metric[score_key])
                assert error <= 1e-10
                direct_error = max(direct_error, error)
            pairs[name] = metric

        for channel in range(2):
            compare(f'avi{channel}_utterance', avi_aligned[:,channel], utterance_ref)
            compare(f'dialogue{channel}_utterance', wav_aligned[:,channel], utterance_ref)
            for dialogue_channel in range(2):
                compare(f'avi{channel}_dialogue{dialogue_channel}', avi_aligned[:,channel],
                        wav_aligned[local_center:local_center+count,dialogue_channel])
        avi_pass = [i for i in range(2) if pairs[f'avi{i}_utterance']['thresholds_pass']]
        dialogue_pass = [i for i in range(2) if pairs[f'dialogue{i}_utterance']['thresholds_pass']]
        selected = None
        passed = False
        if len(avi_pass) == len(dialogue_pass) == 1:
            a, d = avi_pass[0], dialogue_pass[0]
            selected = dict(avi=a, dialogue=d)
            delta = abs(pairs[f'avi{a}_utterance']['best_lag_samples']-pairs[f'dialogue{d}_utterance']['best_lag_samples'])
            expected = case['expected_dialogue_channel']
            passed = (pairs[f'avi{a}_dialogue{d}']['thresholds_pass'] and delta <= threshold['maximum_pair_lag_difference']
                      and (expected is None or d == expected))
        reason = 'passed_local_source_audio_clock' if passed else 'inconclusive_or_mismatch_under_frozen_thresholds'
        explicit_bytes = sum(item['bytes'] for item in identities.values()) + budget.total
        assert explicit_bytes <= PLAN['max_media_bytes_per_case']
        for name, path in (('avi',avi),('dialogue',wav),('utterance',utterance)):
            assert all(identities[name][key] == value for key,value in stat(path).items())
        results.append(dict(sample_id=sample, partition='val', fixed_target=row['fixed_target_class'],
            source_identities=identities, reference_sample_count=count, original_annotation=case['annotation'],
            reference_time_half_open=[fraction_text(source_start),fraction_text(source_end)],
            approximate_reference_seconds=[float(source_start),float(source_end)],
            PCM_utterance_end_minus_annotation_seconds=fraction_text(annotation_start+Fraction(utterance_format['total_frames'],16000)-annotation_end),
            rounded_expected_sample=center, roundoff_samples=fraction_text(Fraction(center)-source_start*16000),
            selected_channels=selected, local_source_audio_clock_agreement=bool(passed), status=reason,
            video_stream_header=audio_header['streams'][0], audio_stream_header=stream,
            extraction=extraction, extraction_explicit_read_bytes=budget.total,
            exact_identity_hash_bytes=sum(item['bytes'] for item in identities.values()),
            direct_pearson_peak_max_error=direct_error, pairs=pairs))
    assert 'torch' not in sys.modules
    return dict(work_package=PLAN['work_package'], results=results, status_counts=Counter(row['status'] for row in results),
                runtime=dict(numpy=np.__version__, scipy=scipy.__version__, elapsed_seconds=time.monotonic()-started),
                validation_model_calls=0, video_decodes=0, original_validation_gate_unchanged=True,
                physical_lip_synchrony_verified=False, ROI_identity_verified=False, trained_visual_parent_bound=False)

if __name__ == '__main__':
    if sys.argv[1:] == ['--metadata']:
        print(json.dumps({'rows': sorted(r for r in validate_metadata() if r in {c['sample_id'] for c in PLAN['cases']}),
                          'payload_reads': 0, 'metadata_admission': True}, sort_keys=True))
    elif sys.argv[1:] == ['--run']:
        print(json.dumps(run(), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit('Choose --metadata or --run')
