"""Read back the F037 endpoint-only check without re-reading media samples."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / 'FROZEN_VAL_REMAINING_MEDIA_20261109R1'
MANIFEST_SHA = 'ad22fc05546bc0d8181f883bf8e5b851332e081d9ce7df79a2e866e2e82b8b15'
REGISTRATION_SHA = 'b47aaed598c6ca8c7cdf2fa34615cb088f650e8d26d813708c7f827482de5e73'
CASE = 'fold0:val:Ses02F_impro07_F037:hap'
SCIPY = ROOT / '.venv/Lib/site-packages/scipy/signal/_signaltools.py'
OUTPUT = HERE / 'independent_readback_R1.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    assert expected is None or sha(raw) == expected, path.name
    return json.loads(raw), sha(raw)


def source_support(reference, halo, search):
    """Derive the actual FIR footprint for the entire registered search."""
    rate = 16000
    up, down, input_rate = 320, 441, 22050
    assert up * input_rate == down * rate
    assert all((point * input_rate).denominator == (point * rate).denominator == 1 for point in halo)
    count = (reference[1] - reference[0]) * rate
    assert count == 26239 and count.denominator == 1
    half_len = 10 * max(up, down)
    pre_pad = down - half_len % down
    pre_remove = (half_len + pre_pad) // down
    assert pre_remove * down - pre_pad == half_len
    source_raw = SCIPY.read_bytes()
    source = source_raw.decode('utf-8')
    for formula in ('half_len = 10 * max_rate', 'n_pre_pad = (down - half_len % down)',
                    'n_pre_remove = (half_len + n_pre_pad) // down'):
        assert formula in source

    center = round(reference[0] * rate) - int(halo[0] * rate)
    first, last_exclusive = center + search[0], center + search[1] + int(count)
    length = halo[1] - halo[0]
    output_frames = int(length * rate)
    assert 0 <= first < last_exclusive <= output_frames
    native_first = math.ceil(Fraction(first * down - half_len, up))
    native_end = math.floor(Fraction((last_exclusive - 1) * down + half_len, up)) + 1
    native_frames = int(length * input_rate)
    assert 0 < native_first < native_end < native_frames
    base = int(halo[0] * input_rate)
    return dict(scipy_signaltools_sha256=sha(source_raw), fir_half_length_upsampled=half_len,
                input_frames=native_frames, output_frames=output_frames, resampled_search_union=[first, last_exclusive],
                native_support_within_halo=[native_first, native_end], native_absolute_support=[base + native_first, base + native_end],
                native_right_margin_frames=native_frames - native_end, requires_boundary_padding=False)


def qualify(pairs, threshold):
    expected = {f'{role}{ch}_utterance' for role in ('avi', 'dialogue') for ch in range(2)}
    expected |= {f'avi{a}_dialogue{d}' for a in range(2) for d in range(2)}
    assert set(pairs) == expected
    eligible = {}
    for name, pair in pairs.items():
        peak = pair['signed_peak_correlation']
        secondary = pair['secondary_peak_correlation']
        lag = pair['best_lag_samples']
        second_lag = pair.get('secondary_best_lag_samples')
        gap = peak - secondary if peak is not None and secondary is not None else None
        if gap is not None:
            assert math.isclose(gap, pair['peak_minus_secondary'], rel_tol=0, abs_tol=1e-14)
            assert abs(lag - second_lag) > threshold['secondary_exclusion_samples']
            assert all(threshold['search'][0] <= value <= threshold['search'][1] for value in (lag, second_lag))
        eligible[name] = bool(pair['all_lag_positions_resolved'] and gap is not None
                              and peak >= threshold['correlation'] and gap >= threshold['minimum_peak_gap']
                              and abs(lag) <= threshold['max_lag'])
        assert eligible[name] == pair['thresholds_pass']

    candidates = {role: [ch for ch in range(2) if eligible[f'{role}{ch}_utterance']]
                  for role in ('avi', 'dialogue')}
    selected, accepted, lag_delta = None, False, None
    if len(candidates['avi']) == len(candidates['dialogue']) == 1:
        a, d = candidates['avi'][0], candidates['dialogue'][0]
        selected = dict(avi=a, dialogue=d)
        lag_delta = abs(pairs[f'avi{a}_utterance']['best_lag_samples'] - pairs[f'dialogue{d}_utterance']['best_lag_samples'])
        accepted = eligible[f'avi{a}_dialogue{d}'] and lag_delta <= threshold['maximum_pair_lag_difference']
    return selected, accepted, lag_delta, eligible


def build():
    manifest, _ = read(PREVIOUS / 'manifest_R1.json', MANIFEST_SHA)
    files = manifest['files']
    original, original_sha = read(PREVIOUS / 'audio_clock_R1.json', files['audio_clock_R1.json']['sha256'])
    diagnosis, diagnosis_sha = read(PREVIOUS / 'F037_tail_diagnosis_R1.json', files['F037_tail_diagnosis_R1.json']['sha256'])
    original_plan, _ = read(PREVIOUS / 'audio_clock_registration_R1.json', files['audio_clock_registration_R1.json']['sha256'])
    registration, _ = read(HERE / 'registration_R1.json', REGISTRATION_SHA)
    assert registration['threshold'] == original_plan['threshold'] and registration['resample'] == original_plan['resample']
    assert registration['permitted_attempts'] == 1 and registration['other_case_rechecks'] == 0
    old, = (row for row in original['results'] if row['case_id'] == CASE)
    assert not old['local_source_audio_clock_agreement'] and old['status'] == 'source_clock_measurement_failed'
    assert diagnosis['source_clock_receipt']['sha256'] == original_sha and diagnosis['original_failure_retained']
    result, digest = read(HERE / 'result_R1.json')
    assert result['case_id'] == CASE and result['partition'] == 'val' and result['sample_id'] == old['sample_id']
    assert result['original_measurement']['sha256'] == original_sha and result['original_measurement']['status'] == old['status']
    assert result['validation_model_calls'] == result['video_decodes'] == 0 and result['validation_inference_withheld']
    assert not any(result[key] for key in ('physical_offset_applied', 'physical_lip_synchrony_verified', 'trained_visual_parent_bound'))
    reference = list(map(Fraction, result['reference_time_half_open']))
    halo = list(map(Fraction, result['halo_time_half_open']))
    assert reference == list(map(Fraction, old['reference_time_half_open']))
    assert result['crop_half_open_samples'] == old['crop_half_open_samples'] == [0, 26239]
    assert list(map(Fraction, result['original_halo_time_half_open'])) == [202, 205]
    end = min(Fraction(diagnosis['source_header_bounds']['avi']['declared_duration_seconds']),
              Fraction(diagnosis['source_header_bounds']['dialogue']['riff_pcm_duration_seconds']))
    assert halo == [Fraction(202), Fraction(math.floor(2 * end), 2)] == [Fraction(202), Fraction('204.5')]
    threshold = original_plan['threshold']
    support = source_support(reference, halo, threshold['search'])
    assert support['scipy_signaltools_sha256'] == registration['scipy_implementation_sources'][SCIPY.relative_to(ROOT).as_posix()]
    pairs = result['pairs']
    if pairs:
        extracted = result['extraction']
        assert extracted['native_start_frame'] == halo[0] * 22050 and extracted['native_end_frame_exclusive'] == halo[1] * 22050
        assert extracted['selected_payload_bytes'] == 4 * support['input_frames']
        selected, accepted, delta, metrics = qualify(pairs, threshold)
        assert selected == result['selected_channels'] and accepted == result['local_source_audio_clock_agreement']
        assert result['status'] == ('passed_local_source_audio_clock' if accepted else 'inconclusive_or_mismatch_under_frozen_thresholds')
        assert result['direct_pearson_peak_max_error'] <= 1e-10
    else:
        assert result['status'] == 'source_clock_measurement_failed'
        assert result['selected_channels'] is None and not result['local_source_audio_clock_agreement']
        selected, accepted, delta, metrics = None, False, None, {}
    return dict(schema_version=1, case_id=CASE, result_sha256=digest, original_result_sha256=original_sha,
                diagnosis_sha256=diagnosis_sha, registration_sha256=REGISTRATION_SHA, original_measurement_retained=True,
                actual_pair_metrics_read_back=len(metrics), pair_threshold_pass=metrics, selected_channels=selected,
                selected_lag_delta_samples=delta, supplemental_local_clock_agreement=accepted, fir_search_support=support,
                original_frozen_pass_count=7, physical_lip_synchrony_verified=False, trained_visual_parent_bound=False,
                media_samples_read=0, model_calls=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = build()
    raw = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if args.check:
        assert OUTPUT.read_bytes() == raw
    else:
        with OUTPUT.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(dict(readback='passed', actual_pair_metrics=data['actual_pair_metrics_read_back'],
                          supplemental_local_clock_agreement=data['supplemental_local_clock_agreement'])))
