"""Read back the F021 media, saved model response, and prior numeric verdict together."""

import argparse
import base64
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import re
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = HERE.parent
REPLAY = ARTIFACTS / 'ENDPOINT_COHORT_FULL_REPLAY_20261108R1'
NUMERIC = ARTIFACTS / 'FROZEN_AUDIO_NUMERIC_AUDIT_20261109R1'
REPLAY_SHA = 'dfde181d3272cf88cf8f6531e72f6f1798fd3899dbebc7e6afa72e73b239ae78'
NUMERIC_SHA = '9309ff54bae38d0a68c0d3274112ea1ff2a1f3c50adfaa7279bc0dc857871b35'
SAMPLE = 'Ses03F_impro02_F021'
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
OUTPUT = HERE / 'binding_readback_R1.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(path, digest, size=None):
    raw = path.read_bytes()
    assert sha(raw) == digest and (size is None or len(raw) == size), path.name
    return raw


def member(directory, digest, path):
    manifest = json.loads(pin(directory / 'manifest_R1.json', digest))
    entry = manifest['files'][path]
    return pin(directory / path, entry['sha256'], entry['bytes'])


def extract_payload(page):
    match = re.search(br'<script id="cc-payload" type="application/json">([^<]+)</script>', page)
    assert match
    return match[1]


def pcm(raw, start, end, total):
    with wave.open(io.BytesIO(raw), 'rb') as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) == (1, 2, 16000, total)
        stream.setpos(start)
        output = stream.readframes(end - start)
    assert len(output) == 2 * (end - start)
    return output


def build():
    previous = member(REPLAY, REPLAY_SHA, 'browser_R1/pages/case-04.html')
    page = (HERE / 'index.html').read_bytes()
    raw_payload = extract_payload(previous)
    assert extract_payload(page) == raw_payload
    payload = json.loads(raw_payload)
    original = payload['original_audio']
    assert payload['case_id'] == CASE and payload['sample_id'] == SAMPLE and payload['actual_trained_parent_bound']
    assert payload['controls_executed'] and payload['local_quality_assessed'] and payload['sensitivity']['local_numerical_check_passed']
    assert payload['fixed_target_class'] == 'sad' and payload['fixed_target_index'] == 3 and not payload['paired_AV']
    assert payload['provenance']['parent_run_id'] == 'IEMO4_A000_b0dda52caf23_f0_s2026'
    source = ARTIFACTS / 'ENDPOINT_COHORT_LOCALITY_001_20261105/source_audio_R1' / f'{SAMPLE}.wav'
    source_raw = pin(source, original['source_audio_sha256'], original['source_audio_bytes'])
    first, end = original['first_source_sample'], original['last_source_sample_exclusive']
    assert [first, end] == [28960, 76960]
    source_pcm = pcm(source_raw, first, end, original['source_frames'])
    prefix = 'data:audio/wav;base64,'
    uri = original['audio_data_uri']
    assert uri.startswith(prefix)
    excerpt = base64.b64decode(uri[len(prefix):], validate=True)
    assert sha(excerpt) == original['excerpt_wav_sha256']
    assert pcm(excerpt, 0, 48000, 48000) == source_pcm
    crop_sha = sha(source_pcm)

    audio_raw = (HERE / 'audio_clock_R1.json').read_bytes()
    video_raw = (HERE / 'video_receipt_R1.json').read_bytes()
    audio, video = json.loads(audio_raw), json.loads(video_raw)
    assert audio['case_id'] == video['case_id'] == CASE and audio['partition'] == video['partition'] == 'train'
    assert audio['crop_half_open_samples'] == video['crop_half_open_samples'] == [first, end]
    expected = [Fraction('136.8'), Fraction('139.8')]
    assert list(map(Fraction, audio['reference_time_half_open'])) == list(map(Fraction, video['reference_time_half_open'])) == expected
    assert audio['original_crop_pcm_sha256'] == original['excerpt_pcm_sha256'] == crop_sha
    assert not any(row[key] for row in (audio, video) for key in ('physical_lip_synchrony_verified', 'trained_visual_parent_bound', 'physical_offset_applied'))
    v = video['video']
    pin(HERE / v['path'], v['sha256'], v['bytes'])
    assert v['frame_count'] == 91 and Fraction(v['track_time_base']) == Fraction(1, 14985)
    frames = v['frames']
    assert [row['display_ordinal'] for row in frames] == list(range(4099, 4190))
    base = Fraction(v['track_time_base'])
    period = Fraction(100, 2997)
    for row in frames:
        frame_time = row['display_ordinal'] * period
        left, right = max(frame_time, expected[0]), min(frame_time + period, expected[1])
        assert Fraction(row['source_time_rational_seconds']) == frame_time
        assert row['preview_pts_ticks'] * base == left - expected[0] and row['preview_duration_ticks'] * base == right - left

    data = json.loads(member(NUMERIC, NUMERIC_SHA, 'numeric_R1.json'))
    numeric, = (row for row in data['rows'] if row['case_id'] == CASE)
    assert numeric['proof']['case_manifest']['sha256'] == payload['case_manifest_sha256']
    assert numeric['proof']['reader_verdict']['sha256'] == payload['provenance']['reader_verdict_sha256']
    assert len(numeric['pairs']) == 4 and all(p['agreement'] and p['resolved'] for p in numeric['pairs'])
    assert numeric['local_quality_status'] == 'local_directional_agreement_under_policy'
    layer_names = ['backbone.feature_projection.projection', 'backbone.encoder.layers.0', 'classifier']
    names = ['original', 'identity', 'target_zero', 'low_zero', 'random_zero']
    assert [row['path'] for row in payload['paths']] == names
    conditions = {}
    for row in payload['paths']:
        assert [item['name'] for item in row['modules']] == layer_names and all(item['time_axis'] is None for item in row['modules'])
        conditions[row['path']] = dict(logit=row['logits'][3], probability=row['probabilities'][3],
            layer_sha256={item['name']: item['sha256'] for item in row['modules']},
            zeroed_range=[row['window']['start_sample'], row['window']['end_sample_exclusive']] if row['window'] else None)
    t, r = conditions['target_zero'], conditions['random_zero']
    effects = dict(target_minus_random_logit_drop=r['logit'] - t['logit'],
                   target_minus_random_probability_drop_pp=(r['probability'] - t['probability']) * 100)
    assert all(effects[key] == payload['effects'][key] for key in effects)
    return dict(schema_version=1, case_id=CASE, source_page_sha256=sha(previous), page_sha256=sha(page),
                model_payload_sha256=sha(raw_payload), original_source_wav_sha256=sha(source_raw), original_crop_pcm_sha256=crop_sha,
                audio_clock_receipt_sha256=sha(audio_raw), video_receipt_sha256=sha(video_raw), frame_count=len(frames),
                reference_time_half_open=list(map(str, expected)), fixed_target_class='sad', conditions=conditions, effects=effects,
                local_quality_checks=numeric['pairs'], local_directional_scope_only=True, model_calls=0,
                trained_visual_parent_bound=False, physical_lip_synchrony_verified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    readback = build()
    raw = (json.dumps(readback, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if args.check:
        assert OUTPUT.read_bytes() == raw
    else:
        with OUTPUT.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(dict(case_id=CASE, frames=readback['frame_count'], conditions=len(readback['conditions']),
                          directional_checks=len(readback['local_quality_checks']), page_sha256=readback['page_sha256'])))
