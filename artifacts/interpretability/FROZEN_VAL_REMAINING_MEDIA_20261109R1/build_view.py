"""Build the offline eight-case frozen validation media entry from pinned receipts."""

import argparse
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import re
import wave


HERE = Path(__file__).resolve().parent
INTERP = HERE.parent
ROOT = HERE.parents[2]
QUEUE = INTERP / 'ENDPOINT_COHORT_PROTOCOL_001_20261105/source_bound_queue_R1.json'
QUEUE_SHA = '265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303'
TAIL_SHA = 'dd55e3131d2507be06185e105e3685404c3b99da594ad97baf31277d3f9d4ada'
SEALED = {
    'Ses02M_impro01_F015': ('FROZEN_VAL_F015_PREVIEW_20261109R1',
                            '575d828e52ad94adc6f30b5f7aa6ae7cd855a154db4aa28025a372eb267f1929'),
    'Ses02F_impro01_F020': ('FROZEN_VAL_F020_PREVIEW_20261109R1',
                            '1c554b80fb102cc9dedbe835559207f0fbb0d189f17974108c71c5a14fb914f0'),
}
RATE = 16000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, maximum=2 * 1024 * 1024, *, expected=None, size=None):
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT),
            f'Missing or unsafe evidence: {path}')
    stat = path.stat()
    require(stat.st_size <= maximum and (size is None or size == stat.st_size), f'Evidence size differs: {path}')
    raw = path.read_bytes()
    require(len(raw) == stat.st_size and (expected is None or sha(raw) == expected), f'Evidence SHA differs: {path}')
    return raw


def link(path):
    if path.is_relative_to(HERE):
        return path.relative_to(HERE).as_posix()
    return '../' + path.relative_to(INTERP).as_posix()


def source(path, raw):
    return dict(path=link(path), bytes=len(raw), sha256=sha(raw))


def receipt_rows(raw, expected_samples):
    rows = json.loads(raw)['results']
    require(type(rows) is list and len(rows) == len(expected_samples), 'Expected exactly six new case receipts')
    keyed = {row['sample_id']: row for row in rows}
    require(set(keyed) == expected_samples, 'New receipt identities differ from frozen cases')
    return keyed


def valid_media_record(record):
    require(type(record['bytes']) is int and record['bytes'] > 0 and
            re.fullmatch(r'[0-9a-f]{64}', record['sha256']), 'Media byte or hash pin is invalid')


def audio_asset(path, record, expected_samples):
    valid_media_record(record)
    raw = read(path, maximum=1024 * 1024, expected=record['sha256'], size=record['bytes'])
    with wave.open(io.BytesIO(raw), 'rb') as reader:
        require((reader.getnchannels(), reader.getframerate(), reader.getsampwidth(), reader.getnframes()) ==
                (1, RATE, 2, expected_samples), f'Original audio format or duration differs: {path}')
        pcm = reader.readframes(expected_samples)
    require(record['samples'] == expected_samples and record['sample_rate'] == RATE
            and len(pcm) == 2 * expected_samples and sha(pcm) == record['pcm_sha256'],
            f'Original audio samples or PCM hash differs: {path}')
    return dict(**source(path, raw), samples=expected_samples, sample_rate=RATE, pcm_sha256=sha(pcm))


def video_asset(path, record, duration):
    valid_media_record(record)
    raw = read(path, maximum=4 * 1024 * 1024, expected=record['sha256'], size=record['bytes'])
    require(abs(float(record.get('duration_s', record.get('duration_seconds'))) - float(duration)) < 1e-9,
            f'Original video duration differs: {path}')
    time_base = Fraction(record['track_time_base'])
    ticks = duration / time_base
    require(time_base > 0 and ticks.denominator == 1 and ticks < 2**53, f'Original video clock differs: {path}')
    frames = record['frames']
    require(type(frames) is list and len(frames) == record['frame_count'] and 1 <= len(frames) <= 125,
            f'Original video frame count differs: {path}')
    pts = [frame['preview_pts_ticks'] for frame in frames]
    ordinals = [frame['display_ordinal'] for frame in frames]
    require(all(type(value) is int for value in pts + ordinals) and pts[0] == 0 and
            ordinals == list(range(ordinals[0], ordinals[0] + len(ordinals))), f'Original frame order differs: {path}')
    durations = [right - left for left, right in zip(pts, pts[1:] + [int(ticks)])]
    require(all(value > 0 for value in durations) and all(
        frame.get('preview_duration_ticks', value) == value for frame, value in zip(frames, durations)),
        f'Original video presentation spans differ: {path}')
    return dict(**source(path, raw), frames=len(frames), first_ordinal=ordinals[0], pts_ticks=pts,
                time_base=str(time_base), seconds_per_tick=float(time_base))


def time_range(exact, duration):
    if exact is None:
        return None
    require(type(exact) is list and len(exact) == 2, 'An original reference window must have two endpoints')
    left, right = map(Fraction, exact)
    require(left >= 0 and right - left == duration, 'Original reference window differs from frozen duration')
    return dict(exact=[str(left), str(right)], seconds=[float(left), float(right)])


def sealed_case(case, duration):
    dirname, expected = SEALED[case['sample_id']]
    directory = INTERP / dirname
    manifest_path = directory / 'manifest_R1.json'
    manifest_raw = read(manifest_path, expected=expected)
    manifest = json.loads(manifest_raw)['files']
    receipt_path = directory / 'preview_receipt_R1.json'
    row = manifest[receipt_path.name]
    receipt_raw = read(receipt_path, expected=row['sha256'], size=row['bytes'])
    receipt = json.loads(receipt_raw)
    require(receipt['case_id'] == case['case_id'] and receipt['sample_id'] == case['sample_id'] and
            receipt['partition'] == 'val' and receipt['frozen_queue_sha256'] == QUEUE_SHA and
            receipt['fixed_target_class'] == case['fixed_target_class'] and
            receipt['validation_inference_withheld'] is True and receipt['validation_model_calls'] == 0 and
            receipt['trained_visual_parent_bound'] is False and receipt['physical_lip_synchrony_verified'] is False and
            receipt['crop_half_open_samples'] == case['crop_samples'], 'Sealed preview does not bind the frozen case')
    audio = receipt['audio']
    video = receipt['video']
    for asset in (audio, video):
        require(manifest[asset['file']] == {'sha256': asset['sha256'], 'bytes': asset['bytes']},
                'Sealed preview manifest does not pin its original media')
    clock = receipt['local_source_audio_clock']
    camera = receipt['target_camera']
    side = camera['side'] if camera['camera_identity_verified'] is True else None
    require(side in (None, 'left', 'right'), 'Sealed camera side differs')
    return dict(audio=audio_asset(directory / audio['file'], audio, case['valid_samples']),
                video=video_asset(directory / video['file'], video, duration),
                reference=time_range(receipt['source_interval_rational_seconds'], duration),
                clock=dict(verified=clock['locally_verified'] is True, selected_channels=clock['selected_channels'],
                           correlation=clock['avi_utterance_correlation'], lag_samples=clock['avi_utterance_lag_samples']),
                audio_outcome='sealed', video_outcome='sealed', camera_side=side,
                sources=[source(manifest_path, manifest_raw), source(receipt_path, receipt_raw)])


def new_case(case, duration, audio_row, video_row, sources):
    require(all(row['case_id'] == case['case_id'] and row['sample_id'] == case['sample_id']
                for row in (audio_row, video_row)), 'New receipt does not bind the frozen case')
    for key, expected in (('partition', 'val'), ('fixed_target_class', case['fixed_target_class']),
                          ('crop_half_open_samples', case['crop_samples'])):
        require(audio_row.get(key, expected) == expected, f'New audio receipt differs on {key}')
    audio = audio_row.get('audio')
    video = video_row.get('video') if video_row['status'] == 'passed' else None
    sample = case['sample_id']
    if audio is not None:
        require(audio['path'] == f'{sample}/original.wav', 'Unexpected original WAV locator')
        audio = audio_asset(HERE / audio['path'], audio, case['valid_samples'])
    if video is not None:
        require(video['path'] == f'{sample}/original.mp4', 'Unexpected original MP4 locator')
        video = video_asset(HERE / video['path'], video, duration)
    ref = time_range(audio_row.get('reference_time_half_open'), duration)
    video_ref = time_range(video_row.get('reference_time_half_open', video_row.get('source_interval_rational_seconds')), duration)
    require(ref is None or video_ref is None or ref == video_ref, 'New audio and video source reference clocks differ')
    side = video_row.get('target_camera_side') if video is not None else None
    require(side in (None, 'left', 'right'), 'New camera side differs')
    return dict(audio=audio, video=video, reference=ref or video_ref,
                clock=dict(verified=audio_row.get('local_source_audio_clock_agreement') is True,
                           selected_channels=audio_row.get('selected_channels'), pairs=audio_row.get('pairs')),
                audio_outcome=audio_row['status'], video_outcome=video_row['status'], camera_side=side, sources=sources)


def build_data():
    raw_queue = read(QUEUE, expected=QUEUE_SHA)
    queue = sorted((row for row in json.loads(raw_queue)['cases'] if row['partition'] == 'val'),
                   key=lambda row: row['registry_index'])
    require(len(queue) == 8 and len({row['case_id'] for row in queue}) == 8, 'Expected eight frozen validation identities')
    samples = {row['sample_id'] for row in queue} - SEALED.keys()
    audio_path, video_path = HERE / 'audio_clock_R1.json', HERE / 'video_receipts_R1.json'
    raw_audio, raw_video = read(audio_path), read(video_path)
    audios, videos = receipt_rows(raw_audio, samples), receipt_rows(raw_video, samples)
    receipts = [source(audio_path, raw_audio), source(video_path, raw_video)]
    diagnosis_path = HERE / 'F037_tail_diagnosis_R1.json'
    diagnosis_raw = read(diagnosis_path, expected=TAIL_SHA)
    diagnosis = json.loads(diagnosis_raw)
    f037 = audios['Ses02F_impro07_F037']
    require(diagnosis['case_id'] == f037['case_id'] and diagnosis['partition'] == 'val' and
            diagnosis['source_clock_receipt']['sha256'] == sha(raw_audio) and
            diagnosis['source_clock_receipt']['row_status'] == f037['status'] == 'source_clock_measurement_failed' and
            diagnosis['local_source_audio_clock_agreement'] is f037['local_source_audio_clock_agreement'] is False and
            diagnosis['validation_model_calls'] == diagnosis['new_comparisons'] == 0,
            'F037 source-tail diagnosis differs from the original clock attempt')
    rows = []
    for original in queue:
        crop = [original['source_crop_first_sample'], original['source_crop_end_sample_exclusive']]
        require(original['sample_rate'] == RATE and crop[1] - crop[0] == original['valid_samples'] and
                0 < original['valid_samples'] <= 48000, 'Frozen validation crop differs')
        case = {key: original[key] for key in ('case_id', 'sample_id', 'fixed_target_class', 'valid_samples')}
        case['crop_samples'] = crop
        duration = Fraction(case['valid_samples'], RATE)
        sample = case['sample_id']
        media = sealed_case(case, duration) if sample in SEALED else new_case(case, duration, audios[sample], videos[sample], receipts)
        if sample == diagnosis['sample_id']:
            media['sources'] = media['sources'] + [source(diagnosis_path, diagnosis_raw)]
            media['clock']['source_halo_exceeds_tail'] = True
        rows.append(dict(**case, **media, duration_s=float(duration), partition='val',
                         model_status='withheld', physical_lip_synchrony_verified=False,
                         trained_visual_parent_bound=False))
    return dict(schema_version=1, frozen_queue_sha256=QUEUE_SHA, cases=rows, validation_model_calls=0)


def build_page(data):
    template = (HERE / 'view.html').read_text(encoding='utf-8')
    script = (HERE / 'view.js').read_text(encoding='utf-8')
    assert template.count('@@DATA@@') == template.count('@@SCRIPT@@') == 1
    data_json = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    return template.replace('@@DATA@@', data_json).replace('@@SCRIPT@@', script).encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reproduce the exact saved page without writing')
    args = parser.parse_args()
    data = build_data()
    page = build_page(data)
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Saved validation entry differs from pinned evidence')
    else:
        output.write_bytes(page)
    print(json.dumps(dict(path=output.name, sha256=sha(page), cases=len(data['cases']),
                          audio=sum(row['audio'] is not None for row in data['cases']),
                          video=sum(row['video'] is not None for row in data['cases']),
                          clocks=sum(row['clock']['verified'] for row in data['cases']))))


if __name__ == '__main__':
    main()
