"""Add the verified original picture to F033's frozen numerical exclusion view."""

from fractions import Fraction
import json
import sys

from build_video import CASE, CROP, EXCLUSIONS, EXCLUSIONS_MANIFEST_SHA, HERE, ROOT, WINDOW, pin, require, sha


def replace(source, before, after):
    require(source.count(before) == 1, f'View insertion point differs: {before[:70]}')
    return source.replace(before, after, 1)


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')


def exclusion_view():
    raw, _ = pin(EXCLUSIONS / 'manifest_R1.json', EXCLUSIONS_MANIFEST_SHA)
    members = json.loads(raw)['files']

    def member(name):
        return pin(EXCLUSIONS / name, members[name]['sha256'], members[name]['bytes'])[0]

    binding = json.loads(member('binding_R1.json'))
    directions = json.loads(member('directions_R1.json'))
    row, = (item for item in binding['rows'] if item['case_id'] == CASE)
    direction, = (item for item in directions['rows'] if item['case_id'] == CASE)
    require(row['status'] == direction['status'] == 'excluded_quality_gate' and row['controls_executed'] is False and
            row['target_class'] == direction['target_class'] == 'neu' and
            direction['source_samples'] == CROP and row['audio']['sample_count'] == CROP[1], 'Frozen exclusion scope differs')
    audio = row['audio']
    raw, _ = pin(EXCLUSIONS / audio['href'], audio['sha256'], audio['bytes'])
    require(len(raw) > CROP[1] * 2, 'Original PCM playback WAV is incomplete')
    audio['href'] = f'../{EXCLUSIONS.name}/{audio["href"]}'
    assessed = [pair for pair in row['pairs'] if pair['role'] == 'assessment']
    require(len(assessed) == 4 and len(row['pairs']) == 6 and sum(not pair['agreement'] for pair in assessed) == 1 and
            sum(not item['stable'] for item in row['directions']) == 1, 'Frozen F033 numerical outcome differs')
    summary = dict(cases=1, assessed_pairs=4, assessed_failures=1, diagnostic_pairs=2, unstable_cases=1)
    payload = dict(binding=dict(rows=[row], summary=summary), directions=dict(rows=[direction]),
                   binding_sha256=members['binding_R1.json']['sha256'], directions_sha256=members['directions_R1.json']['sha256'])
    return member('view.html').decode(), member('view.js').decode(), payload


def media_binding(exclusion):
    raw, video_pin = pin(HERE / 'video_receipt_R1.json')
    receipt = json.loads(raw)
    raw, readback_pin = pin(HERE / 'video_readback_R1.json')
    readback = json.loads(raw)
    raw, audio_pin = pin(HERE / 'audio_clock_R1.json')
    clock = json.loads(raw)
    source = receipt['video']
    audio = exclusion['binding']['rows'][0]['audio']
    pin(HERE / source['path'], source['sha256'], source['bytes'])
    require(receipt['case_id'] == readback['case_id'] == clock['case_id'] == CASE and
            readback['status'] == 'passed' and readback['video_receipt'] == video_pin and
            source['path'] == 'original.mp4' and source['sha256'] == readback['video']['sha256'] and
            source['frame_count'] == readback['picture_packets_checked'] == 68 and
            tuple(map(Fraction, receipt['reference_time_half_open'])) == WINDOW and receipt['crop_half_open_samples'] == CROP and
            source['duration_s'] == audio['duration_s'] == float(Fraction(CROP[1], 16000)) and
            receipt['playback_wav_sha256'] == readback['playback_wav']['sha256'] == audio['sha256'] and
            readback['original_pcm_sha256'] == audio['pcm_sha256'] and
            receipt['physical_lip_synchrony_verified'] is receipt['trained_visual_parent_bound'] is False and
            receipt['controls_executed'] is False and clock['model_calls'] == 0, 'Verified original media scope differs')
    agreement = clock['local_source_audio_clock_agreement']
    require(type(agreement) is bool, 'Measured source audio clock status required')
    avi_lag = dialogue_lag = correlation = None
    if agreement:
        channels = clock['selected_channels']
        pairs = clock['pairs']
        avi = pairs[f'avi{channels["avi"]}_utterance']
        dialogue = pairs[f'dialogue{channels["dialogue"]}_utterance']
        avi_lag, dialogue_lag = avi['best_lag_samples'], dialogue['best_lag_samples']
        correlation = avi['signed_peak_correlation']
    return dict(case_id=CASE, video=source, video_receipt=video_pin, video_readback=readback_pin, audio_clock=audio_pin,
                frames=source['frames'], duration_s=source['duration_s'], track_time_base_s=float(Fraction(source['track_time_base'])),
                reference_start_s=float(WINDOW[0]), reference_end_s=float(WINDOW[1]), target_speaker='Ses04F',
                target_camera_side=receipt['target_camera_side'], camera_identity_verified=receipt['camera_identity_verified'],
                clock_agreement=agreement, clock_status='passed' if agreement else 'unresolved',
                avi_lag_samples=avi_lag, dialogue_lag_samples=dialogue_lag, avi_correlation=correlation)


def build():
    template, js, payload = exclusion_view()
    data = media_binding(payload)
    template = template.replace('冻结训练数值排除 · 原声与方向核验', 'F033 原音画与数值排除回放')
    template = replace(template, '七例在产生目标窗与匹配干预前被排除，干预效果留空。',
                       'F033 在产生目标窗与匹配干预前被排除，干预效果留空。')
    template = replace(template, '选择排除案例', '固定排除案例')
    template = replace(template, '原声裁剪与共用时间轴', '原画、原声与共用时间轴')
    template = replace(template, '<audio id="excluded-audio"',
                       (HERE / 'av_panel.html').read_text(encoding='utf-8').rstrip() + '\n    <audio id="excluded-audio"')
    for name in ('binding_R1.json', 'directions_R1.json'):
        template = replace(template, f'href="{name}"', f'href="../{EXCLUSIONS.name}/{name}"')
    template = replace(template, '@@DATA@@', compact(payload))
    template = replace(template, '@@SCRIPT@@', js)
    sync = (HERE / 'av_sync.js').read_text(encoding='utf-8')
    return replace(template, '</html>', f'<script id="f033-embedded-data" type="application/json">{compact(data)}</script>\n'
                   f'<script>\n{sync}\n</script>\n</html>').encode()


def main():
    raw = build()
    target = HERE / 'index.html'
    if sys.argv[1:] == ['--check']:
        require(target.read_bytes() == raw, 'Saved F033 view differs')
    elif not sys.argv[1:]:
        with target.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(json.dumps(dict(index_html_sha256=sha(raw), bytes=len(raw))))


if __name__ == '__main__':
    main()
