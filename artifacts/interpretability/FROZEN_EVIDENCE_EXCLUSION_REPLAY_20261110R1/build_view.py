"""Bind actual excluded-case replays to the existing frozen cohort viewer."""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote
import wave


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = HERE.parent
BASE = ARTIFACTS / 'FROZEN_EVIDENCE_LINKED_LAYERS_20261110R1'
AUDIO = ARTIFACTS / 'FROZEN_TRAIN_EXCLUSION_AUDIO_20261110R1'
AV = ARTIFACTS / 'F033_NATIVE_SEEK_BRIDGE_20261110R1'
PICTURE = ARTIFACTS / 'F033_EXCLUSION_ORIGINAL_AV_20261110R1'
TIMING = ARTIFACTS / 'F033_LIP_AUDIO_TIMING_20261110R1'
F033 = 'fold0:train:Ses04M_script01_1_F033:neu'
EXCLUDED = 'excluded_quality_gate'
WORK = 'FROZEN-EVIDENCE-EXCLUSION-REPLAY-001'
IDENTITY = ('case_id', 'sample_id', 'target_class', 'status')
MANIFEST_PINS = {
    BASE: '87c8ef81d3381e00dfe36bb38bbe24043961c7f37ea04bdece49fdebedb5b6a3',
    AUDIO: '689e1eb594ebea5d59390d0fffde47ebe6836bb6d8bf3e0150761ded403a2c7e',
    AV: 'ae5a2e3e789860eed57efffb8b43d97b11d3f7cb1685a86efbe9621f5585ef55',
    PICTURE: '96284590b1a9524ca1378ea3928388dab25a1158924d8ba4b90a0b1d8f9c40ac',
    TIMING: '25e77be348f3071801a43ed82eafb871f9e56e41aaad13f4c42eb910ff062c50',
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode()


def pinned(path, expected, size=None):
    path = path.resolve(strict=True)
    require(path.is_relative_to(ARTIFACTS) and path.is_file() and path.stat().st_size <= 2 * 1024**2,
            f'Unexpected evidence path: {path}')
    raw = path.read_bytes()
    require(sha(raw) == expected and (size is None or len(raw) == size), f'Frozen evidence differs: {path.name}')
    return raw


def embedded(page, ident):
    matches = re.findall(r'<script id="' + re.escape(ident) + r'" type="application/json">(.*?)</script>', page, re.S)
    require(len(matches) == 1, f'Missing unique replay data: {ident}')
    return matches[0]


def by_case(rows):
    indexed = {row['case_id']: row for row in rows}
    require(len(rows) == len(indexed), 'Duplicate frozen case')
    return indexed


def route(folder, page, case, label):
    return dict(href=f'../{folder.name}/index.html?case={quote(case, safe="")}', sha256=sha(page), label=label)


def replace_once(page, old, new):
    require(page.count(old) == 1, f'Frozen display anchor differs: {old}')
    return page.replace(old, new, 1)


def build_routes():
    sources = {}

    def keep(path, expected, size=None):
        raw = pinned(path, expected, size)
        sources[path.resolve().relative_to(ROOT).as_posix()] = dict(sha256=expected, bytes=len(raw))
        return raw

    manifests = {folder: json.loads(keep(folder / 'manifest_R1.json', checksum))
                 for folder, checksum in MANIFEST_PINS.items()}

    def member(folder, name):
        item = manifests[folder]['files'][name]
        return keep(folder / name, item['sha256'], item['bytes'])

    base = member(BASE, 'index.html').decode()
    evidence = json.loads(embedded(base, 'evidence-data'))
    joined_raw = member(BASE, 'joined_R1.json')
    joined = json.loads(joined_raw)
    require(json.loads(embedded(base, 'linked-layer-data')) == {'joined': joined, 'joined_sha256': sha(joined_raw)},
            'Original linked layer payload differs')
    frozen, layer = by_case(evidence['rows']), by_case(joined['rows'])
    statuses = Counter((row['partition'], row['status']) for row in frozen.values())
    require(statuses == {('train', 'complete'): 17, ('train', EXCLUDED): 7, ('val', 'withheld'): 8} and
            frozen.keys() == layer.keys(), 'Frozen cohort coverage differs')

    audio_page = member(AUDIO, 'index.html')
    audio_payload = json.loads(embedded(audio_page.decode(), 'exclusion-data'))
    bound_raw, direction_raw = (member(AUDIO, name) for name in ('binding_R1.json', 'directions_R1.json'))
    binding, directions = json.loads(bound_raw), json.loads(direction_raw)
    require(audio_payload == dict(binding=binding, directions=directions, binding_sha256=sha(bound_raw),
                                  directions_sha256=sha(direction_raw)), 'Audio replay payload differs')
    bound, direction = by_case(binding['rows']), by_case(directions['rows'])
    require(bound.keys() == direction.keys() == {case for case, row in frozen.items() if row['status'] == EXCLUDED},
            'Audio routes must cover exactly the seven frozen exclusions')

    av_page = member(AV, 'index.html')
    seek = json.loads(member(AV, 'seek_R1.json'))
    picture = json.loads(member(PICTURE, 'video_receipt_R1.json'))
    clock = json.loads(member(PICTURE, 'audio_clock_R1.json'))
    timing = json.loads(member(TIMING, 'timing_R1.json'))
    av_html = av_page.decode()
    av_audio = json.loads(embedded(av_html, 'exclusion-data'))['binding']['rows']
    av_transport = json.loads(embedded(av_html, 'f033-embedded-data'))
    require(all(row['case_id'] == F033 and row['controls_executed'] is False and
                row['physical_lip_synchrony_verified'] is False and row['trained_visual_parent_bound'] is False
                for row in (seek, picture, clock, timing)) and
            len(av_audio) == 1 and av_audio[0]['case_id'] == av_transport['case_id'] == F033 and
            json.loads(embedded(av_html, 'f033-native-data')) == seek and
            json.loads(embedded(av_html, 'f033-timing-data')) == timing and
            seek['row_counts'] == {'verified_requested_native_frame': 68} and
            clock['local_source_audio_clock_agreement'] is av_transport['clock_agreement'] is True and
            all(row['numerical_exclusion_status'] == EXCLUDED for row in (seek, picture, timing)),
            'F033 original AV route or qualification differs')
    member(PICTURE, picture['video']['path'])

    rows = []
    for case, reference in frozen.items():
        if case not in bound:
            continue
        entry, linked, numeric = bound[case], layer[case], direction[case]
        require(all(all(row[key] == reference[key] for key in IDENTITY) for row in (entry, linked, numeric)) and
                reference['partition'] == linked['partition'] == numeric['partition'] == 'train' and
                reference['media']['kind'] == 'none' and reference['logit'] is reference['probability'] is None and
                reference['numeric']['status'] == reference['model']['status'] == 'excluded' and
                linked['conditions'] is linked['latest_av'] is None and entry['controls_executed'] is False and
                reference['numeric']['failure_reasons'] == entry['failure_reasons'] == numeric['failure_reasons'],
                'Frozen exclusion identity, status or reason differs')
        proof = reference['numeric']['link']
        require(entry['quality_report'] == {key: proof[key] for key in ('href', 'sha256')} and
                (BASE / proof['href']).resolve() == ROOT / numeric['proof']['quality_report']['path'] and
                proof['sha256'] == numeric['proof']['quality_report']['sha256'], 'Original quality report differs')
        keep(BASE / proof['href'], proof['sha256'])
        audio = entry['audio']
        raw = member(AUDIO, audio['href'])
        with wave.open(io.BytesIO(raw), 'rb') as wav:
            require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) ==
                    (1, 2, audio['sample_rate'], audio['sample_count']) and audio['sample_rate'] == 16000 and
                    sha(wav.readframes(wav.getnframes())) == audio['pcm_sha256'], 'Replay WAV PCM differs')
        require(len(raw) == audio['bytes'] and sha(raw) == audio['sha256'], 'Replay WAV artifact differs')
        is_av = case == F033
        if is_av:
            require(av_audio[0]['audio']['sha256'] == picture['playback_wav_sha256'] == audio['sha256'] and
                    clock['original_crop_pcm_sha256'] == audio['pcm_sha256'] and
                    picture['fixed_target_class'] == clock['fixed_target_class'] == timing['fixed_target_class'] ==
                    entry['target_class'], 'F033 AV and the exclusion replay use different original media or class')
        rows.append(dict(**{key: entry[key] for key in IDENTITY},
                         media_kind='original_av' if is_av else 'original_audio',
                         source_clock='passed' if is_av else 'not_applicable',
                         audio_replay=route(AUDIO, audio_page, case, '原声与数值排除回放'),
                         av_replay=route(AV, av_page, case, '原画面、原声与原片帧号') if is_av else None,
                         wav=dict(path=(AUDIO / audio['href']).relative_to(ROOT).as_posix(), sha256=audio['sha256'],
                                  pcm_sha256=audio['pcm_sha256'], sample_count=audio['sample_count']),
                         quality_report_sha256=proof['sha256']))
    return base, dict(schema_version=1, work_package=WORK, rows=rows, sources=sources,
                      excluded_audio_replays=7, excluded_original_av_replays=1,
                      model_calls=0, validation_tensor_reads=0)


def build():
    base, result = build_routes()
    raw = encode(result)
    payload = raw.decode().replace('<', r'\u003c')
    ui = (HERE / 'routes.js').read_bytes().decode().rstrip()
    start = "<script>\nconst data = JSON.parse(document.getElementById('evidence-data').textContent);"
    page = replace_once(base, start, f'<script id="excluded-replay-data" type="application/json">{payload}</script>\n'
                        f'{start}\n{ui}')
    page = replace_once(page, 'function labelClock(row) {\n  const clock = clockOriginal(row.media);',
                        'function labelClock(row, media) {\n  const clock = clockOriginal(media);\n'
                        "  if (replayByCase.get(row.case_id)?.source_clock === 'passed') return 'F033 原音轨局部核验通过';")
    for kind in ('original_audio', 'none'):
        page = replace_once(page, f"clock === 'not_applicable' && row.media.kind === '{kind}'",
                            f"clock === 'not_applicable' && media.kind === '{kind}'")
    page = replace_once(page, "function renderLinks(row) {", "function renderLinks(row, media) {")
    page = replace_once(page, "  const entries = [['media',row.media.play_link || row.media.link],",
                        "  const replay = replayByCase.get(row.case_id);\n"
                        "  const mediaLinks = replay ? [['exclusion-av',replay.av_replay], ['exclusion-audio',replay.audio_replay]]\n"
                        "    : [['media',media.play_link || media.link]];\n"
                        "  const entries = [...mediaLinks,")
    page = replace_once(page, "  displayStatus('selected-media', row.media.kind, mediaNames[row.media.kind]);\n"
                        "  displayStatus('selected-clock', clockOriginal(row.media), labelClock(row));",
                        "  const media = replayMedia(row);\n"
                        "  displayStatus('selected-media', media.kind, mediaNames[media.kind]);\n"
                        "  displayStatus('selected-clock', clockOriginal(media), labelClock(row, media));")
    page = replace_once(page, '  renderLinks(row);', '  renderLinks(row, media);')
    page = replace_once(page, 'const media = data.media_summary;',
                        "const media = {...data.media_summary};\n"
                        "media.train_original_av += replayRoutes.excluded_original_av_replays;\n"
                        "media.train_original_audio_only += replayRoutes.excluded_audio_replays - replayRoutes.excluded_original_av_replays;")
    page = replace_once(page, "['coverage',data.coverage_view_link]]) {",
                        "['coverage',data.coverage_view_link],['excluded-replay',replaySource]]) {")
    page = replace_once(page, "'逐例层响应与位置重组记录', 'joined_R1.json'",
                        f"'逐例层响应与位置重组记录', '../{BASE.name}/joined_R1.json'")
    page = replace_once(page, '__REPLAY_SHA256__', sha(raw))
    for ident in ('evidence-data', 'linked-layer-data'):
        require(embedded(page, ident) == embedded(base, ident), 'Frozen cohort payload changed')
    return raw, page.encode()


def main():
    raw, page = build()
    if sys.argv[1:] == ['--check']:
        require((HERE / 'routes_R1.json').read_bytes() == raw and (HERE / 'index.html').read_bytes() == page,
                'Saved replay overlay differs')
    elif not sys.argv[1:]:
        for name, content in (('routes_R1.json', raw), ('index.html', page)):
            with (HERE / name).open('xb') as stream:
                stream.write(content)
    else:
        raise SystemExit('Use --check or no argument.')
    print(json.dumps(dict(routes_sha256=sha(raw), index_html_sha256=sha(page))))


if __name__ == '__main__':
    main()
