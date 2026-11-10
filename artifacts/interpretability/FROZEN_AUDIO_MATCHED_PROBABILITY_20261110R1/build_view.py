"""Build a frozen matched-probability view with source-bound case links."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.parse import quote, urlsplit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = HERE.parent
PROBABILITY_SHA = 'f54e8b7af31b1d84c6e4cb0d136e4171749eed4c45f85fede1e3c3051c0ed940'
F007 = 'fold0:train:Ses03F_impro02_F007:hap'
F021 = 'fold0:train:Ses03F_impro02_F021:sad'
EVIDENCE = 'FROZEN_EVIDENCE_ENTRY_20261109R1'
LINKED = 'FROZEN_EVIDENCE_LINKED_LAYERS_20261110R1'
AV = 'A000_POSITION_AV_REPLAY_20261110R1'
LIP = 'F021_LIP_AUDIO_TIMING_20261110R1'
EXCLUSIONS = 'FROZEN_TRAIN_EXCLUSION_AUDIO_20261110R1'
MANIFEST_PINS = {
    EVIDENCE: '35ef879adbfa6126c111262e001e89014675ac9cd0f7cdfeb39418361327d9af',
    LINKED: '87c8ef81d3381e00dfe36bb38bbe24043961c7f37ea04bdece49fdebedb5b6a3',
    AV: '8abfb01c45086c7f152504e475623519373f26df1f3cf3166f9b2d7ea3dc074b',
    LIP: '71cf58cc4aaa0d485ced3b385b4e88a050127ecbc8070c13f2105b93f4c72eb0',
    EXCLUSIONS: '689e1eb594ebea5d59390d0fffde47ebe6836bb6d8bf3e0150761ded403a2c7e',
}
ROLES = ('target_zero', 'random_zero')
CLASSES = ['ang', 'hap', 'neu', 'sad']
ROW_KEYS = ('case_id', 'sample_id', 'partition', 'target_class', 'status', 'reason')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, expected=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_relative_to(ROOT) and 0 < path.stat().st_size <= 4 * 1024**2, f'Unexpected input: {path}')
    raw = path.read_bytes()
    require((expected is None or digest(raw) == expected) and (size is None or len(raw) == size),
            f'Input bytes differ: {path.name}')
    return raw


def sign(value):
    return 'positive' if value > 0 else 'negative' if value < 0 else 'zero'


def validate_case(row, reference):
    comp = row['comparison']
    require(all(row[key] == reference[key] for key in ROW_KEYS) and row['speaker'] == reference['speaker'],
            'Frozen case identity or order differs')
    if row['status'] != 'complete':
        require(comp is None and reference['logit'] is reference['probability'] is None,
                'Incomplete case carries comparison values')
        return
    require(comp['target_index'] == CLASSES.index(row['target_class'])
            and comp['saved_logit_delta'] == reference['logit']['target_minus_random']
            and comp['saved_probability_delta_pp'] == reference['probability']['target_minus_random'],
            'Frozen comparison display values differ')
    for role in ROLES:
        endpoint = comp[role]
        target = comp['target_index']
        require(len(endpoint['logits']) == len(endpoint['saved_probabilities']) == len(endpoint['computed_probabilities']) == 4
                and endpoint['target_logit'] == endpoint['logits'][target]
                and endpoint['saved_probability'] == endpoint['saved_probabilities'][target]
                and endpoint['computed_probability'] == endpoint['computed_probabilities'][target], 'Endpoint case scores differ')
        window = endpoint['selected_window']
        begin, end = window['start_sample'], window['end_sample_exclusive']
        require(type(begin) is type(end) is int and 0 <= begin < end <= 48000
                and window['start_s'] == begin / 16000 and window['end_s'] == end / 16000
                and end - begin == endpoint['assigned_support_samples'] == 3200, 'Expected saved 16 kHz half-open zero window')
    expected = {index: name for index, name in enumerate(CLASSES) if index != comp['target_index']}
    competitors = comp['competitor_contributions']
    require(len(competitors) == len(expected) == 3 and {item['index']: item['class'] for item in competitors} == expected
            and all(math.isfinite(item['contribution']) for item in competitors), 'Competitor decomposition identity differs')
    signs = {'fixed_logit': sign(comp['saved_logit_delta']), 'saved_probability': sign(comp['saved_probability_delta_pp']),
             'computed_probability': sign(comp['computed_probability_delta_pp']), 'log_odds': sign(comp['log_odds_delta'])}
    require(comp['signs'] == signs and comp['sign_disagreement'] is (signs['fixed_logit'] != signs['saved_probability']),
            'Frozen disagreement classification differs')


def bind(result):
    manifests = {name: json.loads(read(ARTIFACTS / name / 'manifest_R1.json', pin))['files']
                 for name, pin in MANIFEST_PINS.items()}

    def member(folder, name):
        pin = manifests[folder][name]
        return read(ARTIFACTS / folder / name, pin['sha256'], pin['bytes'])

    evidence = json.loads(member(EVIDENCE, 'evidence_R1.json'))
    linked = json.loads(member(LINKED, 'joined_R1.json'))
    av = json.loads(member(AV, 'binding_R1.json'))
    lip = json.loads(member(LIP, 'timing_R1.json'))
    excluded = json.loads(member(EXCLUSIONS, 'binding_R1.json'))
    latest = {row['case_id']: row['latest_av'] for row in linked['rows'] if row['latest_av']}
    require(set(latest) == {row['case_id'] for row in av['cases']} == {F007, F021}
            and lip['case_id'] == F021, 'Newest AV case identities differ')
    exclusions = {row['case_id'] for row in excluded['rows']}
    require(len(result['rows']) == len(evidence['rows']) == len(linked['rows']) == 32
            and result['classes'] == CLASSES and result['model_calls'] == result['tensor_reads']
            == result['validation_tensor_reads'] == 0 and evidence['validation_execution_authorized'] is False,
            'Frozen matched scope differs')
    counts = Counter((row['partition'], row['status']) for row in result['rows'])
    require(counts == {('train', 'complete'): 17, ('train', 'excluded_quality_gate'): 7, ('val', 'withheld'): 8}
            and exclusions == {row['case_id'] for row in result['rows'] if row['status'] == 'excluded_quality_gate'},
            'Frozen matched cohort membership differs')
    summary = result['summary']
    disagreements = [row['case_id'] for row in result['rows'] if row['comparison'] and row['comparison']['sign_disagreement']]
    require((summary['train_complete'], summary['train_excluded'], summary['validation_withheld']) == (17, 7, 8)
            and summary['sign_disagreements'] == len(disagreements) == 3
            and summary['sign_disagreement_case_ids'] == disagreements, 'Frozen disagreement counts differ')
    verified = set()

    def link(href, sha, label, kind):
        path = urlsplit(href)
        require(not path.scheme and not path.netloc and path.path.startswith('../') and not path.fragment,
                'Only local source-bound links allowed')
        if (path.path, sha) not in verified:
            read(HERE / path.path, sha)
            verified.add((path.path, sha))
        return dict(href=href, sha256=sha, label=label, kind=kind)

    def from_manifest(folder, name, label, kind, case=None):
        query = '?case=' + quote(case, safe='') if case is not None else ''
        return link(f'../{folder}/{name}{query}', manifests[folder][name]['sha256'], label, kind)

    links = {}
    for row, reference, linked_row in zip(result['rows'], evidence['rows'], linked['rows'], strict=True):
        validate_case(row, reference)
        case = row['case_id']
        require(case == linked_row['case_id'], 'Linked case order differs')
        paths = []
        if case in latest:
            name = 'f007.html' if case == F007 else 'f021.html'
            av_link = from_manifest(AV, name, '原音画与 A000 位置回放', 'original_av')
            require(all(latest[case][key] == av_link[key] for key in ('href', 'sha256')), 'Newest AV page binding differs')
            if case == F021:
                paths.append(from_manifest(LIP, 'index.html', 'F021 原片口型与原声核验', 'lip_timing'))
            paths.append(av_link)
        elif row['status'] == 'complete':
            media = reference['media']
            require(media['kind'] == 'original_audio' and media['link'] == reference['model']['link']
                    and all(row['link'][key] == media['link'][key] for key in ('href', 'sha256')),
                    'Complete audio replay case binding differs')
            record = media['link']
            paths.append(link(record['href'], record['sha256'], '原声与保存 A000 回放', 'original_audio'))
        elif row['status'] == 'withheld':
            require(reference['media']['kind'] == 'original_av' and reference['media']['select_case_id'] == case
                    and reference['model']['link'] is None, 'Validation original media scope differs')
            paths.append(from_manifest(EVIDENCE, 'validation.html', '验证原媒体预览', 'validation_media', case))
        else:
            paths.append(from_manifest(EXCLUSIONS, 'index.html', '排除案例原声与数值证据', 'excluded_audio', case))
        paths.append(from_manifest(LINKED, 'index.html', '此例冻结证据入口', 'frozen_case_evidence', case))
        links[case] = paths
    return links


def build():
    result = json.loads(read(HERE / 'probability_R1.json', PROBABILITY_SHA))
    links = bind(result)
    template = read(HERE / 'view.html').decode('utf-8')
    script = read(HERE / 'view.js').decode('utf-8')
    require(template.count('@@DATA@@') == template.count('@@SCRIPT@@') == 1, 'Display anchors differ')
    data = json.dumps(dict(result=result, links=links, probability_sha256=PROBABILITY_SHA), ensure_ascii=False,
                      allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    page = template.replace('@@DATA@@', data).replace('@@SCRIPT@@', script).encode('utf-8')
    return page, dict(index_html_sha256=digest(page), probability_sha256=PROBABILITY_SHA, bytes=len(page))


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
