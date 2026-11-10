"""Build the offline entry into the frozen 32-case evidence."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.parse import parse_qs, quote, unquote, urlsplit


HERE = Path(__file__).resolve().parent
INTERP = HERE.parent
ROOT = HERE.parents[2]
EXPECTED = {'complete': 17, 'excluded_quality_gate': 7, 'withheld': 8}
F037 = 'fold0:val:Ses02F_impro07_F037:hap'
VALIDATION_SHA = '0a02d7f32788f94322b892a58f9331274999c35e49199edc78f7abeebae426cc'
COVERAGE_SHA = '8cf0376432aa5046c77615fd17ad6dc6be1a75eafe1ddd8225eb3db21a838fed'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, maximum):
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(INTERP),
            f'Missing or unsafe source {path}')
    stat = path.stat()
    require(0 < stat.st_size <= maximum, f'Source file size exceeds its scope: {path}')
    raw = path.read_bytes()
    require(len(raw) == stat.st_size, f'Source changed while reading: {path}')
    return raw


def pin_links(data):
    seen = {}
    records = [(None, item) for item in data['sources']]
    records.extend((None, item) for name, item in data.items() if name.endswith('_view_link') and item is not None)
    for row in data['rows']:
        for group in ('model', 'media', 'numeric'):
            records.extend((row, item) for name, item in row[group].items()
                           if (name == 'link' or name.endswith('_link')) and item is not None)
    for row, entry in records:
        href = entry['href']
        url = urlsplit(href)
        require(not url.scheme and not url.netloc and not url.fragment and '\\' not in href and
                not PurePosixPath(url.path).is_absolute(), f'Expected a local evidence link: {href}')
        target = (HERE / unquote(url.path)).resolve()
        require(target.is_relative_to(INTERP), f'Local link leaves evidence area: {href}')
        if url.query:
            query = parse_qs(url.query, strict_parsing=True)
            require(target == HERE / 'validation.html' and row and row['partition'] == 'val' and
                    query == {'case': [row['case_id']]}, 'Validation deep link differs from the exact frozen case')
        if target not in seen:
            seen[target] = sha(read(target, 4 * 1024 * 1024))
        require(entry['sha256'] == seen[target], f'Local evidence link digest differs: {href}')
    return seen


def original_clock(media):
    return media.get('original_source_audio_clock', 'pending' if media['source_audio_clock'] == 'supplement_pass'
                     else media['source_audio_clock'])


def supplement(media):
    return media.get('supplemental_clock_status', 'passed' if media['source_audio_clock'] == 'supplement_pass' else None)


def bind(raw):
    data = json.loads(raw)
    rows = data['rows']
    require(type(rows) is list and len(rows) == 32 and len({row['case_id'] for row in rows}) == 32,
            'Frozen roster must have 32 unique exact case identities')
    require({state: sum(row['status'] == state for row in rows) for state in EXPECTED} == EXPECTED,
            'Frozen outcomes differ')
    for row in rows:
        require(row['case_id'] == f"fold0:{row['partition']}:{row['sample_id']}:{row['target_class']}" and
                row['target_class'] in ('ang', 'hap', 'neu', 'sad'), 'Frozen label identity differs')
        available = row['status'] == 'complete'
        require((row['logit'] is not None) == available and (row['probability'] is not None) == available,
                'Model results must appear only for completed training cases')
        require(row['partition'] == ('val' if row['status'] == 'withheld' else 'train'), 'Frozen partition differs')
    val = [row for row in rows if row['partition'] == 'val']
    require(all(row['media']['kind'] == 'original_av' and row['media']['link'] is not None for row in val) and
            sum(original_clock(row['media']) == 'passed' for row in val) == 7 and
            [row['case_id'] for row in val if supplement(row['media']) in ('pass', 'passed', 'supplement_pass')] == [F037],
            'Frozen validation media or original and supplemental clocks differ')
    for row in val:
        require(row['media']['select_case_id'] == row['case_id'], 'Validation player locator differs')
        row['media']['play_link'] = dict(label='播放此验证原媒体',
            href='validation.html?case=' + quote(row['case_id'], safe=''), sha256=VALIDATION_SHA)
    coverage = read(HERE / 'coverage_readback_R1.json', 32 * 1024)
    require(sha(coverage) == COVERAGE_SHA, 'Independent frozen coverage receipt differs')
    coverage = json.loads(coverage)
    require(coverage['complete_train'] == EXPECTED['complete'] and coverage['excluded_train'] == EXPECTED['excluded_quality_gate'] and
            coverage['withheld_val'] == EXPECTED['withheld'] and coverage['validation_execution_authorized'] is False,
            'Independent coverage does not bind the same frozen outcomes')
    data['coverage'] = coverage
    data['coverage_view_link'] = dict(label='冻结覆盖与指标回读', href='coverage_readback_R1.json', sha256=COVERAGE_SHA)
    verified = pin_links(data)
    require(HERE / 'validation.html' in verified, 'Validation media entry is missing')
    return data, verified[HERE / 'validation.html']


def build():
    raw = read(HERE / 'evidence_R1.json', 2 * 1024 * 1024)
    data, validation_pin = bind(raw)
    template = read(HERE / 'view.html', 128 * 1024).decode('utf-8')
    script = read(HERE / 'view.js', 128 * 1024).decode('utf-8')
    require(template.count('@@DATA@@') == template.count('@@SCRIPT@@') == 1, 'Display anchors differ')
    safe = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    page = template.replace('@@DATA@@', safe).replace('@@SCRIPT@@', script).encode('utf-8')
    return page, dict(evidence_sha256=sha(raw), validation_html_sha256=validation_pin, index_html_sha256=sha(page))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Recompute the saved page without writing')
    args = parser.parse_args()
    page, receipt = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Saved frozen evidence page differs')
    else:
        output.write_bytes(page)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
