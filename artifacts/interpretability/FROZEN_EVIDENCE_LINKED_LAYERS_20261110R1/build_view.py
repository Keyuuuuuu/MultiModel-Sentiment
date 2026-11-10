"""Add linked layer/position evidence to a byte-pinned copy of the frozen entry."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE.parent / 'FROZEN_EVIDENCE_ENTRY_20261109R1'
OLD_MANIFEST_SHA = '35ef879adbfa6126c111262e001e89014675ac9cd0f7cdfeb39418361327d9af'
OLD_PAGE_SHA = 'd7915c3d2d8def55def6403eb158bd3b18e1ec6f81b1ca78ab296cfd28bf0b60'
JOINED_SHA = 'e9ace104b1a1270202f866b328dfd97828574b941b468ec0ebe2ee532940d2a9'
ROLES = ('target_zero', 'low_zero', 'random_zero')
LATEST = {'fold0:train:Ses03F_impro02_F007:hap': '../A000_POSITION_AV_REPLAY_20261110R1/f007.html',
          'fold0:train:Ses03F_impro02_F021:sad': '../A000_POSITION_AV_REPLAY_20261110R1/f021.html'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, digest=None):
    path = path.resolve(strict=True)
    require(path.is_relative_to(ROOT) and 0 < path.stat().st_size <= 2 * 1024**2, f'Unexpected source: {path}')
    raw = path.read_bytes()
    if digest is not None:
        require(sha256(raw).hexdigest() == digest, f'Frozen source digest differs: {path.name}')
    return raw


def insert_before(page, anchor, addition):
    require(page.count(anchor) == 1, f'Sealed display anchor differs: {anchor}')
    return page.replace(anchor, addition + '\n' + anchor, 1)


def validate(old, joined):
    frozen, rows = old['rows'], joined['rows']
    require(len(frozen) == len(rows) == 32, 'Frozen row count differs')
    require(Counter((row['partition'], row['status']) for row in rows) ==
            {('train', 'complete'): 17, ('train', 'excluded_quality_gate'): 7, ('val', 'withheld'): 8},
            'Frozen cohort states differ')
    latest_ids = set()
    complete = []
    for reference, row in zip(frozen, rows, strict=True):
        require(all(reference[key] == row[key] for key in ('case_id', 'sample_id', 'partition', 'target_class', 'status', 'reason')),
                'Linked row identity or order differs')
        case_id = row['case_id']
        conditions, latest = row['conditions'], row['latest_av']
        require((latest is not None) == (case_id in LATEST), 'Latest original AV link membership differs')
        if latest:
            require(latest['href'] == LATEST[case_id] and isinstance(latest['label'], str) and bool(latest['label']),
                    'Latest original AV link differs')
            read(HERE / latest['href'], latest['sha256'])
            latest_ids.add(case_id)
        if row['status'] != 'complete':
            require(conditions is None and latest is None and reference['logit'] is None,
                    'Incomplete case unexpectedly has model results')
            continue
        require(set(conditions) == set(ROLES) and reference['logit'] is not None, 'Complete condition set differs')
        for role in ROLES:
            value = conditions[role]
            numbers = [value[key] for key in ('encoder_outside_fraction', 'inside_component', 'outside_component', 'saved_logit_drop')]
            require(all(type(number) in (int, float) and math.isfinite(number) for number in numbers)
                    and 0 <= numbers[0] <= 1 and all(type(value[key]) is int and value[key] > 0
                    for key in ('inside_count', 'outside_count')) and value['abs_larger'] in ('inside', 'outside', 'tie')
                    and type(value['outside_reverses_inside']) is bool,
                    'Unexpected linked display value')
            complete.append(value)
    require(latest_ids == LATEST.keys(), 'Latest AV routes differ')
    summary = joined['summary']
    require(summary['joined_cases'] == 17 and summary['joined_conditions'] == len(complete) == 51
            and summary['outside_larger'] == sum(row['abs_larger'] == 'outside' for row in complete)
            and summary['outside_reverses_inside'] == sum(row['outside_reverses_inside'] for row in complete)
            and 0 <= summary['outside_fraction_min'] <= summary['outside_fraction_median'] <= summary['outside_fraction_max'] <= 1,
            'Linked summary does not fit the frozen display scope')


def build():
    manifest = json.loads(read(OLD / 'manifest_R1.json', OLD_MANIFEST_SHA))
    base = read(OLD / 'index.html', OLD_PAGE_SHA)
    require(manifest['files']['index.html'] == {'sha256': OLD_PAGE_SHA, 'bytes': len(base)}, 'Old entry manifest differs')
    for name in ('validation.html', 'coverage_readback_R1.json'):
        pin = manifest['files'][name]
        require(len(read(OLD / name, pin['sha256'])) == pin['bytes'], f'Old local route differs: {name}')
    page = base.decode('utf-8')
    evidence = re.search(r'<script id="evidence-data" type="application/json">(.*?)</script>', page, re.S)
    require(evidence is not None, 'Original entry evidence payload is missing')
    raw = read(HERE / 'joined_R1.json', JOINED_SHA)
    joined = json.loads(raw)
    validate(json.loads(evidence.group(1)), joined)
    joined_sha = sha256(raw).hexdigest()
    data = json.dumps({'joined': joined, 'joined_sha256': joined_sha}, ensure_ascii=False,
                      allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    panel = read(HERE / 'linked_panel.html').decode('utf-8').rstrip()
    script = read(HERE / 'linked_panel.js').decode('utf-8').rstrip()
    page = insert_before(page, '      <section id="selected-effects"', panel)
    page = insert_before(page, '</html>', f'<script id="linked-layer-data" type="application/json">{data}</script>\n<script>\n{script}\n</script>')
    result = page.encode('utf-8')
    return result, dict(base_page_sha256=OLD_PAGE_SHA, joined_sha256=joined_sha,
                        index_html_sha256=sha256(result).hexdigest(), bytes=len(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare the reconstructed page without writing')
    args = parser.parse_args()
    page, receipt = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Generated evidence page differs')
    else:
        output.write_bytes(page)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
