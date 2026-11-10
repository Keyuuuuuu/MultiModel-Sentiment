"""Build the offline A000 final-sequence position comparison from frozen evidence."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'FROZEN_AUDIO_HEAD_COHORT_20261110R1'
SPREAD = HERE.parent / 'FROZEN_AUDIO_LAYER_SPREAD_20261110R1'
PREVIOUS_SHA = '045c1bbfaa4d25b99657ca832770f718aae25f51b4cb7d2d9ec588f835cea474'
TEMPLATE_SHA = '459b98ab7ecb4834703c92f8a9b12972c0af117c9326e2b966a4264149a113c8'
PROTOCOL_SHA = '218514df566f80b75c0644e457dad87730290ccf2262b153193f67053c627cfb'
REPORT = 'head_position_R1.json'
REPORT_SHA = '59f29ba37570167b060a8efd66342493f916a039119b2b12304878e510c52752'
INDEPENDENT = 'independent_R1.json'
INDEPENDENT_SHA = '7d851c89ed7bfc4758b91e4ef88f4b83c6de4ed49e639e9d88e9ec61a47ee130'
MATCHED = 'matched_position_R1.json'
MATCHED_SHA = '9eff2970b3c51d3e208d0184b4bc53d4613076e588260a8c2ef12a7a14910d54'
ROLES = ('target_zero', 'low_zero', 'random_zero')
METRICS = ('observed_saved_logit_drop', 'inside_component', 'outside_component')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_file() and path.is_relative_to(HERE.parent), f'Unsafe evidence source {path}')
    length = path.stat().st_size
    require(0 < length <= 3 * 1024 * 1024 and (size is None or length == size), f'Unexpected evidence size {path}')
    raw = path.read_bytes()
    require(len(raw) == length and (pin is None or sha(raw) == pin), f'Evidence SHA differs {path}')
    return raw


def member(folder, manifest, name):
    pin = manifest['files'][name]
    return read(folder / name, pin['sha256'], pin['bytes'])


def close(actual, expected):
    return type(actual) in (int, float) and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)


def bind_groups(readback, spread, previous):
    groups = readback['groups']
    fixed = readback['target_index']
    old = previous['readback']
    require(fixed == old['target_index'] and [group['path'] for group in groups] == list(ROLES),
            'Fixed class or position role order differs')
    conditions = {row['path']: row for row in old['conditions']}
    original = conditions['original']
    for group in groups:
        path = group['path']
        edited = conditions[path]
        nominal = spread['readback']['conditions'][path]['nominal_overlap_indices']
        total = spread['readback']['token_count']
        require(group['nominal_overlap_indices'] == nominal and group['valid_token_count'] == total and
                [group['inside_token_count'], group['outside_token_count']] == [len(nominal), total-len(nominal)],
                'Frozen valid position partition differs')
        o, inside, outside, e = (group['corners'][key] for key in ('original', 'replaced_inside', 'replaced_outside', 'edited'))
        inside_component = ((o - inside) + (outside - e)) / 2
        outside_component = ((o - outside) + (inside - e)) / 2
        observed = original['saved_logits'][fixed] - edited['saved_logits'][fixed]
        replayed = original['replayed_logits'][fixed] - edited['replayed_logits'][fixed]
        require(close(o, original['replayed_logits'][fixed]) and close(e, edited['replayed_logits'][fixed]) and
                close(group['observed_saved_logit_drop'], observed) and close(group['replayed_logit_drop'], replayed) and
                close(group['inside_component'], inside_component) and close(group['outside_component'], outside_component) and
                close(group['residual'], replayed - (inside_component + outside_component)),
                'Position replacement or closure differs')
    return groups


def checked_summary(groups, saved):
    medians = {key: median(group[key] for group in groups) for key in METRICS}
    opposite = sum(group['inside_component'] * group['outside_component'] < 0 for group in groups)
    larger = sum(abs(group['inside_component']) > abs(group['outside_component']) for group in groups)
    require(saved['comparisons'] == len(groups) and saved['opposite_sign_count'] == opposite and
            saved['abs_inside_greater_count'] == larger and all(close(saved[key + '_median'], value) for key, value in medians.items()),
            'Position aggregate differs')
    return dict(comparisons=len(groups), medians=medians, opposite_signs=opposite, inside_larger=larger)


def bind_matched(rows, primary_sha):
    raw = read(HERE / MATCHED, MATCHED_SHA)
    report = json.loads(raw)
    require(report['source_head_position']['sha256'] == primary_sha, 'Matched position source differs')
    keys = ('observed_logit', 'replayed_logit', 'inside_component', 'outside_component')
    source_keys = ('observed_saved_logit_drop', 'replayed_logit_drop', 'inside_component', 'outside_component')
    by_speaker = defaultdict(list)
    observed = []
    for row, match in zip(rows, report['rows'], strict=True):
        require(all(row[key] == match[key] for key in ('case_id', 'status')), 'Matched position identity differs')
        contrast = match['contrast']
        if row['groups'] is None:
            require(contrast is None, 'Unavailable row has a matched position comparison')
            continue
        target, _, random = row['groups']
        require(all(close(contrast[key], target[source] - random[source]) for key, source in zip(keys, source_keys, strict=True)),
                'Matched position contrast differs')
        by_speaker[match['speaker']].append(contrast)
        observed.append(contrast['observed_logit'])
    summary = report['summary']
    macro = {key: math.fsum(math.fsum(row[key] for row in subset)/len(subset) for subset in by_speaker.values())/len(by_speaker)
             for key in keys}
    require(summary['speakers'] == len(by_speaker) and
            [summary['positive'], summary['negative'], summary['zero']] ==
            [sum(value > 0 for value in observed), sum(value < 0 for value in observed), sum(value == 0 for value in observed)] and
            close(summary['case_median']['observed_logit'], median(observed)) and
            all(close(summary['speaker_macro_mean'][key], macro[key]) for key in keys), 'Matched position aggregate differs')
    return dict(summary=summary, link=dict(label='匹配对照的序列位置回读', href=MATCHED, sha256=sha(raw)))


def bind(raw):
    report = json.loads(raw)
    protocol_raw = read(HERE / 'protocol_R1.json', PROTOCOL_SHA)
    protocol = json.loads(protocol_raw)
    independent_raw = read(HERE / INDEPENDENT, INDEPENDENT_SHA)
    independent = json.loads(independent_raw)
    require(report['status'] == 'complete' and report['protocol_sha256'] == independent['protocol_sha256'] == sha(protocol_raw) and
            independent['primary_report_sha256'] == sha(raw) and independent['all_checks_passed'] is True and
            independent['rows_reconciled'] is True and independent['rows_reconciled_count'] == 32,
            'Independent position evidence differs')
    manifest = json.loads(read(PREVIOUS / 'manifest_R1.json', PREVIOUS_SHA))
    previous_page = member(PREVIOUS, manifest, 'index.html')
    display = json.loads(re.findall(rb'<script id="head-cohort-data" type="application/json">([^<]+)</script>', previous_page)[0])
    previous_raw = member(PREVIOUS, manifest, 'head_cohort_R1.json')
    previous = json.loads(previous_raw)
    require(sha(previous_raw) == protocol['inputs']['head_cohort']['sha256'], 'Previous ordinary replay differs')
    spread = json.loads(read(SPREAD / 'layer_spread_R1.json', protocol['inputs']['spread']['sha256']))
    rows, all_groups = [], []
    for current, frozen, old, links in zip(report['rows'], spread['rows'], previous['rows'], display['rows'], strict=True):
        require(all(current[key] == frozen[key] == old[key] == links[key]
                    for key in ('case_id', 'sample_id', 'partition', 'target_class', 'status')) and
                current['link'] == frozen['link'], 'Frozen position cohort identity differs')
        status = current['status']
        head_status = current['head_readback_status']
        readback = current['readback']
        groups = None
        if status == 'complete' and head_status == 'complete_new':
            groups = bind_groups(readback, frozen, old)
            all_groups.extend(groups)
        elif status == 'complete':
            require(head_status == 'failed' and (readback is None or not readback.get('groups')), 'Unexpected failed position row')
        else:
            require(head_status is None and readback is None, 'Excluded or withheld row has position output')
        row = {key: links[key] for key in ('case_id', 'sample_id', 'partition', 'target_class', 'status', 'reason',
                                           'model', 'media', 'numeric', 'detail')}
        row.update(head_status=head_status, groups=groups)
        if groups:
            row['axis_max'] = max(abs(group[key]) for group in groups for key in METRICS)
        rows.append(row)
    require(len(rows) == 32 and len(all_groups) == 51, 'Frozen position coverage differs')
    medians = {role: checked_summary([item for item in all_groups if item['path'] == role], report['summary']['by_role'][role])
               for role in ROLES}
    medians['overall'] = checked_summary(all_groups, report['summary']['overall'])
    scope = independent['summary']
    require([scope[key] for key in ('cases', 'groups_checked', 'hybrid_target_logits')] == [17, 51, 102],
            'Independent position scope differs')
    return dict(rows=rows, summary=medians, report_sha256=sha(raw), independent_sha256=sha(independent_raw),
                matched=bind_matched(rows, sha(raw)), coverage=display['coverage'], evidence_link=display['evidence_link'],
                prior_link=dict(label='分类头均值与标准差组对照', href=f'../{PREVIOUS.name}/index.html', sha256=sha(previous_page)),
                independent_caption=f'独立 FP64 核验覆盖 {scope["groups_checked"]} 次位置组对照和 '
                                    f'{scope["hybrid_target_logits"]} 个重组固定类 logit。普通端点沿用封存分类头回读。')


def replace_once(page, old, new):
    require(page.count(old) == 1, f'Expected unique template hook {old[:70]}')
    return page.replace(old, new, 1)


def build_ui():
    template = PREVIOUS / 'build_view.py'
    read(template, TEMPLATE_SHA)
    page = runpy.run_path(str(template))['PAGE']
    replacements = {
        'A000 冻结队列 · 分类头组分对照': 'A000 冻结队列 · 最终序列位置重组',
        '均值与标准差如何共同改变固定类别 logit？': '相交位置与覆盖外位置，怎样改变固定类别 logit？',
        '将保存序列汇总为均值和总体标准差，在封存分类头输入端替换两组向量。分量是两种替换顺序下的平均变化，方向为原条件减置零条件。类别归因需单独核验。':
            '在保存的最终混合音频序列中，分别替换名义前端卷积覆盖与置零窗相交的位置和其余有效位置，再重新池化并运行封存分类头。分量是两种替换顺序下的平均变化，方向为原条件减置零条件。',
        '<p id="cohort-counts"></p>': '<p class="muted">前端卷积覆盖用于划分序列位置。最终序列已经融合上下文，原始音频时间位置的归因需单独核验。</p><p id="cohort-counts"></p>',
        'head_cohort_R1.json': REPORT,
        '逐案例分类头原始回读': '逐案例位置重组原始回读',
        'F007/F021 四类输出': '分类头均值与标准差组对照',
        '新增分类头回读': '位置重组已回读',
        '分类头回读失败': '位置重组回读失败',
        ' 次分类头对照': ' 次位置组对照',
        '<script id="head-cohort-data"': '<script id="head-position-data"',
        "get('head-cohort-data')": "get('head-position-data')",
        '__COHORT_DATA__': '__POSITION_DATA__',
        'matchedLine.dataset.mean=': 'matchedLine.dataset.inside=',
        'matchedLine.dataset.std=': 'matchedLine.dataset.outside=',
        '<p id="closure" class="muted"></p>': '<p id="closure" class="muted"></p><p id="position-partition" class="muted"></p>'
            '<details><summary>相交位置与两次重组的读数</summary><p id="position-proof" style="overflow-wrap:anywhere"></p></details>',
        '    if(!current.groups) return;': """    if(!current.groups) {
      for(const id of ['position-partition','position-proof']) {
        const value=get(id);value.textContent='';
        for(const key of Object.keys(value.dataset)) delete value.dataset[key];
      }
      return;
    }""",
        "    const sum=group.mean_component+group.std_component;": """    const partition=get('position-partition');
    partition.dataset.inside=String(group.inside_token_count);partition.dataset.outside=String(group.outside_token_count);
    partition.dataset.valid=String(group.valid_token_count);
    partition.textContent='相交 '+group.inside_token_count+' 个位置 · 覆盖外 '+group.outside_token_count+
      ' 个位置 · 共 '+group.valid_token_count+' 个有效位置';
    const proof=get('position-proof');
    proof.dataset.inside=String(group.corners.replaced_inside);proof.dataset.outside=String(group.corners.replaced_outside);
    proof.textContent='相交位置索引 '+group.nominal_overlap_indices.join('、')+
      '。仅替换相交位置时的固定类 logit '+fmt(group.corners.replaced_inside)+
      '，仅替换覆盖外位置时的固定类 logit '+fmt(group.corners.replaced_outside)+'。';
    const sum=group.mean_component+group.std_component;""",
    }
    for old, new in replacements.items():
        page = replace_once(page, old, new)
    for old, new in (('mean_component', 'inside_component'), ('std_component', 'outside_component'),
                     ('mean_larger', 'inside_larger'), ('meanLarger', 'insideLarger'),
                     ('均值分量', '相交分量'), ('标准差分量', '覆盖外分量')):
        page = page.replace(old, new)
    return page


def build():
    raw = read(HERE / REPORT, REPORT_SHA)
    data = json.dumps(bind(raw), ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return replace_once(build_ui(), '__POSITION_DATA__', data).encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Saved position viewer does not reproduce')
    else:
        with output.open('xb') as stream:
            stream.write(page)
    print(json.dumps(dict(index_html_sha256=sha(page), head_position_sha256=REPORT_SHA)))


if __name__ == '__main__':
    main()
