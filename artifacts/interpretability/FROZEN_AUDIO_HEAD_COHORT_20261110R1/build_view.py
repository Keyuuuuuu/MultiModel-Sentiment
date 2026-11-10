"""Build the offline classifier-input comparison for the frozen training cohort."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median


HERE = Path(__file__).resolve().parent
SPREAD = HERE.parent / 'FROZEN_AUDIO_LAYER_SPREAD_20261110R1'
PREVIOUS = HERE.parent / 'A000_AUDIO_HEAD_READBACK_20261110R1'
EVIDENCE = HERE.parent / 'FROZEN_EVIDENCE_ENTRY_20261109R1'
SPREAD_MANIFEST_SHA = 'c729df432a90012f40cb35593b2d8b54965fffbaddaa15c3822698cd9a59b72e'
PREVIOUS_MANIFEST_SHA = '11fe6e62401847627fc9a1c5a268d8deaaeb96e3cbe8e66f1c87a928b062a1d0'
EVIDENCE_SHA = '17dd8ac6952e19f3ca4a4b7dfaeaa7a3dd207ebde4ac62128dc1320973277338'
REPORT = 'head_cohort_R1.json'
REPORT_SHA = 'a8417c6e5356f8c21909b7fecbbbcbb7224e90b8c3b91d33c94aec2f962f971b'
INDEPENDENT = 'independent_R1.json'
INDEPENDENT_SHA = 'dce844e6b603589e5fabc3df3a74054a5e1829f054feb850b26d91fbaf49cc50'
MATCHED = 'matched_difference_R1.json'
MATCHED_SHA = 'd8b45375eab94b943c71e9990ec51ff2118cd26f4f315074cfc3a2a225abda09'
PROTOCOL_SHA = '63a42e3bbf4b9e692b2bd87f2cc2340fbbd8665af7ce1706787715accca70cfa'
PATHS = ('target_zero', 'low_zero', 'random_zero')
METRICS = ('observed_saved_logit_drop', 'mean_component', 'std_component')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_file() and path.is_relative_to(HERE.parent), f'Unsafe evidence file {path}')
    size_now = path.stat().st_size
    require(0 < size_now <= 3 * 1024 * 1024 and (size is None or size_now == size), f'Unexpected evidence size {path}')
    raw = path.read_bytes()
    require(len(raw) == size_now and (pin is None or sha(raw) == pin), f'Evidence SHA differs {path}')
    return raw


def member(folder, manifest, name):
    pin = manifest['files'][name]
    return read(folder / name, pin['sha256'], pin['bytes'])


def close(actual, expected):
    return type(actual) in (int, float) and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)


def bind_groups(readback, paths):
    conditions = readback['conditions']
    fixed = readback['target_index']
    require([condition['path'] for condition in conditions] == paths and type(fixed) is int and 0 <= fixed < 4,
            'Saved classifier condition or fixed class differs')
    original = conditions[0]
    ordered = readback['groups']
    require([group['path'] for group in ordered] == list(PATHS), 'Synthetic classifier role order differs')
    by_path = {condition['path']: condition for condition in conditions}
    for group in ordered:
        condition = by_path[group['path']]
        o, m, s, e = (group['corners'][key] for key in ('original', 'replaced_mean', 'replaced_std', 'edited'))
        expected_mean = ((o - m) + (s - e)) / 2
        expected_std = ((o - s) + (m - e)) / 2
        observed = original['saved_logits'][fixed] - condition['saved_logits'][fixed]
        replayed = original['replayed_logits'][fixed] - condition['replayed_logits'][fixed]
        require(close(o, original['replayed_logits'][fixed]) and close(e, condition['replayed_logits'][fixed]) and
                close(group['observed_saved_logit_drop'], observed) and close(group['replayed_logit_drop'], replayed) and
                close(group['mean_component'], expected_mean) and close(group['std_component'], expected_std) and
                close(group['residual'], replayed - expected_mean - expected_std) and abs(group['residual']) <= 1e-12,
                'Classifier readback component or closure differs')
    return ordered


def summary(groups):
    return dict(comparisons=len(groups),
                medians={key: median([group[key] for group in groups]) if groups else None for key in METRICS},
                opposite_signs=sum(group['mean_component'] * group['std_component'] < 0 for group in groups),
                mean_larger=sum(abs(group['mean_component']) > abs(group['std_component']) for group in groups))


def bind_matched(rows, primary_sha):
    raw = read(HERE / MATCHED, MATCHED_SHA)
    report = json.loads(raw)
    require(report['source_head_cohort']['sha256'] == primary_sha, 'Matched difference has a different cohort')
    quantities = ('observed_logit', 'replayed_logit', 'mean_component', 'std_component')
    speakers = defaultdict(list)
    signs = Counter()
    for row, matched in zip(rows, report['rows'], strict=True):
        require(all(row[key] == matched[key] for key in ('case_id', 'status')), 'Matched cohort identity differs')
        values = matched['contrast']
        if row['groups'] is None:
            require(values is None, 'Unavailable row has a matched contrast')
            continue
        high, _, random = row['groups']
        keys = ('observed_saved_logit_drop', 'replayed_logit_drop', 'mean_component', 'std_component')
        require(all(close(values[key], high[group_key] - random[group_key])
                    for key, group_key in zip(quantities, keys, strict=True)), 'Matched component difference differs')
        speakers[matched['speaker']].append(values)
        signs['positive' if values['observed_logit'] > 0 else 'negative' if values['observed_logit'] < 0 else 'zero'] += 1
    result = report['summary']
    macro = {key: math.fsum(math.fsum(row[key] for row in items) / len(items) for items in speakers.values()) / len(speakers)
             for key in quantities}
    require(result['speakers'] == len(speakers) and result['complete_cases'] == sum(signs.values()) and
            all(result[key] == signs[key] for key in ('positive', 'negative', 'zero')) and
            all(close(result['speaker_macro_mean'][key], value) for key, value in macro.items()),
            'Matched macro summary differs')
    return dict(summary=result, link=dict(label='匹配对照回读', href=MATCHED, sha256=sha(raw)))


def bind(raw):
    report = json.loads(raw)
    protocol_raw = read(HERE / 'protocol_R1.json', PROTOCOL_SHA)
    protocol = json.loads(protocol_raw)
    independent_raw = read(HERE / INDEPENDENT, INDEPENDENT_SHA)
    independent = json.loads(independent_raw)
    require(report['protocol_sha256'] == independent['protocol_sha256'] == sha(protocol_raw) and
            independent['primary_report_sha256'] == sha(raw) and independent['all_checks_passed'] is True and
            independent['rows_reconciled'] is True and independent['rows_reconciled_count'] == 32,
            'Independent cohort classifier receipt differs')
    spread_manifest = json.loads(read(SPREAD / 'manifest_R1.json', SPREAD_MANIFEST_SHA))
    spread_raw = member(SPREAD, spread_manifest, 'layer_spread_R1.json')
    spread = json.loads(spread_raw)
    spread_page = member(SPREAD, spread_manifest, 'index.html')
    display = json.loads(re.findall(rb'<script id="spread-data" type="application/json">([^<]+)</script>', spread_page)[0])
    prior_manifest = json.loads(read(PREVIOUS / 'manifest_R1.json', PREVIOUS_MANIFEST_SHA))
    prior_raw = member(PREVIOUS, prior_manifest, 'head_readback_R1.json')
    prior = json.loads(prior_raw)
    require(sha(spread_raw) == protocol['inputs']['spread']['sha256'] and
            sha(prior_raw) == protocol['inputs']['previous_head']['sha256'], 'Prior cohort or reused pair differs')
    old_cases = {row['case_id']: row for row in prior['cases']}
    rows = []
    status_counts = Counter()
    head_counts = Counter()
    by_path = {path: [] for path in PATHS}
    for current, frozen, links in zip(report['rows'], spread['rows'], display['rows'], strict=True):
        require(all(current[key] == frozen[key] == links[key] for key in ('case_id', 'sample_id', 'partition', 'target_class', 'status'))
                and current['link'] == frozen['link'], 'Frozen case membership or replay link differs')
        case = current['case_id']
        status = current['status']
        head_status = current['head_readback_status']
        status_counts[status] += 1
        head_counts[head_status] += 1
        readback = current['readback']
        groups = None
        if status == 'complete' and head_status in ('complete_new', 'reused_sealed'):
            require(prior['classes'][readback['target_index']] == current['target_class'], 'Frozen class index differs')
            groups = bind_groups(readback, protocol['condition_order'])
            if case in old_cases:
                old = old_cases[case]
                require(head_status == 'reused_sealed' and readback['conditions'] == old['conditions'] and groups == old['groups'],
                        'Expected byte-value reuse of sealed F007/F021 comparisons')
            else:
                require(head_status == 'complete_new', 'Unexpected reused classifier case')
            for group in groups:
                by_path[group['path']].append(group)
        elif status == 'complete':
            require(head_status == 'failed' and (readback is None or not readback.get('groups')), 'Failed head has synthetic output')
        else:
            require(readback is None and head_status is None, 'Excluded or withheld case advertises classifier output')
        row = {key: links[key] for key in ('case_id', 'sample_id', 'partition', 'target_class', 'status', 'reason',
                                           'model', 'media', 'numeric', 'detail')}
        row.update(head_status=head_status, groups=groups)
        if groups:
            row['axis_max'] = max(abs(group[key]) for group in groups for key in METRICS)
        rows.append(row)
    require(status_counts == {'complete': 17, 'excluded_quality_gate': 7, 'withheld': 8} and
            len(rows) == len({row['case_id'] for row in rows}) == 32, 'Frozen cohort status totals differ')
    all_groups = [group for groups in by_path.values() for group in groups]
    medians = {key: summary(groups) for key, groups in by_path.items()} | {'overall': summary(all_groups)}
    for key, derived in medians.items():
        saved = report['summary']['overall'] if key == 'overall' else report['summary']['by_role'][key]
        require(saved['comparisons'] == derived['comparisons'] and saved['opposite_sign_count'] == derived['opposite_signs'] and
                saved['abs_mean_greater_count'] == derived['mean_larger'] and
                all(close(saved[name + '_median'], value) for name, value in derived['medians'].items()),
                f'Frozen aggregate differs for {key}')
    counts = independent['summary']
    require(counts['new_cases'] == head_counts['complete_new'] and counts['reused_cases'] == head_counts['reused_sealed'] and
            counts['group_decompositions'] == 3 * head_counts['complete_new'], 'Independent group scope differs')
    prior_page = member(PREVIOUS, prior_manifest, 'index.html')
    coverage = json.loads(read(EVIDENCE / 'evidence_R1.json', EVIDENCE_SHA))['coverage_gate']
    require(coverage['complete_train_cases'] == status_counts['complete'] and coverage['coverage_conditions_met'] is False,
            'Frozen coverage gate differs')
    return dict(rows=rows, summary=medians, report_sha256=sha(raw), independent_sha256=sha(independent_raw),
                matched=bind_matched(rows, sha(raw)), coverage=coverage,
                evidence_link=display['evidence_link'],
                prior_link=dict(label='F007/F021 四类分类头回读', href=f'../{PREVIOUS.name}/index.html', sha256=sha(prior_page)),
                independent_caption=f'独立 FP64 核验覆盖 {counts["ordinary_class_logits"]} 个新增普通 logit 和 '
                                    f'{counts["hybrid_target_logits"]} 个新增重组固定类 logit。'
                                    f'{counts["reused_cases"]} 例沿用封存回读与独立核验。')


PAGE = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A000 冻结队列 · 分类头组分对照</title><style>
:root{color-scheme:light dark;--page:light-dark(#f4f6fb,#111622);--panel:light-dark(#fff,#1a2232);--ink:light-dark(#192336,#f0f3f8);--muted:light-dark(#455575,#bbc6dc);--line:light-dark(#cfd8e7,#394662);--plus:light-dark(#086f83,#53bfd2);--minus:light-dark(#9e4725,#f8a576);--focus:light-dark(#6844a5,#c7a9fb)}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}main{max-width:1110px;margin:auto;padding:22px 18px}
h1,h2,h3,p{margin:0 0 7px}h1{font-size:clamp(22px,4vw,33px);line-height:1.22}h2{font-size:19px}h3{font-size:16px}.muted{color:var(--muted)}a{color:inherit;text-underline-offset:3px;overflow-wrap:anywhere}
.eyebrow{font-weight:700;color:var(--plus)}.box,.role-card{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:10px;min-width:0}.box{margin:11px 0}.toolbar,.proof{display:flex;flex-wrap:wrap;align-items:center;gap:6px 11px;margin:6px 0}
button,select{font:inherit;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 8px;max-width:100%}button{cursor:pointer}button[aria-pressed=true]{outline:2px solid var(--plus);outline-offset:-2px}button:focus-visible,a:focus-visible,select:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
.roles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px}.role-card dl{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:3px;margin:3px 0;font-size:13px}.role-card dd{margin:0;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.case-results{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:11px;align-items:start}.axis{display:flex;justify-content:space-between;gap:5px;font-variant-numeric:tabular-nums}.metric{display:grid;grid-template-columns:minmax(6em,1fr) minmax(65px,2fr) minmax(65px,.9fr);align-items:center;gap:4px 7px;margin:6px 0}.metric output{text-align:right;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.track{height:11px;background:var(--page);border:1px solid var(--line);border-radius:3px;position:relative}.track::after{content:"";width:1px;height:13px;background:var(--ink);position:absolute;left:50%;top:-2px}.track span{position:absolute;top:1px;bottom:1px;background:var(--plus);border-radius:2px}.track span[data-sign=negative]{background:var(--minus)}
table{width:100%;border-collapse:collapse;table-layout:fixed}th,td{text-align:left;padding:4px 5px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}tr[data-selected=true]{background:color-mix(in srgb,var(--focus) 10%,transparent)}
#case-heading{overflow-wrap:anywhere}
@media(max-width:780px){.roles{grid-template-columns:repeat(2,minmax(0,1fr))}.case-results{grid-template-columns:minmax(0,1fr)}}
@media(max-width:450px){main{padding:12px 9px}.box,.role-card{padding:7px}.role-card dl{grid-template-columns:1fr;gap:0}.role-card dd{padding-bottom:3px}th,td,.metric{font-size:13px;padding:3px}}
</style></head><body><main>
  <p class="eyebrow">A000 · 冻结训练队列</p>
  <h1>均值与标准差如何共同改变固定类别 logit？</h1>
  <p class="muted">将保存序列汇总为均值和总体标准差，在封存分类头输入端替换两组向量。分量是两种替换顺序下的平均变化，方向为原条件减置零条件。类别归因需单独核验。</p>
  <p id="cohort-counts"></p>
  <p id="coverage-note" class="muted"></p>
  <section class="box">
    <h2>按置零条件汇总</h2>
    <p class="muted">三列中位数分别计算。每次重组的分量闭合可在案例下方回读。</p>
    <div class="roles" id="role-summary"></div>
    <p id="matched-summary"></p><p class="proof"><a id="matched-source">匹配对照回读</a></p>
    <p class="proof"><a id="primary-source" href="head_cohort_R1.json">逐案例分类头原始回读</a><a id="independent-source" href="independent_R1.json">独立 FP64 核验</a><a id="evidence-source">冻结证据入口</a><a id="prior-source">F007/F021 四类输出</a></p>
    <p id="independent-caption" class="muted"></p>
  </section>
  <section class="box">
    <div class="toolbar">
      <label for="case-status">状态</label><select id="case-status"><option value="all">全部 32 例</option><option value="complete">训练完成</option><option value="excluded_quality_gate">训练排除</option><option value="withheld">验证暂缓</option></select>
      <label for="case-select">案例</label><select id="case-select"></select>
    </div>
    <h2 id="case-heading"></h2><p id="case-state" class="muted"></p><p id="case-links" class="proof"></p>
    <div id="response" hidden>
      <div class="toolbar" id="condition-buttons" role="group" aria-label="选择置零条件"></div>
      <div class="case-results">
        <div>
          <p>固定类别 · 三种条件共享横轴（logit）</p>
          <div id="effect-axis" class="axis"><span></span><span>0</span><span></span></div>
          <div id="effect-bars"></div>
          <p id="closure" class="muted"></p>
        </div>
        <table aria-label="当前案例三个条件的保存降幅和分类头分量"><thead><tr><th>条件</th><th>保存降幅</th><th>均值分量</th><th>标准差分量</th></tr></thead><tbody id="case-comparison"></tbody></table>
      </div>
    </div>
  </section>
</main>
<script id="head-cohort-data" type="application/json">__COHORT_DATA__</script>
<script>
(() => {
  const get=id=>document.getElementById(id), data=JSON.parse(get('head-cohort-data').textContent);
  const paths={target_zero:'高敏感区置零',low_zero:'低敏感区置零',random_zero:'匹配随机区置零'};
  const metrics={observed_saved_logit_drop:'保存降幅',mean_component:'均值分量',std_component:'标准差分量'};
  const statuses={complete:'训练完成',excluded_quality_gate:'训练排除',withheld:'验证暂缓'};
  const reads={complete_new:'新增分类头回读',reused_sealed:'沿用封存分类头回读',failed:'分类头回读失败'};
  const labels={ang:'生气',hap:'高兴',neu:'中性',sad:'悲伤'};
  const selector=get('case-select'), filter=get('case-status'), chart=get('effect-bars');
  let current=null, condition='target_zero';
  function fmt(value){return value===null?'—':value===0?'0':(value<0?'−':'+')+Math.abs(value).toPrecision(7);}
  function link(element,source) {
    element.href=source.href;element.dataset.sha256=source.sha256;element.textContent=source.label;
  }
  get('primary-source').dataset.sha256=data.report_sha256;
  get('independent-source').dataset.sha256=data.independent_sha256;
  link(get('evidence-source'),data.evidence_link);
  link(get('prior-source'),data.prior_link);
  link(get('matched-source'),data.matched.link);
  const matched=data.matched.summary, macro=matched.speaker_macro_mean, matchedLine=get('matched-summary');
  matchedLine.dataset.observed=String(macro.observed_logit);
  matchedLine.dataset.mean=String(macro.mean_component);
  matchedLine.dataset.std=String(macro.std_component);
  matchedLine.dataset.median=String(matched.case_median.observed_logit);
  matchedLine.textContent='冻结主对照（高敏感降幅减匹配随机降幅） · '+matched.speakers+' 位说话人等权均值 '+fmt(macro.observed_logit)+
    ' logit · 均值分量 '+fmt(macro.mean_component)+' · 标准差分量 '+fmt(macro.std_component)+
    ' · 逐例 '+matched.positive+' 正 / '+matched.negative+' 负 / '+matched.zero+' 零 · 案例中位数 '+fmt(matched.case_median.observed_logit);
  get('independent-caption').textContent=data.independent_caption;
  const count=status=>data.rows.filter(row=>row.status===status).length;
  get('cohort-counts').textContent=count('complete')+' 例训练完成 · '+data.summary.overall.comparisons+
    ' 次分类头对照 · '+count('excluded_quality_gate')+' 例训练排除 · '+count('withheld')+' 例验证暂缓';
  const gate=data.coverage;
  get('coverage-note').textContent='冻结门槛要求至少 '+gate.minimum_complete_train_cases+' 个完整训练案例，实际 '+gate.complete_train_cases+
    '。每位说话人要求至少 '+gate.minimum_complete_per_train_speaker+' 例；未达门槛 '+
    Object.entries(gate.failing_speakers).map(([speaker,count])=>speaker+' '+count+' 例').join('、')+'。验证推理仍暂缓。';

  for(const [key,label] of Object.entries({...paths,overall:'三条件合看'})) {
    const value=data.summary[key];
    const card=document.createElement('article');card.className='role-card';card.dataset.condition=key;
    const title=document.createElement('h3');title.textContent=label;
    const list=document.createElement('dl');
    for(const [metric,name] of Object.entries(metrics)) {
      const dt=document.createElement('dt'), dd=document.createElement('dd');
      dt.textContent=name+'中位数';dd.dataset.metric=metric;dd.dataset.value=value.medians[metric]??'';
      dd.textContent=fmt(value.medians[metric]);list.append(dt,dd);
    }
    const counts=document.createElement('p');counts.className='muted';
    counts.dataset.opposite=String(value.opposite_signs);counts.dataset.meanLarger=String(value.mean_larger);
    counts.dataset.comparisons=String(value.comparisons);
    counts.textContent='分量异号 '+value.opposite_signs+'/'+value.comparisons+
      ' · 均值分量绝对值更大 '+value.mean_larger+'/'+value.comparisons;
    card.append(title,list,counts);get('role-summary').append(card);
  }
  for(const [key,label] of Object.entries(paths)) {
    const button=document.createElement('button');
    button.type='button';button.dataset.condition=key;button.textContent=label;
    button.addEventListener('click',()=>{condition=key;renderCase();});
    get('condition-buttons').append(button);
  }
  function effect(key,value,max) {
    const row=document.createElement('div');row.className='metric';row.dataset.metric=key;
    const title=document.createElement('span');title.textContent=metrics[key];
    const track=document.createElement('span');track.className='track';track.setAttribute('aria-hidden','true');
    const bar=document.createElement('span'), extent=max?Math.abs(value)*50/max:0;
    bar.dataset.sign=value<0?'negative':value>0?'positive':'zero';
    bar.style.left=(value<0?50-extent:50)+'%';bar.style.width=extent+'%';track.append(bar);
    const output=document.createElement('output');output.dataset.value=String(value);output.textContent=fmt(value);
    row.append(title,track,output);chart.append(row);
  }
  function renderCase() {
    const heading=get('case-heading');heading.textContent=current.sample_id;heading.dataset.case=current.case_id;
    heading.dataset.status=current.status;heading.dataset.headStatus=current.head_status||'';
    const kind=reads[current.head_status];
    get('case-state').textContent=statuses[current.status]+' · 固定类别 '+labels[current.target_class]+' / '+current.target_class+
      (kind?' · '+kind:'')+(current.reason&&current.status!=='complete'?' · '+current.reason:'');
    const links=get('case-links');links.replaceChildren();
    for(const [key,source] of Object.entries({model:current.model,media:current.media,numeric:current.numeric,case:current.detail})) {
      if(!source) continue;
      const anchor=document.createElement('a');anchor.dataset.evidence=key;link(anchor,source);links.append(anchor);
    }
    const response=get('response'), comparison=get('case-comparison'), closure=get('closure');
    response.hidden=!current.groups;
    chart.replaceChildren();comparison.replaceChildren();
    for(const key of ['sum','cpuDelta','residual','savedResidual']) delete closure.dataset[key];
    closure.textContent='';
    if(!current.groups) return;
    for(const button of get('condition-buttons').children) button.setAttribute('aria-pressed',String(button.dataset.condition===condition));
    const axis=get('effect-axis'), max=current.axis_max;
    axis.dataset.max=String(max);axis.firstElementChild.textContent=fmt(-max);axis.lastElementChild.textContent=fmt(max);
    const group=current.groups.find(row=>row.path===condition);
    for(const key of Object.keys(metrics)) effect(key,group[key],max);
    const sum=group.mean_component+group.std_component;
    closure.dataset.sum=String(sum);closure.dataset.cpuDelta=String(group.replayed_logit_drop);
    closure.dataset.residual=String(group.residual);closure.dataset.savedResidual=String(group.observed_saved_logit_drop-sum);
    closure.textContent='分量和 '+fmt(sum)+' · 回读降幅 '+fmt(group.replayed_logit_drop)+' · 回读减分量和 '+fmt(group.residual)+
      ' · 保存减分量和 '+fmt(group.observed_saved_logit_drop-sum)+' logit';
    for(const value of current.groups) {
      const tr=comparison.insertRow();tr.dataset.condition=value.path;tr.dataset.selected=String(value.path===condition);
      tr.insertCell().textContent=paths[value.path];
      for(const key of Object.keys(metrics)) {
        const cell=tr.insertCell();cell.dataset.metric=key;cell.dataset.value=String(value[key]);cell.textContent=fmt(value[key]);
      }
    }
  }
  function choose(id) {current=data.rows.find(row=>row.case_id===id);renderCase();}
  function options(preferred) {
    const rows=data.rows.filter(row=>filter.value==='all'||row.status===filter.value);
    selector.replaceChildren();
    for(const row of rows) {
      const option=document.createElement('option');option.value=row.case_id;
      option.textContent=row.sample_id+' · '+statuses[row.status];selector.append(option);
    }
    selector.value=rows.some(row=>row.case_id===preferred)?preferred:rows[0].case_id;
    choose(selector.value);
  }
  selector.addEventListener('change',()=>choose(selector.value));
  filter.addEventListener('change',()=>options(current.case_id));
  options(data.rows.find(row=>row.sample_id==='Ses03F_impro02_F007')?.case_id);
})();
</script></body></html>'''


def build():
    raw = read(HERE / REPORT, REPORT_SHA)
    data = json.dumps(bind(raw), ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return PAGE.replace('__COHORT_DATA__', data).encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Saved cohort classifier viewer does not reproduce')
    else:
        with output.open('xb') as stream:
            stream.write(page)
    print(json.dumps(dict(index_html_sha256=sha(page), head_cohort_sha256=REPORT_SHA)))


if __name__ == '__main__':
    main()
