"""Build the offline frozen A000 layer spread viewer from pinned research evidence."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote, urlsplit


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
PROJECT = HERE.parents[2]
EVIDENCE = ARTIFACTS / 'FROZEN_EVIDENCE_ENTRY_20261109R1'
COMPARISON = ARTIFACTS / 'FROZEN_COHORT_COMPARISON_20261109R1'
REPORT = 'layer_spread_R1.json'
REPORT_SHA = '34041d80587eb15cabecccdf81f6d9c06a6d49352420751ca282024e133c4846'
EVIDENCE_SHA = '35ef879adbfa6126c111262e001e89014675ac9cd0f7cdfeb39418361327d9af'
COMPARISON_SHA = 'a62debc1c1fcc3dca0ba8703e7a5ff9a4b23dbf99465f0a186182e1faef004a8'
PATHS = ('target_zero', 'low_zero', 'random_zero')
REPLAYS = {
    'Ses03F_impro02_F007': ('F007', '7d97b1d04f3e2ec0afd458c04a8f340e2360d543617349e6ca8aa5356e5091cd'),
    'Ses03F_impro02_F021': ('F021', '10dc4bf6073a5423edf167761d3aed9b2dbe4f817b236de854482dc3dbe4935a'),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_file() and path.is_relative_to(ARTIFACTS), f'Unsafe source {path}')
    size_now = path.stat().st_size
    require(0 < size_now <= 3 * 1024 * 1024 and (size is None or size_now == size), f'Unexpected source size {path}')
    raw = path.read_bytes()
    require(len(raw) == size_now and (pin is None or sha(raw) == pin), f'Source SHA differs {path}')
    return raw


def member(folder, manifest, name):
    pin = manifest['files'][name]
    return read(folder / name, pin['sha256'], pin['bytes'])


def local_link(link):
    if link is None:
        return None
    target = urlsplit(link['href'])
    require(not target.scheme and not target.netloc and target.path.startswith('../') and '\\' not in target.path,
            'Expected a local sibling evidence path')
    read(HERE / target.path, link['sha256'])
    return link


def package_page(folder, manifest, name, label):
    raw = member(folder, manifest, name)
    return dict(label=label, href=f'../{folder.name}/{name}', sha256=sha(raw))


def newest_replays():
    links = {}
    for sample, (short, pin) in REPLAYS.items():
        folder = ARTIFACTS / f'{short}_AUDIO_LAYER_TIME_REPLAY_20261110R1'
        manifest = json.loads(read(folder / 'manifest_R1.json', pin))
        links[sample] = package_page(folder, manifest, 'index.html', f'{short} 原音画与具名层定位')
    return links


def checked_counts(condition, total):
    counts = {}
    for name in ('nominal_overlap', 'projection_changed', 'encoder0_changed'):
        indices = condition[name + '_indices']
        count = condition[name + '_count']
        require(type(count) is int and count == len(indices) and indices == sorted(set(indices)) and
                all(type(index) is int and 0 <= index < total for index in indices),
                f'Unexpected {name} positions')
        counts[name] = count
    window = condition['assigned_sample_window']
    require(type(window) is list and len(window) == 2 and all(type(value) is int for value in window) and
            0 <= window[0] < window[1], 'Unexpected model input edit interval')
    return dict(**counts, window=window, projection_nominal_exact=condition['projection_nominal_exact'],
                encoder0_all_tokens_changed=condition['encoder0_all_tokens_changed'])


def build_data(report, report_sha):
    evidence_manifest = json.loads(read(EVIDENCE / 'manifest_R1.json', EVIDENCE_SHA))
    comparison_manifest = json.loads(read(COMPARISON / 'manifest_R1.json', COMPARISON_SHA))
    evidence = json.loads(member(EVIDENCE, evidence_manifest, 'evidence_R1.json'))
    comparison = json.loads(member(COMPARISON, comparison_manifest, 'comparison_R1.json'))
    newest = newest_replays()
    evidence_link = package_page(EVIDENCE, evidence_manifest, 'index.html', '冻结队列证据入口')
    validation = package_page(EVIDENCE, evidence_manifest, 'validation.html', '原音画回放 · 验证推理暂缓')
    sources = {row['case_id']: row for row in evidence['rows']}
    compared = {row['case_id']: row for row in comparison['rows']}
    rows = []
    totals = {path: Counter() for path in PATHS}
    status_counts = Counter()
    for source in report['rows']:
        case = source['case_id']
        evidence_row, comparison_row = sources[case], compared[case]
        for key in ('sample_id', 'partition', 'target_class', 'status'):
            require(source[key] == evidence_row[key] == comparison_row[key], f'Frozen {key} differs for {case}')
        require(source['link'] == comparison_row['link'], f'Frozen comparison replay differs for {case}')
        sample = source['sample_id']
        status = source['status']
        status_counts[status] += 1
        require(source['partition'] == ('val' if status == 'withheld' else 'train'), f'Unexpected partition for {case}')
        counts, model, media, denominator = None, None, None, None
        if status == 'complete':
            readback = source['readback']
            denominator = readback['token_count']
            require(type(denominator) is int and denominator > 0, f'Unexpected token denominator for {case}')
            pin = readback['replay_page']
            read(PROJECT / pin['path'], pin['sha256'], pin['bytes'])
            model = newest.get(sample) or local_link(source['link'])
            require(model is not None, f'Missing replay source for {case}')
            counts = {name: checked_counts(readback['conditions'][name], denominator) for name in PATHS}
            for name, observed in counts.items():
                require(observed['window'][1] <= readback['valid_audio_samples'], f'Edit exceeds source support for {case}')
                totals[name].update(cases=1, token_count=denominator, nominal_overlap_count=observed['nominal_overlap'],
                                    projection_changed_count=observed['projection_changed'],
                                    encoder0_changed_count=observed['encoder0_changed'],
                                    projection_nominal_exact_cases=int(observed['projection_nominal_exact']),
                                    encoder0_all_tokens_changed_cases=int(observed['encoder0_all_tokens_changed']))
        else:
            require(source['readback'] is None and evidence_row['model']['link'] is None,
                    f'Unavailable row advertises model output for {case}')
            if status == 'withheld':
                require(evidence_row['media']['kind'] == 'original_av' and evidence_row['media']['select_case_id'] == case,
                        f'Validation media routing differs for {case}')
                local_link(source['link'])
                media = dict(validation, href=validation['href']+'?case='+quote(case, safe=''))
            else:
                require(source['link'] is None, f'Unexpected excluded replay for {case}')
        rows.append(dict(case_id=case, sample_id=sample, partition=source['partition'], status=status,
                         target_class=source['target_class'], reason=evidence_row['reason_zh'], token_count=denominator,
                         conditions=counts, model=model, media=media,
                         media_kind=evidence_row['media']['kind'],
                         numeric=local_link(evidence_row['numeric']['link']),
                         detail=dict(evidence_link, href=evidence_link['href']+'?case='+quote(case, safe=''))))
    require(len(rows) == len({row['case_id'] for row in rows}) == len(sources) == len(compared) == 32 and
            status_counts == {'complete': 17, 'excluded_quality_gate': 7, 'withheld': 8}, 'Frozen cohort membership differs')
    summary = report['summary']
    require([summary[key] for key in ('total_rows', 'train_total', 'train_complete', 'train_excluded', 'val_withheld')] ==
            [32, 24, 17, 7, 8], 'Frozen summary status counts differ')
    for name, derived in totals.items():
        require(all(summary['by_condition'][name][key] == value for key, value in derived.items()),
                f'Frozen condition aggregate differs for {name}')
    return dict(rows=rows, summary=summary, report_sha256=report_sha, evidence_link=evidence_link,
                comparison_link=package_page(COMPARISON, comparison_manifest, 'index.html', '固定类别分数与匹配对照'))


PAGE = '''<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A000 训练队列 · 具名层变化位置</title>
<style>
:root{color-scheme:light dark;--page:light-dark(#f4f6fb,#111622);--panel:light-dark(#fff,#1a2232);--ink:light-dark(#192336,#f0f3f8);--muted:light-dark(#455575,#bbc6dc);--line:light-dark(#cfd8e7,#394662);--projection:light-dark(#086f83,#53bfd2);--encoder:light-dark(#6942a9,#b592f5);--nominal:light-dark(#a5521c,#e9a775)}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}main{max-width:1150px;margin:auto;padding:24px 20px}
h1,h2,p{margin:0 0 8px}h1{font-size:clamp(22px,4vw,34px);line-height:1.22}h2{font-size:19px}small,.muted{color:var(--muted)}a{color:inherit;text-underline-offset:3px;overflow-wrap:anywhere}
.eyebrow{font-weight:700;color:var(--projection);letter-spacing:.035em}.box{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px;margin:12px 0;min-width:0}
.summary,.toolbar,.proof{display:flex;flex-wrap:wrap;align-items:center;gap:7px 12px}.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}
.summary div{background:var(--panel);border:1px solid var(--line);padding:8px 10px;border-radius:8px;min-width:0}
.summary strong{display:block;font-size:21px;font-variant-numeric:tabular-nums}.toolbar button,.toolbar select,.toolbar input,.case-button{font:inherit;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 8px;max-width:100%}
button{cursor:pointer}button[aria-pressed=true]{outline:2px solid var(--projection);outline-offset:-2px}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--encoder);outline-offset:2px}
.toolbar{margin:8px 0}.case-button{text-align:left;overflow-wrap:anywhere}.case-status{display:block;color:var(--muted);font-size:12px}
table{width:100%;border-collapse:collapse;table-layout:fixed}th,td{text-align:left;padding:6px 5px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}
thead th:first-child{width:32%}td .count{display:block;font-variant-numeric:tabular-nums;white-space:nowrap}.bar{display:block;width:100%;height:5px;border-radius:3px;background:var(--line);margin-top:2px;overflow:hidden}
.bar span{display:block;height:100%;background:var(--nominal)}.projection .bar span{background:var(--projection)}.encoder .bar span{background:var(--encoder)}
#selected-id{overflow-wrap:anywhere}#selected-detail th:first-child{width:32%}#visible-count{margin-left:auto}
@media(max-width:650px){main{padding:13px 9px}.summary{grid-template-columns:repeat(2,minmax(0,1fr))}.box{padding:8px}th,td{padding:5px 3px;font-size:12px}.case-button{padding:3px 4px}.case-status{font-size:11px}td .count{white-space:normal}thead th:first-child{width:31%}#visible-count{margin-left:0}.share{display:block}}
</style></head>
<body><main>
  <p class="eyebrow">A000 · 冻结音频训练队列</p>
  <h1>置零后，哪些时间位置发生了变化？</h1>
  <p class="muted">逐位比对同一案例的保存激活。每个位置只计一次，分母是该案例实际有效位置数。卷积覆盖栏只表示前端输入位置与置零窗相交。</p>
  <div class="summary" aria-label="冻结队列状态">
    <div><strong id="complete-count"></strong>训练完成</div><div><strong id="edit-count"></strong>实际置零对照</div>
    <div><strong id="excluded-count"></strong>训练排除</div><div><strong id="withheld-count"></strong>验证暂缓</div>
  </div>
  <div class="box">
    <div class="toolbar" id="condition-buttons" role="group" aria-label="置零条件"></div>
    <p id="condition-summary"></p>
    <p class="muted">投影层按前端卷积位置索引。首个编码层可利用整窗上下文。类别归因和固定类别得分可分别回查。</p>
    <div class="proof"><a id="spread-source" href="layer_spread_R1.json">逐案例、逐位置原始回读</a><a id="evidence-source">冻结队列证据入口</a><a id="comparison-source">固定类别分数与匹配对照</a></div>
  </div>
  <section class="box" aria-labelledby="cases-title">
    <h2 id="cases-title">按案例比较</h2>
    <div class="toolbar">
      <label for="case-status">状态</label><select id="case-status"><option value="all">全部 32 例</option><option value="complete">训练完成</option><option value="excluded_quality_gate">训练排除</option><option value="withheld">验证暂缓</option></select>
      <label for="case-search">查找</label><input id="case-search" type="search" placeholder="例如 F007">
      <output id="visible-count" aria-live="polite"></output>
    </div>
    <div class="box" id="selected-case">
      <h2 id="selected-id"></h2><p id="selected-status" class="muted"></p><div id="selected-detail"></div><div id="selected-links" class="proof"></div>
    </div>
    <table aria-label="所选条件逐案例有效位置变化">
      <thead><tr><th scope="col">案例</th><th scope="col">卷积相交</th><th scope="col">投影层变化</th><th scope="col">首编码层变化</th></tr></thead>
      <tbody id="case-rows"></tbody>
    </table>
  </section>
</main>
<script id="spread-data" type="application/json">__SPREAD_DATA__</script>
<script>
(() => {
  const get=id=>document.getElementById(id), data=JSON.parse(get('spread-data').textContent);
  const labels={target_zero:'高敏感区置零',low_zero:'低敏感区置零',random_zero:'匹配随机区置零'};
  const statuses={complete:'训练完成',excluded_quality_gate:'训练排除',withheld:'验证暂缓'};
  let condition='target_zero', selected=data.rows.find(row=>row.sample_id.endsWith('_F007'))?.case_id||data.rows[0].case_id;
  const caseStatus=get('case-status'), search=get('case-search');
  function setLink(element,link) {
    element.href=link.href;
    element.dataset.sha256=link.sha256;
    element.textContent=link.label;
  }
  get('spread-source').dataset.sha256=data.report_sha256;
  setLink(get('evidence-source'),data.evidence_link);
  setLink(get('comparison-source'),data.comparison_link);
  const summary=data.summary;
  get('complete-count').textContent=summary.train_complete+' / '+summary.train_total;
  get('edit-count').textContent=String(Object.keys(labels).reduce((n,key)=>n+summary.by_condition[key].cases,0));
  get('excluded-count').textContent=String(summary.train_excluded);
  get('withheld-count').textContent=String(summary.val_withheld);
  for(const [key,label] of Object.entries(labels)) {
    const button=document.createElement('button');
    button.type='button';
    button.dataset.condition=key;
    button.textContent=label;
    button.addEventListener('click',()=>{condition=key;render();});
    get('condition-buttons').append(button);
  }

  function countCell(row,count,total,className='') {
    const cell=row.insertCell();
    cell.className=className;
    if(count===null) {
      cell.textContent='—';
      cell.setAttribute('aria-label','无实际干预数据');
      return;
    }
    cell.dataset.count=String(count);
    cell.dataset.denominator=String(total);
    const value=document.createElement('span'), share=document.createElement('small');
    value.className='count';
    value.textContent=count+' / '+total+' ';
    share.className='share';
    share.textContent=(100*count/total).toFixed(2)+'%';
    value.append(share);
    const track=document.createElement('span'), bar=document.createElement('span');
    track.className='bar';
    track.setAttribute('aria-hidden','true');
    bar.style.width=100*count/total+'%';
    track.append(bar);
    cell.append(value,track);
  }
  function showDetails(row) {
    const wrapper=get('selected-case'), detail=get('selected-detail'), links=get('selected-links');
    wrapper.hidden=!row;
    if(!row) return;
    wrapper.dataset.case=row.case_id;
    wrapper.dataset.status=row.status;
    get('selected-id').textContent=row.sample_id;
    const mediaLabel=row.media_kind==='original_av'?'原音画可回放':
      row.media_kind==='original_audio'?'原声与训练音频模型可回放':'原媒体回放入口待接入';
    get('selected-status').textContent=statuses[row.status]+' · 固定类 '+row.target_class+' · '+mediaLabel+
      (row.reason&&row.status!=='complete'?' · '+row.reason:'');
    detail.replaceChildren();
    links.replaceChildren();
    if(row.conditions) {
      const table=document.createElement('table'), header=table.createTHead().insertRow(), body=table.createTBody();
      table.setAttribute('aria-label','当前案例的三个实际置零条件');
      for(const title of ['置零条件与输入样本','卷积相交','投影变化','首编码变化']) {
        const cell=document.createElement('th');
        cell.scope='col';cell.textContent=title;header.append(cell);
      }
      for(const [key,label] of Object.entries(labels)) {
        const input=row.conditions[key], entry=body.insertRow();
        entry.dataset.condition=key;
        entry.insertCell().textContent=label+' ['+input.window[0]+', '+input.window[1]+')';
        countCell(entry,input.nominal_overlap,row.token_count,'nominal');
        countCell(entry,input.projection_changed,row.token_count,'projection');
        countCell(entry,input.encoder0_changed,row.token_count,'encoder');
      }
      detail.append(table);
    }
    for(const [kind,link] of Object.entries({model:row.model,media:row.media,numeric:row.numeric,case:row.detail})) {
      if(!link) continue;
      const anchor=document.createElement('a');
      anchor.dataset.evidence=kind;
      setLink(anchor,link);
      links.append(anchor);
    }
  }
  function render() {
    for(const button of get('condition-buttons').children) button.setAttribute('aria-pressed',String(button.dataset.condition===condition));
    const group=summary.by_condition[condition];
    get('condition-summary').textContent=group.cases+' 例 · 投影层有 '+group.projection_nominal_exact_cases+
      ' 例的变化位置与卷积相交位置完全一致 · 首编码层有 '+group.encoder0_all_tokens_changed_cases+' 例的所有有效位置改变。';
    const needle=search.value.trim().toLowerCase();
    const rows=data.rows.filter(row=>(caseStatus.value==='all'||caseStatus.value===row.status)&&row.case_id.toLowerCase().includes(needle));
    if(!rows.some(row=>row.case_id===selected)) selected=rows[0]?.case_id;
    const tbody=get('case-rows');
    tbody.replaceChildren();
    get('visible-count').textContent=rows.length+' / '+summary.total_rows+' 例';
    for(const row of rows) {
      const tr=tbody.insertRow();
      tr.dataset.case=row.case_id;tr.dataset.status=row.status;
      const button=document.createElement('button'), status=document.createElement('small');
      button.type='button';
      button.className='case-button';
      button.textContent=row.sample_id;
      button.setAttribute('aria-pressed',String(row.case_id===selected));
      button.addEventListener('click',()=>{selected=row.case_id;render();get('selected-id').scrollIntoView({block:'nearest'});});
      status.className='case-status';status.textContent=statuses[row.status];
      const cell=tr.insertCell();
      cell.append(button,status);
      const record=row.conditions?.[condition];
      countCell(tr,record?.nominal_overlap??null,row.token_count,'nominal');
      countCell(tr,record?.projection_changed??null,row.token_count,'projection');
      countCell(tr,record?.encoder0_changed??null,row.token_count,'encoder');
    }
    showDetails(rows.find(row=>row.case_id===selected));
  }
  caseStatus.addEventListener('change',render);
  search.addEventListener('input',render);
  render();
})();
</script>
</body></html>'''


def build():
    raw = read(HERE / REPORT, REPORT_SHA)
    data = build_data(json.loads(raw), sha(raw))
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return PAGE.replace('__SPREAD_DATA__', encoded).encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Saved cohort spread page does not reproduce')
    else:
        with output.open('xb') as file:
            file.write(page)
    print(json.dumps(dict(index_html_sha256=sha(page), source_sha256=REPORT_SHA, model_calls=0)))


if __name__ == '__main__':
    main()
