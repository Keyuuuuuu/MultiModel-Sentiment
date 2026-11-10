"""Build the offline A000 classifier replay for the two frozen original A/V cases."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPORT = 'head_readback_R1.json'
REPORT_SHA = '7583773436a91dd086fe681728fc0c7415ad0d679a310242122b0b033e7bf383'
PROTOCOL_SHA = 'e4a3656501b3f3352b3faefdc977114a1ac9330d2023f17f459934ec4dc00376'
INDEPENDENT = 'independent_R1.json'
INDEPENDENT_SHA = '9d8481493986436835a7ea135a7351102b2138ecb5fe1877484d90a023aefa8c'
REPLAYS = {
    'F007': '7d97b1d04f3e2ec0afd458c04a8f340e2360d543617349e6ca8aa5356e5091cd',
    'F021': '10dc4bf6073a5423edf167761d3aed9b2dbe4f817b236de854482dc3dbe4935a',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_file() and path.is_relative_to(HERE.parent), f'Unsafe evidence path {path}')
    expected_size = path.stat().st_size
    require(0 < expected_size <= 3 * 1024 * 1024 and (size is None or expected_size == size),
            f'Unexpected evidence size {path}')
    raw = path.read_bytes()
    require(len(raw) == expected_size and (pin is None or sha(raw) == pin), f'Evidence SHA differs {path}')
    return raw


def replay(short, expected):
    folder = HERE.parent / f'{short}_AUDIO_LAYER_TIME_REPLAY_20261110R1'
    manifest = json.loads(read(folder / 'manifest_R1.json', REPLAYS[short]))
    pin = manifest['files']['index.html']
    read(folder / 'index.html', pin['sha256'], pin['bytes'])
    mapping = manifest['files']['layer_time_R1.json']
    require(mapping['sha256'] == expected['layer_time_sha256'], 'A/V time replay identity differs')
    data = json.loads(read(folder / 'layer_time_R1.json', mapping['sha256'], mapping['bytes']))
    require(data['case_id'] == expected['case_id'] and len(data['tokens']) == 149, 'Valid sequence timeline differs')
    return dict(label=f'{short} 原音画与具名层回放', href=f'../{folder.name}/index.html', sha256=pin['sha256']), len(data['tokens'])


def close(left, right):
    return type(left) in (int, float) and math.isfinite(left) and math.isclose(left, right, rel_tol=0, abs_tol=1e-12)


def bind_case(case, expected, classes, paths, tolerance, short):
    require(all(case[key] == expected[key] for key in ('case_id', 'target_index', 'target_class')) and
            case['sample_id'] in case['case_id'] and classes[case['target_index']] == case['target_class'],
            'Fixed classifier case or class differs')
    original = case['conditions'][0]
    fixed = case['target_index']
    conditions = []
    groups = {group['path']: group for group in case['groups']}
    require(list(groups) == paths[2:] and [condition['path'] for condition in case['conditions']] == paths,
            'Expected five ordinary paths and exactly three synthetic group comparisons')
    for condition in case['conditions']:
        path = condition['path']
        saved, cpu = condition['saved_logits'], condition['replayed_logits']
        require(len(saved) == len(cpu) == len(classes) == 4 and all(math.isfinite(value) for value in [*saved, *cpu]),
                'Invalid saved or CPU four-class logit vector')
        errors = [abs(left - right) for left, right in zip(saved, cpu, strict=True)]
        require(all(error <= tolerance['absolute'] + tolerance['relative'] * abs(value)
                    for error, value in zip(errors, saved, strict=True)) and close(condition['max_abs_error'], max(errors)),
                'Ordinary head replay mismatch')
        saved_delta = original['saved_logits'][fixed] - saved[fixed]
        cpu_delta = original['replayed_logits'][fixed] - cpu[fixed]
        row = dict(path=path, saved=saved, cpu=cpu, max_error=condition['max_abs_error'], saved_delta=saved_delta,
                   cpu_delta=cpu_delta, mean_component=None, std_component=None)
        if path in groups:
            group = groups[path]
            o, m, s, e = (group['corners'][key] for key in ('original', 'replaced_mean', 'replaced_std', 'edited'))
            mean = ((o - m) + (s - e)) / 2
            std = ((o - s) + (m - e)) / 2
            total = mean + std
            require(close(o, original['replayed_logits'][fixed]) and close(e, cpu[fixed]) and
                    close(group['observed_saved_logit_drop'], saved_delta) and close(group['replayed_logit_drop'], cpu_delta) and
                    close(group['mean_component'], mean) and close(group['std_component'], std) and
                    close(group['residual'], cpu_delta - total) and abs(group['residual']) <= 1e-12,
                    'Symmetric component or closure mismatch')
            row.update(mean_component=group['mean_component'], std_component=group['std_component'], component_sum=total,
                       residual=group['residual'], saved_residual=saved_delta - total, mean_only=m, std_only=s)
        conditions.append(row)
    axis_max = max(abs(row[field]) for row in conditions for field in ('saved_delta', 'mean_component', 'std_component')
                   if row[field] is not None)
    link, valid = replay(short, expected)
    return dict(short=short, case_id=case['case_id'], sample_id=case['sample_id'], fixed_class=case['target_class'],
                fixed_index=fixed, classes=classes, valid_positions=valid, replay=link, conditions=conditions, axis_max=axis_max)


def bind(raw):
    report = json.loads(raw)
    protocol = json.loads(read(HERE / 'protocol_R1.json', PROTOCOL_SHA))
    independent_raw = read(HERE / INDEPENDENT, INDEPENDENT_SHA)
    independent = json.loads(independent_raw)
    require(report['protocol_sha256'] == independent['protocol_sha256'] == PROTOCOL_SHA and
            independent['primary_report_sha256'] == sha(raw) and independent['all_checks_passed'] is True and
            report['classes'] == protocol['classes'] == ['ang', 'hap', 'neu', 'sad'] and
            report['parent_run_id'] == protocol['parent']['run_id'] and
            report['checkpoint_sha256'] == protocol['parent']['checkpoint_sha256'], 'Primary or independent head evidence differs')
    expected = protocol['cases']
    paths = protocol['conditions']
    tolerance = protocol['replay_tolerance']
    cases = [bind_case(case, row, report['classes'], paths, tolerance, short)
             for case, row, short in zip(report['cases'], expected, REPLAYS, strict=True)]
    primary = report['summary']
    require([primary[key] for key in ('ordinary_conditions', 'saved_logit_values_checked', 'hybrid_head_forwards', 'comparisons')] ==
            [10, 40, 12, 6] and report['primary_head_forwards'] == 22 and
            all(report[key] == 0 for key in ('backbone_forwards', 'backward_calls', 'gpu_calls', 'validation_tensor_reads')),
            'Primary classifier replay scope differs')
    summary = independent['summary']
    require([summary[key] for key in ('cases', 'ordinary_conditions', 'ordinary_class_logits', 'hybrid_target_logits')] ==
            [2, 10, 40, 12], 'Independent comparison counts differ')
    maximum = summary['max_abs_ordinary_vs_primary']
    require(type(maximum) in (int, float) and math.isfinite(maximum) and maximum >= 0, 'Independent replay error differs')
    return dict(cases=cases, report_sha256=sha(raw), tolerance=tolerance,
                primary_caption=f'CPU 回读四类共 40 个 logit，最大绝对差 {primary["max_saved_logit_absolute_error"]:.6g}；'
                                f'6 个重组对照的最大闭合差 {primary["max_additivity_residual"]:.6g}。',
                independent=dict(link=dict(label='独立 FP64 核验凭证', href=INDEPENDENT, sha256=sha(independent_raw)),
                                 caption=f'独立 FP64 核验通过 · 四类共 40 个普通输出、12 个重组固定类输出 · 普通输出与 CPU 回读的最大绝对差 {maximum:.6g} logit。'))


PAGE = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A000 · 分类头回读</title>
<style>
:root{color-scheme:light dark;--page:light-dark(#f4f6fb,#111622);--panel:light-dark(#fff,#1a2232);--ink:light-dark(#192336,#f0f3f8);--muted:light-dark(#455575,#bbc6dc);--line:light-dark(#cfd8e7,#394662);--plus:light-dark(#086f83,#53bfd2);--minus:light-dark(#9e4725,#f8a576);--focus:light-dark(#6844a5,#c7a9fb)}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1050px;margin:auto;padding:22px 18px}h1,h2,p{margin:0 0 7px}h1{font-size:clamp(22px,4vw,34px);line-height:1.22}h2{font-size:19px}small,.muted{color:var(--muted)}a{color:inherit;text-underline-offset:3px;overflow-wrap:anywhere}
.eyebrow{font-weight:700;color:var(--plus)}.box{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:12px;margin:10px 0;min-width:0}.controls,.proof{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;margin:6px 0}
button{font:inherit;cursor:pointer;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 8px}button[aria-pressed=true]{outline:2px solid var(--plus);outline-offset:-2px}button:focus-visible,a:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
.columns{display:grid;grid-template-columns:minmax(0,1.04fr) minmax(0,1fr);gap:10px}.columns .box{margin:0}
table{width:100%;border-collapse:collapse;table-layout:fixed}th,td{text-align:left;padding:4px 5px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
tr[data-fixed=true]{background:color-mix(in srgb,var(--plus) 9%,transparent)}tr[data-selected=true]{background:color-mix(in srgb,var(--focus) 10%,transparent)}
.metric{display:grid;grid-template-columns:minmax(6em,1fr) minmax(65px,2fr) minmax(62px,.9fr);gap:4px 8px;align-items:center;margin:6px 0;font-variant-numeric:tabular-nums}.metric output{text-align:right;overflow-wrap:anywhere}
.track{height:11px;background:var(--page);border:1px solid var(--line);border-radius:3px;position:relative}.track::after{content:"";width:1px;height:13px;background:var(--ink);position:absolute;left:50%;top:-2px}.track span{position:absolute;top:1px;bottom:1px;background:var(--plus);border-radius:2px}.track span[data-sign=negative]{background:var(--minus)}
.axis{display:flex;justify-content:space-between;gap:5px;font-variant-numeric:tabular-nums}.axis span{overflow-wrap:anywhere}
#closure{font-variant-numeric:tabular-nums}details{margin-top:8px}summary{cursor:pointer}
@media(max-width:690px){main{padding:13px 9px}.box{padding:8px}.columns{grid-template-columns:minmax(0,1fr)}th,td{font-size:13px;padding:4px 3px}.metric{font-size:13px}}
</style></head><body><main>
  <p class="eyebrow">A000 · 两个冻结训练案例</p>
  <h1>分类头如何回应均值与标准差的变化？</h1>
  <p class="muted">先用保存的有效时序位置重新计算均值和总体标准差，方差下限为 10⁻⁵。分量来自在封存分类头的输入端重组两组向量，并对两种替换顺序取平均。</p>
  <section class="box">
    <div id="case-buttons" class="controls" role="group" aria-label="选择案例"></div>
    <div id="condition-buttons" class="controls" role="group" aria-label="选择保存的条件"></div>
    <p id="case-meta"></p>
    <p class="proof"><a id="case-replay">原音画与具名层回放</a><a id="primary-source" href="head_readback_R1.json">分类头原始回读</a><a id="independent-source">独立核验凭证</a></p>
    <p id="primary-status" class="muted"></p><p id="independent-status" class="muted"></p>
  </section>
  <div class="columns">
    <section class="box">
      <h2>四类输出回读</h2>
      <table aria-label="保存与CPU回读的四类logit"><thead><tr><th>类别</th><th>保存 logit</th><th>回读 logit</th><th>绝对差</th></tr></thead>
      <tbody id="logit-rows"></tbody></table>
      <p id="replay-error" class="muted"></p>
    </section>
    <section class="box">
      <h2>固定类别的整窗变化</h2>
      <p class="muted">方向为原条件减所选条件。当前案例的五种条件共享同一横轴，单位为 logit。</p>
      <div id="effect-axis" class="axis text-small"><span></span><span>0</span><span></span></div>
      <div id="effect-bars"></div>
      <p id="closure"></p>
      <details><summary>查看分类头输入的两组重组</summary><div id="hybrid-detail"></div></details>
    </section>
  </div>
  <section class="box">
    <h2>同一案例的五种条件</h2>
    <table aria-label="所有条件下固定类别的有符号分量"><thead><tr><th>条件</th><th>保存 Δ</th><th>均值分量</th><th>标准差分量</th></tr></thead><tbody id="comparison-rows"></tbody></table>
    <p class="muted">以上重组只改变分类头的两组统计输入。音画时间位置和实际置零窗可在原回放查看，类别归因需单独核验。</p>
  </section>
</main>
<script id="head-data" type="application/json">__HEAD_DATA__</script>
<script>
(() => {
  const get=id=>document.getElementById(id), data=JSON.parse(get('head-data').textContent);
  const labels={original:'原条件',identity:'恒等核验',target_zero:'高敏感区置零',low_zero:'低敏感区置零',random_zero:'匹配随机区置零'};
  const classes={ang:'生气',hap:'高兴',neu:'中性',sad:'悲伤'};
  let active=data.cases[0], path='target_zero';
  const cases=get('case-buttons'), conditions=get('condition-buttons');
  function number(value){return value===0?'0':value.toPrecision(8);}
  function signed(value){return value===0?'0':(value<0?'−':'+')+number(Math.abs(value));}
  function link(element,source){
    element.href=source.href;element.dataset.sha256=source.sha256;element.textContent=source.label;
  }
  function button(container,key,text,action) {
    const node=document.createElement('button');node.type='button';node.dataset.value=key;node.textContent=text;
    node.addEventListener('click',action);container.append(node);
  }
  for(const entry of data.cases) button(cases,entry.short,entry.short,()=>{active=entry;render();});
  for(const [key,text] of Object.entries(labels)) button(conditions,key,text,()=>{path=key;render();});
  get('primary-source').dataset.sha256=data.report_sha256;
  get('primary-status').textContent=data.primary_caption;
  link(get('independent-source'),data.independent.link);
  get('independent-status').textContent=data.independent.caption;
  function numberCell(row,key,value,formatter=number) {
    const cell=row.insertCell();cell.dataset.metric=key;cell.dataset.value=value===null?'':String(value);
    cell.textContent=value===null?'—':formatter(value);
  }
  function effect(key,label,value,max) {
    const row=document.createElement('div');row.className='metric';row.dataset.metric=key;
    const title=document.createElement('span');title.textContent=label;
    const track=document.createElement('span');track.className='track';track.setAttribute('aria-hidden','true');
    const bar=document.createElement('span'), extent=max ? Math.abs(value)*50/max : 0;
    bar.dataset.sign=value<0?'negative':value>0?'positive':'zero';
    bar.style.left=(value<0?50-extent:50)+'%';bar.style.width=extent+'%';track.append(bar);
    const output=document.createElement('output');output.dataset.value=String(value);output.textContent=signed(value);
    row.append(title,track,output);get('effect-bars').append(row);
  }
  function render() {
    for(const node of cases.children) node.setAttribute('aria-pressed',String(node.dataset.value===active.short));
    for(const node of conditions.children) node.setAttribute('aria-pressed',String(node.dataset.value===path));
    const row=active.conditions.find(item=>item.path===path);
    get('case-meta').textContent=active.sample_id+' · 固定类别 '+classes[active.fixed_class]+' / '+active.fixed_class+
      ' · '+active.valid_positions+' 个有效位置';
    get('case-meta').dataset.case=active.case_id;
    link(get('case-replay'),active.replay);
    const body=get('logit-rows');body.replaceChildren();
    for(const [i,code] of active.classes.entries()) {
      const tr=body.insertRow();tr.dataset.class=code;tr.dataset.fixed=String(i===active.fixed_index);
      tr.insertCell().textContent=(classes[code]||code)+' / '+code;
      numberCell(tr,'saved',row.saved[i]);numberCell(tr,'cpu',row.cpu[i]);numberCell(tr,'abs_error',Math.abs(row.cpu[i]-row.saved[i]));
    }
    const maxError=get('replay-error');maxError.dataset.value=String(row.max_error);
    maxError.textContent='本条件四类最大绝对差 '+number(row.max_error)+' logit。逐类容差 '+data.tolerance.absolute.toExponential()+
      ' + '+data.tolerance.relative.toExponential()+' × |保存值|。';
    const max=active.axis_max, axis=get('effect-axis');
    axis.dataset.max=String(max);
    axis.firstElementChild.textContent=signed(-max);
    axis.lastElementChild.textContent=signed(max);
    get('effect-bars').replaceChildren();
    effect('saved_delta','保存 Δ',row.saved_delta,max);
    const closure=get('closure');
    const hybrid=get('hybrid-detail');hybrid.replaceChildren();
    closure.dataset.cpuDelta=String(row.cpu_delta);
    for(const key of ['sum','residual','savedResidual']) delete closure.dataset[key];
    hybrid.parentElement.hidden=row.mean_component===null;
    if(row.mean_component===null) {
      closure.textContent='回读 Δ '+signed(row.cpu_delta)+' logit。重组分量见三种置零条件。';
    } else {
      effect('mean_component','均值分量',row.mean_component,max);
      effect('std_component','标准差分量',row.std_component,max);
      closure.dataset.sum=String(row.component_sum);
      closure.dataset.residual=String(row.residual);closure.dataset.savedResidual=String(row.saved_residual);
      closure.textContent='分量和 '+signed(row.component_sum)+' · 回读 Δ '+signed(row.cpu_delta)+
        ' · 回读减分量和 '+signed(row.residual)+' · 保存减分量和 '+signed(row.saved_residual)+' logit';
      for(const [key,label] of [['mean_only','替换均值、保留原标准差'],['std_only','替换标准差、保留原均值']]) {
        const p=document.createElement('p');p.dataset.hybrid=key;p.dataset.value=String(row[key]);
        p.textContent=label+' · 固定类 logit '+number(row[key]);hybrid.append(p);
      }
    }
    const comparison=get('comparison-rows');comparison.replaceChildren();
    for(const entry of active.conditions) {
      const tr=comparison.insertRow();tr.dataset.condition=entry.path;tr.dataset.selected=String(entry.path===path);
      tr.insertCell().textContent=labels[entry.path];
      numberCell(tr,'saved_delta',entry.saved_delta,signed);
      numberCell(tr,'mean_component',entry.mean_component,signed);
      numberCell(tr,'std_component',entry.std_component,signed);
    }
  }
  render();
})();
</script></body></html>'''


def build():
    raw = read(HERE / REPORT, REPORT_SHA)
    encoded = json.dumps(bind(raw), ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return PAGE.replace('__HEAD_DATA__', encoded).encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Saved classifier head viewer does not reproduce')
    else:
        with output.open('xb') as stream:
            stream.write(page)
    print(json.dumps(dict(index_html_sha256=sha(page), head_readback_sha256=REPORT_SHA)))


if __name__ == '__main__':
    main()
