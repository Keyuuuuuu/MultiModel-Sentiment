"""Build an offline view of squared activation differences from frozen A000 tensors."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median


HERE = Path(__file__).resolve().parent
SPREAD = HERE.parent / 'FROZEN_AUDIO_LAYER_SPREAD_20261110R1'
SPREAD_MANIFEST_SHA = 'c729df432a90012f40cb35593b2d8b54965fffbaddaa15c3822698cd9a59b72e'
REPORT = 'layer_magnitude_R1.json'
REPORT_SHA = '8a78d5b7a35efb43829eed4f70704618a8d6c72a93c3fb63c76af48d947566a8'
PATHS = ('target_zero', 'low_zero', 'random_zero')
LAYERS = {'projection': 'backbone.feature_projection.projection', 'encoder0': 'backbone.encoder.layers.0'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_file() and path.is_relative_to(HERE.parent), f'Unsafe evidence source {path}')
    size_now = path.stat().st_size
    require(0 < size_now <= 4 * 1024 * 1024 and (size is None or size_now == size), f'Unexpected evidence size {path}')
    raw = path.read_bytes()
    require(len(raw) == size_now and (pin is None or sha(raw) == pin), f'Evidence SHA differs {path}')
    return raw


def source_member(manifest, name):
    pin = manifest['files'][name]
    return read(SPREAD / name, pin['sha256'], pin['bytes'])


def close(actual, expected):
    return actual is None if expected is None else (
        type(actual) in (int, float) and math.isfinite(actual) and math.isclose(actual, expected, rel_tol=2e-12, abs_tol=1e-14))


def bind_layer(layer, key, total, inside):
    values = layer['token_squared_l2']
    require(layer['name'] == LAYERS[key] and len(values) == total and
            all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in values),
            f'Invalid squared activation series for {key}')
    inside_sum = math.fsum(value for index, value in enumerate(values) if index in inside)
    outside_sum = math.fsum(value for index, value in enumerate(values) if index not in inside)
    inside_count, outside_count = len(inside), total - len(inside)
    summed = inside_sum + outside_sum
    expect = dict(energy_inside=inside_sum, energy_outside=outside_sum, energy_total=summed,
                  outside_energy_fraction=outside_sum / summed if summed else None,
                  inside_token_count=inside_count, outside_token_count=outside_count,
                  mean_squared_l2_inside=inside_sum / inside_count if inside_count else None,
                  mean_squared_l2_outside=outside_sum / outside_count if outside_count else None)
    require(all(close(layer[field], value) for field, value in expect.items()), f'Partition reduction differs for {key}')
    return {field: layer[field] for field in ('token_squared_l2', *expect)}


def bind(raw):
    report = json.loads(raw)
    manifest = json.loads(read(SPREAD / 'manifest_R1.json', SPREAD_MANIFEST_SHA))
    page = source_member(manifest, 'index.html')
    base = json.loads(re.findall(rb'<script id="spread-data" type="application/json">([^<]+)</script>', page)[0])
    spread_raw = source_member(manifest, 'layer_spread_R1.json')
    spread = json.loads(spread_raw)
    require(len(report['rows']) == len(base['rows']) == len(spread['rows']) == 32, 'Frozen cohort row count differs')
    rows = []
    samples = {(path, key): [] for path in PATHS for key in LAYERS}
    for current, old, links in zip(report['rows'], spread['rows'], base['rows'], strict=True):
        require(all(current[key] == old[key] == links[key] for key in ('case_id', 'sample_id', 'status', 'partition', 'target_class')) and
                current['link'] == old['link'], 'Frozen case identity differs')
        readback = current['readback']
        derived = None
        if current['status'] == 'complete':
            denominator = readback['token_count']
            require(denominator == old['readback']['token_count'] == links['token_count'] and type(denominator) is int and denominator > 0,
                    'Valid case position count differs')
            derived = {}
            for path in PATHS:
                condition = readback['conditions'][path]
                inside = condition['nominal_overlap_indices']
                require(inside == old['readback']['conditions'][path]['nominal_overlap_indices'], 'Nominal overlap differs')
                bound = {key: bind_layer(condition['layers'][key], key, denominator, set(inside)) for key in LAYERS}
                derived[path] = dict(inside=inside, layers=bound)
                for key, layer in bound.items():
                    value = layer['outside_energy_fraction']
                    if value is not None:
                        samples[path, key].append(value)
        else:
            require(readback is None, 'Excluded or withheld case has unexpected activation data')
        keys = ('case_id', 'sample_id', 'partition', 'status', 'target_class', 'reason', 'token_count',
                'model', 'media', 'media_kind', 'numeric', 'detail')
        rows.append({key: links[key] for key in keys} | {'magnitude': derived})
    by_condition = {}
    for path in PATHS:
        by_condition[path] = {}
        for key in LAYERS:
            values = samples[path, key]
            saved = report['summary']['by_condition'][path][key]['case_outside_fraction_median']
            require(close(saved, median(values) if values else None), 'Saved case-median differs')
            by_condition[path][key] = dict(median=saved, observed_cases=len(values))
    overall = {}
    for key in LAYERS:
        values = [value for path in PATHS for value in samples[path, key]]
        saved = report['summary']['overall'][key]['case_outside_fraction_median']
        require(close(saved, median(values) if values else None), 'Saved case-condition median differs')
        overall[key] = dict(median=saved, observed_cases=len(values))
    return dict(rows=rows, by_condition=by_condition, overall=overall, report_sha256=sha(raw),
                spread_link=dict(label='有效位置数与逐位变化回读', href=f'../{SPREAD.name}/index.html', sha256=sha(page)),
                evidence_link=base['evidence_link'])


PAGE = '''<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A000 冻结队列 · 激活平方差</title>
<style>
:root{color-scheme:light dark;--page:light-dark(#f4f6fb,#111622);--panel:light-dark(#fff,#1a2232);--ink:light-dark(#192336,#f0f3f8);--muted:light-dark(#455575,#bbc6dc);--line:light-dark(#cfd8e7,#394662);--curve:light-dark(#086f83,#53bfd2);--overlap:light-dark(#e9bc86,#6e482b);--cursor:light-dark(#542e99,#ddc6ff)}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1150px;margin:auto;padding:24px 20px}h1,h2,h3,p{margin:0 0 7px}h1{font-size:clamp(22px,4vw,33px);line-height:1.22}h2{font-size:19px}h3{font-size:16px}small,.muted{color:var(--muted)}a{color:inherit;text-underline-offset:3px;overflow-wrap:anywhere}
.eyebrow{font-weight:700;color:var(--curve)}.box,.chart{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:11px;min-width:0}.box{margin:11px 0}
.toolbar,.proof{display:flex;flex-wrap:wrap;align-items:center;gap:7px 12px}.toolbar{margin:7px 0}.toolbar select,.toolbar button{font:inherit;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 8px;max-width:100%}
button{cursor:pointer}button[aria-pressed=true]{outline:2px solid var(--curve);outline-offset:-2px}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--cursor);outline-offset:2px}
table{width:100%;border-collapse:collapse;table-layout:fixed}th,td{text-align:left;padding:4px 5px;border-bottom:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}
.charts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}.plot{display:block;width:100%;height:auto;cursor:crosshair;border:1px solid var(--line);border-radius:4px}.plot .base{stroke:var(--line)}.plot .band{fill:var(--overlap);opacity:.52}.plot .series{fill:none;stroke:var(--curve);stroke-width:1.5;vector-effect:non-scaling-stroke}.plot .marker{stroke:var(--cursor);stroke-width:1.4;vector-effect:non-scaling-stroke}
.chart dl{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:3px 5px;margin:5px 0 0;font-size:13px}.chart dd{margin:0;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}.chart dt{color:var(--muted)}.chart .token-reading{margin:4px 0 0}
#case-heading{overflow-wrap:anywhere}#token-picker{flex:1 1 180px;min-width:100px;max-width:340px}#common-scale,#token-position{font-variant-numeric:tabular-nums}.swatch{display:inline-block;width:.8em;height:.8em;background:var(--overlap);vertical-align:baseline;border:1px solid var(--line)}
@media(max-width:690px){main{padding:13px 9px}.box,.chart{padding:8px}.charts{grid-template-columns:minmax(0,1fr)}th,td{font-size:13px}}
</style></head>
<body><main>
  <p class="eyebrow">A000 · 冻结训练队列</p>
  <h1>前端卷积覆盖之外，激活变化有多大？</h1>
  <p class="muted">对每个有效位置，计算置零条件和原条件的 1,024 个激活分量之差，平方后相加。曲线单位为激活值²。阴影标出前端卷积输入覆盖与置零窗相交的位置。</p>
  <p id="cohort-counts"></p>
  <section class="box">
    <h2>跨案例中位数</h2>
    <p class="muted">先在每次实际置零中计算覆盖外平方差占该层总平方差的比例。按条件取案例中位数，合看一行汇集案例与条件。分层阅读，类别归因需单独核验。</p>
    <table aria-label="覆盖外平方差占比的跨案例中位数"><thead><tr><th>置零条件</th><th>投影层</th><th>首编码层</th></tr></thead>
    <tbody id="cohort-medians"></tbody></table>
    <p class="proof"><a id="magnitude-source" href="layer_magnitude_R1.json">逐位置与分区原始回读</a><a id="spread-source">有效位置数与逐位变化回读</a><a id="evidence-source">冻结队列证据入口</a></p>
  </section>
  <section class="box">
    <div class="toolbar">
      <label for="case-status">状态</label><select id="case-status"><option value="all">全部 32 例</option><option value="complete">训练完成</option><option value="excluded_quality_gate">训练排除</option><option value="withheld">验证暂缓</option></select>
      <label for="case-select">案例</label><select id="case-select"></select>
    </div>
    <h2 id="case-heading"></h2><p id="case-state" class="muted"></p><p id="case-links" class="proof"></p>
    <div id="response" hidden>
      <div class="toolbar" id="layer-buttons" role="group" aria-label="选择具名层"></div>
      <p id="common-scale"></p>
      <p class="muted"><span class="swatch"></span> 前端卷积相交位置。首编码层可利用整个输入窗，覆盖外按位置索引。</p>
      <div class="toolbar">
        <label for="token-picker">读取位置</label><input id="token-picker" type="range" min="0" step="1" value="0">
        <output id="token-position" for="token-picker"></output>
      </div>
      <div id="charts" class="charts"></div>
    </div>
  </section>
</main>
<script id="magnitude-data" type="application/json">__MAGNITUDE_DATA__</script>
<script>
(() => {
  const get=id=>document.getElementById(id), data=JSON.parse(get('magnitude-data').textContent);
  const paths={target_zero:'高敏感区置零',low_zero:'低敏感区置零',random_zero:'匹配随机区置零'};
  const layers={projection:'投影层',encoder0:'首编码层'};
  const statuses={complete:'训练完成',excluded_quality_gate:'训练排除',withheld:'验证暂缓'};
  const filter=get('case-status'), selector=get('case-select'), range=get('token-picker');
  const charts=get('charts'), ns='http://www.w3.org/2000/svg';
  const x0=6,x1=594,y0=9,y1=119;
  let layer='projection', current=null, token=0, chartControls=[];
  function link(element,source) {
    element.href=source.href;element.dataset.sha256=source.sha256;element.textContent=source.label;
  }
  function num(value) {return value===null?'—':value===0?'0':value.toPrecision(6);}
  function share(value) {
    if(value===null) return '—';
    if(value===0) return '0%';
    const pct=100*value;
    return (pct<.01?pct.toPrecision(4):pct.toFixed(2))+'%';
  }
  get('magnitude-source').dataset.sha256=data.report_sha256;
  link(get('spread-source'),data.spread_link);
  link(get('evidence-source'),data.evidence_link);
  const n=status=>data.rows.filter(row=>row.status===status).length;
  get('cohort-counts').textContent=n('complete')+' 例训练完成 · '+n('complete')*Object.keys(paths).length+
    ' 次实际置零 · '+n('excluded_quality_gate')+' 例训练排除 · '+n('withheld')+' 例验证暂缓';
  for(const [key,label] of Object.entries({...paths,overall:'三条件合看'})) {
    const tr=get('cohort-medians').insertRow();tr.dataset.condition=key;
    tr.insertCell().textContent=label;
    for(const name of Object.keys(layers)) {
      const result=(key==='overall'?data.overall:data.by_condition[key])[name], cell=tr.insertCell();
      cell.dataset.layer=name;
      cell.dataset.value=result.median===null?'':String(result.median);
      cell.textContent=share(result.median)+' · '+result.observed_cases+(key==='overall'?' 次':' 例');
    }
  }
  for(const [name,label] of Object.entries(layers)) {
    const button=document.createElement('button');
    button.type='button';button.dataset.layer=name;button.textContent=label;
    button.addEventListener('click',()=>{layer=name;renderCharts();});
    get('layer-buttons').append(button);
  }

  function svgElement(tag,attrs) {
    const node=document.createElementNS(ns,tag);
    for(const [key,value] of Object.entries(attrs)) node.setAttribute(key,String(value));
    return node;
  }
  function x(index,total) {return x0+(x1-x0)*index/Math.max(1,total-1);}
  function bands(svg,inside,total) {
    let start=0;
    for(let i=0;i<inside.length;i++) {
      if(i+1<inside.length&&inside[i+1]===inside[i]+1) continue;
      const left=x(Math.max(0,inside[start]-.5),total), right=x(Math.min(total-1,inside[i]+.5),total);
      svg.append(svgElement('rect',{class:'band',x:left,y:y0,width:right-left,height:y1-y0,
        'data-first':inside[start],'data-last':inside[i]}));
      start=i+1;
    }
  }
  function metrics(list,name,label,value,formatter=num) {
    const term=document.createElement('dt'), text=document.createElement('dd');
    term.textContent=label;text.textContent=formatter(value);text.dataset.metric=name;
    text.dataset.value=value===null?'':String(value);list.append(term,text);
  }
  function updateToken() {
    range.value=String(token);
    get('token-position').textContent='#'+token+' / '+(current.token_count-1);
    for(const item of chartControls) {
      const location=x(token,current.token_count);
      item.marker.setAttribute('x1',location);item.marker.setAttribute('x2',location);
      const value=item.values[token];
      item.reading.dataset.index=String(token);
      item.reading.dataset.value=String(value);
      item.reading.textContent='位置 #'+token+' · '+num(value)+' 激活值² · '+(item.inside.has(token)?'覆盖相交':'覆盖外');
    }
  }
  function renderCharts() {
    charts.replaceChildren();chartControls=[];
    for(const button of get('layer-buttons').children) button.setAttribute('aria-pressed',String(button.dataset.layer===layer));
    const count=current.token_count, dataByPath=current.magnitude;
    const peak=Math.max(...Object.values(dataByPath).flatMap(condition=>condition.layers[layer].token_squared_l2));
    get('common-scale').dataset.yMax=String(peak);
    get('common-scale').textContent=layers[layer]+' · 三个条件共享纵轴 0–'+num(peak)+' 激活值² · '+count+' 个有效位置';
    range.max=String(count-1);
    for(const [key,label] of Object.entries(paths)) {
      const record=dataByPath[key], result=record.layers[layer], values=result.token_squared_l2;
      const card=document.createElement('article');card.className='chart';card.dataset.condition=key;
      const heading=document.createElement('h3');heading.textContent=label;
      const svg=svgElement('svg',{class:'plot',viewBox:'0 0 600 128',role:'img','aria-label':label+'每位置平方差',
        'data-y-max':peak,'data-token-count':count});
      bands(svg,record.inside,count);
      svg.append(svgElement('line',{class:'base',x1:x0,x2:x1,y1:y1,y2:y1}));
      const points=values.map((value,index)=>x(index,count)+','+(y1-(y1-y0)*value/(peak||1))).join(' ');
      svg.append(svgElement('polyline',{class:'series',points}));
      const marker=svgElement('line',{class:'marker',y1:y0,y2:y1});svg.append(marker);
      svg.addEventListener('click',event=>{
        const rect=svg.getBoundingClientRect(), scaled=600*(event.clientX-rect.left)/rect.width;
        token=Math.max(0,Math.min(count-1,Math.round((count-1)*(scaled-x0)/(x1-x0))));
        updateToken();
      });
      const reading=document.createElement('p');reading.className='token-reading muted';
      const list=document.createElement('dl');
      metrics(list,'energy_inside','相交区平方差和',result.energy_inside);
      metrics(list,'energy_outside','覆盖外平方差和',result.energy_outside);
      metrics(list,'outside_energy_fraction','覆盖外占比',result.outside_energy_fraction,share);
      metrics(list,'mean_squared_l2_inside','相交区每位置均值',result.mean_squared_l2_inside);
      metrics(list,'mean_squared_l2_outside','覆盖外每位置均值',result.mean_squared_l2_outside);
      const partition=document.createElement('small');
      partition.textContent='相交 '+result.inside_token_count+' · 覆盖外 '+result.outside_token_count+' 个位置';
      card.append(heading,svg,reading,partition,list);charts.append(card);
      chartControls.push({marker,reading,values,inside:new Set(record.inside)});
    }
    updateToken();
  }
  function selectCase(id) {
    current=data.rows.find(row=>row.case_id===id);
    token=0;
    get('case-heading').textContent=current.sample_id;
    get('case-heading').dataset.case=current.case_id;
    get('case-heading').dataset.status=current.status;
    get('case-state').textContent=statuses[current.status]+' · 固定类 '+current.target_class+
      (current.reason&&current.status!=='complete'?' · '+current.reason:'');
    const links=get('case-links');links.replaceChildren();
    for(const [key,source] of Object.entries({model:current.model,media:current.media,numeric:current.numeric,case:current.detail})) {
      if(!source) continue;
      const anchor=document.createElement('a');anchor.dataset.evidence=key;link(anchor,source);links.append(anchor);
    }
    get('response').hidden=!current.magnitude;
    if(current.magnitude) renderCharts();
    else {charts.replaceChildren();chartControls=[];}
  }
  function options(preferred) {
    const rows=data.rows.filter(row=>filter.value==='all'||row.status===filter.value);
    selector.replaceChildren();
    for(const row of rows) {
      const option=document.createElement('option');
      option.value=row.case_id;option.textContent=row.sample_id+' · '+statuses[row.status];selector.append(option);
    }
    selector.value=rows.some(row=>row.case_id===preferred)?preferred:rows[0].case_id;
    selectCase(selector.value);
  }
  selector.addEventListener('change',()=>selectCase(selector.value));
  filter.addEventListener('change',()=>options(current.case_id));
  range.addEventListener('input',()=>{token=Number(range.value);updateToken();});
  options(data.rows.find(row=>row.sample_id==='Ses03F_impro02_F007')?.case_id);
})();
</script>
</body></html>'''


def build():
    raw = read(HERE / REPORT, REPORT_SHA)
    encoded = json.dumps(bind(raw), ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return PAGE.replace('__MAGNITUDE_DATA__', encoded).encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Saved magnitude view does not reproduce')
    else:
        with output.open('xb') as file:
            file.write(page)
    print(json.dumps(dict(index_html_sha256=sha(page), magnitude_sha256=REPORT_SHA, model_calls=0)))


if __name__ == '__main__':
    main()
