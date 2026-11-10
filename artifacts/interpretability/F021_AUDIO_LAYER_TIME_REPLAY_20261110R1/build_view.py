"""Join independently checked F021 layer time anchors to the sealed A/V replay."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'F021_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
BASE_MANIFEST_SHA = '4d9c1193a49d35d6402c452efb94e6b70bf8ab6c6859f3f29243898b4545bda4'
BASE_PAGE_SHA = '1f613394e032e7b3bfe47b0ff57b649b271f73a9b299ae7d6e2ed7d3fa8e7f3e'
MODEL_SHA = '6e0b5e8a8d3b05cb5c7fc657a61c8e158b09fd0c3cd8e57d67b79c0881615b9d'
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
TEMPORAL = ('backbone.feature_projection.projection', 'backbone.encoder.layers.0')
REPORT = 'layer_time_R1.json'
REPORT_SHA = 'f129bbeb65ccdb093591d2df4bf9175ee15d3c59d487700164bd586f129f361d'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, *, pin=None, size=None):
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(HERE.parent),
            f'Unsafe or missing source {path}')
    raw = path.read_bytes()
    require(0 < len(raw) <= 2 * 1024 * 1024 and (size is None or len(raw) == size) and
            (pin is None or sha(raw) == pin), f'Source size or digest differs {path}')
    return raw


def script_text(page, name):
    matches = re.findall(fr'<script id="{name}" type="application/json">([^<]+)</script>', page)
    require(len(matches) == 1, f'Expected one embedded source {name}')
    return matches[0]


def replace_once(page, before, after):
    require(page.count(before) == 1, f'Expected one saved renderer hook {before[:55]}')
    return page.replace(before, after, 1)


def bind_mapping(payload, raw):
    report = json.loads(raw)
    require(payload['case_id'] == report['case_id'] == CASE and payload['sample_id'] == report['sample_id'] and
            report['model_payload_sha256'] == MODEL_SHA and report['sample_rate'] == payload['audio']['sample_rate'] == 16000 and
            report['clip_duration_s'] == 3 and report['clip_end_sample'] == 48000 and
            report['covered_end_sample_exclusive'] == 47760 and report['model_calls'] == 0 and
            report['physical_lip_synchrony_verified'] is False and report['trained_visual_parent_bound'] is False,
            'Layer mapping sample, A000 payload, or fixed clip differs')
    origin = payload['original_audio']['first_source_sample']
    require(origin == 28960 and payload['original_audio']['last_source_sample_exclusive'] == 76960,
            'Saved source audio crop differs')
    tokens = report['tokens']
    require(len(tokens) == 149, 'Expected all 149 real sequence positions')
    for index, token in enumerate(tokens):
        start, end = index * 320, index * 320 + 400
        center = (start + 199.5) / 16000
        f32_center = struct.unpack('<f', struct.pack('<f', center))[0]
        require(token['index'] == index and [token['start_sample'], token['end_sample_exclusive']] == [start, end] and
                [token['utterance_start_sample'], token['utterance_end_sample_exclusive']] == [origin + start, origin + end] and
                token['time_s'] == center and token['saved_anchor_s'] == f32_center, f'Layer input time anchor differs at {index}')
    conditions = report['conditions']
    require([row['path'] for row in conditions] == payload['path_order'], 'Saved condition order differs')
    for derived, saved in zip(conditions, payload['paths'], strict=True):
        window = derived['window']
        overlap = [token['index'] for token in tokens if window is not None and
                   token['start_sample'] < window['end_sample_exclusive'] and
                   window['start_sample'] < token['end_sample_exclusive']]
        require(overlap == derived['nominally_overlapping_token_indices'], 'Intervention overlap differs')
        require(derived['path'] == saved['path'] and [item['name'] for item in derived['modules']] ==
                [item['name'] for item in saved['modules']] == [*TEMPORAL, 'classifier'], 'Saved named layers differ')
        for module, base in zip(derived['modules'], saved['modules'], strict=True):
            temporal = base['name'] in TEMPORAL
            require(module['temporal'] is temporal and module['raw_tensor_sha256'] == base['sha256'] and
                    module['shape'] == base['shape'] and module['preview_row_index_ranges'] ==
                    (base['row_index_ranges'] if temporal else None), f"Named layer identity differs {base['name']}")
            if temporal:
                rms = module['token_rms']
                changed = module['changed_token_indices']
                require(base['shape'] == [1, 149, 1024] and len(rms) == 149 and
                        all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in rms) and
                        all(type(index) is int and 0 <= index < 149 for index in changed) and
                        changed == sorted(set(changed)),
                        'Temporal tensor or per-token RMS values differ')
            else:
                require(base['shape'] == [1, 4] and not module['token_rms'], 'Classifier must remain clip level')
    return {key: report[key] for key in ('case_id', 'sample_rate', 'clip_duration_s', 'clip_end_sample',
                                         'covered_end_sample_exclusive', 'tokens', 'conditions')} | {'report_sha256': sha(raw)}


CANVAS = '''<div id="f021-layer-map-canvas">
        <canvas id="cc-layer" height="200" role="img" aria-label="当前条件独立保存的内部响应矩阵，属于激活而非类别归因"></canvas>
        <span id="f021-preview-row-outline" hidden aria-hidden="true"></span>
      </div>'''

PANEL = '''<style>
#f021-layer-map-canvas{position:relative}
#f021-preview-row-outline{position:absolute;inset-inline:0;box-sizing:border-box;border:2px solid var(--foreground);pointer-events:none}
#cc-layer[data-token-seek="true"]{cursor:pointer}
#f021-layer-time{display:grid;gap:5px;min-width:0}
#f021-layer-time p{margin:0}
#f021-layer-controls{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
#f021-token-select{max-width:100%}
#f021-token-track{position:relative;height:14px;border:1px solid var(--border);border-radius:3px}
#f021-token-support{position:absolute;top:0;height:100%;box-sizing:border-box;border:1px solid var(--foreground);background:var(--viz-series-1)}
#f021-uncovered-tail{position:absolute;top:0;right:0;height:100%;border-left:1px dashed var(--foreground)}
</style>
<div id="f021-layer-time" aria-label="具名层时间定位">
  <p id="f021-layer-time-status" class="text-small"></p>
  <div id="f021-layer-controls" class="text-small" hidden>
    <label for="f021-token-select">定位原时序位置</label>
    <select id="f021-token-select" aria-describedby="f021-layer-time-status"></select>
    <button id="f021-token-jump" class="btn" type="button">跳到中心</button>
  </div>
  <div id="f021-token-track" role="img" aria-label="三秒输入窗内的卷积覆盖" hidden>
    <span id="f021-token-support" hidden></span><span id="f021-uncovered-tail"></span>
  </div>
  <p id="f021-token-detail" class="text-small"></p>
  <p id="f021-layer-effect" class="text-small" hidden></p>
  <p id="f021-layer-time-scope" class="text-small"></p>
  <p class="text-small"><a id="f021-layer-time-source" href="layer_time_R1.json">读取时间映射与张量核验</a></p>
</div>'''


SCRIPT = '''<script>(() => {
  const get=id=>document.getElementById(id);
  const root=get('endpoint-cohort-controls'), panel=get('f021-layer-time'), canvas=get('cc-layer');
  const slider=get('cc-time'), audio=get('cc-player'), rowOutline=get('f021-preview-row-outline');
  const controls=get('f021-layer-controls'), chooser=get('f021-token-select'), track=get('f021-token-track');
  const support=get('f021-token-support'), detail=get('f021-token-detail'), scope=get('f021-layer-time-scope');
  const effect=get('f021-layer-effect');
  const data=JSON.parse(get('f021-layer-time-data').textContent);
  const conditions=new Map(data.conditions.map(condition=>[condition.path,condition]));
  const encoder='backbone.encoder.layers.0';
  let module=null;
  get('f021-layer-time-source').dataset.sha256=data.report_sha256;
  get('f021-uncovered-tail').style.width=100*(data.clip_end_sample-data.covered_end_sample_exclusive)/data.clip_end_sample+'%';
  const empty=document.createElement('option');
  empty.value='';
  empty.textContent='当前无覆盖位置';
  empty.disabled=true;
  chooser.append(empty);
  for(const token of data.tokens) {
    const option=document.createElement('option');
    option.value=String(token.index);
    option.textContent='#'+token.index+' · '+token.time_s.toFixed(6)+' s';
    chooser.append(option);
  }

  function jump(index) {
    const token=data.tokens[index];
    if(!module?.temporal||!token) return;
    audio.pause();
    slider.value=String(token.time_s);
    slider.dispatchEvent(new Event('input',{bubbles:true}));
    slider.dispatchEvent(new Event('change',{bubbles:true}));
  }
  function tokenAt(time) {
    const sample=time*data.sample_rate;
    let best=null, bestDistance=Infinity;
    for(const token of data.tokens) {
      if(time<token.start_sample/data.sample_rate||time>=token.end_sample_exclusive/data.sample_rate) continue;
      const center=(token.start_sample+token.end_sample_exclusive-1)/2;
      const distance=Math.abs(sample-center);
      if(distance<bestDistance-1e-9) {
        best=token;
        bestDistance=distance;
      }
    }
    return best;
  }
  function paint(path,name,time) {
    const condition=conditions.get(path);
    module=condition?.modules.find(item=>item.name===name);
    const temporal=module?.temporal===true;
    const token=temporal ? tokenAt(time) : null;
    const row=token ? module.preview_row_index_ranges.findIndex(([lo,hi])=>lo<=token.index&&token.index<hi) : -1;
    panel.dataset.state=temporal ? (token ? 'temporal' : 'uncovered') : (name==='classifier' ? 'clip-level' : 'saved-sequence');
    panel.dataset.path=path;
    panel.dataset.module=name;
    panel.dataset.token=token ? String(token.index) : '';
    panel.dataset.previewRow=row<0 ? '' : String(row);
    canvas.dataset.tokenSeek=String(temporal);
    controls.hidden=!temporal;
    track.hidden=!temporal;
    rowOutline.hidden=row<0;
    support.hidden=!token;
    support.dataset.startSample=token ? String(token.start_sample) : '';
    support.dataset.endSampleExclusive=token ? String(token.end_sample_exclusive) : '';
    chooser.value=token ? String(token.index) : '';
    get('f021-token-jump').disabled=!token;
    detail.textContent='';
    scope.textContent='';
    effect.hidden=!temporal;
    effect.dataset.changedCount='';
    effect.dataset.nominalOverlapCount='';
    const status=get('f021-layer-time-status');
    if(!temporal) {
      status.textContent=name==='classifier' ? '分类器是固定 3 秒的整窗输出，无时间行。' : '有效时序表示保留原有时间标记。';
      return;
    }
    scope.textContent=name===encoder ?
      '这一层沿用卷积位置。自注意力可利用整个输入窗，框内仅标示该位置的前端卷积覆盖。' :
      '框内标示该位置的前端卷积覆盖。各条件先做整窗归一化，再执行登记的置零操作。';
    const changed=module.changed_token_indices.length, overlap=condition.nominally_overlapping_token_indices.length;
    effect.dataset.changedCount=String(changed);
    effect.dataset.nominalOverlapCount=String(overlap);
    effect.textContent='相对原条件，实测 '+changed+'/'+data.tokens.length+' 个位置的张量发生变化。'+
      (condition.window ? '置零窗与 '+overlap+' 个位置的前端卷积覆盖相交。' : '当前条件无置零窗。');
    if(!token) {
      status.textContent='2.985–3.000 s 的末尾 240 个样本没有卷积位置覆盖。';
      get('cc-layer-selection').textContent='当前时刻没有具名层时间标记。';
      return;
    }
    const count=module.preview_row_index_ranges.length;
    rowOutline.style.top=100*row/count+'%';
    rowOutline.style.height=100/count+'%';
    support.style.left=100*token.start_sample/data.clip_end_sample+'%';
    support.style.width=100*(token.end_sample_exclusive-token.start_sample)/data.clip_end_sample+'%';
    status.textContent='点击热图行可跳到该行靠中间的真实位置。拖动共用时间轴时，框选覆盖当前时刻且中心最近的位置。';
    const [lo,hi]=module.preview_row_index_ranges[row];
    const location='位置 #'+token.index+' · 中心 '+token.time_s.toFixed(8)+' s · 热图第 '+(row+1)+' 行（位置 '+lo+'–'+(hi-1)+'）';
    detail.textContent=location+' · 输入样本 ['+token.start_sample+', '+token.end_sample_exclusive+
      ') · 原录音样本 ['+token.utterance_start_sample+', '+token.utterance_end_sample_exclusive+
      ') · 该位置张量 RMS '+module.token_rms[token.index].toPrecision(6)+
      (module.changed_token_indices.includes(token.index) ? ' · 相对原条件有变化' : ' · 相对原条件未变化');
    get('cc-layer-selection').textContent=location;
  }
  canvas.addEventListener('click',event=>{
    if(!module?.temporal) return;
    const bounds=canvas.getBoundingClientRect(), ranges=module.preview_row_index_ranges;
    const index=Math.min(ranges.length-1,Math.max(0,Math.floor((event.clientY-bounds.top)/bounds.height*ranges.length)));
    const [lo,hi]=ranges[index];
    jump(lo+Math.floor((hi-lo-1)/2));
  });
  chooser.addEventListener('change',()=>{if(chooser.value!=='') jump(Number(chooser.value));});
  get('f021-token-jump').addEventListener('click',()=>{if(chooser.value!=='') jump(Number(chooser.value));});
  root.addEventListener('f021:layer-position',event=>paint(event.detail.path,event.detail.module,event.detail.time));
  paint(canvas.dataset.path,canvas.dataset.module,Number(slider.value));
})();</script>'''


def build():
    manifest = json.loads(read(BASE / 'manifest_R1.json', pin=BASE_MANIFEST_SHA))
    entry = manifest['files']['index.html']
    require(entry['sha256'] == BASE_PAGE_SHA, 'Prior F021 replay membership differs')
    page = read(BASE / 'index.html', pin=BASE_PAGE_SHA, size=entry['bytes']).decode('utf-8')
    model = script_text(page, 'cc-payload')
    require(sha(model.encode('utf-8')) == MODEL_SHA, 'Prior saved A000 payload differs')
    other_sources = {name: script_text(page, name) for name in ('f021-media-data', 'f021-face-data', 'f021-yunet-data')}
    data = bind_mapping(json.loads(model), read(HERE / REPORT, pin=REPORT_SHA))
    for file in ('detector_R1.json', 'audit_R1.json', 'registration_R1.json', 'comparison_R1.json'):
        page = replace_once(page, f'href="{file}"', f'href="../{BASE.name}/{file}"')
    canvas = '<canvas id="cc-layer" height="200" role="img" aria-label="当前条件独立保存的内部响应矩阵，属于激活而非类别归因"></canvas>'
    page = replace_once(page, canvas, CANVAS)
    page = replace_once(page, '<span id="cc-layer-selection" class="text-small"></span>',
                        '<span id="cc-layer-selection" class="text-small"></span>\n      '+PANEL)
    page = replace_once(page, 'value="0" step="0.0000625"', 'value="0" step="0.00003125"')
    hook = 'canvas.dataset.path=state.path;canvas.dataset.module=state.module;}'
    event = "root.dispatchEvent(new CustomEvent('f021:layer-position',{detail:{path:state.path,module:state.module,time:state.time_s}}));"
    page = replace_once(page, hook, hook[:-1]+event+'}')
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = replace_once(page, '</html>', '<script id="f021-layer-time-data" type="application/json">'+encoded+'</script>\n'+SCRIPT+'\n</html>')
    require(script_text(page, 'cc-payload') == model and all(script_text(page, name) == raw for name, raw in other_sources.items()),
            'Layer time replay changed the saved response, original media, native image, or detection evidence')
    return page.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Derived layer time replay differs')
    else:
        with output.open('xb') as file:
            file.write(page)
    print(json.dumps(dict(index_html_sha256=sha(page), model_payload_sha256=MODEL_SHA, new_model_calls=0)))


if __name__ == '__main__':
    main()
