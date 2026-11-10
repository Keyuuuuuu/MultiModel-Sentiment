"""Join the sealed A000 final-sequence position comparison to the two original A/V replays."""

import argparse
import base64
from hashlib import sha256
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
PROJECT = HERE.parents[2]
BINDING = 'binding_R1.json'
BINDING_SHA = '53be11e6b2648254ad59f55e6ef47fb3053b5aa22f4f51bd717bea41f8562aa7'
CASES = {
    'F007': ('7d97b1d04f3e2ec0afd458c04a8f340e2360d543617349e6ca8aa5356e5091cd',
             '60d0b56c1f279aa7d0469c0b195e2c2590be513c7de67629d5a4a390f809df97', '<details id="fx-layer" open>'),
    'F021': ('10dc4bf6073a5423edf167761d3aed9b2dbe4f817b236de854482dc3dbe4935a',
             'bcc03a919f5602422bd9f4e5bf9d911eb3b146ae7dc91782fd5d22d19826b37f', '<div class="cc-plots">'),
}
PATHS = ('original', 'identity', 'target_zero', 'low_zero', 'random_zero')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_file() and path.is_relative_to(ARTIFACTS), f'Unsafe evidence source {path}')
    length = path.stat().st_size
    require(0 < length <= 3 * 1024 * 1024 and (size is None or size == length), f'Unexpected evidence length {path}')
    raw = path.read_bytes()
    require(len(raw) == length and (pin is None or sha(raw) == pin), f'Evidence SHA differs {path}')
    return raw


def source(pin):
    return read(PROJECT / pin['path'], pin['sha256'], pin.get('bytes'))


def one(page, before, after):
    require(page.count(before) == 1, f'Expected one replay hook {before[:60]}')
    return page.replace(before, after, 1)


def scripts(page):
    entries = re.findall(r'<script id="([^"]+)" type="application/json">([^<]+)</script>', page)
    require(entries and len(entries) == len(dict(entries)), 'Replay data scripts are missing or ambiguous')
    return dict(entries)


def close(left, right):
    return type(left) in (int, float) and math.isfinite(left) and math.isclose(left, right, rel_tol=0, abs_tol=1e-12)


def bind_case(case):
    short = case['short_id']
    folder = ARTIFACTS / f'{short}_AUDIO_LAYER_TIME_REPLAY_20261110R1'
    manifest_pin, page_pin, marker = CASES[short]
    manifest = json.loads(read(folder / 'manifest_R1.json', manifest_pin))
    page_member = manifest['files']['index.html']
    require(page_member['sha256'] == page_pin == case['sources']['base_page']['sha256'], 'Sealed A/V page identity differs')
    raw = read(folder / 'index.html', page_pin, page_member['bytes'])
    require(source(case['sources']['base_page']) == raw, 'Bound A/V source page differs')
    page = raw.decode('utf-8')
    sealed = scripts(page)
    model_text = sealed['cc-payload']
    model = json.loads(model_text)
    clock_raw = source(case['sources']['layer_time'])
    clock = json.loads(clock_raw)
    media = json.loads(sealed['f007-full-evidence' if short == 'F007' else 'f021-media-data'])
    require(case['case_id'] == model['case_id'] == clock['case_id'] and case['sample_id'] == model['sample_id'] and
            case['target_class'] == model['fixed_target_class'] and case['target_index'] == model['fixed_target_index'] and
            sha(model_text.encode('utf-8')) == case['model_payload_sha256'] == clock['model_payload_sha256'] and
            sha(clock_raw) == manifest['files']['layer_time_R1.json']['sha256'] and model['path_order'] == list(PATHS) and
            case['sample_rate'] == model['audio']['sample_rate'] == 16000, 'Bound model response or exact layer clock differs')
    rate = case['sample_rate']
    start, end = case['model_window_replay_s']
    duration = case['replay_duration_s']
    require(case['model_window_replay_s'] == (media['model_crop_s'] if short == 'F007' else [0, 3]) and
            close(end - start, 3) and duration == media['duration_s'] and
            close(case['coverage_end_replay_s'], start+clock['covered_end_sample_exclusive']/rate), 'Full and model clocks differ')
    video = case['sources']['video']
    require(sha(source(video)) == video['sha256'] == media['video_sha256'], 'Original picture differs')
    source(case['sources']['media_receipt'])
    if short == 'F007':
        wav = read(ARTIFACTS / 'F007_FULL_UTTERANCE_20261109R1' / 'media' / 'f007_full_original.wav', media['audio_sha256'])
    else:
        wav = base64.b64decode(model['original_audio']['audio_data_uri'].removeprefix('data:audio/wav;base64,'), validate=True)
        require(sha(wav) == model['original_audio']['excerpt_wav_sha256'], 'Original cropped waveform differs')
    require(sha(wav) == case['playback_wav_sha256'], 'Bound playback waveform differs')
    require(len(case['tokens']) == len(clock['tokens']) == 149, 'Expected 149 actual mixed-sequence positions')
    for token, saved in zip(case['tokens'], clock['tokens'], strict=True):
        require(all(token[key] == saved[key] for key in ('index', 'start_sample', 'end_sample_exclusive')) and
                close(token['center_replay_s'], start+saved['time_s']) and
                close(token['start_replay_s'], start+saved['start_sample']/rate) and
                close(token['end_replay_s_exclusive'], start+saved['end_sample_exclusive']/rate),
                'Bound replay token differs from sealed lattice')
    paths = {path['path']: path for path in model['paths']}
    fixed = case['target_index']
    groups = case['conditions']
    require(set(groups) == set(PATHS) and groups['original'] is None and groups['identity'] is None,
            'Expected ordinary original/identity plus three actual edited conditions')
    for path in PATHS[2:]:
        group = groups[path]
        edit = model['role_windows'][path]
        lo, hi = edit['start_sample'], edit['end_sample_exclusive']
        inside = [token['index'] for token in case['tokens'] if token['start_sample'] < hi and lo < token['end_sample_exclusive']]
        require(group['edit_samples'] == [lo, hi] and
                all(close(actual, wanted) for actual, wanted in zip(group['edit_replay_s'], [start+lo/rate, start+hi/rate], strict=True)) and
                group['inside_indices'] == inside and [group['inside_count'], group['outside_count']] == [len(inside),149-len(inside)],
                'Bound group position partition differs')
        o, a, b, e = (group['corners'][key] for key in ('original', 'replaced_inside', 'replaced_outside', 'edited'))
        require(close(group['logit_drop'], paths['original']['logits'][fixed]-paths[path]['logits'][fixed]) and
                close(group['inside_component'], ((o-a)+(b-e))/2) and close(group['outside_component'], ((o-b)+(a-e))/2) and
                close(group['residual'], o-e-(group['inside_component']+group['outside_component'])),
                'Bound signed head response differs')
    return page, sealed, folder, marker


PANEL = '''<style>
#position-head{--pos-inside:light-dark(#9f4f12,#efa862);--pos-outside:light-dark(#176e87,#6cc4dd);--pos-positive:light-dark(#086f83,#53bfd2);--pos-negative:light-dark(#9e4725,#f8a576);margin:10px 0;padding:9px;border:1px solid var(--border,#bac6d3);border-radius:7px;min-width:0;display:grid;gap:5px}
#position-head [hidden]{display:none!important}#position-head h3,#position-head p{margin:0}#position-head a{overflow-wrap:anywhere}
#position-head-rows{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px}
#position-head-rows>div{min-width:0}
#position-head-rail{grid-column:1/-1}
#position-head-track-scroll{width:100%;min-width:0;overflow-x:auto}
#position-head-axis{display:flex;justify-content:space-between;gap:5px;font-variant-numeric:tabular-nums}
#position-head-bars .position-head-metric{display:grid;grid-template-columns:minmax(5.6em,1fr) minmax(52px,1.5fr) minmax(60px,.9fr);align-items:center;gap:4px 6px;margin:4px 0}
#position-head-bars output{text-align:right;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.position-head-bar{height:10px;position:relative;background:var(--background,#e7edf4);border:1px solid var(--border,#bac6d3);border-radius:3px}
.position-head-bar::after{content:"";position:absolute;left:50%;top:-2px;height:12px;width:1px;background:var(--foreground,currentColor)}
.position-head-bar span{position:absolute;top:1px;bottom:1px;background:var(--pos-positive)}
.position-head-bar span[data-sign=negative]{background:var(--pos-negative)}
#position-head-track{position:relative;min-height:20px;margin:4px 0;border:1px solid var(--border,#bac6d3);border-radius:3px;background:var(--background,#e7edf4)}
#position-head-tokens{position:absolute;inset:0}
#position-head-tokens button{position:absolute;top:0;height:100%;margin:0;padding:0;min-width:0;border:0;border-radius:0;cursor:pointer;background:var(--pos-outside);opacity:.72}
#position-head-tokens button[data-group=inside]{background:var(--pos-inside);opacity:1}
#position-head-tokens button:hover{outline:1px solid var(--foreground,currentColor);z-index:1}
#position-head-cursor{position:absolute;top:-3px;bottom:-3px;width:3px;margin-left:-1px;border:1px solid var(--background,#fff);background:var(--foreground,#151b24);pointer-events:none;z-index:2}
.position-head-controls{display:flex;flex-wrap:wrap;align-items:center;gap:4px 7px}
.position-head-legend i{display:inline-block;width:.75em;height:.75em;background:var(--pos-inside);margin-right:2px}
.position-head-legend i.outside{background:var(--pos-outside)}
@media(max-width:720px){#position-head-rows{grid-template-columns:minmax(0,1fr)}}
</style>
<section id="position-head" aria-labelledby="position-head-title">
  <h3 id="position-head-title">最终音频序列位置重组</h3>
  <p class="text-small">按名义前端卷积覆盖与置零窗是否相交划分保存序列的位置。分别替换两组位置，重新池化，再运行封存分类头。最终序列已含上下文，原始时间位置归因需单独核验。</p>
  <p id="position-head-ordinary" class="text-small"></p>
  <div id="position-head-rows" hidden>
    <div>
      <p class="text-small">固定类整窗 logit 降幅 · 原条件减所选条件</p>
      <div id="position-head-axis" class="position-head-controls text-small"><span></span><span>0</span><span></span></div>
      <div id="position-head-bars" class="text-small"></div>
      <p id="position-head-closure" class="text-small"></p>
    </div>
    <div>
      <p id="position-head-partition" class="text-small"></p>
      <p id="position-head-detail" class="text-small"></p>
    </div>
    <div id="position-head-rail">
      <p class="position-head-legend text-small"><i></i>相交位置 <i class="outside"></i>覆盖外位置 · 横向滚动查看，点击位置跳到原音画</p>
      <div id="position-head-track-scroll">
        <div id="position-head-track" aria-label="播放时间轴上的最终序列位置组">
          <div id="position-head-tokens"></div><span id="position-head-cursor" hidden aria-hidden="true"></span>
        </div>
      </div>
      <div class="position-head-controls text-small">
        <label for="position-head-token-select">精确位置</label><select id="position-head-token-select"></select>
        <button id="position-head-jump" class="btn btn-ghost" type="button">跳到中心</button>
      </div>
    </div>
  </div>
  <p class="text-small"><a id="position-head-source" href="binding_R1.json">音画与位置重组绑定</a> ·
  <a href="../FROZEN_AUDIO_HEAD_POSITION_COHORT_20261110R1/index.html">全部训练案例与独立回读</a> ·
  <a id="position-head-other"></a></p>
</section>'''


SCRIPT = '''<script>(() => {
  const get=id=>document.getElementById(id);
  const data=JSON.parse(get('position-head-data').textContent), c=data.case, full=c.short_id==='F007';
  const root=get(full?'f007-evidence-workbench':'endpoint-cohort-controls');
  const slider=get(full?'f007-full-time':'cc-time'), audio=get(full?'f007-full-audio':'cc-player');
  const panel=get('position-head'), rows=get('position-head-rows'), chooser=get('position-head-token-select');
  const track=get('position-head-tokens'), cursor=get('position-head-cursor'), bars=get('position-head-bars');
  const partition=get('position-head-partition'), detail=get('position-head-detail');
  const [start,end]=c.model_window_replay_s, tokens=c.tokens;
  const labels={observed_saved_logit_drop:'保存降幅',inside_component:'相交分量',outside_component:'覆盖外分量'};
  const maximum=Math.max(...Object.values(c.conditions).filter(Boolean).flatMap(group=>
    [Math.abs(group.logit_drop),Math.abs(group.inside_component),Math.abs(group.outside_component)]));
  const percent=time=>100*time/c.replay_duration_s+'%';
  const signed=value=>value===0?'0':(value<0?'−':'+')+Math.abs(value).toPrecision(7);
  const activePath=()=>get('cc-layer').dataset.path||'original';
  let active=null, shownToken=null, shownCoverage=null, inside=new Set();
  panel.dataset.case=c.case_id;
  get('position-head-track').style.minWidth=full?'900px':'540px';
  get('position-head-source').dataset.sha256=data.binding_sha256;
  get('position-head-other').href=full?'f021.html':'f007.html';
  get('position-head-other').textContent=full?'F021 同窗音画':'F007 整句音画';

  function jump(index) {
    const token=tokens[index];
    if(!token||!c.conditions[active]) return;
    if(full) root.dispatchEvent(new CustomEvent('fx:seek-window',{detail:token.center_replay_s}));
    else {
      audio.pause();
      slider.value=String(token.center_replay_s);
      slider.dispatchEvent(new Event('input',{bubbles:true}));
      slider.dispatchEvent(new Event('change',{bubbles:true}));
    }
  }
  function effect(key,value) {
    const metric=document.createElement('div');metric.className='position-head-metric';metric.dataset.metric=key;
    const label=document.createElement('span');label.textContent=labels[key];
    const bar=document.createElement('span');bar.className='position-head-bar';bar.setAttribute('aria-hidden','true');
    const fill=document.createElement('span'), length=maximum?50*Math.abs(value)/maximum:0;
    fill.dataset.sign=value<0?'negative':value>0?'positive':'zero';
    fill.style.left=(value<0?50-length:50)+'%';fill.style.width=length+'%';bar.append(fill);
    const output=document.createElement('output');output.dataset.value=String(value);output.textContent=signed(value);
    metric.append(label,bar,output);bars.append(metric);
  }
  function reset(path) {
    const group=c.conditions[path];
    active=path;shownToken=null;shownCoverage=null;
    panel.dataset.condition=path;panel.dataset.state=group?'edited':'ordinary';panel.dataset.token='';
    rows.hidden=!group;
    const ordinary=get('position-head-ordinary');ordinary.hidden=Boolean(group);
    ordinary.textContent=path==='identity'?'恒等核验显示保存输出。位置重组可在三个实际置零条件中查看。':
      '原条件提供比较基准。位置重组可在三个实际置零条件中查看。';
    bars.replaceChildren();track.replaceChildren();chooser.replaceChildren();detail.textContent='';
    for(const key of Object.keys(partition.dataset)) delete partition.dataset[key];
    partition.textContent='';get('position-head-closure').textContent='';
    cursor.hidden=true;delete cursor.dataset.index;delete cursor.dataset.group;
    if(!group) return;

    inside=new Set(group.inside_indices);
    const axis=get('position-head-axis');axis.dataset.max=String(maximum);
    axis.firstElementChild.textContent=signed(-maximum);axis.lastElementChild.textContent=signed(maximum);
    effect('observed_saved_logit_drop',group.logit_drop);
    effect('inside_component',group.inside_component);
    effect('outside_component',group.outside_component);
    get('position-head-closure').textContent='两组之和 '+signed(group.inside_component+group.outside_component)+
      ' · 回读闭合差 '+signed(group.residual)+' logit';
    partition.dataset.inside=String(group.inside_count);partition.dataset.outside=String(group.outside_count);
    partition.dataset.valid=String(tokens.length);
    partition.textContent='相交 '+group.inside_count+' · 覆盖外 '+group.outside_count+' · 共 '+tokens.length+
      ' 个位置 · 置零窗 '+group.edit_replay_s.map(time=>time.toFixed(5)).join('–')+' s';
    for(const [index,token] of tokens.entries()) {
      const begin=index===0?start:(tokens[index-1].center_replay_s+token.center_replay_s)/2;
      const finish=index===tokens.length-1?c.coverage_end_replay_s:(token.center_replay_s+tokens[index+1].center_replay_s)/2;
      const groupName=inside.has(index)?'inside':'outside';
      const button=document.createElement('button');
      button.type='button';button.tabIndex=-1;button.dataset.index=String(index);
      button.dataset.timeS=String(token.center_replay_s);button.dataset.group=groupName;
      button.style.left=percent(begin);button.style.width=percent(finish-begin);
      button.setAttribute('aria-label','位置 '+index+'，'+token.center_replay_s.toFixed(8)+' 秒，'+(groupName==='inside'?'相交':'覆盖外'));
      button.title=button.getAttribute('aria-label');button.addEventListener('click',()=>jump(index));track.append(button);
      const option=document.createElement('option');option.value=String(index);
      option.textContent='#'+index+' · '+token.center_replay_s.toFixed(6)+' s';chooser.append(option);
    }
    chooser.value='0';
  }
  function tokenAt(time) {
    let nearest=null,distance=Infinity;
    for(const token of tokens) {
      if(time<token.start_replay_s||time>=token.end_replay_s_exclusive) continue;
      const delta=Math.abs(time-token.center_replay_s);
      if(delta<distance-1e-12) {nearest=token;distance=delta;}
    }
    return nearest;
  }
  function paint(path,time) {
    if(active!==path) reset(path);
    const coverage=time<start||time>=end?'outside':time>=c.coverage_end_replay_s?'uncovered':'inside';
    panel.dataset.coverage=coverage;
    if(!c.conditions[path]) return;
    const token=coverage==='inside'?tokenAt(time):null;
    const index=token?.index??null;
    if(shownToken===index&&shownCoverage===coverage) return;
    shownToken=index;shownCoverage=coverage;panel.dataset.token=index===null?'':String(index);
    cursor.hidden=!token;
    if(!token) {
      delete cursor.dataset.index;delete cursor.dataset.group;
      detail.textContent=coverage==='outside'?'当前在固定模型窗外。整窗重组读数仍可查看。':
        '当前落在卷积未覆盖的 15 ms 窗末。';
      return;
    }
    const group=inside.has(index)?'inside':'outside';
    cursor.dataset.index=String(index);cursor.dataset.group=group;
    cursor.style.left=percent(token.center_replay_s);chooser.value=String(index);
    detail.textContent='位置 #'+index+' · '+(group==='inside'?'相交':'覆盖外')+' · 播放中心 '+
      token.center_replay_s.toFixed(8)+' s · 模型输入样本 ['+token.start_sample+', '+token.end_sample_exclusive+')';
  }
  chooser.addEventListener('change',()=>jump(Number(chooser.value)));
  get('position-head-jump').addEventListener('click',()=>jump(Number(chooser.value)));
  root.addEventListener(full?'f007:layer-position':'f021:layer-position',event=>paint(event.detail.path,event.detail.time));
  root.addEventListener(full?'f007:full-position':'f021:position',event=>paint(activePath(),event.detail.time));
  paint(activePath(),Number(slider.value));
})();</script>'''


def build():
    raw = read(HERE / BINDING, BINDING_SHA)
    binding = json.loads(raw)
    require([case['short_id'] for case in binding['cases']] == list(CASES), 'Expected F007 then F021')
    result = {}
    for case in binding['cases']:
        page, sealed, folder, marker = bind_case(case)
        page = one(page, 'href="layer_time_R1.json"', f'href="../{folder.name}/layer_time_R1.json"')
        page = one(page, marker, PANEL + '\n' + marker)
        encoded = json.dumps(dict(case=case, binding_sha256=sha(raw)), ensure_ascii=False,
                             separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
        addition = '<script id="position-head-data" type="application/json">' + encoded + '</script>\n' + SCRIPT
        page = one(page, '</html>', addition + '\n</html>')
        finished = scripts(page)
        require(all(finished[key] == value for key, value in sealed.items()), 'Saved replay payload changed')
        result[case['short_id'].lower() + '.html'] = page.encode('utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    pages = build()
    if not args.check:
        require(all(not (HERE / name).exists() for name in pages), 'New replay page already exists')
    for name, raw in pages.items():
        if args.check:
            require((HERE / name).read_bytes() == raw, f'Saved replay differs {name}')
        else:
            with (HERE / name).open('xb') as stream:
                stream.write(raw)
    print(json.dumps({name: sha(raw) for name, raw in pages.items()}))


if __name__ == '__main__':
    main()
