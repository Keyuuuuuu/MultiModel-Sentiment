"""Reproduce the F021 native-frame evidence view from the sealed A/V replay."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import struct


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'F021_FROZEN_TRAIN_AV_REPLAY_20261109R1'
MANIFEST_SHA = 'ee9a23dc09563f51cb7091eb3b47554d226c313932876d09082fcba0c55b676b'
PAGE_SHA = '3ce7675d80ded1caefc81ebf57f3839c280ae31af4c6e267d5009cda95b69655'
MODEL_SHA = '6e0b5e8a8d3b05cb5c7fc657a61c8e158b09fd0c3cd8e57d67b79c0881615b9d'
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
DIMENSIONS = [720, 480]
TIME_BASE = Fraction(1, 14985)
RECEIPT = 'native/native_receipt_R1.json'
REGISTRATION = 'native/native_registration_R1.json'
PROTOCOL = 'review_protocol_R1.json'
REPORT = 'face_review_R1.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, size=None):
    require(path.is_file() and not path.is_symlink() and
            path.resolve().is_relative_to(HERE.parent), f'Unsafe or missing input {path}')
    raw = path.read_bytes()
    require(0 < len(raw) <= 2 * 1024 * 1024 and (size is None or len(raw) == size) and
            (pin is None or sha(raw) == pin), f'Input size or digest differs {path}')
    return raw


def script_text(page, name):
    matches = re.findall(fr'<script id="{name}" type="application/json">([^<]+)</script>', page)
    require(len(matches) == 1, f'Expected sealed data {name}')
    return matches[0]


def replace_once(page, old, new):
    require(page.count(old) == 1, f'Sealed replay hook differs {old[:50]}')
    return page.replace(old, new, 1)


def validate_frame(row, capture, source):
    ordinal = row['display_ordinal']
    tick = row['preview_pts_ticks']
    require(type(ordinal) is int and type(tick) is int and
            ordinal == capture['display_ordinal'] == source['display_ordinal'] and
            tick == capture['preview_pts_ticks'] == source['preview_pts_ticks'] and
            row['preview_duration_ticks'] == capture['preview_duration_ticks'] == source['preview_duration_ticks'] and
            row['native_bgr_sha256'] == capture['native_bgr_sha256'] and
            row['source_YUV_sha256'] == capture['native_yuv_sha256'] == source['source_YUV_sha256'] and
            row['time_s'] == capture['time_s'] and abs(row['time_s'] - float(tick * TIME_BASE)) < 1e-12,
            f'Native frame and sealed preview clock differ for {ordinal}')
    box = row['consensus_box_xyxy']
    require(row['status'] in ('agreed', 'unresolved') and (box is not None) == (row['status'] == 'agreed') and
            row['mouth_visibility'] in ('clear', 'unclear', 'obscured', 'unresolved'),
            f'Unexpected human review state for {ordinal}')
    if box is not None:
        require(len(box) == 4 and all(type(x) is int for x in box), f'Invalid human face box for {ordinal}')
        x0, y0, x1, y1 = box
        require(0 <= x0 < x1 <= 360 and 0 <= y0 < y1 <= 480,
                f'Human face box not wholly in the left pane for {ordinal}')
    image = row['image']
    name = f'native_display_{ordinal:06d}.png'
    require(image['path'] == 'native/' + name and capture['image']['path'] == name and
            all(image[key] == capture['image'][key] for key in ('bytes', 'sha256')),
            f'Native image identity differs for {ordinal}')
    raw = read(HERE / image['path'], image['sha256'], image['bytes'])
    require(raw[:16] == b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' and
            list(struct.unpack('>II', raw[16:24])) == DIMENSIONS, f'Native image dimensions differ for {ordinal}')


def bind_evidence(page, members):
    media = json.loads(script_text(page, 'f021-media-data'))
    video_meta = members['video_receipt_R1.json']
    video = json.loads(read(SOURCE / 'video_receipt_R1.json', video_meta['sha256'], video_meta['bytes']))
    preview = video['video']
    read(SOURCE / 'original.mp4', preview['sha256'], preview['bytes'])
    review_raw, receipt_raw, protocol_raw = (read(HERE / file) for file in (REPORT, RECEIPT, PROTOCOL))
    review, receipt, protocol = map(json.loads, (review_raw, receipt_raw, protocol_raw))
    registration_raw = read(HERE / REGISTRATION, receipt['registration_sha256'])
    registration = json.loads(registration_raw)
    require(media['case_id'] == video['case_id'] == review['case_id'] == receipt['case_id'] == CASE and
            media['video_sha256'] == preview['sha256'] == members['original.mp4']['sha256'] and
            media['source_interval'] == receipt['source_model_window'] == ['684/5', '699/5'] and
            Fraction(review['track_time_base']) == Fraction(receipt['track_time_base']) ==
            Fraction(preview['track_time_base']) == TIME_BASE and
            review['native_receipt_sha256'] == sha(receipt_raw) and review['review_protocol_sha256'] == sha(protocol_raw) and
            review['model_calls'] == 0 and review['no_interpolation'] is True and
            all(review[key] is False for key in ('trained_visual_parent_bound', 'production_roi_verified',
                                                 'physical_lip_synchrony_verified')),
            'F021 identity, frozen media window, or human review pins differ')
    rows, frames = review['rows'], receipt['frames']
    require(len(rows) == len(frames) == 16 and [row['display_ordinal'] for row in rows] == protocol['display_ordinals'] ==
            [row['display_ordinal'] for row in registration['frames']],
            'Native evidence requires exactly 16 registered frame rows')
    sealed_frames = {row['display_ordinal']: row for row in preview['frames']}
    require(len(sealed_frames) == len(media['pts_ticks']) == 91 and
            [row['preview_pts_ticks'] for row in preview['frames']] == media['pts_ticks'],
            'F021 browser and saved MP4 clocks differ')
    for row, frame in zip(rows, frames):
        validate_frame(row, frame, sealed_frames[row['display_ordinal']])
    summary = review['summary']
    expected = dict(reviewed_frames=len(rows), agreed_frames=sum(row['status'] == 'agreed' for row in rows),
                    unresolved_face_frames=sum(row['status'] == 'unresolved' for row in rows))
    for status in ('clear', 'unclear', 'obscured', 'unresolved'):
        expected['mouth_' + status] = sum(row['mouth_visibility'] == status for row in rows)
    require(all(summary[key] == value for key, value in expected.items()), 'F021 face summary does not follow its evidence rows')
    return dict(case_id=CASE, dimensions=DIMENSIONS, tick_denominator=TIME_BASE.denominator,
                first_ordinal=media['first_display_ordinal'], ticks=media['pts_ticks'], duration_s=3,
                rows=rows, summary=expected, report_sha256=sha(review_raw), native_receipt_sha256=sha(receipt_raw),
                review_protocol_sha256=sha(protocol_raw), registration_sha256=sha(registration_raw))


PANEL = '''<style>
#f021-face{min-width:0;border-top:1px solid var(--border);margin:10px 0;padding:9px 0;display:grid;gap:6px}
#f021-face h3,#f021-face p,#f021-face figure{margin:0}
#f021-face-buttons{display:flex;gap:5px;flex-wrap:wrap}
#f021-face-buttons [aria-pressed="true"]{outline:2px solid currentColor;outline-offset:-2px}
#f021-face-current{display:grid;gap:10px;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);align-items:start}
#f021-face-picture{position:relative;min-width:0}
#f021-face-image{width:100%;height:auto;display:block;border-radius:4px}
#f021-face-box{position:absolute;pointer-events:none;box-sizing:border-box;border:2px solid var(--viz-series-1,#197ccc);box-shadow:0 0 0 1px var(--background)}
#f021-face pre{white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:680px){#f021-face-current{grid-template-columns:minmax(0,1fr)}}
</style>
<section id="f021-face" aria-labelledby="f021-face-title">
  <h3 id="f021-face-title">原片脸部可见性</h3>
  <p id="f021-face-summary" class="text-small"></p>
  <details open>
    <summary class="text-small">跳到登记的助手读图帧</summary>
    <div id="f021-face-buttons" role="group" aria-label="登记的助手读图帧"></div>
  </details>
  <p id="f021-face-status" class="text-small" role="status"></p>
  <div id="f021-face-current" hidden>
    <figure id="f021-face-picture">
      <img id="f021-face-image" alt="" decoding="async">
      <span id="f021-face-box" hidden></span>
    </figure>
    <div>
      <p id="f021-face-ordinal" class="text-small"></p>
      <p id="f021-face-consensus" class="text-small"></p>
      <p id="f021-face-mouth" class="text-small"></p>
      <details>
        <summary class="text-small">两次独立助手读图与原帧凭证</summary>
        <pre id="f021-face-proof" class="text-small"></pre>
        <a id="f021-face-original" class="text-small" target="_blank" rel="noopener">打开此原生帧</a>
      </details>
    </div>
  </div>
  <p id="f021-face-scope" class="text-small">蓝框来自两次独立助手读图一致的可见脸区，仅覆盖登记帧。训练裁剪 ROI 待核验，训练视觉模型待接入，物理唇音同步待核验。</p>
  <p class="text-small"><a id="f021-face-report" href="face_review_R1.json">助手读图回读</a> ·
    <a id="f021-face-receipt" href="native/native_receipt_R1.json">原生帧封存</a> ·
    <a id="f021-face-protocol" href="review_protocol_R1.json">读片规则</a> ·
    <a id="f021-face-registration" href="native/native_registration_R1.json">固定采样登记</a></p>
</section>'''


SCRIPT = '''<script>(() => {
  const get=id=>document.getElementById(id);
  const root=get('endpoint-cohort-controls'), panel=get('f021-face'), video=get('f021-video');
  const audio=get('cc-player'), slider=get('cc-time'), image=get('f021-face-image'), box=get('f021-face-box');
  const current=get('f021-face-current'), data=JSON.parse(get('f021-face-data').textContent);
  const [width,height]=data.dimensions;
  const rows=new Map(data.rows.map(row=>[row.display_ordinal,row]));
  const buttons=new Map();
  const mouth={clear:'上下唇边界可辨',unclear:'唇边界不清',obscured:'嘴部遮挡',unresolved:'嘴部状态未形成一致'};
  const supported=typeof video.requestVideoFrameCallback==='function';
  let time=Number(slider.value), presented=null, shown=null, imageFailed=false;

  function status(code, label) {
    if(panel.dataset.state!==code) get('f021-face-status').textContent=label;
    panel.dataset.state=code;
  }
  function select(row) {
    if(shown===row) return;
    shown=row;
    panel.dataset.ordinal=row ? String(row.display_ordinal) : '';
    for(const [ordinal,button] of buttons) button.setAttribute('aria-pressed',String(row?.display_ordinal===ordinal));
    current.hidden=true;
    box.hidden=true;
    box.dataset.xyxy='';
    imageFailed=false;
    if(!row) return;
    get('f021-face-ordinal').textContent='原片帧 '+row.display_ordinal+' · 窗内 '+row.time_s.toFixed(5)+' s';
    get('f021-face-consensus').textContent=row.consensus_box_xyxy ? '形成一致可见脸框' : '未形成一致可见脸框';
    get('f021-face-mouth').textContent=mouth[row.mouth_visibility];
    get('f021-face-mouth').dataset.status=row.mouth_visibility;
    get('f021-face-proof').textContent=JSON.stringify(row,null,2);
    image.alt='F021 原片帧 '+row.display_ordinal+'，左侧目标说话人';
    image.dataset.sha256=row.image.sha256;
    image.src=row.image.path;
    const link=get('f021-face-original');
    link.href=row.image.path;
    link.dataset.sha256=row.image.sha256;
    if(row.consensus_box_xyxy) {
      const [x0,y0,x1,y1]=row.consensus_box_xyxy;
      Object.assign(box.style,{left:100*x0/width+'%',top:100*y0/height+'%',
        width:100*(x1-x0)/width+'%',height:100*(y1-y0)/height+'%'});
      box.dataset.xyxy=row.consensus_box_xyxy.join();
    }
  }
  function clear(code,label) {
    select(null);
    status(code,label);
  }
  function render() {
    if(time<0||time>=data.duration_s) return clear('outside','当前时刻在固定训练窗外。');
    const desired=data.ticks.findLastIndex(tick=>tick/data.tick_denominator<=time)+data.first_ordinal;
    const row=rows.get(desired);
    if(!row) return clear('not-reviewed','当前原片帧未抽审。');
    if(!supported) return clear('unavailable','此浏览器未提供实际呈现帧回读。');
    if(presented!==desired||audio.seeking||video.seeking) return clear('seeking','正在定位登记的原片帧。');
    select(row);
    if(imageFailed) {
      current.hidden=true;
      box.hidden=true;
      return status('image-missing','此原生帧文件未能读取。');
    }
    const loaded=image.complete&&image.naturalWidth===width&&image.naturalHeight===height&&
      image.currentSrc===new URL(row.image.path,location.href).href;
    current.hidden=!loaded;
    box.hidden=!loaded||!row.consensus_box_xyxy;
    status(loaded?'reviewed':'loading-image',loaded?'当前呈现帧与登记原生帧一致。':'正在读取登记原生帧。');
  }
  function onFrame(_now,meta) {
    const observed=meta.mediaTime*data.tick_denominator;
    const i=data.ticks.findIndex(tick=>Math.abs(tick-observed)<2);
    presented=i<0 ? null : data.first_ordinal+i;
    panel.dataset.presentedOrdinal=presented===null?'':String(presented);
    render();
    video.requestVideoFrameCallback(onFrame);
  }
  for(const row of data.rows) {
    const button=document.createElement('button');
    button.type='button';
    button.className='btn';
    button.dataset.ordinal=String(row.display_ordinal);
    button.dataset.timeS=String(row.time_s);
    button.textContent=row.display_ordinal+' · '+row.time_s.toFixed(3)+' s';
    button.setAttribute('aria-pressed','false');
    button.addEventListener('click',()=>{
      audio.pause();
      // Seek inside the exact frame interval. The label keeps the actual frame PTS.
      slider.value=String((row.preview_pts_ticks+row.preview_duration_ticks/2)/data.tick_denominator);
      slider.dispatchEvent(new Event('input',{bubbles:true}));
      slider.dispatchEvent(new Event('change',{bubbles:true}));
    });
    get('f021-face-buttons').append(button);
    buttons.set(row.display_ordinal,button);
  }
  const sum=data.summary;
  get('f021-face-summary').textContent='登记 '+sum.reviewed_frames+' 帧 · 一致脸框 '+sum.agreed_frames+
    ' 帧 · 脸框未形成一致 '+sum.unresolved_face_frames+' 帧 · 唇部清楚 '+sum.mouth_clear+
    ' 帧、不清 '+sum.mouth_unclear+' 帧、遮挡 '+sum.mouth_obscured+' 帧、未形成一致 '+sum.mouth_unresolved+' 帧';
  get('f021-face-report').dataset.sha256=data.report_sha256;
  get('f021-face-receipt').dataset.sha256=data.native_receipt_sha256;
  get('f021-face-protocol').dataset.sha256=data.review_protocol_sha256;
  get('f021-face-registration').dataset.sha256=data.registration_sha256;
  root.addEventListener('f021:position',event=>{time=event.detail.time;render();});
  for(const player of [audio,video]) for(const event of ['seeking','seeked']) player.addEventListener(event,render);
  image.addEventListener('load',render);
  image.addEventListener('error',()=>{imageFailed=true;render();});
  if(supported) video.requestVideoFrameCallback(onFrame);
  render();
})();</script>'''


def build():
    members = json.loads(read(SOURCE / 'manifest_R1.json', MANIFEST_SHA))['files']
    source = members['index.html']
    require(source['sha256'] == PAGE_SHA, 'Saved F021 replay identity differs')
    page = read(SOURCE / 'index.html', PAGE_SHA, source['bytes']).decode('utf-8')
    model = script_text(page, 'cc-payload')
    require(sha(model.encode('utf-8')) == MODEL_SHA, 'Saved A000 payload differs')
    evidence = bind_evidence(page, members)
    relative = '../' + SOURCE.name + '/'
    page = replace_once(page, 'src="original.mp4"', 'src="' + relative + 'original.mp4"')
    page = replace_once(page, 'link.href=source.path;', f'link.href={relative!r}+source.path;')
    page = replace_once(page, '<dt>目标脸部区域</dt>', '<dt>训练裁剪 ROI</dt>')
    page = replace_once(page, '  <div id="cc-paths"', PANEL + '\n  <div id="cc-paths"')
    data = json.dumps(evidence, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = replace_once(page, '</html>', '<script id="f021-face-data" type="application/json">'+data+'</script>\n'+SCRIPT+'\n</html>')
    require(script_text(page, 'cc-payload') == model, 'Derived view changed the saved A000 payload')
    return page.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Derived F021 page does not reproduce')
    else:
        with output.open('xb') as file:
            file.write(page)
    print(json.dumps(dict(index_html_sha256=sha(page), source_page_sha256=PAGE_SHA, model_payload_sha256=MODEL_SHA)))


if __name__ == '__main__':
    main()
