"""Project the sealed F007 model replay onto its complete original utterance."""

import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import struct


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'F007_SYNC_SPEAKER_20261109R1'
THREAD = Path('C:/Users/20111/.codex/visualizations/2026/11/02/01a19e9f-9fd0-77d2-9633-82a112b8a131')
PIN = {
    'standalone': '336536f2a11f527441147ffaeb7ad1c13b449ebacabc786ebdb3a3df7a9983a8',
    'inline': 'a5582037c0bc85c466fb230abc32b347ddabf196af1f83636549dbdfec68d163',
    'model': '74fd14fdeedd7b3d97d7626ab6f1073dafc24bdb15fc95481c2d3f3c74a5fd08',
    'full_wav': 'f881a05f0961ba712e86290638bcf9ecb2519fbee1262227b60d815986e07892',
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def b64(raw):
    return base64.b64encode(raw).decode()


def between(text, start, end):
    first = text.index(start)
    last = text.index(end, first)
    return text[first:last]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected one occurrence of {old[:80]!r}')
    return text.replace(old, new, 1)


def audio_data(raw):
    assert raw[:4] == b'RIFF' and raw[8:12] == b'WAVE'
    offset = 12
    while offset + 8 <= len(raw):
        kind, size = struct.unpack_from('<4sI', raw, offset)
        offset += 8
        assert offset + size <= len(raw)
        if kind == b'data':
            return offset, size
        offset += size + size % 2
    raise ValueError('No WAV data chunk')


def payload_bytes(page):
    markup = re.search(r'<script\b[^>]*id="cc-payload"[^>]*>([^<]+)</script>', page)
    raw = markup[1].encode()
    if 'data-encoding="gzip"' in markup[0]:
        raw = gzip.decompress(base64.b64decode(raw))
    assert sha(raw) == PIN['model']
    return raw


def compact_audio(model, full):
    old = json.loads(model)['original_audio']
    start, end = old['first_source_sample'], old['last_source_sample_exclusive']
    assert (start, end) == (19660, 67660)
    old_wav = base64.b64decode(old['audio_data_uri'].removeprefix('data:audio/wav;base64,'))
    old_at, old_count = audio_data(old_wav)
    full_at, full_count = audio_data(full)
    assert old_count == 2 * (end - start) and full_count == 2 * 87320
    prefix, suffix = full[:full_at + 2 * start], full[full_at + 2 * end:]
    assert prefix + old_wav[old_at:old_at + old_count] + suffix == full
    return dict(prefix=b64(prefix), suffix=b64(suffix), crop_data_offset=old_at, crop_data_bytes=old_count)


def attach_model_clock(code):
    code = replace_once(code, ",player=el('cc-player')", '')
    code = replace_once(code, "source:'original_recording',time_s:0", 'time_s:0,inModel:false')
    code = replace_once(code, '  let loading=true,pendingSeek=0,frame=0,lastPaint=0;',
                        "  const replay=document.getElementById('f007-full-replay');\n  let fullTime=0;")
    code = replace_once(code, between(code, '  function sourceURI(', '  function css('), '''  function save(){
    window.openai?.setWidgetState?.({modelContent:{timeline:'F007-full-R1',sample_id:data.sample_id,
      path:state.path,module:state.module,time_s:fullTime},privateContent:null}).catch(()=>{});
  }
  function restore(saved){
    const v=saved?.modelContent;
    if(v?.timeline!=='F007-full-R1'||v?.sample_id!==data.sample_id)return;
    if(data.path_order.includes(v.path))state.path=v.path;
    const p=selected();
    state.module=v.module==='sequence'||p.modules.some(m=>m.name===v.module)?v.module:'sequence';
  }
''')
    cursor = "svgNode('line',{x1:x(state.time_s),x2:x(state.time_s),y1:p.t,y2:p.b,class:'cc-cursor','data-time-cursor':''})"
    code = replace_once(code, ',' + cursor + ');}', ');if(state.inModel)svg.append(' + cursor + ');}')
    code = replace_once(code, "'片段时间（秒）'", "'模型窗内时间（秒）'")
    code = replace_once(code, 'if(m.time){let i=0;', 'if(m.time&&state.inModel){let i=0;')
    code = replace_once(code, "}else text('cc-layer-selection'", "}else if(m.time)text('cc-layer-selection','当前时刻在模型窗外 · 仅显示三秒窗保存的矩阵。');else text('cc-layer-selection'")
    code = replace_once(code, between(code, "text('cc-current-path'", 'const w=formatWindow'), '')
    code = replace_once(code, between(code, '  function draw()', "  text('cc-origin'"), '''  function draw(){wave();sensitivityPlot();layer();}
  function refresh(){controls();probabilities();draw();}
  el('cc-paths').querySelectorAll('[data-path]').forEach(b=>b.addEventListener('click',()=>{
    state.path=b.dataset.path;refresh();save();
  }));
  replay.addEventListener('f007:save-full',save);
  replay.addEventListener('f007:full-position',event=>{
    fullTime=event.detail.time;
    const inside=fullTime>=1.22875&&fullTime<4.22875;
    const status=replay.querySelector('#f007-model-status');
    status.dataset.coverage=inside?'inside':'outside';
    const local=inside?fullTime-1.22875:0;
    status.dataset.modelTimeS=inside?String(local):'';
    status.textContent=inside?'模型窗内 '+local.toFixed(5)+' s':'当前时刻在模型窗外';
    const changed=state.inModel!==inside||state.time_s!==local;
    state.inModel=inside;
    state.time_s=local;
    if(changed)draw();
  });
''')
    code = replace_once(code, between(code, "text('cc-source-offset'", "text('cc-provenance'"), '')
    code = replace_once(code, between(code, "el('cc-time').max=duration;", '\n})();'), '''restore(window.openai?.widgetState);effects();refresh();
  new ResizeObserver(draw).observe(root);
  matchMedia('(prefers-color-scheme:dark)').addEventListener('change',draw);
  window.addEventListener('openai:set_globals',e=>{restore(e.detail?.globals?.widgetState);refresh();});''')
    return code


def build(page, evidence, video_uri):
    page = page.replace('f007-replay', 'f007-full-replay')
    media = between(page, '<div class="f007-media"', '  <div class="cc-plots">')
    conditions = between(media, '<div id="cc-paths"', '  <div class="cc-controls"')
    template = (HERE / 'full_media_view.html').read_text(encoding='utf-8')
    media_view = (template.replace('@@VIDEO@@', video_uri)
                  .replace('@@CLOCK@@', evidence['audio_clock_label'])
                  .replace('@@CONDITIONS@@', conditions))
    page = replace_once(page, media, media_view)
    page = page.replace('F007 真实视听回放', 'F007 完整原声与画面')
    page = page.replace('完整片段输出', '固定 3 秒模型窗输出')
    page = page.replace('完整片段概率固定', '模型窗的整体概率固定')
    page = page.replace('当前条件四类完整片段概率', '当前条件四类模型窗整体概率')
    page = page.replace('本页为一个真实样本的局部检查与五条件实际比较', '模型响应与五条件均来自固定三秒窗')
    css = '''#f007-full-replay .f007-timeline { display:grid; gap:calc(var(--font-size-base)*.4); }
#f007-full-replay #f007-full-time { touch-action:pan-y; }
#f007-full-replay .f007-track { position:relative; height:8px; background:var(--muted); }
#f007-full-replay .f007-track span { position:absolute; inset-block:0; }
#f007-full-replay .f007-track-candidate { width:8px; border-radius:50%; transform:translateX(-50%); background:var(--viz-series-1); }
#f007-full-replay .f007-track-unresolved { background:var(--muted-foreground); opacity:.45; }
#f007-full-replay .f007-track-model { background:var(--viz-series-2); }
'''
    page = replace_once(page, '#f007-full-replay #cc-player { display:none; }', css)
    old_evidence = between(page, '<script id="f007-sync-review"', '<script>\n(async()=>{')
    packed = json.dumps(evidence, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = replace_once(page, old_evidence, f'<script id="f007-full-evidence" type="application/json">{packed}</script>\n')
    original_model = between(page, '(() => {\n  const root=document.getElementById', '// The saved WAV player controls time.')
    page = replace_once(page, original_model, attach_model_clock(original_model))
    transport = between(page, '// The saved WAV player controls time.', '})().catch(error=>{')
    return replace_once(page, transport, (HERE / 'full_transport.js').read_text(encoding='utf-8') + '\n')


def main():
    evidence = json.loads((HERE / 'replay_evidence_R1.json').read_bytes())
    wav = (HERE / 'media/f007_full_original.wav').read_bytes()
    video = (HERE / 'media/f007_full_original.mp4').read_bytes()
    assert sha(wav) == evidence['audio_sha256'] == PIN['full_wav']
    assert sha(video) == evidence['video_sha256']
    outputs = {}
    for mode, old_name, new_name in [('standalone', 'index.html', 'index.html'), ('inline', 'inline_fragment.html', 'inline_fragment.html')]:
        raw = (PREVIOUS / old_name).read_bytes()
        assert sha(raw) == PIN[mode]
        page = raw.decode()
        model = payload_bytes(page)
        packed = dict(evidence, audio_parts=compact_audio(model, wav) if mode == 'inline' else None)
        uri = 'data:video/mp4;base64,' + b64(video) if mode == 'inline' else 'media/f007_full_original.mp4'
        page = build(page, packed, uri)
        assert payload_bytes(page) == model
        result = page.encode()
        if mode == 'inline':
            assert result.startswith(b'<section id="f007-full-replay"') and len(result) < 1_000_000, len(result)
            (THREAD / 'f007-full-utterance-replay.html').write_bytes(result)
        (HERE / new_name).write_bytes(result)
        outputs[new_name] = dict(bytes=len(result), sha256=sha(result))
    (HERE / 'build_receipt_R1.json').write_text(json.dumps(dict(model_payload_sha256=PIN['model'],
        inline_full_wav_reconstruction_sha256=sha(wav), full_video_sha256=sha(video), pages=outputs), indent=2) + '\n')


if __name__ == '__main__':
    main()
