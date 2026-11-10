"""Rearrange the sealed F007 replay around its existing evidence and controls."""

import base64
import gzip
import hashlib
from html import escape
import json
import os
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / 'F007_FULL_UTTERANCE_20261109R1'
THREAD = Path('C:/Users/20111/.codex/visualizations/2026/11/02/01a19e9f-9fd0-77d2-9633-82a112b8a131')
INPUT_PINS = {
    'index.html': 'd4851fa87a0cc15a25119087d61844ae4c84bf7279da38c23f4879c13e3a40d2',
    'inline_fragment.html': '3e74472da0222e2d2b9e8ff87b0cc721f82922837fd1ce5e436ca0b3b3bcff5c',
    'media/full_media_receipt_R1.json': '33fce1fc12f4a0da49d923b4f3d953233769d3423b674a27058eef44d4fa25d3',
}
VERIFY_SHA = 'ebd5d56b795f0e754ebe831908215d2cb93853c206c8948252a0d704ef5cbe4f'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def replace_once(page, old, new):
    if page.count(old) != 1:
        raise ValueError(f'Expected one occurrence of {old[:80]!r}')
    return page.replace(old, new, 1)


def span(page, start, end):
    first = page.index(start)
    return page[first:page.index(end, first)]


def pinned(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f'Source digest differs at {path}')
    return raw


def script(page, name):
    return re.search(rf'<script[^>]*id="{name}"[^>]*>([^<]+)</script>', page)


def pack_json(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')


def raw_model(page):
    entry = script(page, 'cc-payload')
    return gzip.decompress(base64.b64decode(entry[1])) if 'data-encoding="gzip"' in entry[0] else entry[1].encode()


def add_timeline(page):
    previous = span(page, '  <div id="f007-anchor-track"', '\n</div>\n<hr class="f007-separator">')
    anchor_picker = span(previous, '  <div id="f007-anchors"', '\n  <p id="f007-anchor-detail"')
    anchor_detail = previous[previous.index('  <p id="f007-anchor-detail"'):]
    timeline = '''  <div class="fx-track-set">
    <span class="fx-track-name text-small">口型核对 · ● 候选　▰ 未决</span>
    <div id="f007-anchor-track" class="f007-track" aria-hidden="true"></div>
    <span class="fx-track-name text-small">A000 分析范围 · 1.22875–4.22875 s</span>
    <div id="f007-model-track" class="f007-track" aria-hidden="true"></div>
    <div class="cc-heading text-small"><span>所选条件的置零窗</span><span id="fx-window-status"></span></div>
    <div id="fx-window-track" class="f007-track" aria-hidden="true"></div>
  </div>
  <div class="viz-row"><button id="fx-window-jump" class="btn" type="button" disabled>跳到所选窗</button><span id="fx-frame-id" class="text-small">原片帧 1357</span></div>
  <details>
    <summary>逐处口型核对 · 1 个候选 / 8 处未决</summary>
    <div class="fx-detail">
''' + anchor_picker + '\n' + anchor_detail + '''
    </div>
  </details>'''
    return replace_once(page, previous, timeline)


def repack_audio(page):
    entry = script(page, 'f007-full-evidence')
    evidence = json.loads(entry[1])
    parts = evidence['audio_parts']
    if parts:
        for name in ('prefix', 'suffix'):
            original = base64.b64decode(parts[name], validate=True)
            encoded = gzip.compress(original, compresslevel=9, mtime=0)
            assert gzip.decompress(encoded) == original
            parts[name] = base64.b64encode(encoded).decode()
        page = replace_once(page, entry[0], entry[0].replace(entry[1], pack_json(evidence)))
    old = '  const prefix = decode(parts.prefix);\n  const suffix = decode(parts.suffix);'
    new = '''  const unpack = async encoded => {
    const stream = new Blob([decode(encoded)]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  };
  const [prefix, suffix] = await Promise.all([unpack(parts.prefix), unpack(parts.suffix)]);'''
    page = replace_once(page, old, new)
    page = replace_once(page, "audio.src = 'media/f007_full_original.wav';",
                        f"audio.src = '../{PREVIOUS.name}/media/f007_full_original.wav';")
    if not parts:
        page = replace_once(page, 'src="media/f007_full_original.mp4"',
                            f'src="../{PREVIOUS.name}/media/f007_full_original.mp4"')
    return page


def build(page, verification, *, standalone):
    original_payload = raw_model(page)
    assert digest(original_payload) == verification['model_payload_sha256']
    model = json.loads(original_payload)
    ranges = model['sensitivity']['index_ranges']
    assert len(ranges) == len(model['sensitivity']['signed_bin_sums']) and ranges[0][0] == 0
    assert ranges[-1][-1] == model['audio']['valid_samples'] and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    assert all(max(range(len(model['classes'])), key=path['probabilities'].__getitem__) == model['fixed_target_index'] for path in model['paths'])
    page = page.replace('f007-full-replay', 'f007-evidence-workbench')
    page = page.replace('F007 完整原声与画面', 'F007 · 模型解释与核验')
    page = page.replace('IEMOCAP · 已训练音频模型 A000 · 五条件保存结果', 'IEMOCAP · A000 音频 · 训练样本')
    page = page.replace("'F007-full-R1'", "'F007-evidence-workbench-R1'")
    page = add_timeline(page)
    markup = (HERE / 'workbench.html').read_text(encoding='utf-8')
    links = ''
    if standalone:
        for entry in verification['sources']:
            relative = Path(os.path.relpath(ROOT / entry['path'], HERE)).as_posix()
            links += f'<li><a href="{escape(relative, quote=True)}">{escape(entry["label"])}</a></li>\n'
        links = f'<ul class="text-small" aria-label="打开本地原始证据">{links}</ul>'
    markup = markup.replace('@@LOCAL_LINKS@@', links)
    previous = span(page, '<div class="cc-heading" aria-label="A000 固定分析窗状态">', '<script id="cc-payload"')
    page = replace_once(page, previous, markup)
    css = (HERE / 'workbench.css').read_text(encoding='utf-8')
    page = replace_once(page, '\n<div class="f007-media"', f'\n<style>\n{css}</style>\n<div class="f007-media"')
    code = (HERE / 'workbench.js').read_text(encoding='utf-8')
    page = replace_once(page, span(page, '  function effects()', '  function draw()'), code + '\n')
    page = replace_once(page, 'restore(window.openai?.widgetState);effects();refresh();',
                        'restore(window.openai?.widgetState);initializeWorkbench();refresh();')
    page = replace_once(page, 'function refresh(){controls();probabilities();draw();}',
                        'function refresh(){controls();probabilities();draw();renderComparison();}')
    page = replace_once(page, 'if(changed)draw();', 'if(changed)draw();\n    renderPosition();')
    page = replace_once(page, 'state.module=m.name;controls();layer();save();',
                        "state.module=m.name;controls();layer();if(now('fx-proof').open)renderProof();save();")
    page = replace_once(page, 'if(state.inModel)svg.append(', '''if(selected().window){
    const win=selected().window;
    const left=x(win.start_sample/data.audio.sample_rate),right=x(win.end_sample_exclusive/data.audio.sample_rate);
    svg.insertBefore(svgNode('rect',{x:left,y:p.t,width:right-left,height:p.b-p.t,class:'fx-chart-window'}),svg.querySelector('.cc-wave'));
  }if(state.inModel)svg.append(''')
    page = replace_once(page, 'playhead.addEventListener(\'input\', () => {', '''replay.addEventListener('fx:seek-window', event => {
  if (!ready()) return;
  audio.pause();
  selectedAnchor = undefined;
  seek(event.detail);
  requestSave();
});
playhead.addEventListener('input', () => {''')
    page = replace_once(page, '\n<script>\n(async()=>{',
                        f'\n<script id="fx-verification-data" type="application/json">{pack_json(verification)}</script>\n<script>\n(async()=>{{')
    page = repack_audio(page)
    assert raw_model(page) == original_payload
    return page.encode()


def main():
    verification = json.loads(pinned(HERE / 'verification_R1.json', VERIFY_SHA))
    receipt = json.loads(pinned(PREVIOUS / 'media/full_media_receipt_R1.json', INPUT_PINS['media/full_media_receipt_R1.json']))
    frames = receipt['video']['frames']
    assert [row['display_ordinal'] for row in frames] == list(range(1357, 1522))
    assert receipt['video']['track_time_base'] == '1/1198800'
    for asset in ('audio', 'video'):
        pin = receipt[asset]
        pinned(PREVIOUS / 'media' / pin['file'], pin['sha256'])
    for source in verification['sources']:
        pinned(ROOT / source['path'], source['sha256'])
    verification['frame_clock'] = {'first_ordinal': 1357, 'denominator': 1198800,
                                   'ticks': [row['preview_pts_ticks'] for row in frames]}
    verification['limits'].append('局部数值核对通过。时间窗排序和归因忠实性仍待验证。')
    outputs = {}
    for name in ('index.html', 'inline_fragment.html'):
        raw = pinned(PREVIOUS / name, INPUT_PINS[name])
        result = build(raw.decode(), verification, standalone=name == 'index.html')
        if name == 'inline_fragment.html':
            assert result.startswith(b'<section id="f007-evidence-workbench"') and len(result) < 1_000_000, len(result)
            (THREAD / 'f007-explanation-workbench.html').write_bytes(result)
        (HERE / name).write_bytes(result)
        outputs[name] = {'sha256': digest(result), 'bytes': len(result)}
    (HERE / 'build_receipt_R1.json').write_text(json.dumps({'inputs': INPUT_PINS, 'verification_sha256': VERIFY_SHA,
        'model_payload_sha256': verification['model_payload_sha256'], 'pages': outputs}, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
