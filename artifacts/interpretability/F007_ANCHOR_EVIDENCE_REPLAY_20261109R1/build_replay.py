"""Attach the per-anchor evidence panel to the sealed local F007 workbench."""

import argparse
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
WORKBENCH = HERE.parent / 'F007_EXPLANATION_WORKBENCH_20261109R1/index.html'
WORKBENCH_SHA = 'f12b3ca68b21c160b7b0976ea41bc0d6f2100e360799bf62274921204cecb0e2'
MODEL_SHA = '74fd14fdeedd7b3d97d7626ab6f1073dafc24bdb15fc95481c2d3f3c74a5fd08'
EVIDENCE_SHA = '7b559f0aa2d4c08d28b4185d80dab94395af6a9aa8eaf72dd0c17ebb05897b27'
OBSERVATIONS = {
    'well_w': '左侧人物低头。下半脸轻微移动，难以辨认何时开始圆唇。',
    'umm_m': '低头时嘴部占用的像素很少，闭合和释放均辨不清。',
    'actually_ae': '能量升高附近，左侧下半脸轻微变化，头部和脸颊也在动。',
    'labeled_silence_control': '左右人物的裁图都没有能唯一配对这段突发声音的口型。原标注为静音，声音来源待核。',
    'they_dh': '左侧下颌随头部转动。低阈值的能量起点落在帧间范围内，较高阈值对应的起点更晚。',
    'i_ay': '左侧下颌在 1478 帧比 1477 帧张得更开，之后继续张开。声能起点落在这两个帧的时刻之间。',
    'was_w': '唇形有变化，难以定位清楚的圆唇起点，声能阈值也未定位这次 W 的起点。',
    'promoted_p': '约 1495 帧嘴唇收窄，随后再张开。难以分别辨认完全闭合和释放。',
    'promoted_m': '标注的 M 区间内，1498 帧嘴仍张开。采样帧之间是否短暂闭合待核。',
    'trailing_silence': '左侧人物低头，嘴部动作减弱。画面和原声的结束点无法准确配对。',
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def replace(page, old, new):
    if page.count(old) != 1:
        raise ValueError(f'Expected one occurrence of {old[:100]!r}')
    return page.replace(old, new, 1)


def inline_script(page, name):
    return re.search(rf'<script id="{name}" type="application/json">([^<]+)</script>', page)[1]


def build():
    source = WORKBENCH.read_bytes()
    evidence = (HERE / 'anchor_evidence_R1.json').read_bytes()
    assert sha(source) == WORKBENCH_SHA and sha(evidence) == EVIDENCE_SHA
    page = source.decode()
    original_model = inline_script(page, 'cc-payload')
    media = inline_script(page, 'f007-full-evidence')
    clock = json.loads(media)
    proof = json.loads(evidence)
    assert proof['sample_id'] == clock['sample_id'] and proof['duration_s'] == clock['duration_s']
    assert [row['id'] for row in proof['anchors']] == [row['id'] for row in clock['anchors']]
    for row, previous in zip(proof['anchors'], clock['anchors']):
        assert all(row[key] == previous[key] for key in ('start_s', 'end_s', 'seek_s', 'seek_source_display_ordinal', 'status'))
        for review in row['reviews']:
            review['observation_zh'] = OBSERVATIONS[review['id']]
    proof_json = json.dumps(proof, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    page = replace(page, '<script id="cc-payload"',
        f'<script id="anchor-proof-data" type="application/json">{proof_json}</script>\n<script id="cc-payload"')
    page = replace(page, '<details>\n    <summary>逐处口型核对', '<details id="f007-anchor-review">\n    <summary>逐处口型核对')
    detail = '  <p id="f007-anchor-detail" class="text-small" aria-live="polite"></p>'
    page = replace(page, detail, detail + '\n' + (HERE / 'anchor_panel.html').read_text(encoding='utf-8'))
    page = replace(page, '\n<div class="f007-media"',
        '\n<style>\n' + (HERE / 'anchor_panel.css').read_text(encoding='utf-8') + '</style>\n<div class="f007-media"')
    page = replace(page, 'const anchorButtons = new Map();',
        'const anchorButtons = new Map();\n' + (HERE / 'anchor_panel.js').read_text(encoding='utf-8'))
    page = replace(page, 'const visible = row ?? selectedAnchor;', 'const visible = selectedAnchor ?? row;')
    page = replace(page, '  activeAnchor = visible;', '  activeAnchor = visible;\n  showAnchorProof(visible);')
    page = replace(page, '    audio.pause();\n    selectedAnchor = anchor;',
        '    clipEnd = null;\n    audio.pause();\n    selectedAnchor = anchor;')
    page = replace(page, '  play.disabled = playhead.disabled = !ready();',
        '  play.disabled = playhead.disabled = proofPlay.disabled = !ready();')
    page = replace(page, "'播放中 · 完整原声';", "clipEnd === null ? '播放中 · 完整原声' : '播放中 · 所选核对片段';")
    page = replace(page, 'function tick(stamp) {\n  if (audio.paused) return;', '''function tick(stamp) {
  if (audio.paused) return;
  if (clipEnd !== null && audio.currentTime >= clipEnd) {
    const boundary = clipEnd;
    clipEnd = null;
    audio.pause();
    seek(boundary);
    return;
  }''')
    page = replace(page, "play.addEventListener('click', async () => {\n  if (!audio.paused)",
        "play.addEventListener('click', async () => {\n  clipEnd = null;\n  if (!audio.paused)")
    page = replace(page, "  if (audio.ended || audio.currentTime >= duration) seek(0);",
        "  selectedAnchor = undefined;\n  if (audio.ended || audio.currentTime >= duration) seek(0);")
    page = replace(page, "replay.addEventListener('fx:seek-window', event => {\n  if (!ready()) return;",
        "replay.addEventListener('fx:seek-window', event => {\n  if (!ready()) return;\n  clipEnd = null;")
    page = replace(page, "playhead.addEventListener('input', () => {\n  selectedAnchor",
        "playhead.addEventListener('input', () => {\n  clipEnd = null;\n  selectedAnchor")
    page = replace(page, '  playhead.value = String(time);\n  selectedAnchor',
        '  playhead.value = String(time);\n  clipEnd = null;\n  selectedAnchor')
    assert inline_script(page, 'cc-payload') == original_model and sha(original_model.encode()) == MODEL_SHA
    assert inline_script(page, 'f007-full-evidence') == media
    return page.encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='reproduce the saved page byte for byte')
    args = parser.parse_args()
    output = HERE / 'index.html'
    result = build()
    if args.check:
        assert output.read_bytes() == result
        print('Replay page reproduced from pinned inputs')
    else:
        output.write_bytes(result)
        print(output)
