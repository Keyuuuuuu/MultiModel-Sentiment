"""Annotate the sealed F007 replay without changing its media or audio-model payload."""

import base64
import gzip
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "F007_REAL_AV_REPLAY_20261109R1"
THREAD = Path("C:/Users/20111/.codex/visualizations/2026/11/02/01a19e9f-9fd0-77d2-9633-82a112b8a131")
INLINE = THREAD / "f007-sync-speaker-replay.html"
PINS = {
    "standalone": "60d5eb5060c124c88c3b154874e1a21058b7e222a7131b4333d041d015202c78",
    "inline": "988b0c019d85febaba3cd6f9e7992c0a5b914cc85c5e87872fb0169025d57415",
    "payload": "74fd14fdeedd7b3d97d7626ab6f1073dafc24bdb15fc95481c2d3f3c74a5fd08",
    "video": "66c66718a6e2b5a3d2dc61307e7e506bea1bddc86382b62fe06e9b314aa8fe29",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def replace_once(page, old, new):
    if page.count(old) != 1:
        raise ValueError(f"Unexpected occurrence count for {old[:80]!r}")
    return page.replace(old, new, 1)


def raw_payload(page):
    match = re.search(r'<script\b[^>]*id="cc-payload"[^>]*>([^<]+)</script>', page)
    content = match[1]
    return content.encode() if content.startswith("{") else gzip.decompress(base64.b64decode(content.strip()))


def annotate(page, review, video):
    source = re.search(r'(<video id="f007-video" .*?</video>)', page)[1]
    page = replace_once(page, source, '''<div class="f007-camera-view">
      ''' + re.sub(r'src="[^"]+"', f'src="data:video/mp4;base64,{video}"', source, count=1) + '''
      <div class="f007-speaker-labels" aria-label="双人机位身份">
        <span id="f007-target-speaker" class="text-small">左 · 目标说话人 Ses03F</span>
        <span class="text-small">右 · Ses03M</span>
      </div>
    </div>''')
    page = replace_once(page, '#f007-replay .f007-state {', '''#f007-replay .f007-camera-view { position:relative; }
#f007-replay .f007-speaker-labels { position:absolute; inset:0 0 auto; display:flex; justify-content:space-between; gap:4px; padding:6px; pointer-events:none; }
#f007-replay .f007-speaker-labels span { box-sizing:border-box; max-width:48%; background:var(--card); color:var(--card-foreground); padding:3px 6px; border-radius:4px; }
#f007-replay #f007-target-speaker { background:var(--accent); color:var(--accent-foreground); }
#f007-replay .f007-observation { display:flex; flex-wrap:wrap; align-items:center; gap:4px 8px; }
#f007-replay .f007-state {''')
    page = replace_once(page, '<div><dt>物理视听对齐</dt><dd>待验证</dd></div>',
                        '<div><dt>物理唇音同步</dt><dd id="f007-lip-status">局部相符 · 未能确认</dd></div>')
    page = replace_once(page, '<div><dt>目标人物 ROI</dt><dd>待验证</dd></div>',
                        '<div><dt>目标说话人</dt><dd>左侧 Ses03F · 已核对</dd></div>')
    page = replace_once(page, '<div><dt>视觉模型</dt><dd>待接入</dd></div>',
                        '<div><dt>视觉模型轨迹</dt><dd id="f007-visual-track" data-state="pending">待训练父模型与原始帧绑定</dd></div>')
    slider = re.search(r'<input id="cc-time"[^>]+>', page)[0]
    page = replace_once(page, slider, slider + '''
   <div class="f007-observation">
     <button id="f007-mouth-cue" class="btn btn-ghost" type="button">跳到 2.785 s</button>
     <span class="text-small">左侧张口 · 原声起声附近</span>
   </div>''')
    page = replace_once(page, '<summary>原片来源与对齐依据</summary>', '''<summary>说话人与同步依据</summary>
      <p class="text-small">F007 的原始转写标注为 Ses03F。同一对话的机位记录和片段画面均指向左侧。此处标到机位，人物面部区域仍待核验。</p>
      <p class="text-small">AVI 内嵌音与原录音在该窗的相关系数为 0.99825，采样滞后为 0。约 2.785 s 可见左侧张口，接近原声起声和词级标注的 “I”。低头、转头与右侧对照限制了唇音判定，当前无法确认整窗物理同步。</p>''')
    marker = '<script id="f007-media-evidence" type="application/json">'
    evidence = json.dumps(review, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = replace_once(page, marker, '<script id="f007-sync-review" type="application/json">' + evidence + '</script>\n' + marker)
    page = replace_once(page, "const playhead = replay.querySelector('#cc-time');", '''const playhead = replay.querySelector('#cc-time');
const syncReview = JSON.parse(replay.querySelector('#f007-sync-review').textContent);
replay.querySelector('#f007-mouth-cue').addEventListener('click', () => {
  // Round up to the next slider step so the observed frame is on screen.
  playhead.value = String(Math.ceil(syncReview.mouth_observation.preview_time_s * 1000) / 1000);
  playhead.dispatchEvent(new Event('input', {bubbles: true}));
});''')
    return page


def main():
    review = json.loads((HERE / "sync_speaker_review_R1.json").read_bytes())
    video = (PREVIOUS / "media_preview/f007_original.mp4").read_bytes()
    assert sha(video) == PINS["video"]
    paths = {
        "standalone": (PREVIOUS / "index_R2.html", HERE / "index.html"),
        "inline": (PREVIOUS / "inline_fragment_R2.html", HERE / "inline_fragment.html"),
    }
    output_pins = {}
    for mode, (source, destination) in paths.items():
        raw = source.read_bytes()
        assert sha(raw) == PINS[mode]
        result = annotate(raw.decode(), review, base64.b64encode(video).decode())
        assert sha(raw_payload(result)) == PINS["payload"]
        embedded = re.search(r'<video id="f007-video" src="data:video/mp4;base64,([^"]+)"', result)[1]
        assert sha(base64.b64decode(embedded)) == PINS["video"]
        raw = result.encode()
        if mode == "inline":
            assert raw.startswith(b'<section id="f007-replay"') and len(raw) < 1_000_000
            INLINE.write_bytes(raw)
        destination.write_bytes(raw)
        output_pins[mode] = {"sha256": sha(raw), "bytes": len(raw)}
    print(json.dumps({"inputs": PINS, "outputs": output_pins}, indent=2))


if __name__ == "__main__":
    main()
