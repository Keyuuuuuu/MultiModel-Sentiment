"""Join the frozen F021 A000 replay with its original same-window picture."""

import argparse
import base64
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import re
import wave


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'ENDPOINT_COHORT_FULL_REPLAY_20261108R1'
OLD_MANIFEST_SHA = 'dfde181d3272cf88cf8f6531e72f6f1798fd3899dbebc7e6afa72e73b239ae78'
OLD_PAGE = 'browser_R1/pages/case-04.html'
OLD_PAGE_SHA = '2a187b955590aecf181b43f2cefef2b44ac34a45adc59a3f2c8c0a8ea3beb504'
PAYLOAD_SHA = '6e0b5e8a8d3b05cb5c7fc657a61c8e158b09fd0c3cd8e57d67b79c0881615b9d'
CASE_MANIFEST_SHA = '16d355905621a39d3f44d9a76e4b9b62fa864c6acf84f376921ce043c19c8492'
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
SAMPLE = 'Ses03F_impro02_F021'
PCM_SHA = '484ad705e285afb2bf470e982ac3a9088ebbafab73bd91f21fac471320553618'
SOURCE_INTERVAL = [Fraction(684, 5), Fraction(699, 5)]
CONDITIONS = ['original', 'identity', 'target_zero', 'low_zero', 'random_zero']
PAYLOAD = re.compile(r'<script id="cc-payload" type="application/json">([^<]+)</script>')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, *, pin=None, size=None):
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(HERE.parent),
            f'Unsafe local source {path}')
    before = path.stat()
    require(before.st_size <= 4 * 1024 * 1024 and (size is None or size == before.st_size), f'Source size differs {path}')
    raw = path.read_bytes()
    require(len(raw) == before.st_size and (pin is None or sha(raw) == pin), f'Source digest differs {path}')
    return raw


def replace_once(text, old, new):
    require(text.count(old) == 1, f'Expected a unique saved renderer anchor {old[:65]}')
    return text.replace(old, new, 1)


def bind_payload(page):
    match = PAYLOAD.search(page)
    require(match is not None and sha(match[1].encode('utf-8')) == PAYLOAD_SHA, 'Sealed model replay payload differs')
    payload = json.loads(match[1])
    require(payload['case_id'] == CASE and payload['sample_id'] == SAMPLE and payload['partition'] == 'train' and
            payload['fold'] == 0 and payload['fixed_target_class'] == 'sad' and payload['fixed_target_index'] == 3 and
            payload['actual_trained_parent_bound'] is True and payload['controls_executed'] is True and
            payload['paired_AV'] is False and payload['case_manifest_sha256'] == CASE_MANIFEST_SHA and
            payload['path_order'] == CONDITIONS and payload['audio']['duration_s'] == 3, 'Frozen A000 identity differs')
    audio = payload['original_audio']
    require([audio['first_source_sample'], audio['last_source_sample_exclusive']] == [28960, 76960],
            'Original recording crop differs from the frozen model window')
    raw = base64.b64decode(audio['audio_data_uri'].removeprefix('data:audio/wav;base64,'), validate=True)
    require(sha(raw) == audio['excerpt_wav_sha256'], 'Sealed original recording container differs')
    with wave.open(io.BytesIO(raw), 'rb') as source:
        require((source.getnchannels(), source.getframerate(), source.getsampwidth(), source.getnframes()) ==
                (1, 16000, 2, 48000), 'Original recording is not exact 48,000 mono PCM16 samples')
        pcm = source.readframes(48000)
    require(sha(pcm) == audio['excerpt_pcm_sha256'] == PCM_SHA, 'Sealed source PCM differs')
    return payload


def bind_media():
    audio_path, video_path = HERE / 'audio_clock_R1.json', HERE / 'video_receipt_R1.json'
    audio_raw, video_raw = read(audio_path), read(video_path)
    audio, video = json.loads(audio_raw), json.loads(video_raw)
    for report in (audio, video):
        require(report['case_id'] == CASE and report['sample_id'] == SAMPLE and
                list(map(Fraction, report['reference_time_half_open'])) == SOURCE_INTERVAL,
                'Local media receipt does not share the F021 frozen source clock')
    require(audio['partition'] == 'train' and audio['fixed_target_class'] == 'sad' and
            audio['crop_half_open_samples'] == [28960, 76960] and audio['original_crop_pcm_sha256'] == PCM_SHA and
            all(audio[key] is False for key in ('physical_offset_applied', 'physical_lip_synchrony_verified',
                                                'trained_visual_parent_bound')), 'Local audio receipt scope differs')
    clock_verified = audio['local_source_audio_clock_agreement'] is True
    clock = None
    if clock_verified:
        channels = audio['selected_channels']
        selected = audio['pairs'][f"avi{channels['avi']}_utterance"]
        require(audio['status'] == 'passed_local_source_audio_clock' and selected['thresholds_pass'] is True,
                'Local source-audio status is inconsistent with selected observation')
        clock = dict(channels=channels, lag_samples=selected['best_lag_samples'], correlation=selected['signed_peak_correlation'])
    require(video['target_camera_side'] == 'left', 'Target camera side differs')
    clip = video['video']
    require(clip['path'] == 'original.mp4' and clip['duration_s'] == 3 and clip['frame_count'] == 91,
            'Expected the original silent three-second picture')
    read(HERE / clip['path'], pin=clip['sha256'], size=clip['bytes'])
    frames = clip['frames']
    pts = [row['preview_pts_ticks'] for row in frames]
    ordinals = [row['display_ordinal'] for row in frames]
    time_base = Fraction(clip['track_time_base'])
    ticks = 3 / time_base
    require(time_base == Fraction(1, 14985) and ticks == 44955 and ordinals == list(range(4099, 4190)) and
            all(type(value) is int for value in pts) and pts == [0] + [52 + 500 * i for i in range(90)],
            'Video proxy does not preserve exact source display timing')
    widths = [right - left for left, right in zip(pts, pts[1:] + [int(ticks)])]
    require(widths == [52] + [500] * 89 + [403] and all(row.get('preview_duration_ticks', width) == width
                for row, width in zip(frames, widths)), 'Unexpected preview frame duration')
    return dict(sample_id=SAMPLE, case_id=CASE, source_start_s=float(SOURCE_INTERVAL[0]),
                source_end_s=float(SOURCE_INTERVAL[1]), source_interval=[str(value) for value in SOURCE_INTERVAL],
                duration_s=3, first_display_ordinal=ordinals[0], pts_ticks=pts, seconds_per_tick=float(time_base),
                video_sha256=clip['sha256'], video_bytes=clip['bytes'], original_pcm_sha256=PCM_SHA,
                clock_verified=clock_verified, audio_clock_status=audio['status'], clock=clock,
                camera_side='left', physical_lip_synchrony_verified=False, roi_identity_verified=False,
                trained_visual_parent_bound=False, sources=[{'path': audio_path.name, 'sha256': sha(audio_raw)},
                                                          {'path': video_path.name, 'sha256': sha(video_raw)}])


STYLE = '''<style>
.f021-view{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:14px;align-items:start;margin:10px 0}
.f021-picture{position:relative}.f021-picture video{display:block;width:100%;background:#000;border-radius:5px}
.f021-picture span{position:absolute;top:6px;left:6px;background:var(--background);color:var(--foreground);padding:3px 6px;border-radius:4px}
.f021-transport{display:grid;gap:7px}.f021-status{display:grid;grid-template-columns:minmax(0,9em) minmax(0,1fr);gap:4px 7px;margin:4px 0}
.f021-status dd{margin:0}.f021-controls{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.f021-view a{color:var(--foreground)}
#cc-time{touch-action:none} [hidden]{display:none!important}
@media(max-width:680px){.f021-view{grid-template-columns:1fr}}
</style>'''


PANEL = '''<section class="f021-view" aria-label="F021 固定训练窗原画面与共用播放器">
    <div class="f021-picture">
      <video id="f021-video" src="original.mp4" muted playsinline preload="auto" aria-label="F021 原片窗口画面"></video>
      <span class="text-small">目标说话人 · 画面左侧</span>
    </div>
    <div class="f021-transport">
      <div class="f021-controls"><button id="f021-play" class="btn" type="button" disabled>播放</button>
        <span id="f021-play-status" class="text-small" role="status"></span></div>
      <div class="f021-controls text-small"><span id="f021-source-time"></span><span id="f021-frame"></span></div>
      <p id="f021-audition" class="text-small"></p>
      <dl class="f021-status text-small">
        <dt>局部源音轨时基</dt><dd id="f021-clock"></dd>
        <dt>物理唇音同步</dt><dd id="f021-physical" data-status="unverified">待核验</dd>
        <dt>目标脸部区域</dt><dd id="f021-roi" data-status="unverified">待核验</dd>
        <dt>训练视觉模型</dt><dd id="f021-vision" data-status="pending">待接入</dd>
      </dl>
      <div class="f021-controls text-small"><button id="f021-window-jump" class="btn" type="button" disabled>跳到所选置零窗</button></div>
      <p id="f021-fault" class="text-small" role="alert"></p>
      <details><summary class="text-small">回读原媒体与局部音轨来源</summary>
        <ul id="f021-source-links" class="text-small"></ul>
      </details>
    </div>
  </section>
  '''


AUDIO_SWITCH = '''  function setAudio(){
    const uri=sourceURI(state.source,data,state.path);
    if(!loading && player.readyState>=1) state.time_s=clamp(player.currentTime);
    pendingSeek=state.time_s;
    if(player.getAttribute('src')===uri){controls();probabilities();draw();return;}
    player.pause();cancelAnimationFrame(frame);loading=true;player.src=uri;
    player.setAttribute('aria-label',state.source==='original_recording'?'同一样本的原始录音精确裁剪':'当前真实模型输入缩放试听');
    player.load();controls();probabilities();draw();
  }'''


SYNC = '''<script>(()=>{
  const root=document.getElementById('endpoint-cohort-controls'), get=id=>root.querySelector('#'+id);
  const video=get('f021-video'), audio=get('cc-player'), slider=get('cc-time'), button=get('f021-play');
  const media=JSON.parse(document.getElementById('f021-media-data').textContent);
  const payload=JSON.parse(document.getElementById('cc-payload').textContent);
  const jump=get('f021-window-jump');
  let desired=0, playToken=0, pointer=null, loading=false;
  const ready=()=>!loading&&audio.readyState>=1&&video.readyState>=2&&!audio.error&&!video.error;
  const clamp=value=>Math.max(0,Math.min(media.duration_s,value));
  const activeWindow=()=>payload.role_windows[get('cc-paths').querySelector('[aria-pressed="true"]')?.dataset.path];

  function refresh(){
    button.disabled=!ready();
    button.textContent=audio.paused?(audio.ended?'重播':'播放'):'暂停';
    get('f021-play-status').textContent=!ready()?'正在加载媒体':audio.paused?'固定窗 · 3.000 s':'播放中 · 共用时间轴';
    jump.disabled=!ready()||!activeWindow();
  }
  function seekVideo(time, threshold){
    if(video.readyState<1||video.seeking) return;
    const target=Math.min(time,video.duration);
    if(Math.abs(video.currentTime-target)>threshold)video.currentTime=target;
  }
  function paint(time, source, busy){
    desired=clamp(time);loading=busy;
    get('f021-source-time').textContent=`原片时标 ${(media.source_start_s+desired).toFixed(5)} s`;
    const index=Math.max(0,media.pts_ticks.findLastIndex(tick=>tick*media.seconds_per_tick<=desired));
    const ordinal=media.first_display_ordinal+index;
    get('f021-frame').dataset.ordinal=String(ordinal);
    get('f021-frame').textContent=`原片帧 ${ordinal}`;
    get('f021-audition').textContent=source==='original_recording'?'原声试听 · 原始录音精确裁剪':
      '模型输入试听 · 当前所选条件的缩放输入，画面沿用原片';
    seekVideo(desired,audio.paused||audio.seeking ? .0002 : .07);
    refresh();
  }
  function stopVideo(){++playToken;video.pause();seekVideo(desired,.0002);refresh();}
  async function startVideo(){
    if(audio.paused||!video.paused)return;
    const token=++playToken;
    seekVideo(audio.currentTime,.0002);
    try {await video.play();if(token!==playToken&&audio.paused)video.pause();}
    catch(error){if(token===playToken&&!audio.paused&&error.name!=='AbortError'){
      audio.pause();get('f021-fault').textContent='原片播放未能开始。';
    }}
  }
  button.addEventListener('click',async()=>{
    if(!ready())return;
    if(!audio.paused){audio.pause();return;}
    get('f021-fault').textContent='';
    if(audio.ended||audio.currentTime>=media.duration_s-.0001)seek(0);
    try{await audio.play();}catch(error){if(error.name!=='AbortError')get('f021-fault').textContent='当前试听音轨无法开始播放。';}
  });
  function seek(time){
    slider.value=String(clamp(time));
    slider.dispatchEvent(new Event('input',{bubbles:true}));
  }
  function drag(event){
    const rect=slider.getBoundingClientRect();
    seek((event.clientX-rect.left)/rect.width*media.duration_s);
  }
  slider.addEventListener('pointerdown',event=>{
    if(!ready()||event.button!==0)return;
    event.preventDefault();slider.focus();pointer=event.pointerId;root.dataset.f021Scrub='active';
    slider.setPointerCapture(pointer);drag(event);
  });
  slider.addEventListener('pointermove',event=>{if(event.pointerId===pointer)drag(event);});
  slider.addEventListener('pointerup',event=>{
    if(event.pointerId!==pointer)return;drag(event);pointer=null;delete root.dataset.f021Scrub;
    slider.dispatchEvent(new Event('change',{bubbles:true}));
  });
  for(const type of ['pointercancel','lostpointercapture'])slider.addEventListener(type,event=>{
    if(event.pointerId===pointer){pointer=null;delete root.dataset.f021Scrub;}
  });
  jump.addEventListener('click',()=>{
    const window=activeWindow();if(!window)return;
    audio.pause();seek((window.start_s+window.end_s)/2);
    slider.dispatchEvent(new Event('change',{bubbles:true}));
  });
  root.addEventListener('f021:position',event=>paint(event.detail.time,event.detail.source,event.detail.loading));
  audio.addEventListener('play',startVideo);audio.addEventListener('playing',startVideo);
  for(const type of ['pause','ended','emptied','waiting'])audio.addEventListener(type,stopVideo);
  video.addEventListener('seeked',()=>seekVideo(desired,audio.paused ? .0002 : .07));
  for(const player of [audio,video]){
    for(const type of ['loadedmetadata','loadeddata','canplay'])player.addEventListener(type,refresh);
    player.addEventListener('error',()=>{audio.pause();stopVideo();get('f021-fault').textContent='当前原片或试听音轨无法读取。';});
  }
  addEventListener('pagehide',()=>{audio.pause();video.pause();});
  get('f021-clock').dataset.status=media.clock_verified?'verified':'unverified';
  get('f021-clock').textContent=media.clock_verified?`同窗局部源音轨已核验 · 滞后 ${media.clock.lag_samples} 样本 · 相关 ${media.clock.correlation.toFixed(8)}`:'同窗局部源音轨未核验';
  for(const source of media.sources){
    const item=document.createElement('li'), link=document.createElement('a');
    link.href=source.path;link.textContent=source.path;link.dataset.sha256=source.sha256;
    item.append(link);get('f021-source-links').append(item);
  }
  paint(Number(slider.value),get('cc-audio-source').value,false);
})();</script>'''


def build():
    manifest = json.loads(read(OLD / 'manifest_R1.json', pin=OLD_MANIFEST_SHA))
    member = manifest['files'][OLD_PAGE]
    require(member['sha256'] == OLD_PAGE_SHA, 'Original bundled replay pin differs')
    page = read(OLD / OLD_PAGE, pin=OLD_PAGE_SHA, size=member['bytes']).decode('utf-8')
    bind_payload(page)
    page = page.replace('\r\n', '\n')
    media = bind_media()
    page = replace_once(page, '<meta charset="utf-8">', '<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>F021 原画面与训练音频回放</title>')
    page = replace_once(page, '</style>\n<div id="endpoint-cohort-controls"',
                        '</style>' + STYLE + '\n<div id="endpoint-cohort-controls"')
    page = replace_once(page, '<h2>听声音，比较实际删改</h2>', '<h2>F021 · 原画面与训练音频回放</h2>')
    page = replace_once(page, '  <div id="cc-paths"', '  ' + PANEL + '<div id="cc-paths"')
    page = replace_once(page, '<audio id="cc-player" controls', '<audio id="cc-player" hidden')
    page = replace_once(page, '非排名证书 · 非忠实性证明 · 视频未接入', '固定类别局部敏感度 · 排名与忠实性待验证')
    page = replace_once(page, "el('cc-time').value=state.time_s;", "if(!root.dataset.f021Scrub)el('cc-time').value=state.time_s;")
    page = replace_once(page, "+' s');}\n  function fromAudio", "+' s');root.dispatchEvent(new CustomEvent('f021:position',"
                        "{detail:{time:state.time_s,source:state.source,loading}}));}\n  function fromAudio")
    page = replace_once(page, 'function fromAudio(){if(loading)return;', 'function fromAudio(){if(loading||root.dataset.f021Scrub)return;')
    begin = page.index('  function setAudio(){')
    end = page.index("\n  el('cc-paths')", begin)
    page = page[:begin] + AUDIO_SWITCH + page[end:]
    encoded = json.dumps(media, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    appendix = '<script id="f021-media-data" type="application/json">' + encoded + '</script>\n' + SYNC
    page = replace_once(page, '</html>', appendix + '\n</html>')
    require(sha(PAYLOAD.search(page)[1].encode('utf-8')) == PAYLOAD_SHA, 'Projection changed the exact saved model payload')
    return page.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Rebuilt F021 page differs')
    else:
        output.write_bytes(page)
    print(json.dumps(dict(index_html_sha256=sha(page), original_case_page_sha256=OLD_PAGE_SHA,
                          unchanged_payload_sha256=PAYLOAD_SHA, new_model_calls=0)))


if __name__ == '__main__':
    main()
