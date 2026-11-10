"""Join the sealed F007 audio replay and a verified local silent video proxy."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import wave

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
VISUALIZATIONS = Path('C:/Users/20111/.codex/visualizations/2026/11/02/01a19e9f-9fd0-77d2-9633-82a112b8a131')
SOURCE = VISUALIZATIONS / 'cohort-hap-five-controls-r2.html'
SOURCE_PIN = 'f65775c2cd9e35f3f39b616eb25e33aad9432d5dbbdabb22cfa98de644615644'
PHASE_B_PIN = 'a2a8a1830b52287fdf55cc9197d4325ef40d00a2ec4b8f2d6c6d9202739f0f5f'
PREVIEW_RECEIPT_PIN = 'd125b99a570069a4b2f3102f36e0a0d949c57f5400423a9989af7bf5bec39412'
SAMPLE = 'Ses03F_impro02_F007'
INTERVAL = [46.53125, 49.53125]
CONDITIONS = ['original', 'identity', 'target_zero', 'low_zero', 'random_zero']

AUDIO_SWITCH = '''function setAudio(restorePosition=false){
    const uri=sourceURI(state.source,data,state.path);
    if(!restorePosition && !loading && player.readyState>=1)state.time_s=clamp(player.currentTime);
    pendingSeek=state.time_s;
    if(player.getAttribute('src')===uri){
      if(restorePosition && !loading)player.currentTime=pendingSeek;
      controls();probabilities();draw();return;
    }
    loading=true;
    player.pause();cancelAnimationFrame(frame);
    player.src=uri;
    player.setAttribute('aria-label',state.source==='original_recording'?'同一样本的原始录音精确裁剪':'当前真实模型输入缩放试听');
    player.load();controls();probabilities();draw();
  }'''

BOOTSTRAP = '''(async()=>{
  const payload=document.getElementById('cc-payload');
  if(payload.dataset.encoding==='gzip'){
    const bytes=Uint8Array.from(atob(payload.textContent), character=>character.charCodeAt(0));
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    payload.textContent=await new Response(stream).text();
  }
__F007_RENDERER__
__F007_SYNC__
})().catch(error=>{
  document.getElementById('f007-fault').textContent='回放初始化失败。';
  console.error(error);
});'''


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def replace_one(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError('The pinned replay anchor changed: ' + old[:90])
    return text.replace(old, new, 1)


def write_new(path: Path, raw: bytes) -> None:
    with path.open('xb') as stream:
        stream.write(raw)
    if path.read_bytes() != raw:
        raise ValueError(f'Readback mismatch: {path}')


def pcm(wav: bytes) -> bytes:
    with wave.open(io.BytesIO(wav), 'rb') as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) != (1, 2, 16000, 48000):
            raise ValueError('The fixed crop must contain 48,000 mono PCM16 samples')
        return stream.readframes(48000)


def load_bindings(media_dir: Path):
    raw = SOURCE.read_bytes()
    if len(raw) != 876746 or sha(raw) != SOURCE_PIN:
        raise ValueError('The accepted F007 audio fragment differs')
    match = re.fullmatch(r'(.*?)<script id="cc-payload" type="application/json">(.*?)</script>\s*<script>\s*(.*?)\s*</script>\s*',
                         raw.decode('utf-8'), re.S)
    if not match:
        raise ValueError('Expected the pinned F007 replay fragment structure')
    markup, payload, renderer = match.groups()
    data = json.loads(payload)
    original = data['original_audio']
    if (data['sample_id'], data['partition'], data['fixed_target_index'], data['fixed_target_class'],
            data['phase_b_manifest_sha256'], data['actual_trained_parent_bound'], data['paired_AV'],
            data['path_order'], data['audio']['duration_s'],
            [original['first_source_sample'], original['last_source_sample_exclusive']]) != (
            SAMPLE, 'train', 1, 'hap', PHASE_B_PIN, True, False, CONDITIONS, 3.0, [19660, 67660]):
        raise ValueError('Saved case identity, fixed target or conditions differ')
    old_wav = base64.b64decode(original['audio_data_uri'].removeprefix('data:audio/wav;base64,'), validate=True)
    receipt_path = media_dir / 'preview_receipt.json'
    receipt_raw = receipt_path.read_bytes()
    if sha(receipt_raw) != PREVIEW_RECEIPT_PIN:
        raise ValueError('The verified local media receipt differs')
    receipt = json.loads(receipt_raw)
    if receipt['source_interval_seconds'] != INTERVAL or receipt['source_crop_half_open_samples'] != [19660, 67660]:
        raise ValueError('Media window does not match the saved model crop')
    for key in ('physical_lip_synchrony_verified', 'global_AV_alignment_verified', 'ROI_identity_verified', 'trained_visual_parent_bound'):
        if receipt[key] is not False:
            raise ValueError(f'Media preview cannot grant {key}')
    video_meta = receipt['video']
    if (video_meta['file'], video_meta['audio_stream_count'], video_meta['frame_count'],
            video_meta['track_duration_seconds']) != ('f007_original.mp4', 0, 91, 3):
        raise ValueError('The preview must be the silent three-second source-frame crop')
    if [row['display_ordinal'] for row in video_meta['frames']] != list(range(1394, 1485)):
        raise ValueError('Expected the 91 registered display ordinals in order')
    video = (media_dir / video_meta['file']).read_bytes()
    audio_meta = receipt['audio']
    if audio_meta['file'] != 'f007_original_crop.wav':
        raise ValueError('Unexpected original audio filename')
    new_wav = (media_dir / audio_meta['file']).read_bytes()
    if (sha(video) != video_meta['sha256'] or len(video) != video_meta['bytes'] or
            sha(new_wav) != audio_meta['sha256'] or pcm(new_wav) != pcm(old_wav) or
            sha(pcm(new_wav)) != audio_meta['PCM_sha256']):
        raise ValueError('New source crop differs from the accepted playback bytes')
    clock = receipt['selected_audio']
    evidence = dict(sample_id=SAMPLE, source_start_s=INTERVAL[0], source_end_s=INTERVAL[1], duration_s=3,
        source_crop_half_open_samples=[19660, 67660], local_source_audio_clock_agreement=clock['local_source_audio_clock_agreement'],
        physical_lip_synchrony_verified=False, global_AV_alignment_verified=False, ROI_identity_verified=False,
        trained_visual_parent_bound=False, video_sha256=sha(video), video_frame_count=91,
        audio_pcm_sha256=sha(pcm(old_wav)), phase_b_manifest_sha256=PHASE_B_PIN, preview_receipt_sha256=sha(receipt_raw))
    return markup, payload, renderer, evidence, video


def build_fragment(markup, payload, renderer, evidence, video_uri, *, compress):
    start = markup.index('  <div id="cc-paths"')
    end = markup.index('  <div class="cc-plots">')
    controls = markup[start:end]
    controls = replace_one(controls, '共用位置 ', '片段位置 ')
    controls = replace_one(controls, 'step="0.0000625"', 'step="0.001"')
    slot = (HERE / 'f007_real_av_replay_slot.html').read_text('utf-8')
    slot = replace_one(slot, '__F007_CONTROLS__', controls)
    slot = replace_one(slot, '__F007_VIDEO_URI__', video_uri)
    slot = replace_one(slot, '__F007_CLOCK_STATUS__', '已核验' if evidence['local_source_audio_clock_agreement'] else '待确认')
    note = ('原片范围 [46.53125, 49.53125) 秒，91 帧。片段起点沿用当时正在显示的原帧，'
            '其余帧保留原呈现时间差。播放以同窗原录音或当前条件试听为时钟。')
    slot = replace_one(slot, '__F007_TIMELINE_NOTE__', note)
    markup = markup[:start] + slot + markup[end:]
    markup = replace_one(markup, '<h2>听声音，比较实际删改</h2>', '<h2>F007 真实视听回放</h2>')
    markup = replace_one(markup, '非排名证书 · 非忠实性证明 · 视频未接入', '固定类别局部敏感度 · 排名与忠实性待验证')
    renderer = replace_one(renderer, "text('cc-origin','真实训练音频模型 · 五条件实际重算')",
                           "text('cc-origin','IEMOCAP · 已训练音频模型 A000 · 五条件保存结果')")
    renderer = replace_one(renderer, "'原录音 '+(data.original_audio.source_start_s+state.time_s)",
                           "'原声文件内 '+(data.original_audio.source_start_s+state.time_s)")
    renderer = replace_one(renderer, "+' s');}\n  function fromAudio", "+' s');root.dispatchEvent(new CustomEvent('f007:position',{detail:{time_s:state.time_s}}));}\n  function fromAudio")
    switch_start = renderer.index('  function setAudio(){')
    switch_end = renderer.index("\n  el('cc-paths')", switch_start)
    renderer = renderer[:switch_start] + '  ' + AUDIO_SWITCH + renderer[switch_end:]
    renderer = replace_one(renderer, 'if(restore(e.detail?.globals?.widgetState))setAudio();',
                           'if(restore(e.detail?.globals?.widgetState))setAudio(true);')
    renderer = replace_one(renderer, '...data.provenance,local_quality_assessed:true',
                           '...data.provenance,remaining31_not_executed:undefined,'
                           'historical_pilot_snapshot_remaining31_not_executed:data.provenance.remaining31_not_executed,'
                           'local_quality_assessed:true')
    script = replace_one(BOOTSTRAP, '__F007_RENDERER__', renderer)
    script = replace_one(script, '__F007_SYNC__', (HERE / 'f007_real_av_replay_sync.js').read_text('utf-8'))
    content = payload
    encoding = ''
    if compress:
        packed = gzip.compress(payload.encode('utf-8'), mtime=0)
        assert gzip.decompress(packed) == payload.encode('utf-8')
        content = base64.b64encode(packed).decode('ascii')
        encoding = ' data-encoding="gzip"'
    media_json = json.dumps(evidence, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    return ('<section id="f007-replay" aria-label="F007 已训练音频模型与真实媒体回放">\n' + markup +
            f'<script id="cc-payload" type="application/json"{encoding}>{content}</script>\n' +
            f'<script id="f007-media-evidence" type="application/json">{media_json}</script>\n' +
            '<script>\n' + script + '\n</script>\n</section>\n').encode('utf-8')


def build(output: Path, inline_path: Path, revision: str) -> dict:
    markup, payload, renderer, evidence, video = load_bindings(output / 'media_preview')
    standalone = build_fragment(markup, payload, renderer, evidence, 'media_preview/f007_original.mp4', compress=False)
    wrapper = (HERE / 'f007_real_av_replay_standalone.html').read_text('utf-8')
    standalone = replace_one(wrapper, '__F007_FRAGMENT__', standalone.decode('utf-8')).encode('utf-8')
    inline = build_fragment(markup, payload, renderer, evidence,
                            'data:video/mp4;base64,' + base64.b64encode(video).decode('ascii'), compress=True)
    if len(inline) >= 1_000_000:
        raise ValueError(f'Inline view exceeds the 1 MB limit: {len(inline)}')
    index = output / ('index.html' if revision == 'R1' else f'index_{revision}.html')
    receipt = output / f'replay_build_receipt_{revision}.json'
    fragment = output / f'inline_fragment_{revision}.html'
    if inline_path.parent != VISUALIZATIONS or any(path.exists() for path in (inline_path, index, fragment, receipt)):
        raise ValueError('Both delivery paths must be new and explicit')
    write_new(index, standalone)
    write_new(fragment, inline)
    write_new(inline_path, inline)
    result = dict(status='saved_audio_conditions_and_verified_local_video_proxy_joined', sample_id=SAMPLE,
        source_fragment_sha256=SOURCE_PIN, unchanged_audio_payload_sha256=sha(payload.encode('utf-8')),
        media=evidence, standalone_file=index.name, standalone_sha256=sha(standalone), standalone_bytes=len(standalone),
        inline_sha256=sha(inline), inline_bytes=len(inline), inline_path=str(inline_path),
        new_model_forwards=0, new_backward_calls=0, checkpoint_reads=0)
    write_new(receipt, (json.dumps(result, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('inline_path', type=Path)
    parser.add_argument('--revision', choices=['R1', 'R2'], default='R1')
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'artifacts/interpretability'):
        raise ValueError('Expected an independent replay artifact directory')
    print(json.dumps(build(output, args.inline_path, args.revision), ensure_ascii=True))


if __name__ == '__main__':
    main()
