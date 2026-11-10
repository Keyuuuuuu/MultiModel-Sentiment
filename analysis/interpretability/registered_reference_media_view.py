"""Native original-audio playback linked to one verified real A000 reference.

This reference-only entry does not weaken the complete power8 case gate. It
does not run a model or claim attribution, controls, cohort or AV completion.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from . import single_audio_replay
from .power8_replay_original_audio import verify_original_audio_crop,MODEL_SOURCE_SHA256
from .trace_recorder import canonical,sha

MAX_HTML_BYTES=2*1024*1024+128*1024


def _read(path):return json.loads(Path(path).read_text('utf-8'))
def _hex(value):return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def _preflight(directory,sample_id,expected):
    trace=_read(directory/'trace/trace.json')
    single_audio_replay._metadata_scope(trace,sample_id,allow_registered=True)
    context=trace['context'];claim=_read(directory/'execution_claim.json');report=_read(directory/'report.json')
    if (context.get('origin')!='verified_registered_parent' or trace.get('parent_identity_verified') is not True
            or trace.get('precision')!='fp32' or trace.get('device')!='cpu' or context.get('fold')!=0
            or context.get('model_source_sha256')!=MODEL_SOURCE_SHA256
            or context.get('AV_alignment_verified') is not False or context.get('target_speaker_ROI_verified') is not False
            or claim.get('synthetic') is not False or report.get('synthetic') is not False
            or report.get('actual_real_trained_parent') is not True or report.get('sample_id')!=sample_id):
        raise ValueError('Only a verified real fold0 CPU FP32 A000 reference may be linked to original voice')
    if not _hex(expected) or sha(directory/'manifest.json')!=expected:
        raise ValueError('External reference manifest SHA differs before saved-tensor verification')
    return trace


NATIVE_SECTION='''<section id="rrm-original-audio" class="iar-panel" aria-label="真实原始录音与已保存模型参考联动">
  <div class="iar-title"><h3>真实原始录音与模型响应</h3><span>参考轨迹 · 仅音频</span></div>
  <p class="iar-note">已绑定真实训练音频模型及同一样本的原始录音。归因与干预尚未执行；不是配对视听模型，也不宣称复现历史 BF16 验证概率。</p>
  <audio id="rrm-player" controls preload="metadata" aria-label="同一样本的原始录音裁剪，未经编辑"></audio>
  <p id="rrm-source-offset" class="iar-note"></p><p id="rrm-original-position" class="iar-note"></p>
</section>'''

NATIVE_BRIDGE='''
<style>
#iemocap-audio-replay #iar-play{display:none!important}
#iemocap-audio-replay #rrm-original-audio{margin:0 20px 16px}
#iemocap-audio-replay #rrm-player{display:block;width:100%;margin:10px 0}
#iemocap-audio-replay #rrm-original-position{font-variant-numeric:tabular-nums}
@media(max-width:600px){#iemocap-audio-replay #rrm-original-audio{margin:0 12px 12px}}
</style>
<script>
(() => {
  const root=document.getElementById('iemocap-audio-replay'),data=JSON.parse(document.getElementById('iar-bundle').textContent),recording=data.registered_original_audio;
  const audio=root.querySelector('#rrm-player'),range=root.querySelector('#iar-time'),duration=recording.duration_s;
  let frame=0,synchronizing=false,lastPaint=0;
  const clamp=value=>Math.max(0,Math.min(duration,Number.isFinite(value)?value:0));
  function position(){root.querySelector('#rrm-original-position').textContent='原始 utterance WAV 位置 '+(recording.source_start_s+clamp(Number(range.value))).toFixed(5)+' s；此时间不是视频对齐时间。';}
  function fromAudio(){if(audio.readyState<1)return;synchronizing=true;range.value=String(clamp(audio.currentTime));range.dispatchEvent(new Event('input',{bubbles:true}));synchronizing=false;position();}
  function tick(stamp){if(audio.paused)return;if(!lastPaint||stamp-lastPaint>=30){fromAudio();lastPaint=stamp;}frame=requestAnimationFrame(tick);}
  audio.src=recording.audio_data_uri;
  audio.addEventListener('loadedmetadata',()=>{audio.currentTime=clamp(Number(range.value));position();});
  audio.addEventListener('timeupdate',fromAudio);audio.addEventListener('seeking',fromAudio);
  audio.addEventListener('play',()=>{lastPaint=0;cancelAnimationFrame(frame);frame=requestAnimationFrame(tick);});
  audio.addEventListener('pause',()=>{cancelAnimationFrame(frame);fromAudio();range.dispatchEvent(new Event('change',{bubbles:true}));});
  audio.addEventListener('ended',()=>{fromAudio();range.dispatchEvent(new Event('change',{bubbles:true}));});
  range.addEventListener('input',()=>{if(!synchronizing&&audio.readyState>=1)audio.currentTime=clamp(Number(range.value));position();});
  window.addEventListener('openai:set_globals',()=>{if(audio.readyState>=1)audio.currentTime=clamp(Number(range.value));position();root.querySelector('#iar-analysis-status').textContent='真实参考已就绪 · 归因/干预未执行';});
  root.querySelector('#rrm-source-offset').textContent='原始录音裁剪 '+recording.source_start_s.toFixed(5)+'–'+recording.source_end_s.toFixed(5)+' s；与本页 0–'+duration.toFixed(3)+' s 一一对应。PCM 原样保留，没有归一化或编辑。下方波形是模型收到的归一化输入。';
  root.querySelector('#iar-recording-note').textContent='已核验同一原始录音与真实模型参考。原生播放器、时间滑条及保存的参考响应共用片段时间；概率始终是完整片段输出。';
  root.querySelector('#iar-speed').textContent='原声播放 · 1×';
  root.querySelector('#iar-analysis-status').textContent='真实参考已就绪 · 归因/干预未执行';
  root.querySelector('#iar-analysis-empty').textContent='固定类别归因、匹配干预和数值质量尚未执行。本页只展示真实参考输入、完整片段输出和具名层，不提供贡献图或忠实性结论。';
  position();audio.load();
})();
</script>
'''


def build_reference_media_view(reference_directory,sample_id,original_audio_path,output,expected_reference_manifest_sha256):
    """Verify one real reference once, then attach its exact original PCM crop."""
    directory,output=Path(reference_directory).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Reference media views are immutable; choose a new output')
    if output.is_relative_to(directory):raise ValueError('A viewer cannot be written inside its fixed source reference')
    metadata=_preflight(directory,sample_id,expected_reference_manifest_sha256)
    references={name:sha(directory/name) for name in ['manifest.json','execution_claim.json','report.json','trace/trace.json']}
    payload=single_audio_replay.build_audio_payload(directory/'trace',sample_id,binding_directory=directory)
    if (payload.get('actual_trained_parent_bound') is not True or payload.get('synthetic_only') is not False
            or payload.get('sample_id')!=sample_id or payload.get('partition')!=metadata['context']['partition']
            or payload.get('trace_id')!=metadata['trace_id']
            or payload.get('origin')!='verified_registered_parent' or payload.get('parent_identity_verified') is not True
            or payload.get('original_recording_bound') is not True or payload.get('analysis') is not None
            or payload.get('precision')!='fp32' or payload.get('device')!='cpu'
            or payload.get('attribution_computed') is not False or payload.get('fit_or_test_performed') is not False):
        raise ValueError('A reference-only real payload is required; no synthetic or full-analysis relabeling')
    if payload['reference_files']['trace.json']!=sha(directory/'trace/trace.json'):
        raise ValueError('Verified payload trace differs from selected frozen metadata')
    valid=payload['input']['reduction']['original_valid_samples']
    original=verify_original_audio_crop(metadata['context'],original_audio_path=original_audio_path,valid_samples=valid)
    if (payload['sample_id']!=original['sample_id'] or payload['partition']!=original['partition']
            or payload['input']['sample_rate']!=original['sample_rate'] or payload['input']['duration_s']!=original['duration_s']
            or payload['window']!=dict(start_s=original['source_start_s'],end_s=original['source_end_s'])
            or payload['binding_evidence']['source_audio_sha256']!=original['source_audio_sha256']):
        raise ValueError('Original recording crop does not belong to this verified model reference')
    original.update(status='source_bound_trained_reference_original_excerpt',model_media_binding_verified=True,
        parent_reference_manifest_sha256=expected_reference_manifest_sha256,current_parent_reload_performed=False,
        cohort_member_verified=False,attribution_computed=False,controls_executed=False,
        saved_parent_reference_verified=True,
        verification_scope='same_verified_real_registered_reference_PCM_not_attribution_control_cohort_or_AV')
    payload.update(work_package='IEMOCAP-REGISTERED-REFERENCE-MEDIA-VIEW-001',registered_original_audio=original,
        origin_label='真实训练音频模型 · 原始录音联动',original_audio_playback_provided=True,
        attribution_computed=False,controls_executed=False,cohort_member_verified=False,
        AV_alignment_verified=False,target_speaker_ROI_verified=False,real_pilot_execution_admitted=False,
        formal_method_proven=False,explanation_faithfulness_verified=False,
        reference_manifest_sha256=expected_reference_manifest_sha256)
    template_path=Path(single_audio_replay.__file__).with_name('single_audio_viewer.html')
    template=template_path.read_text('utf-8')
    marker='__SINGLE_AUDIO_PAYLOAD__'
    if template.count(marker)!=1 or template.count('</header>')!=1:raise ValueError('One intact saved-audio viewer template required')
    encoded=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    for value,replacement in [('&','\\u0026'),('<','\\u003c'),('>','\\u003e'),('\u2028','\\u2028'),('\u2029','\\u2029')]:encoded=encoded.replace(value,replacement)
    content=template.replace(marker,encoded).replace('</header>','</header>'+NATIVE_SECTION,1)
    text='这里保持参考预测。已保存的干预输出在下方单独选择；拖动不重新推理。'
    content=content.replace(text,'这是此真实参考的完整片段预测；拖动只联动原声和保存的内部响应，不改变概率或重新推理。归因与干预尚未执行。',1)+NATIVE_BRIDGE
    raw=content.encode('utf-8')
    if len(raw)>=MAX_HTML_BYTES:raise ValueError('Reference audio view exceeds its finite HTML bound')
    if sha(directory/'manifest.json')!=expected_reference_manifest_sha256 or any(sha(directory/name)!=digest for name,digest in references.items()):
        raise ValueError('Source reference changed while exporting original-audio view')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as stream:stream.write(raw)
    if output.read_bytes()!=raw:raise ValueError('Reference media HTML byte readback differs')
    return dict(output=str(output),bytes=len(raw),sha256=sha(output),sample_id=sample_id,
        reference_manifest_sha256=expected_reference_manifest_sha256,reference_verifications=1,
        actual_trained_parent_bound=True,original_audio_playback_provided=True,original_source_sha256=original['source_audio_sha256'],
        excerpt_wav_sha256=original['excerpt_wav_sha256'],model_calls=0,model_or_checkpoint_reloaded=False,
        attribution_computed=False,controls_executed=False,cohort_member_verified=False,eligible_as_paired_AV_parent=False,
        AV_alignment_verified=False,formal_method_proven=False,explanation_faithfulness_verified=False,
        source_sha256=sha(__file__),template_sha256=sha(template_path))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',required=True);parser.add_argument('--sample-id',required=True)
    parser.add_argument('--original-audio',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--expected-reference-manifest-sha256',required=True)
    args=parser.parse_args()
    print(json.dumps(build_reference_media_view(args.reference,args.sample_id,args.original_audio,args.output,
        args.expected_reference_manifest_sha256),ensure_ascii=False))
