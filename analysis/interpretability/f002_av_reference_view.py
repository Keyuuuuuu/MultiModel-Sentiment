"""Join accepted F002 audio replay and existing JPEGs, without model execution.

Only a pinned prior audio fragment, prior media preview and the new accepted
metadata clock are consumed. Pictures remain an unverified video reference;
they never become visual-model outputs or follow the audio zero intervention.
"""
import argparse
import base64
import copy
from fractions import Fraction
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
AUDIO_HTML=ROOT/'artifacts/interpretability/REAL_ENDPOINT_CONTROLS_VIEW_001_20261105/actual_F002_endpoints_R3.html'
AUDIO_PIN='40e63d7603a45ae76f6606a1191d8a30dbc0c54c4927aaef39be80b73efd1c39'
PREVIEW_HTML=ROOT/'artifacts/interpretability/REAL_MEDIA_VIEWER_001_20261104/preview.html'
PREVIEW_PIN='6d97a872613a647d07975b2c60797ee84b49407fa511af6762884e9dd157ce9d'
TIME_SNAPSHOT=ROOT/'artifacts/interpretability/F002_MEDIA_TIME_BINDING_001_20261105/actual_snapshot_R1'
TIME_PIN='4a6b553581b387d846cbd73912d01bd2d1b0161a5da2be813c6d64713db3860c'
CASE_PIN='3f7c26b79b647cb8746f39b3ced49178d3989be356c55c1742b0e1751c1de0e0'
TEMPLATE=Path(__file__).with_name('f002_av_reference_slot.html')
NEW_ROOT='f002-av-reference-replay'

def _require(value,message):
    if not value:raise ValueError(message)

def _sha(raw):return hashlib.sha256(raw).hexdigest()

def _canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')

def _read(path,maximum=4*1024*1024):
    path=Path(path)
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size<=maximum,'Bounded regular accepted view/metadata required')
    before=path.stat();raw=path.read_bytes();after=path.stat()
    _require((before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino),'Accepted view changed during read')
    return raw

class _Scripts(HTMLParser):
    def __init__(self):super().__init__();self.active=None;self.values={};self.preview_documents=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='iframe' and attrs.get('id')=='codex-visualization':
            self.preview_documents.append(attrs.get('data-srcdoc',attrs.get('srcdoc','')))
        if tag=='script' and attrs.get('type')=='application/json':
            key=attrs.get('id');_require(key and key not in self.values,'Unique embedded payload ID required')
            self.active=key;self.values[key]=''
    def handle_data(self,data):
        if self.active is not None:self.values[self.active]+=data
    def handle_endtag(self,tag):
        if tag=='script':self.active=None

def _payload(text,key):
    parser=_Scripts();parser.feed(text)
    _require(key in parser.values,'Accepted embedded payload missing')
    return json.loads(parser.values[key])

def _preview_payload(text):
    parser=_Scripts();parser.feed(text)
    _require(len(parser.preview_documents)==1,'Exactly one accepted preview document required')
    return _payload(parser.preview_documents[0],'rm-payload')

def _round_display_rows(payload):
    """Reduce only existing layer-display values, never scientific endpoints."""
    result=copy.deepcopy(payload);maximum=0.;count=0
    for condition in result['conditions']:
        for owner,key in [(condition.get('sequence',{}),'values'),*[(m,'rows') for m in condition.get('modules',[])]]:
            if key not in owner:continue
            for row in owner[key]:
                for i,value in enumerate(row):
                    _require(type(value) in (float,int) and math.isfinite(value),'Finite saved display value required')
                    rounded=round(value,6);maximum=max(maximum,abs(rounded-value));row[i]=rounded;count+=1
    result['display_preview_precision']=dict(layer_values_decimal_places=6,maximum_saved_preview_rounding_error=maximum,
        raw_tensors_unchanged=True,endpoint_logits_probabilities_effects_unchanged=True)
    return result,dict(values=count,maximum_error=maximum,decimal_places=6)

def _join_frames(audio,preview,timing):
    _require(audio['sample_id']==preview['sample_id']==timing['sample_id']=='Ses03F_impro01_F002'
        and audio['partition']==preview['partition']==timing['partition']=='train'
        and audio['fold']==preview['fold']==timing['fold']==0,'Same accepted train sample/fold required')
    _require(audio['source_anchor']['endpoint_manifest_sha256']==timing['accepted_audio_case_manifest_sha256']==CASE_PIN,
        'Accepted audio endpoint case differs from time map')
    _require(audio['fixed_target_index']==timing['fixed_target_index']==2 and audio['fixed_target_class']==timing['fixed_target_class']=='neu',
        'Original fixed target cannot change')
    for key in ('AV_alignment_verified','video_origin_verified','target_speaker_ROI_verified','visual_trained_parent_bound','eligible_as_paired_AV_parent'):
        _require(timing[key] is False,'Unverified video/ROI/visual-parent scope must remain explicit')
    _require(preview['AV_alignment_verified'] is False and preview['target_ROI_verified'] is False
        and preview['actual_trained_parent_bound'] is False and preview['model_predictions_available'] is False,
        'Prior pictures are media reference, never a visual-model trace')
    _require(preview['source_files']['audio_member']['sha256']==timing['media']['audio']['source_sha256']
        and preview['source_files']['video_member']['sha256']==timing['media']['video']['source_sha256']
        and audio['original_audio']['source_audio_sha256']==timing['media']['audio']['source_sha256'],
        'Original audio/video source pins differ')
    anchors=timing['timeline']['anchors'];selected=preview['source_window']['source_images']
    duration=float(Fraction(timing['timeline']['clip_duration_s']))
    _require(len(anchors)==len(selected)==len(preview['frames'])==len(preview['frame_times_s'])==16
        and preview['frame_count']==16 and duration==preview['duration_s']==audio['audio']['duration_s']
        and audio['audio']['valid_samples']==29680,'Exact shared duration and16 frame anchors required')
    _require(Fraction(preview['source_window']['video_start_s'])==Fraction(timing['timeline']['video_start_s'])
        and Fraction(preview['source_window']['explicit_video_offset_hypothesis_s'])==0,'Fixed video-offset hypothesis differs')
    frames=[]
    for i,(anchor,source,uri) in enumerate(zip(anchors,selected,preview['frames'])):
        t=float(Fraction(anchor['clip_time_s']))
        _require(anchor['decoded_ordinal']==source['ordinal'] and Fraction(anchor['source_time_s'])==Fraction(source['source_time'])
            and abs(preview['frame_times_s'][i]-t)<=1e-6,'Original reference frame order/time differs')
        _require(isinstance(uri,str) and uri.startswith('data:image/jpeg;base64,'),'Only existing embedded JPEG preview bytes accepted')
        raw=base64.b64decode(uri.split(',',1)[1],validate=True)
        _require(len(raw)<=32*1024 and raw.startswith(b'\xff\xd8') and raw.endswith(b'\xff\xd9'),'Bounded existing JPEG preview required')
        frames.append(dict(decoded_ordinal=anchor['decoded_ordinal'],clip_time_s=t,source_time_s=float(Fraction(anchor['source_time_s'])),
            jpeg_data_uri=uri,jpeg_sha256=_sha(raw)))
    return dict(schema_version=1,sample_id=audio['sample_id'],duration_s=duration,frames=frames,
        source_audio_sha256=timing['media']['audio']['source_sha256'],source_video_sha256=timing['media']['video']['source_sha256'],
        AV_alignment_verified=False,target_speaker_ROI_verified=False,visual_trained_parent_bound=False,
        video_offset_hypothesis_s='0',video_frame_condition='original_video',reference_frames_do_not_follow_audio_zeroing=True)

def build_f002_av_reference_view(output, *, endpoint_html=AUDIO_HTML, expected_endpoint_html_sha256,
        media_preview_html=PREVIEW_HTML, expected_media_preview_sha256, time_snapshot=TIME_SNAPSHOT,
        expected_time_snapshot_manifest_sha256):
    """New fragment from pinned prior display bytes; no inference or decoding."""
    _require(expected_endpoint_html_sha256==AUDIO_PIN and expected_media_preview_sha256==PREVIEW_PIN
        and expected_time_snapshot_manifest_sha256==TIME_PIN,'Only the fixed accepted F002 inputs are registered')
    audio_raw=_read(endpoint_html);preview_raw=_read(media_preview_html)
    _require(_sha(audio_raw)==AUDIO_PIN and _sha(preview_raw)==PREVIEW_PIN,'Accepted audio or media-preview bytes differ')
    manifest_raw=_read(Path(time_snapshot)/'manifest.json');_require(_sha(manifest_raw)==TIME_PIN,'Accepted time snapshot pin differs')
    item=json.loads(manifest_raw)['files']['report.json'];timing_raw=_read(Path(time_snapshot)/'report.json')
    _require(len(timing_raw)==item['bytes'] and _sha(timing_raw)==item['sha256'],'Accepted time report bytes differ')
    original=audio_raw.decode('utf-8');audio=_payload(original,'ecr-payload');preview=_preview_payload(preview_raw.decode('utf-8'))
    frames=_join_frames(audio,preview,json.loads(timing_raw));display,rounding=_round_display_rows(audio)
    pattern=r'(<script id="ecr-payload" type="application/json">)(.*?)(</script>)'
    matches=list(re.finditer(pattern,original,re.S));_require(len(matches)==1,'Exactly one accepted audio payload required')
    match=matches[0];text=original[:match.start(2)]+_canonical(display).decode('utf-8').replace('<','\\u003c')+original[match.end(2):]
    text=text.replace('endpoint-control-replay',NEW_ROOT)
    template=_read(TEMPLATE,24*1024).decode('utf-8')
    start='<!-- F002_VIDEO_SLOT_START -->';end='<!-- F002_VIDEO_SLOT_END -->'
    _require(template.count(start)==template.count(end)==1,'One independent video reference slot required')
    slot=template.split(start,1)[1].split(end,1)[0]
    appendix=template.split(start,1)[0]+template.split(end,1)[1]
    marker='<div id="ecr-audio-sources"';_require(text.count(marker)==1,'Stable accepted audio-source slot differs')
    text=text.replace(marker,slot+'\n      '+marker,1)
    media_assignment=r"text\('ecr-media-status',hasOriginal\?.*?\);"
    text,count=re.subn(media_assignment,"text('ecr-media-status','原视频参考已接入 · 零偏移假设未验证 · 目标ROI身份未验 · 视觉模型未接入');",text,count=1)
    _require(count==1,'Stable accepted media-status hook differs')
    text=text.replace('aria-label="音频五条件实际比较"','aria-label="原视频参考与真实音频五条件联动"',1)
    text=text.replace('<h2>听声音，比较实际响应</h2>','<h2>沿画面与声音，查看音频响应</h2>',1)
    _require(appendix.count('__F002_AV_REFERENCE_PAYLOAD__')==1,'One video reference payload marker required')
    text+=appendix.replace('__F002_AV_REFERENCE_PAYLOAD__',_canonical(frames).decode('utf-8').replace('<','\\u003c'))
    raw=text.encode('utf-8');_require(len(raw)<1_000_000,'Joined inline reference must remain below one million bytes')
    output=Path(output);_require(not output.exists(),'New unique AV reference fragment required')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as stream:stream.write(raw)
    _require(output.read_bytes()==raw,'Joined reference byte readback differs')
    return dict(path=str(output.resolve()),bytes=len(raw),sha256=_sha(raw),sample_id=audio['sample_id'],
        endpoint_html_sha256=AUDIO_PIN,prior_media_preview_sha256=PREVIEW_PIN,time_snapshot_manifest_sha256=TIME_PIN,
        frame_count=16,shared_audio_conditions=5,preview_layer_rounding=rounding,
        endpoint_logits_probabilities_effects_unchanged=True,embedded_audio_URIs_unchanged=True,
        embedded_JPEG_bytes_unchanged=True,actual_new_model_forwards=0,actual_new_backwards=0,
        raw_media_or_case_array_reads=False,old_actual_case_reader_reruns=0,AV_alignment_verified=False,
        target_speaker_ROI_verified=False,visual_trained_parent_bound=False,contains_private_media=True,
        original_sources_modified=False,browser_runtime_QA_performed=False,
        source_sha256=_sha(_read(__file__)),appendix_sha256=_sha(_read(TEMPLATE)))

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args(argv)
    result=build_f002_av_reference_view(args.output,expected_endpoint_html_sha256=AUDIO_PIN,
        expected_media_preview_sha256=PREVIEW_PIN,expected_time_snapshot_manifest_sha256=TIME_PIN)
    print(json.dumps(result,ensure_ascii=True))

if __name__=='__main__':main()
