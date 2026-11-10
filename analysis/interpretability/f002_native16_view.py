"""Source-bound native-frame display, retaining the accepted audio data exactly.

No model, decoder, original AVI, lag arrays or old scientific reader is run.
Only already-accepted private native PNGs are transcoded for compact display.
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'artifacts/interpretability/F002_SOURCE_CLOCK_STATUS_VIEW_001_20261105/f002-source-clock-status-r3.html'
OLD_SHA='a2784295840a2a0a00a63e6345494dedb72ee77e51ae4b6cc14e5b4427246e3b'
TEMPLATE=Path(__file__).with_name('f002_native16_slot.html')
ORDINALS=[548,551,555,558,562,565,569,572,576,579,583,586,589,593,596,600]
UNPACK="""async function unpack(id){const n=document.getElementById(id);if(!n)throw Error('缺少保存数据');const raw=Uint8Array.from(atob(n.textContent.trim()),c=>c.charCodeAt(0));if(typeof DecompressionStream==='undefined')throw Error('浏览器不支持保存数据解包');const text=await new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))).text();n.textContent=text;n.dataset.encoding='decoded-json';return JSON.parse(text);}\n"""

def need(value,message):
    if not value:raise ValueError(message)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def bounded(path,maximum):
    path=Path(path);need(path.is_file() and not path.is_symlink() and path.stat().st_size<=maximum,'Bounded regular file required')
    before=path.stat();raw=path.read_bytes();after=path.stat()
    need((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Input changed during display export')
    return raw
def payload(text,name):
    pattern=r'(<script id="'+re.escape(name)+r'" type="application/json">)(.*?)(</script>)'
    matches=list(re.finditer(pattern,text,re.S));need(len(matches)==1,'One pinned payload required: '+name)
    return matches[0]
def source_index(path,expected):
    raw=bounded(path,131072);need(sha(raw)==expected,'Externally pinned source index required')
    data=json.loads(raw)
    need(type(data['schema_version']) is int and data['schema_version']==1 and data['sample_id']=='Ses03F_impro01_F002'
        and data['source_video_sha256']=='759fd0a92008813403e86fcb8f70ac1e536be7ad9f73a69ec06551f762245b63'
        and data['old_reference_ordinals']==ORDINALS
        and [f['display_ordinal'] for f in data['frames']]==ORDINALS
        and all(type(f['display_ordinal']) is int for f in data['frames']),'Fixed16 source-frame binding required')
    need(type(data['actual_source_native_old16_coverage']) is int and data['actual_source_native_old16_coverage']==16
        and data['target_ROI_identity_verified'] is False and data['physical_AV_alignment_verified'] is False
        and data['visual_trained_parent_bound'] is False,'Native coverage must not imply ROI/AV/visual-model claims')
    return data
def build(index_path,expected_index_sha256,output):
    old=bounded(OLD,1000000);need(sha(old)==OLD_SHA,'Exact accepted R3 viewer required')
    index=source_index(index_path,expected_index_sha256)
    text=old.decode('utf-8');audio_match=payload(text,'ecr-payload');audio_raw=audio_match[2].encode('utf-8')
    video_match=payload(text,'f002-av-reference-payload');video=json.loads(video_match[2])
    need([f['decoded_ordinal'] for f in video['frames']]==ORDINALS,'Accepted frame order differs')
    from PIL import Image
    display=[]
    for frame,source in zip(video['frames'],index['frames']):
        path=Path(source['PNG_path'])
        need(path.resolve().is_relative_to((ROOT/'artifacts/interpretability').resolve()),'Native source path escapes analysis')
        raw=bounded(path,5242880);need(sha(raw)==source['PNG_sha256'],'Accepted native PNG bytes differ')
        with Image.open(io.BytesIO(raw)) as image:
            need(image.format=='PNG' and image.size==(720,480) and image.mode=='RGB','Accepted native PNG format differs')
            target=io.BytesIO();image.save(target,format='JPEG',quality=24,optimize=False,progressive=False)
        jpeg=target.getvalue();need(len(jpeg)<=20000,'Bounded source display JPEG required')
        frame['native_preview_data_uri']='data:image/jpeg;base64,'+base64.b64encode(jpeg).decode('ascii')
        frame['native_PNG_sha256']=source['PNG_sha256'];frame['native_display_JPEG_sha256']=sha(jpeg)
        frame['native_source_geometry']=[720,480];frame['native_display_lossy']=True
        display.append(dict(ordinal=source['display_ordinal'],native_PNG_sha256=source['PNG_sha256'],
            display_JPEG_sha256=sha(jpeg),display_JPEG_bytes=len(jpeg)))
    video['actual_source_native_old16_coverage']=16
    video['native_display_encoding']=dict(format='JPEG',quality=24,width=720,height=480,lossy=True)
    replacements={'ecr-payload':audio_raw,'f002-av-reference-payload':canonical(video)}
    for name,raw in replacements.items():
        match=payload(text,name);compressed=gzip.compress(raw,compresslevel=9,mtime=0)
        encoded=base64.b64encode(compressed).decode('ascii')
        need(gzip.decompress(base64.b64decode(encoded))==raw,'Lossless display-container roundtrip differs')
        text=text[:match.start(2)]+encoded+text[match.end(2):]
    for name in replacements:
        exact="JSON.parse(document.getElementById('"+name+"').textContent)"
        need(text.count(exact)==1,'Accepted initializer differs')
        text=text.replace(exact,"await unpack('"+name+"')",1)
    need(text.count('(() => {')==2,'Expected exactly two accepted interface initializers')
    text=text.replace('(() => {','(async () => {\n'+UNPACK)
    text=text.replace("image=get('f002-av-image');","image=get('f002-av-image'),nativeImage=get('f002-native-image');",1)
    hook='image.src=frame.jpeg_data_uri;image.dataset.referenceFrame=String(index);'
    need(text.count(hook)==1,'Accepted image/time hook differs')
    text=text.replace(hook,hook+"nativeImage.src=frame.native_preview_data_uri;nativeImage.dataset.decodedOrdinal=String(frame.decoded_ordinal);nativeImage.dataset.nativePngSha256=frame.native_PNG_sha256;nativeImage.dataset.referenceCondition='original_video';",1)
    marker='  <img id="f002-av-image"'
    need(text.count(marker)==1,'Accepted face preview slot differs')
    template=bounded(TEMPLATE,8192).decode('utf-8')
    text=text.replace(marker,template+'\n  <span class="text-small">51×51源区域的显示放大 · 未增加源分辨率</span>\n'+marker,1)
    text=text.replace('原视频参考 · 16帧','原生来源画面 · 16帧',1)
    text=text.replace('零偏移假设未验证 · 目标ROI身份未验 · 视觉模型未接入',
        '16帧原生来源已读回 · 目标ROI身份未验 · 视觉模型未接入',1)
    # Preserve the original complete-segment audio output semantics and explicit AV boundary.
    old_status="原视频参考已接入 · 零偏移假设未验证 · 目标ROI身份未验 · 视觉模型未接入"
    text=text.replace(old_status,'原生16帧参考已接入 · 局部音轨时基通过 · 物理AV/ROI身份未验 · 视觉模型未接入',1)
    stale='人物视频和配对视听模型尚未接入'
    need(text.count(stale)==1,'Expected one inherited record-summary media label')
    text=text.replace(stale,'人物画面目前仅作原视频参考；配对视听模型尚未接入',1)
    # A failed local unpack must surface visibly rather than leave an apparently valid blank view.
    catch="})().catch(error=>{const r=document.getElementById('f002-av-reference-replay');const s=r&&r.querySelector('.ecr-scope');if(s){s.textContent='保存数据暂时无法读取';s.setAttribute('role','alert');}console.error(error);});"
    need(text.count('})();')==2,'Expected exact accepted script endings')
    text=text.replace('})();',catch)
    raw=text.encode('utf-8');need(len(raw)<1000000,'Native view must remain below one million bytes')
    output=Path(output);need(not output.exists(),'Unique new fragment required');output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as stream:stream.write(raw)
    need(output.read_bytes()==raw,'Written native view bytes differ')
    return dict(schema_version=1,path=str(output.resolve()),bytes=len(raw),sha256=sha(raw),source_index_sha256=expected_index_sha256,
        prior_view_sha256=OLD_SHA,audio_payload_decompressed_sha256=sha(audio_raw),audio_data_exactly_unchanged=True,
        original_16_face_JPEGs_unchanged=True,native_frames=display,actual_old16_native_coverage=16,
        source_frame_display_lossy=True,display_JPEG_quality=24,source_time_zero_changed=False,
        model_calls=0,source_AVI_reads=0,scientific_reader_reruns=0,ROI_identity_verified=False,
        physical_AV_alignment_verified=False,trained_visual_parent_bound=False,
        requires_browser_DecompressionStream=True,browser_runtime_QA_performed=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--index-sha256',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.index,a.index_sha256,a.output),ensure_ascii=False))
if __name__=='__main__':main()
