"""Explicitly join accepted disjoint frame records; make private review sheets."""
from pathlib import Path
import hashlib
import json
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
ORDINALS=[548,551,555,558,562,565,569,572,576,579,583,586,589,593,596,600]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def put(path,value):
    with path.open('xb') as f:f.write((json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
def main():
    p3=ROOT/'artifacts/interpretability/F002_NATIVE3_ACTUAL_DELIVERY_001_20261105/readback_R1.json'
    p14=HERE/'native14_readback_R1.json'
    data=[json.loads(p.read_bytes()) for p in [p3,p14]]
    runs=[Path(d['run_directory']) for d in data]
    requests=[json.loads((r/'request.json').read_bytes()) for r in runs]
    assert all(d['accepted'] and not d['failures'] and not any(d['claims'].values()) for d in data)
    assert requests[0]['source']==requests[1]['source']
    records=[];seen=set()
    for p,d,run,req in zip([p3,p14],data,runs,requests):
        assert sha((run/'request.json').read_bytes())==d['request_sha256']
        for f in d['details']['frames']:
            ordinal=f['display_ordinal']
            if ordinal==574:continue
            assert ordinal in ORDINALS and ordinal not in seen and f['producer_reported_prior_YUV_equal']
            path=run/'native_frames'/f['path'];raw=path.read_bytes()
            assert len(raw)==f['png_bytes'] and sha(raw)==f['png_sha256']
            seen.add(ordinal)
            records.append(dict(display_ordinal=ordinal,PNG_path=str(path),PNG_sha256=f['png_sha256'],
                readback_path=str(p),readback_sha256=sha(p.read_bytes()),request_sha256=d['request_sha256']))
    assert seen==set(ORDINALS)
    records.sort(key=lambda f:f['display_ordinal'])
    index=dict(schema_version=1,sample_id='Ses03F_impro01_F002',
        source_video_sha256=requests[0]['source']['prior_verified_sha256'],source_metadata=requests[0]['source'],
        old_reference_ordinals=ORDINALS,frames=records,actual_source_native_old16_coverage=16,
        cross_scope_union_verified=True,extra_ordinal574_not_counted=True,
        verification_scope='accepted_producer_report_bindings_and_saved_native_PNG_integrity',
        target_ROI_identity_verified=False,physical_AV_alignment_verified=False,visual_trained_parent_bound=False)
    put(HERE/'native16_source_index_R1.json',index)
    font=ImageFont.load_default(size=14)
    for group in range(4):
        sheet=Image.new('RGB',(610,4*276),(255,255,255));draw=ImageDraw.Draw(sheet)
        for row,record in enumerate(records[group*4:(group+1)*4]):
            image=Image.open(record['PNG_path']).convert('RGB')
            context=image.crop((0,120,360,360))
            context_draw=ImageDraw.Draw(context)
            context_draw.rectangle((189,74,239,124),outline=(0,110,180),width=1)
            y=row*276
            draw.text((0,y+2),f"ordinal {record['display_ordinal']} | left native pane + fixed ROI",font=font,fill=(0,0,0))
            sheet.paste(context,(0,y+24))
            crop=image.crop((189,194,240,245)).resize((204,204),Image.Resampling.NEAREST)
            sheet.paste(crop,(390,y+30))
            draw.text((390,y+240),'51x51 pixels; nearest x4',font=font,fill=(0,0,0))
        path=HERE/f'manual_native_review_group{group+1}.png'
        with path.open('xb') as stream:sheet.save(stream,format='PNG')
    print(json.dumps(dict(status='explicit_native16_union_built',old16_count=16,
        index_sha256=sha((HERE/'native16_source_index_R1.json').read_bytes()),review_sheets=4,
        old_source_AVI_reads=0,model_calls=0,ROI_identity_verified=False)))
if __name__=='__main__':main()
