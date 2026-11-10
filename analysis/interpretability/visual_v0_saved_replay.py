"""Bounded, stdlib-only projection of existing untrained B16/T2 saved records.

This is a new display consumer, not a rerun of previous product acceptances.
No checkpoint, native runtime or model is opened. Float reductions are display
projections, not exact derivative tests. Every scientific admission stays false.
"""
from __future__ import annotations
import ast
import base64
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import stat
import struct
import time
import zipfile
import zlib

SAMPLE='SYNTHETIC_B16_T2_Session3_hap_000'
STATE='2dcee8bb339a35297f099acca85cd397e1a41de9e52b30fc1e9372fe74f9dab3'
BUFFER='848114a27b46f2461d5e52b67c88469b2f1558c5a7aecbf8799b9718411da6b1'
CLASSES=['ang','hap','neu','sad']
ORDER=['original','identity_clone','target','temporal_control','spatial_control','joint_control']
DISPLAY_NAMES=['原始输入','原样副本','手工目标区域','时间匹配控制','空间匹配控制','联合匹配控制']
BASE='artifacts/interpretability/'
SIX=BASE+'VISUAL_V0_NATIVE_SIX_20261106R1'
PIXEL=BASE+'VISUAL_V0_LOADED_PIXEL_20261106R1'
DYAD=BASE+'VISUAL_V0_DYADIC_DIAGNOSTICS_20261107R1'
SOURCE_BINDINGS={
 'six_master':dict(path=SIX+'/manifest_R1.json',sha256='e674787397eb31aa5905165dd3dd3f483ed355f1acb2de9e50b43cfebe67a467'),
 'six_case':dict(path=SIX+'/candidate_R1/case/manifest.json',sha256='718ced76a33ce4e8d99ac404d1ae29f4cba9a89500aefe63a02e81e1bd43d016'),
 'pixel_master':dict(path=PIXEL+'/manifest_R1.json',sha256='b129409b5718cdba7bb249aa3bbd875e2a7e98b7191eb138cdd4ad4da04845c6'),
 'pixel_case':dict(path=PIXEL+'/scope_R1/case/manifest.json',sha256='3fdd35f933f774c90b544399ee20d75fb4b86bc8c35b23f50bb08a37dd5ce730'),
 'dyadic_master':dict(path=DYAD+'/manifest_R1.json',sha256='6f887207d0604ad598c373b1c1daac81b452c4d879245cdbb419d17b53d93f9a'),
 'dyadic_case':dict(path=DYAD+'/scope_R1/case/manifest.json',sha256='71a1fd4abd073694bf07b8986fd5285f55e415ac3f95ba37ac606724857314db')}
PREFIX='output/synthetic-B16-T2-six-001/'
PROBE='output/pixel_T2_hap1/'
LAYERS=[dict(id='encoder',name='backbone.vision_model.encoder.layers.0',rows=2,channels=list(range(197)),time_scope='frame_anchored',projection='signed_channel_mean_per_token_including_CLS'),
 dict(id='post_layernorm',name='backbone.vision_model.post_layernorm',rows=2,channels=list(range(32)),time_scope='frame_anchored',projection='first32_channels'),
 dict(id='classifier',name='classifier',rows=1,channels=list(range(4)),time_scope='clip',projection='all4_logits')]
SHAPES={'input/frames':[1,2,3,224,224],'input/frame_mask':[1,2],'input/frame_times_s':[1,2],'input/labels':[1],
 'module/backbone.vision_model.encoder.layers.0':[2,197,768],'module/backbone.vision_model.post_layernorm':[2,768],
 'module/classifier':[1,4],'output/logits':[1,4],'output/probabilities':[1,4],'output/sequence':[1,2,768],'output/mask':[1,2]}

def require(value,message):
    if not value:raise ValueError(message)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def portable(name):
    return type(name) is str and bool(name) and '\\' not in name and ':' not in name and not name.startswith('/') and all(x not in ('','.', '..') for x in name.split('/'))
def _identity(path):
    s=path.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def _unlinked(path,root):
    require(path.is_relative_to(root),'Outside explicit project root')
    for item in [path,*path.parents]:
        if not item.is_relative_to(root):break
        s=item.lstat();require(not stat.S_ISLNK(s.st_mode) and not getattr(s,'st_file_attributes',0)&0x400,'Reparse or symbolic link refused')
def _json(raw):return json.loads(raw.decode('utf-8'),parse_constant=lambda value:(_ for _ in ()).throw(ValueError('Nonfinite JSON refused')))
def _rows(value):
    rows=value['files'];count=len(rows);rows={r['path']:{k:r[k] for k in ('bytes','sha256')} for r in rows} if isinstance(rows,list) else rows
    require(type(rows) is dict and len(rows)==count and len(rows)<=1024 and all(portable(n) and type(r['bytes']) is int and 0<=r['bytes']<=400*1024**2 and type(r['sha256']) is str and len(r['sha256'])==64 and all(c in '0123456789abcdef' for c in r['sha256']) for n,r in rows.items()),'Invalid closed source manifest')
    return rows

class SavedManifest:
    """Read only members selected from an externally pinned manifest."""
    def __init__(self,root,binding,deadline):
        require(portable(binding['path']),'Portable manifest locator required');self.root=Path(root).absolute();self.path=self.root/binding['path'];self.deadline=deadline
        self.reads=[];self.seen={};raw=self._read(self.path,1024*1024);require(sha(raw)==binding['sha256'],'External saved manifest pin differs')
        self.rows=_rows(_json(raw));self.pin=binding['sha256'];self.directory=self.path.parent
    def _read(self,path,cap):
        self.deadline();_unlinked(path,self.root);before=_identity(path);require(before[2]<=cap,'Saved display input exceeds per-file cap')
        require(path.suffix!='.pt','Checkpoint opening is outside display scope')
        raw=path.read_bytes();require(len(raw)==before[2] and _identity(path)==before,'Saved display input changed')
        self.seen[path]=before;self.reads.append(dict(path=path.relative_to(self.root).as_posix(),bytes=len(raw),sha256=sha(raw)));self.deadline();return raw
    def member(self,name,maximum=256*1024):
        require(portable(name) and name in self.rows,'Member absent from explicit saved manifest');row=self.rows[name]
        require(row['bytes']<=maximum,'Member declared size exceeds display cap');raw=self._read(self.directory/name,maximum)
        require(len(raw)==row['bytes'] and sha(raw)==row['sha256'],'Saved display member differs from manifest');return raw
    def json(self,name):return _json(self.member(name))
    def finish(self):
        for path,identity in self.seen.items():self.deadline();_unlinked(path,self.root);require(_identity(path)==identity,'Display source identity changed before publication')

def record_map(descriptor):
    rows=descriptor['records'];result={r['name']:r for r in rows};require(len(result)==len(rows),'Repeated tensor names refused');return result
def _same_model(receipt):
    for key in ('loaded_guard','before_call_guard'):
        require(receipt[key]['state_sha256']==STATE and receipt[key]['buffers_sha256']==BUFFER,'Saved candidate model state differs')
    after=receipt.get('after_call_guard',receipt.get('after_calls_guard'))
    require(after['state_sha256']==STATE and after['buffers_sha256']==BUFFER,'Saved candidate model drift')
def _context(context):
    require(context['sample_id']==SAMPLE and context['partition']=='train' and context['origin']=='synthetic_fixture'
        and context['frame_mask']==[[True,True]] and context['prepared_duration_s']==1.0
        and context['frame_times_s']==[[0.47999998927116394,0.8799999952316284]],'Fixed T2 sample/time/mask context differs')

def validate_saved_join(*,six,pixel,probe,comparison,plan,traces,rgb,diagnostics,diagnostic_plan):
    """Metadata-only cross-case joins; never equates per-process object IDs."""
    require(six['sample']==pixel['sample']==dict(sample_id=SAMPLE,partition='train',label_index=1),'Fixed sample or target label differs')
    _same_model(six);_same_model(pixel)
    require(six['checkpoint']['sha256']==pixel['checkpoint']['sha256']=='417adf78eac1bac4951a44054a525fa0b1176540753941e603f0358851820e26'
        and six['checkpoint']['bytes']==pixel['checkpoint']['bytes']==343298665,'Checkpoint container declaration differs')
    require(six['parent_spec_file_sha256']==pixel['parent_spec_file_sha256'],'Parent declaration differs')
    require(len(six['source_sha256'])==28 and set(six['source_sha256'])<=set(pixel['source_sha256'])
        and all(pixel['source_sha256'][k]==v for k,v in six['source_sha256'].items()),'Shared underlying source pin differs')
    require(comparison['condition_order']==ORDER and len(traces)==6 and len(comparison['conditions'])==6 and [r['name'] for r in plan['conditions']]==ORDER,'Six locked saved conditions differ')
    require(plan['fixed_target']['index']==1 and plan['fixed_target']['name']=='hap' and six['target']['index']==pixel['target']['index']==1,'Fixed target changed')
    base=record_map(traces[0]);p=record_map(probe)
    for i,trace in enumerate(traces):
        _context(trace['context']);require(trace['classes']==CLASSES and trace['precision']=='fp32' and trace['device']=='cpu','Trace class/precision differs')
        rows=record_map(trace);require(set(rows)==set(SHAPES) and all(rows[n]['shape']==s for n,s in SHAPES.items()),'Named tensor geometry differs')
        require(trace['source_sha256']==six['source_sha256']['analysis/interpretability/visual_v0_reference_capture.py'],'Reference capture source differs')
        for prefix in ('before','after'):
            require(trace['state_guards']['state_'+prefix+'_sha256']==STATE and trace['state_guards']['buffers_'+prefix+'_sha256']==BUFFER,'Trace state/buffers differ')
        for name in ('input/frame_mask','input/frame_times_s','input/labels'):
            require(rows[name]['sha256']==base[name]['sha256'],'Control sidebuffer differs')
        require(rows['input/frames']['sha256']==comparison['conditions'][i]['input_frames_sha256'],'Control input differs from comparison')
    require(all(base[n]['sha256']==record_map(traces[1])[n]['sha256'] for n in SHAPES),'Saved original/clone tensor gate differs')
    _context(probe['context']);require(probe['classes']==CLASSES and probe['context']['target_index']==1,'Pixel target context differs')
    require(probe['source_sha256']==pixel['source_sha256']['analysis/interpretability/visual_v0_pixel_probe.py'],'Pixel adapter source differs')
    for name in ('input/frames','input/frame_mask','input/frame_times_s','input/labels'):require(p[name]['sha256']==base[name]['sha256'],'Original/pixel input binding differs')
    for name in ('logits','probabilities'):
        require(base['output/'+name]['sha256']==p['reference/'+name]['sha256']==p['differentiable/'+name]['sha256'],'Original/pixel fixed score differs')
    require(p['attribution/signed_gradient_times_input']['shape']==[1,2,3,224,224],'Candidate attribution shape differs')
    rr=record_map(rgb);rc=rgb['context'];require(rc['sample_id']==SAMPLE and rc['partition']=='train' and rc['label_index']==1 and rc['classes']==CLASSES and rc['origin']=='synthetic_fixture'
        and rc['frame_mask']==[True,True] and rc['frame_times_s']==probe['context']['frame_times_s'][0] and rc['prepared_duration_s']==1.0,'RGB export context differs')
    require(rr['source_RGB']['shape']==[2,224,224,3] and rr['source_RGB']['dtype']=='|u1' and rr['source_RGB']['bytes']==301056,'RGB display HWC layout differs')
    for name in ('frames','frame_mask','frame_times_s','labels'):require(rr[name]['sha256']==base['input/'+name]['sha256'],'RGB export/input binding differs')
    require(diagnostic_plan['expected_model']==dict(state_sha256=STATE,buffers_sha256=BUFFER)
        and diagnostic_plan['prior_pixel']['gradient']['sha256']==p['gradient/frames']['sha256']
        and diagnostic_plan['prior_pixel']['base_frames']['sha256']==base['input/frames']['sha256'],'Dyadic candidate model/input differs')
    require(diagnostics['fixed_target']==dict(index=1,name='hap',quantity='initial_input_label_logit_not_probability')
        and diagnostics['prior_gradient_sha256']==p['gradient/frames']['sha256'],'Dyadic gradient or fixed target differs')
    expected={(s,h) for s in (61031,61043) for h in (1,2,4)};rows=diagnostics['rows']
    require(len(rows)==6 and {(r['seed'],r['h']) for r in rows}==expected and diagnostics['status']=='unresolved_no_model_forward_error_or_smoothness_provider' and diagnostics['gradient_numerical_quality_qualified'] is False
        and set(diagnostics['unknown_providers'])=={'model_forward_error_provider','Hessian_norm_provider','third_derivative_norm_provider'}
        and all(v is None for v in diagnostics['unknown_providers'].values()),'All six diagnostics must remain unresolved with null providers')
    for row in rows:require(row['gradient_numerical_quality_qualified'] is False and row['diagnostic_status']=='unresolved_no_model_forward_error_or_smoothness_provider' and all(row[k] is None for k in diagnostics['unknown_providers']),'Diagnostic quality promotion refused')
    require(probe['scope']['gradient_numerical_quality_verified'] is False and probe['scope']['real_parent_bound'] is False
        and comparison['scope']['manual_support_not_attribution_ranked'] is True and comparison['scope']['trained_parent_bound'] is False,'Candidate/source scope changed')
    return True

def finite_floats(raw,shape):
    require(len(raw)==math.prod(shape)*4,'Float display tensor byte geometry differs')
    values=[x[0] for x in struct.iter_unpack('<f',raw)];require(all(math.isfinite(x) for x in values),'Nonfinite display tensor refused');return values
def channel_means(values,frames,tokens,channels):
    require(len(values)==frames*tokens*channels and all(math.isfinite(x) for x in values),'Projection geometry/nonfinite value differs')
    return [[math.fsum(values[(t*tokens+k)*channels:(t*tokens+k+1)*channels])/channels for k in range(tokens)] for t in range(frames)]
def patch_gxi(values,frames=2,size=224,patch=16):
    require(size%patch==0 and len(values)==frames*3*size*size and all(math.isfinite(x) for x in values),'GxI planar geometry/nonfinite value differs')
    area=size*size;out=[]
    for t in range(frames):
        out.append([math.fsum(values[(t*3+c)*area+y*size+x] for c in range(3) for y in range(py,py+patch) for x in range(px,px+patch))/(patch*patch)
            for py in range(0,size,patch) for px in range(0,size,patch)])
    return out
def png_rgb(raw,width,height):
    require(type(width) is int and type(height) is int and 1<=width<=224 and 1<=height<=224 and len(raw)==width*height*3,'Bounded HWC RGB PNG geometry required')
    def chunk(kind,data):return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
    scan=b''.join(b'\0'+raw[y*width*3:(y+1)*width*3] for y in range(height))
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',width,height,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(scan,9))+chunk(b'IEND',b'')
def positive_scale(values):return max([abs(x) for x in values]+[1e-30])
def signed_contrasts(comparison):
    """Display all three predeclared saved comparisons, including negatives."""
    require(comparison['condition_order']==ORDER and len(comparison['conditions'])==6,'Locked six-condition comparison required')
    conditions={r['name']:r for r in comparison['conditions']};require(set(conditions)==set(ORDER),'Unique condition names required')
    labels={'temporal_control':'时间匹配控制','spatial_control':'空间匹配控制','joint_control':'时间与空间匹配控制'};out=[]
    for control,label in labels.items():
        key='target_minus_'+control;row=comparison['matched_contrasts'][key];target=conditions['target'];other=conditions[control]
        a=target['logit_effect_base_minus_condition']-other['logit_effect_base_minus_condition']
        b=target['probability_effect_pp_base_minus_condition']-other['probability_effect_pp_base_minus_condition']
        require(all(type(v) in (int,float) and math.isfinite(v) for v in (a,b,row['logit_effect_difference'],row['probability_effect_difference_pp']))
            and math.isclose(a,row['logit_effect_difference'],rel_tol=0,abs_tol=1e-12)
            and math.isclose(b,row['probability_effect_difference_pp'],rel_tol=0,abs_tol=1e-12),'Saved matched contrast rebound or arithmetic differs')
        out.append(dict(id=key,name='手工目标 − '+label,target_condition_id='target',control_condition_id=control,
            logit_drop_difference=row['logit_effect_difference'],probability_drop_difference_pp=row['probability_effect_difference_pp']))
    return out
def dyadic_display(value):
    require(type(value['coefficient']) is str and len(value['coefficient'])<1024 and type(value['power_of_two_exponent']) is int and abs(value['power_of_two_exponent'])<=4096,'Bounded exact dyadic display required')
    k=int(value['coefficient']);e=value['power_of_two_exponent'];answer=float(Fraction(k<<e,1) if e>=0 else Fraction(k,1<<(-e)))
    require(math.isfinite(answer),'Nonfinite dyadic display refused');return answer
def frame_indices_from_npz(raw):
    require(len(raw)<=8192,'Only the existing small synthetic prepared container allowed')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(archive.namelist().count('frame_indices.npy')==1,'Unique saved source-frame indices required');item=archive.getinfo('frame_indices.npy')
        require(item.file_size<=256,'Bounded source-frame index member required');data=archive.read(item)
    require(data[:8]==b'\x93NUMPY\x01\x00','Explicit little-endian NPY1 index header required');length=struct.unpack('<H',data[8:10])[0]
    header=ast.literal_eval(data[10:10+length].decode('ascii'));require(header=={'descr':'<i8','fortran_order':False,'shape':(2,)} and len(data)==10+length+16,'Exactly two saved int64 indices required')
    return list(struct.unpack('<2q',data[10+length:]))

def build_visual_v0_saved_payload(*,project_root,source_bindings=None,max_seconds=90):
    """Consume selected old saved files once for a NEW display, with no reruns."""
    require(type(max_seconds) in (int,float) and math.isfinite(max_seconds) and 0<max_seconds<=90,'Finite display consumer deadline required')
    require(source_bindings is None or source_bindings==SOURCE_BINDINGS,'This first display supports only the pinned untrained T2 family')
    started=time.monotonic()
    def deadline():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Saved display projection deadline exceeded')
    views={k:SavedManifest(project_root,b,deadline) for k,b in SOURCE_BINDINGS.items()};sm,sc,pm,pc,dm,dc=[views[k] for k in ('six_master','six_case','pixel_master','pixel_case','dyadic_master','dyadic_case')]
    for master,case,relative in ((sm,sc,'candidate_R1/case/manifest.json'),(pm,pc,'scope_R1/case/manifest.json'),(dm,dc,'scope_R1/case/manifest.json')):
        require(master.rows[relative]['sha256']==case.pin,'Outer/inner source manifest binding differs')
    six=sc.json('pipeline_receipt.json');pixel=pc.json('pixel_receipt.json');probe=pc.json(PROBE+'probe.json')
    comparison=sc.json(PREFIX+'comparison.json');plan=sc.json(PREFIX+'plan.json');traces=[sc.json(PREFIX+'traces/c%02d/trace.json'%i) for i in range(6)]
    rgb=pm.json('bundle/RGB_export/export.json');diagnostics=dc.json('diagnostics.json');diagnostic_plan=dc.json('diagnostic_plan.json')
    validate_saved_join(six=six,pixel=pixel,probe=probe,comparison=comparison,plan=plan,traces=traces,rgb=rgb,diagnostics=diagnostics,diagnostic_plan=diagnostic_plan)
    def tensor(view,directory,record,shape):
        require(record['shape']==shape and record['dtype']=='torch.float32','Display float dtype/shape differs')
        raw=view.member(directory+record['key'],2*1024**2);require(len(raw)==record['bytes'] and sha(raw)==record['sha256'],'Tensor/descriptor binding differs');return finite_floats(raw,shape)
    conditions=[]
    for i,trace in enumerate(traces):
        deadline();r=record_map(trace);directory=PREFIX+'traces/c%02d/'%i;values={}
        values['encoder']=channel_means(tensor(sc,directory,r['module/'+LAYERS[0]['name']],[2,197,768]),2,197,768)
        post=tensor(sc,directory,r['module/'+LAYERS[1]['name']],[2,768]);values['post_layernorm']=[post[t*768:t*768+32] for t in range(2)]
        values['classifier']=[tensor(sc,directory,r['module/classifier'],[1,4])]
        logits=tensor(sc,directory,r['output/logits'],[1,4]);probs=tensor(sc,directory,r['output/probabilities'],[1,4]);saved=comparison['conditions'][i]
        require(logits==saved['logits'] and probs==saved['probabilities'] and logits==values['classifier'][0],'Display scores differ from saved condition')
        require(saved['logit_effect_base_minus_condition']==comparison['conditions'][0]['logits'][1]-logits[1]
            and saved['probability_effect_pp_base_minus_condition']==100*(comparison['conditions'][0]['probabilities'][1]-probs[1]),'Fixed-target effect arithmetic differs')
        edit=plan['conditions'][i];conditions.append(dict(id=ORDER[i],name=DISPLAY_NAMES[i],role=ORDER[i],logits=logits,probabilities=probs,
            target_logit_drop=saved['logit_effect_base_minus_condition'],target_probability_drop_pp=saved['probability_effect_pp_base_minus_condition'],
            edit=None if i<2 else dict(frames=edit['frame_indices'],box_xyxy=edit['box_xyxy']),layer_values=values))
    gxi=patch_gxi(tensor(pc,PROBE,record_map(probe)['attribution/signed_gradient_times_input'],[1,2,3,224,224]))
    rgb_record=record_map(rgb)['source_RGB'];rgb_raw=pm.member('bundle/RGB_export/'+rgb_record['key'],400*1024)
    require(sha(rgb_raw)==rgb_record['sha256'] and len(rgb_raw)==rgb_record['bytes'],'RGB source record differs')
    npz=sm.member('generator_R1/case/prepared/'+SAMPLE+'.npz',8192);require(sha(npz)==rgb['source_prepared']['sha256'],'Small prepared source/source-frame indices differ')
    indices=frame_indices_from_npz(npz);times=rgb['context']['frame_times_s'];frames=[]
    for t in range(2):
        png=png_rgb(rgb_raw[t*224*224*3:(t+1)*224*224*3],224,224)
        frames.append(dict(index=t,time_s=times[t],source_index=indices[t],rgb_png_data_url='data:image/png;base64,'+base64.b64encode(png).decode(),gxi=dict(width=14,height=14,values=gxi[t])))
    rows=[dict(seed=r['seed'],h=r['h'],residual_display=dyadic_display(r['residual']),midpoint_shift_max_abs_display=dyadic_display(r['midpoint_shift_max_abs']),status='UNRESOLVED') for r in diagnostics['rows']]
    for view in views.values():view.finish()
    inputs=[row for view in views.values() for row in view.reads];require(sum(row['bytes'] for row in inputs)<16*1024**2,'Display consumer total input budget exceeded')
    return dict(schema_version=1,origin='synthetic_untrained_original_B16_T2_saved_only',sample=dict(id=SAMPLE,partition='train',label_index=1,duration_s=1.0,frame_times_s=times,frame_source_indices=indices),
        target=dict(index=1,name='hap',quantity='initial_input_label_logit_not_probability'),scope=dict(trained_parent_bound=False,real_media_bound=False,gradient_numerical_quality_qualified=False,physical_AV_verified=False,controls_selected_by_attribution=False),
        frames=frames,layers=LAYERS,conditions=conditions,contrasts=signed_contrasts(comparison),scales=dict(gxi_abs=positive_scale(x for f in gxi for x in f),layers={layer['id']:positive_scale(x for c in conditions for row in c['layer_values'][layer['id']] for x in row) for layer in LAYERS}),
        diagnostics=dict(status='UNRESOLVED',unknown_providers=diagnostics['unknown_providers'],rows=rows),
        provenance=dict(source_manifests=SOURCE_BINDINGS,state_sha256=STATE,buffers_sha256=BUFFER,parent_spec_sha256=six['parent_spec_file_sha256'],checkpoint_declaration_only=six['checkpoint']['sha256'],
            original_input_records_sha256={n:r['sha256'] for n,r in record_map(traces[0]).items() if n.startswith('input/')},
            source_adapters=dict(reference=traces[0]['source_sha256'],pixel=probe['source_sha256']),shared_underlying_source_count=28,
            selected_saved_input_reads=inputs,read_bytes=sum(r['bytes'] for r in inputs),new_model_forwards=0,new_input_backwards=0,checkpoint_streams=0,old_product_consumers_invoked=0,
            display_reductions='math.fsum binary64 signed channel means and patch means; not exact derivative verification',
            GxI_scope='original reference only; saved unverified gradient times normalized input; no edited-condition attribution',
            layer_coordinates='prepared frame anchors only; encoder block0 tokens are contextual responses, not spatial attribution',
            control_matching='manual valid-frame-count and box-dimensions only; not attribution rank, physical duration, energy, or ROI',
            original_RGB_is_reference_only_not_edited_media=True,physical_media_player_provided=False,independent_OS_or_trained_parent_attestation=False,elapsed_seconds=time.monotonic()-started))
