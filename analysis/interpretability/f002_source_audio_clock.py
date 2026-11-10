"""Registered local source-audio clock comparison; never a model analysis.

Registration reads only prior metadata/source and current file stats. Execution
rehashes the three exact media sources once, then reads only registered audio
windows; all other AVI payloads are seek-skipped. Physical lip sync, ROI and a
visual parent are explicitly outside the resulting audio-clock claim.
"""
import argparse
import ast
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import secrets
import struct
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
POLICY=ROOT/'configs/interpretability_f002_source_audio_clock_v1.json'
SOURCE='analysis/interpretability/f002_source_audio_clock.py'
SOURCE_FILES=[SOURCE,'configs/interpretability_f002_source_audio_clock_v1.json',
 'analysis/interpretability/windows_memory_job.py','analysis/interpretability/endpoint_cohort_cpu_scope.py']
HEADER_DIR=ROOT/'artifacts/interpretability/F002_AV_STREAM_AUDIT_001_20261105/actual_audit_R1'
HEADER_PIN='6009fa3312be292d21affe86456dad03020ac7624511728ca98d6eee130ecf98'
CACHE=ROOT/'control_web/.local/iemocap_crop_capacity_probe_20261104R1/source_cache'
PROBE=ROOT/'control_web/.local/iemocap_crop_capacity_probe_20261104R1/probe.py'
ARCHIVED_PROBE=ROOT/'control_web/.local/iemocap_media_audit_snapshots/IEMOCAP_AUDIO_AND_CAPACITY_20261104R1/21_probe.py'

def require(value,message):
    if not value:raise ValueError(message)

def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text('utf-8'))
def write(path,value):
    with Path(path).open('xb') as f:f.write(canonical(value)+b'\n')
def stat(path):
    s=Path(path).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino,device=s.st_dev)
def now():return datetime.now(timezone.utc).isoformat()

def source_map():return {name:sha(ROOT/name) for name in SOURCE_FILES}

def dependency_evidence():
    module=ROOT/'.venv/Lib/site-packages/scipy/signal/_signaltools.py';raw=module.read_bytes();source=module.read_text('utf-8')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='resample_poly')
    return dict(scipy_version=importlib.metadata.version('scipy'),numpy_version=importlib.metadata.version('numpy'),
                module_path=str(module),module_sha256=hashlib.sha256(raw).hexdigest(),
                function_AST_source_sha256=hashlib.sha256(ast.get_source_segment(source,node).encode('utf-8')).hexdigest())

def check_policy(p):
    require(p['policy_id']=='F002_SOURCE_AUDIO_CLOCK_LOCAL_WINDOW_V1' and p['avi_audio_chunk_id']=='01wb'
            and p['avi_audio_stream_index']==1 and p['primary_dialogue_channel_zero_based']==1,'Exact source/track registration required')
    require((p['native_start_frame'],p['native_end_frame_exclusive'],p['expected_resampled_window_index'],p['reference_samples'])==(385875,457538,11520,29680),'Frozen exact sample bounds required')
    require((p['resample_up'],p['resample_down'],p['resample_window'],p['resample_padtype'],p['resample_cval'])==(320,441,['kaiser',5.0],'constant',0.0),'Frozen resampler required')
    require((p['lag_min_samples'],p['lag_max_samples'],p['signed_peak_correlation_minimum'],p['absolute_best_lag_maximum_samples'],p['uniqueness_exclusion_radius_samples'],p['minimum_peak_minus_secondary'])==(-1600,1600,.98,16,160,.05),'Frozen lag/correlation/uniqueness gates required')
    require(p['maximum_worker_seconds']==30 and p['maximum_process_commit_bytes']==1073741824
            and p['maximum_total_read_bytes']==25165824 and p['maximum_primary_lag_difference_samples']==16,'Frozen finite execution bounds required')
    return p

def build_registration(directory):
    directory=Path(directory);require(not directory.exists(),'New immutable registration required')
    p=check_policy(read(POLICY));deps=dependency_evidence()
    require(deps['scipy_version']==p['expected_scipy_version'] and deps['numpy_version']==p['expected_numpy_version']
            and deps['module_sha256']==p['resample_source_module_sha256']
            and deps['function_AST_source_sha256']==p['resample_function_AST_source_sha256'],'Installed registered dependency bytes differ')
    require(sha(HEADER_DIR/'manifest.json')==HEADER_PIN,'Prior accepted AVI header audit pin differs')
    hm=read(HEADER_DIR/'manifest.json');header=read(HEADER_DIR/'report.json')
    require(sha(HEADER_DIR/'report.json')==hm['files']['report.json']['sha256'],'Prior accepted header report differs')
    a=header['streams'][1];v=header['streams'][0]
    require(a['type']=='auds' and a['start']==a['initial_frames']==0 and a['sample_size']==4
            and a['stream_format']['format_tag']==1 and a['stream_format']['samples_per_second']==22050
            and a['stream_format']['channels']==2 and a['stream_format']['bits_per_sample']==16
            and v['type']=='vids' and v['start']==v['initial_frames']==0,'Exact supported source PCM clock/format required')
    probe_raw=PROBE.read_bytes();require(probe_raw==ARCHIVED_PROBE.read_bytes(),'Current/archived channel-numbering code differs')
    probe_text=probe_raw.decode('utf-8')
    require('for channel in range(2):' in probe_text and 'dialog_audio[lo:hi,channel]' in probe_text
            and 'dict(channel=channel,correlation=score' in probe_text,'Explicit zero-based old channel mapping evidence required')
    sources={key:dict(path=str((CACHE/p[key]['filename']).resolve()),expected_sha256=p[key]['sha256'],expected_bytes=p[key]['bytes'],stat_at_registration=stat(CACHE/p[key]['filename']))
             for key in ['source_avi','source_dialogue','source_utterance']}
    require(all(v['stat_at_registration']['bytes']==v['expected_bytes'] for v in sources.values()),'Registered current source sizes differ')
    require(Fraction(p['window_start_s'])*22050==p['native_start_frame']
            and -((-Fraction(p['window_end_exclusive_s'])*22050).numerator//(-Fraction(p['window_end_exclusive_s'])*22050).denominator)==p['native_end_frame_exclusive'],'Ceil native geometry differs')
    require((Fraction(p['annotation_start_s'])-Fraction(p['window_start_s']))*16000==11520,'Expected zero-lag window index differs')
    registration=dict(schema_version=1,created_at=now(),policy=p,policy_sha256=sha(POLICY),dependencies=deps,sources=sources,
                      source_sha256=source_map(),prior_header_manifest_sha256=HEADER_PIN,prior_header=header,
                      channel_numbering_source_sha256=hashlib.sha256(probe_raw).hexdigest(),
                      prior_dialogue_reference_channel_index=1,channel_numbering='Python_zero_based_range2_direct_array_column',
                      execution_performed=False,source_audio_clock_agreement=None,AV_alignment_verified=False,
                      ROI_identity_verified=False,visual_trained_parent_bound=False)
    directory.mkdir(parents=True);sd=directory/'sources';sd.mkdir()
    for name,raw in {'policy.json':POLICY.read_bytes(),'producer.py':Path(__file__).read_bytes(),
                     'accepted_header_audit.json':(HEADER_DIR/'report.json').read_bytes(),
                     'accepted_header_audit_manifest.json':(HEADER_DIR/'manifest.json').read_bytes(),
                     'old_probe_channel_numbering_source.py':probe_raw}.items():
        with (sd/name).open('xb') as f:f.write(raw)
    write(directory/'registration.json',registration)
    files={x.relative_to(directory).as_posix():dict(bytes=x.stat().st_size,sha256=sha(x)) for x in sorted(directory.rglob('*')) if x.is_file()}
    write(directory/'manifest.json',dict(schema_version=1,files=files))
    return dict(directory=str(directory.resolve()),manifest_sha256=sha(directory/'manifest.json'),registration=registration)

def verify_registration(directory,expected):
    directory=Path(directory);require(sha(directory/'manifest.json')==expected,'External registration manifest pin differs')
    m=read(directory/'manifest.json');actual={x.relative_to(directory).as_posix() for x in directory.rglob('*') if x.is_file()}
    require(actual==set(m['files'])|{'manifest.json'},'Registration inventory is not closed')
    for name,item in m['files'].items():
        rel=Path(name);require(not rel.is_absolute() and '..' not in rel.parts and ':' not in name,'Relative registration member required')
        x=directory/rel;require(x.stat().st_size==item['bytes'] and sha(x)==item['sha256'],'Registration source bytes differ')
    r=read(directory/'registration.json');check_policy(r['policy'])
    require(r['source_sha256']==source_map() and r['dependencies']==dependency_evidence(),'Frozen producer or dependency source changed')
    return r

class Budget:
    def __init__(self,p,started=None):self.policy=p;self.started=time.monotonic() if started is None else started;self.total=0;self.by_reason={};self.headers=0;self.seeks=0;self.chunks=0
    def check(self):require(time.monotonic()-self.started<=self.policy['maximum_worker_seconds'],'Cooperative30second deadline exceeded')
    def read_at(self,f,offset,count,reason):
        self.check();require(type(count) is int and count>=0,'Nonnegative bounded read required')
        require(self.total+count<=self.policy['maximum_total_read_bytes'],'Total source-read byte bound exceeded')
        self.seeks+=1;require(self.seeks<=self.policy['maximum_seek_operations'],'Seek operation bound exceeded')
        f.seek(offset);raw=f.read(count);require(len(raw)==count,'Truncated source read')
        self.total+=count;self.by_reason[reason]=self.by_reason.get(reason,0)+count
        if reason=='avi_chunk_header':
            self.headers+=count;require(self.headers<=self.policy['maximum_extraction_header_bytes'],'AVI header byte bound exceeded')
        return raw
    def source_hash(self,path,expected):
        before=stat(path);require(before['bytes']==expected['expected_bytes'],'Source byte count changed')
        digest=hashlib.sha256()
        with Path(path).open('rb',buffering=0) as f:
            for offset in range(0,before['bytes'],1024*1024):digest.update(self.read_at(f,offset,min(1024*1024,before['bytes']-offset),'identity_full_file_hash'))
        require(digest.hexdigest()==expected['expected_sha256'] and before==stat(path),'Fresh source SHA/stat mismatch')
        return dict(sha256=digest.hexdigest(),bytes=before['bytes'],stat_before=before,stat_after=stat(path),full_hash_passes=1)

def extract_pcm_window(path,movi_spans,*,start_frame,end_frame,chunk_id='01wb',block_align=4,budget):
    require(0<=start_frame<end_frame and block_align==4 and chunk_id=='01wb','Registered stereoPCM window required')
    size=Path(path).stat().st_size;position=0;pieces=[];segments=[];counts={};done=False
    with Path(path).open('rb',buffering=0) as f:
        def scan(start,end,depth):
            nonlocal position,done
            require(depth<=budget.policy['maximum_list_depth'],'Nested rec depth exceeded')
            cursor=start
            while cursor<end and not done:
                require(cursor+8<=end,'Truncated movi chunk header')
                raw=budget.read_at(f,cursor,8,'avi_chunk_header');tag=raw[:4];n=struct.unpack_from('<I',raw,4)[0]
                first=cursor+8;last=first+n;after=last+(n&1)
                require(after<=end and after<=size,'movi chunk/padding exceeds parent')
                budget.chunks+=1;require(budget.chunks<=budget.policy['maximum_chunk_headers'],'Chunk count bound exceeded')
                code=tag.decode('latin-1');counts[code]=counts.get(code,0)+1
                if tag==b'LIST':
                    require(n>=4,'Nested LIST has no type');kind=budget.read_at(f,first,4,'avi_chunk_header')
                    require(kind==b'rec ','Unsupported nested movi list cannot silently conceal audio')
                    scan(first+4,last,depth+1)
                elif code==chunk_id:
                    require(n%block_align==0,'PCM packet not aligned to complete stereo frames')
                    frames=n//block_align;lo=max(start_frame,position);hi=min(end_frame,position+frames)
                    if hi>lo:
                        offset=first+(lo-position)*block_align;count=(hi-lo)*block_align
                        require(budget.by_reason.get('avi_selected_PCM',0)+count<=budget.policy['maximum_audio_payload_bytes'],'SelectedPCM byte cap exceeded')
                        pieces.append(budget.read_at(f,offset,count,'avi_selected_PCM'))
                        segments.append(dict(file_offset=offset,bytes=count,stream_first_frame=lo,stream_end_frame_exclusive=hi))
                    position+=frames;done=position>=end_frame
                cursor=after
        for span in movi_spans:
            start=span['payload_offset'];end=start+span['payload_bytes'];require(0<=start<=end<=size,'Frozen movi bounds differ')
            scan(start,end,0)
            if done:break
    raw=b''.join(pieces);require(done and len(raw)==(end_frame-start_frame)*block_align,'Incomplete registeredPCM window')
    return raw,dict(native_start_frame=start_frame,native_end_frame_exclusive=end_frame,selected_segments=segments,
                    selected_payload_bytes=len(raw),video_payload_bytes_read_by_extraction=0,other_audio_payload_bytes_read_by_extraction=0,
                    cumulative_audio_frames_scanned=position,chunk_headers=budget.chunks,chunk_types=counts)

def read_wave_window(path,start,count,expected,budget):
    size=Path(path).stat().st_size
    with Path(path).open('rb',buffering=0) as f:
        raw=budget.read_at(f,0,12,'WAV_header');require(raw[:4]==b'RIFF' and raw[8:]==b'WAVE','PCM WAV RIFF required')
        end=8+struct.unpack_from('<I',raw,4)[0];require(end<=size,'WAV RIFF exceeds file')
        cursor=12;fmt=None;data=None
        while cursor<end:
            raw=budget.read_at(f,cursor,8,'WAV_header');tag=raw[:4];n=struct.unpack_from('<I',raw,4)[0];first=cursor+8;last=first+n
            require(last+(n&1)<=end,'WAV chunk exceeds parent')
            if tag==b'fmt ':
                require(fmt is None and 16<=n<=1024,'Unique bounded WAV format required')
                fields=struct.unpack('<HHIIHH',budget.read_at(f,first,16,'WAV_header'))
                fmt=dict(format_tag=fields[0],channels=fields[1],rate=fields[2],average_bytes=fields[3],block_align=fields[4],bits=fields[5])
            elif tag==b'data':
                require(data is None,'Unique WAV data chunk required');data=(first,n)
            cursor=last+(n&1)
        require(fmt is not None and data is not None and fmt['format_tag']==1 and fmt['bits']==16
                and fmt['channels']==expected['channels'] and fmt['rate']==expected['rate']
                and fmt['block_align']==fmt['channels']*2 and data[1]%fmt['block_align']==0,'Exact registeredPCM WAV format required')
        total=data[1]//fmt['block_align'];require(0<=start<start+count<=total,'Registered WAV reference exceeds source')
        raw=budget.read_at(f,data[0]+start*fmt['block_align'],count*fmt['block_align'],'selected_WAV_PCM')
    return raw,dict(**fmt,total_frames=total,window_start_frame=start,window_frames=count)

def lag_curve(candidate,reference,expected_index,p):
    import numpy as np
    from scipy.signal import correlate
    x=np.asarray(candidate,dtype=np.float64);y=np.asarray(reference,dtype=np.float64)
    require(x.ndim==y.ndim==1 and len(y)==p['reference_samples'] and np.isfinite(x).all() and np.isfinite(y).all(),'Finite registered1D correlation vectors required')
    lo=expected_index+p['lag_min_samples'];hi=expected_index+p['lag_max_samples']+len(y)
    require(0<=lo<hi<=len(x),'Full fixed lag search must fit inside resampled window')
    search=x[lo:hi];n=len(y);ys=float(y.sum(dtype=np.float64));ym2=float(np.dot(y,y)-ys*ys/n)
    sums=np.concatenate(([0.0],np.cumsum(search,dtype=np.float64)));squares=np.concatenate(([0.0],np.cumsum(search*search,dtype=np.float64)))
    sx=sums[n:]-sums[:-n];m2=squares[n:]-squares[:-n]-sx*sx/n
    numerator=correlate(search,y,mode='valid',method='fft')-sx*ys/n
    denominator=np.sqrt(np.maximum(m2,0)*max(ym2,0));valid=(denominator>0)&np.isfinite(denominator)&np.isfinite(numerator)
    curve=np.full(len(sx),np.nan,dtype=np.float64)
    with np.errstate(divide='ignore',invalid='ignore'):curve[valid]=numerator[valid]/denominator[valid]
    lags=np.arange(p['lag_min_samples'],p['lag_max_samples']+1,dtype=np.int64)
    if not valid.any():
        return dict(best_lag_samples=None,signed_peak_correlation=None,secondary_peak_correlation=None,peak_minus_secondary=None,
                    correlation_pass=False,lag_pass=False,uniqueness_pass=False,all_lag_positions_resolved=False,thresholds_pass=False),curve,valid
    best=int(np.argmax(np.where(valid,curve,-np.inf)));lag=int(lags[best]);outside=np.abs(lags-lag)>p['uniqueness_exclusion_radius_samples']
    second_index=int(np.argmax(np.where(outside&valid,curve,-np.inf))) if (outside&valid).any() else None
    second=float(curve[second_index]) if second_index is not None else None;peak=float(curve[best]);gap=None if second is None else peak-second
    corr=peak>=p['signed_peak_correlation_minimum'];lag_ok=abs(lag)<=p['absolute_best_lag_maximum_samples'];unique=gap is not None and gap>=p['minimum_peak_minus_secondary']
    metric=dict(best_lag_samples=lag,bounded_peak_offset_seconds=lag/p['output_rate'],signed_peak_correlation=peak,
                zero_lag_correlation=float(curve[-p['lag_min_samples']]) if valid[-p['lag_min_samples']] else None,
                secondary_peak_correlation=second,secondary_best_lag_samples=int(lags[second_index]) if second_index is not None else None,
                peak_minus_secondary=gap,correlation_pass=corr,lag_pass=lag_ok,
                uniqueness_pass=unique,all_lag_positions_resolved=bool(valid.all()),thresholds_pass=bool(valid.all() and corr and lag_ok and unique),
                peak_on_search_boundary=lag in (p['lag_min_samples'],p['lag_max_samples']),bounded_search_peak_is_not_global_offset=True)
    return metric,curve,valid

def decide_pairs(pairs,p):
    by_id={x['pair_id']:x for x in pairs};require(len(by_id)==6 and set(by_id)==set(p['comparison_pairs']),'All six preregistered pairs required')
    score=lambda c:by_id[f'avi{c}_vs_utterance']['signed_peak_correlation']
    selected=min(range(2),key=lambda c:(-(score(c) if score(c) is not None else float('-inf')),c))
    qualifications=[]
    for c in range(2):
        a,b=by_id[f'avi{c}_vs_utterance'],by_id[f'avi{c}_vs_dialogue1']
        delta=None if a['best_lag_samples'] is None or b['best_lag_samples'] is None else abs(a['best_lag_samples']-b['best_lag_samples'])
        qualifications.append(dict(avi_channel_zero_based=c,primary_pair_ids=[a['pair_id'],b['pair_id']],
                                   primary_best_lag_difference_samples=delta,qualifies=bool(a['thresholds_pass'] and b['thresholds_pass'] and delta is not None and delta<=16)))
    qualified=[q['avi_channel_zero_based'] for q in qualifications if q['qualifies']]
    all_lags=[by_id[f'avi{c}_vs_{r}']['best_lag_samples'] for c in qualified for r in ['utterance','dialogue1']]
    span=max(all_lags)-min(all_lags) if all_lags else None
    selected_ok=qualifications[selected]['qualifies'];conflict=len(qualified)>1 and span>16
    passed=bool(selected_ok and not conflict)
    status='inconclusive_conflicting_qualified_tracks' if conflict else ('redundant_tracks_same_local_clock' if passed and len(qualified)>1 else 'single_selected_track_local_clock_agreement' if passed else 'failed_selected_primary_requirements')
    return dict(status=status,source_audio_clock_agreement=passed,initial_max_correlation_selected_avi_channel=selected,
                canonical_recorded_avi_channel=min(qualified) if passed and len(qualified)>1 else selected if passed else None,
                channel_qualifications=qualifications,qualified_avi_channels=qualified,qualified_primary_lag_span_samples=span,
                single_qualifying_audio_track=bool(passed and len(qualified)==1),unique_speaker_or_ROI_identity_verified=False,ROI_identity_verified=False,
                diagnostic_pairs_can_rescue_primary_failure=False,automatic_clock_correction_applied=False,
                scope='F002_fixed_reference_interval_18.22_to20.075_seconds_only',whole_dialogue_clock_agreement_verified=False,
                physical_lip_audio_synchrony_verified=False,AV_alignment_verified=False,visual_trained_parent_bound=False)

def execute_registered(registration_directory,registration_pin,directory,started=None):
    r=verify_registration(registration_directory,registration_pin);p=r['policy'];directory=Path(directory)
    require(not directory.exists(),'Immutable new execution directory required');directory.mkdir(parents=True)
    budget=Budget(p,started)
    import numpy as np
    import scipy
    from scipy.signal import resample_poly
    import scipy.fft
    require(scipy.__version__==p['expected_scipy_version'] and np.__version__==p['expected_numpy_version']
            and scipy.fft.get_workers()==1,'Registered numerical dependencies and single FFT worker required')
    identities={key:budget.source_hash(item['path'],item) for key,item in r['sources'].items()}
    raw,extraction=extract_pcm_window(r['sources']['source_avi']['path'],r['prior_header']['movi_payloads'],
                                    start_frame=p['native_start_frame'],end_frame=p['native_end_frame_exclusive'],budget=budget)
    native=np.frombuffer(raw,dtype='<i2').reshape(-1,2).astype(np.float64)/32768.0
    resampled_full=resample_poly(native,p['resample_up'],p['resample_down'],axis=0,window=tuple(p['resample_window']),padtype=p['resample_padtype'],cval=p['resample_cval'])
    keep=p['resample_output_keep_first_samples'];require(resampled_full.shape==(52001,2),'Expected ceil-native resampler output geometry differs')
    resampled=np.array(resampled_full[:keep],copy=True);budget.check()
    d_raw,d_meta=read_wave_window(r['sources']['source_dialogue']['path'],p['dialogue_start_sample'],p['reference_samples'],p['dialogue_audio'],budget)
    u_raw,u_meta=read_wave_window(r['sources']['source_utterance']['path'],0,p['reference_samples'],p['utterance_audio'],budget)
    dialogue=np.frombuffer(d_raw,dtype='<i2').reshape(-1,2).astype(np.float64)/32768.0
    utterance=np.frombuffer(u_raw,dtype='<i2').astype(np.float64)/32768.0
    pairs=[];curves={}
    for c in range(2):
        for name,reference in [('utterance',utterance),('dialogue0',dialogue[:,0]),('dialogue1',dialogue[:,1])]:
            budget.check();metric,curve,valid=lag_curve(resampled[:,c],reference,p['expected_resampled_window_index'],p)
            checked=[]
            for kind,lag,value in [('peak',metric['best_lag_samples'],metric['signed_peak_correlation']),('secondary',metric.get('secondary_best_lag_samples'),metric['secondary_peak_correlation'])]:
                if lag is None:continue
                segment=resampled[p['expected_resampled_window_index']+lag:p['expected_resampled_window_index']+lag+len(reference),c]
                centered_segment=segment-segment.mean(dtype=np.float64);centered_reference=reference-reference.mean(dtype=np.float64)
                direct=float(np.dot(centered_segment,centered_reference)/np.sqrt(np.dot(centered_segment,centered_segment)*np.dot(centered_reference,centered_reference)))
                error=abs(direct-value);require(error<=p['independent_peak_readback_absolute_tolerance'],'FFT peak differs from independently centered direct Pearson')
                checked.append(dict(kind=kind,lag_samples=lag,direct_Pearson=direct,absolute_error=error))
            pair_id=f'avi{c}_vs_{name}';pairs.append(dict(pair_id=pair_id,direct_peak_readback=checked,**metric));curves[pair_id]=curve;curves[pair_id+'_valid']=valid
    decision=decide_pairs(pairs,p)
    for key,item in r['sources'].items():require(stat(item['path'])==identities[key]['stat_after'],'Source changed before output publication')
    with (directory/'avi_window_s16le.pcm').open('xb') as f:f.write(raw)
    np.savez(directory/'resampled_and_references.npz',avi_resampled=resampled,dialogue_reference=dialogue,utterance_reference=utterance)
    np.savez(directory/'all_six_lag_curves.npz',lags=np.arange(-1600,1601,dtype=np.int64),**curves)
    report=dict(schema_version=1,status='registered_local_source_audio_comparison_completed',registration_manifest_sha256=registration_pin,
                policy_sha256=r['policy_sha256'],source_sha256=r['source_sha256'],sources=identities,dependencies=dependency_evidence(),
                extraction=extraction,resampling=dict(up=320,down=441,window=['kaiser',5.0],padtype='constant',cval=0.0,input_dtype='float64',
                  native_shape=list(native.shape),full_output_shape=list(resampled_full.shape),kept_output_shape=list(resampled.shape),fixed_end_tail_samples_discarded=1),
                reference_WAV_formats=dict(dialogue=d_meta,utterance=u_meta),pairs=pairs,decision=decision,
                read_bytes_total=budget.total,read_bytes_by_reason=budget.by_reason,read_seeks=budget.seeks,
                read_byte_measurement='bytes_returned_by_explicit_unbuffered_Python_file_reads_not_kernel_readahead',
                elapsed_seconds=time.monotonic()-budget.started,full_identity_hash_passes_per_source=1,
                model_or_case_reader_calls=0,frame_or_video_payload_decode_calls=0,
                source_audio_clock_agreement=decision['source_audio_clock_agreement'],AV_alignment_verified=False,ROI_identity_verified=False,visual_trained_parent_bound=False)
    require('torch' not in sys.modules and 'transformers' not in sys.modules,'No model package may enter source-clock execution')
    write(directory/'report.json',report)
    files={x.name:dict(bytes=x.stat().st_size,sha256=sha(x)) for x in directory.iterdir() if x.is_file()}
    write(directory/'manifest.json',dict(schema_version=1,files=files))
    return dict(report=report,manifest_sha256=sha(directory/'manifest.json'))

def _worker(request_path):
    require('numpy' not in sys.modules and 'scipy' not in sys.modules and 'torch' not in sys.modules,'Handshake must precede numerical imports')
    path=Path(request_path);require(path.resolve().is_relative_to(ROOT/'artifacts/interpretability') and path.stat().st_size<=131072,'Bounded independent clock execution request required');pin=sha(path);request=read(path)
    require(request['kind']=='F002_SOURCE_AUDIO_CLOCK_LOCAL_CPU_V1' and request['source_sha256']==source_map(),'Exact new source-clock request required')
    require(Path(request['output_directory']).resolve().is_relative_to(ROOT/'artifacts/interpretability'),'Clock output must remain in independent artifacts')
    raw=sys.stdin.buffer.readline(8193);require(len(raw)<=8192 and raw.endswith(b'\n'),'Bounded complete Job handshake required')
    h=json.loads(raw);nonce=os.environ.get('F002_AUDIO_CLOCK_NONCE')
    require(isinstance(nonce,str) and len(nonce)==64 and all(c in '0123456789abcdef' for c in nonce)
            and h['nonce']==nonce and h['request_sha256']==pin and h['worker_pid']==os.getpid()
            and h['supervisor_pid']==os.getppid() and h['maximum_process_commit_bytes']==1073741824
            and h['maximum_worker_seconds']==30 and sha(path)==pin,'Exact PID/nonce/source-before-import handshake required')
    for q in [ROOT,ROOT/'src',ROOT/'.venv/Lib/site-packages']:sys.path.insert(0,str(q))
    from importlib.machinery import PathFinder
    for name in ['numpy','scipy']:
        spec=PathFinder.find_spec(name);require(spec is not None and Path(spec.origin).resolve()==(ROOT/'.venv/Lib/site-packages'/name/'__init__.py').resolve(),'Controlled numerical dependency origin required')
    result=execute_registered(request['registration_directory'],request['registration_manifest_sha256'],request['output_directory'])
    require(sha(path)==pin and request['source_sha256']==source_map(),'Source/request drift during clock execution')
    print(json.dumps(dict(status=result['report']['status'],manifest_sha256=result['manifest_sha256'],
                         decision=result['report']['decision'],read_bytes=result['report']['read_bytes_total']),ensure_ascii=True),flush=True)

def run_bounded(registration_directory,registration_pin,directory):
    """Exact-PID Job, shared analysis CPU lease,1GiB commit and30second cap."""
    require('torch' not in sys.modules and 'numpy' not in sys.modules and 'scipy' not in sys.modules,'Lightweight supervisor required')
    from .endpoint_cohort_cpu_scope import probe,WORKER_ENV,LOCK_PATH
    from .windows_memory_job import WindowsMemoryJob,observe_owned_process_memory
    r=verify_registration(registration_directory,registration_pin);p=r['policy'];directory=Path(directory)
    require(not directory.exists() and directory.resolve().is_relative_to(ROOT/'artifacts/interpretability'),'New independent artifact execution scope required')
    directory.mkdir(parents=True);nonce=secrets.token_hex(32)
    lease=dict(phase='F002_source_audio_clock',supervisor_pid=os.getpid(),nonce=nonce,registration_manifest_sha256=registration_pin)
    try:
        with LOCK_PATH.open('xb') as f:f.write(canonical(lease)+b'\n')
    except FileExistsError:
        result=dict(status='deferred_existing_analysis_CPU_lease',worker_spawned=False,model_calls=0,source_payload_reads=0)
        write(directory/'process_receipt.json',result);return result
    child=job=None;final=None;reason=None;memory=[];started=time.monotonic()
    try:
        observed=probe(directory);write(directory/'resource_before.json',observed)
        require(all(type(observed.get(k)) is int for k in ['physical_available_bytes','system_commit_headroom_bytes']),'Known fresh resources required')
        if observed['physical_available_bytes']<p['minimum_available_physical_bytes'] or observed['system_commit_headroom_bytes']<p['minimum_system_commit_headroom_bytes']:
            result=dict(status='deferred_resources',worker_spawned=False,model_calls=0,source_payload_reads=0)
            write(directory/'process_receipt.json',result);return result
        request=dict(kind='F002_SOURCE_AUDIO_CLOCK_LOCAL_CPU_V1',registration_directory=str(Path(registration_directory).resolve()),
                     registration_manifest_sha256=registration_pin,output_directory=str((directory/'result').resolve()),source_sha256=source_map())
        rp=directory/'request.json';write(rp,request)
        environment=dict(os.environ,**WORKER_ENV,F002_AUDIO_CLOCK_NONCE=nonce)
        environment['PYTHONPATH']=os.pathsep.join(map(str,[ROOT,ROOT/'src']))
        for name in ['PYTHONHOME','PYTHONINSPECT','PYTHONSTARTUP']:environment.pop(name,None)
        with (directory/'stdout.log').open('xb') as out,(directory/'stderr.log').open('xb') as err:
            job=WindowsMemoryJob(p['maximum_process_commit_bytes']);job.__enter__()
            child=subprocess.Popen([sys._base_executable,'-S','-u',str(ROOT/SOURCE),'--worker',str(rp.resolve())],cwd=ROOT,env=environment,
                                   stdin=subprocess.PIPE,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            job.assign(child)
            handshake=dict(worker_pid=child.pid,supervisor_pid=os.getpid(),nonce=nonce,request_sha256=sha(rp),maximum_process_commit_bytes=1073741824,maximum_worker_seconds=30)
            write(directory/'OS_job_before_import.json',dict(handshake=handshake,job=job.observation()))
            child.stdin.write(canonical(handshake)+b'\n');child.stdin.flush();child.stdin.close()
            while child.poll() is None:
                memory.append(observe_owned_process_memory(child));obs=probe(directory)
                if time.monotonic()-started>=30:reason='hard_deadline30seconds'
                if type(obs.get('physical_available_bytes')) is not int or obs['physical_available_bytes']<p['emergency_available_physical_bytes']:reason='physical_resource_floor'
                if source_map()!=request['source_sha256']:reason='source_changed'
                if reason:final=job.observation();job.close();break
                time.sleep(.1)
            child.wait(timeout=5)
            if final is None:final=job.observation()
        result=dict(status='completed' if child.returncode==0 and reason is None else 'failed',worker_spawned=True,worker_pid=child.pid,
                    worker_reaped=child.poll() is not None,exit_code=child.returncode,termination_reason=reason,job=final,
                    elapsed_seconds=time.monotonic()-started,memory_observations=memory,model_or_case_reader_calls=0,
                    stdout_sha256=sha(directory/'stdout.log'),stderr_sha256=sha(directory/'stderr.log'),source_execution_authenticated_by_receipt_alone=False)
        write(directory/'process_receipt.json',result);return result
    except BaseException as error:
        if job is not None:
            try:
                if job.handle is not None:final=job.observation()
            except OSError:pass
            job.close()
        if child is not None and child.poll() is None:child.kill();child.wait(timeout=5)
        failure=dict(status='supervision_failed',error=type(error).__name__+': '+str(error),worker_spawned=child is not None,
                     worker_reaped=child is None or child.poll() is not None,job=final,model_or_case_reader_calls=0)
        if not (directory/'process_receipt.json').exists():write(directory/'process_receipt.json',failure)
        raise
    finally:
        if job is not None:job.close()
        if LOCK_PATH.is_file() and LOCK_PATH.read_bytes()==canonical(lease)+b'\n':LOCK_PATH.unlink()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register-output');parser.add_argument('--execute-registration');parser.add_argument('--registration-pin');parser.add_argument('--execution-output')
    args=parser.parse_args()
    if args.register_output:
        result=build_registration(args.register_output);print(json.dumps(dict(status='registered_before_payload_read',directory=result['directory'],manifest_sha256=result['manifest_sha256'])))
    else:
        require(args.execute_registration and args.registration_pin and args.execution_output,'Explicit frozen registration and new execution output required')
        print(json.dumps(run_bounded(args.execute_registration,args.registration_pin,args.execution_output),ensure_ascii=True))

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':_worker(sys.argv[2])
    else:main()
