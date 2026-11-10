"""Render a generic19/1 case from its already accepted strict-reader verdict.

This consumes pinned saved arrays, never reruns a model or the case reader.
Three reviewed pure display functions are isolated from the old exporter by an
AST whitelist, avoiding its Torch imports while preserving its preview math.
"""
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
import zipfile

ROOT=Path(__file__).resolve().parents[2]
PRODUCER='analysis/interpretability/execute_endpoint_cohort_case.py'
READER='analysis/interpretability/endpoint_cohort_case_readback.py'
PRODUCER_PIN='173c32494a522bc071b140989ff9b11d49fca7eebcf14940e2e6b0c6bf661232'
READER_PIN='73d63317d820b748a9118e1530b53c460bee01e5e648ed013cdc8312d236290a'
PINS={
 'analysis/interpretability/endpoint_cohort_controls_view.py':'6edff86d31fcdb0cb75b9f7654a9bb64685ce804c599d7726d4057bb5f429350',
 'analysis/interpretability/endpoint_cohort_reference_view.py':'598cf2af0d288b34614070e6ad22075a1c58513c8ec4f10545de8850c6ac2287',
 'analysis/interpretability/endpoint_control_payload.py':'3e0f459ea75fcb9baef4da5e442d020eed1365a5ba44c32e8e43237df647c390',
 'analysis/interpretability/endpoint_cohort_controls_viewer.html':'9be62e0e7603aad6c003b3b353395cae392ec357755357170be5a0d2e25a11ba',
 'analysis/interpretability/power8_replay_original_audio.py':'26eff3da0dbb38478ab3631fc2faa6e1478aa83b133f71b32130db2295996df6'}
ORDER=['original','identity','target_zero','low_zero','random_zero']
CLASSES=['ang','hap','neu','sad']

def _require(value,message):
    if not value:raise ValueError(message)
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _tensor_sha(value):return hashlib.sha256(value.tobytes(order='C')).hexdigest()
def _hex(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _json(path):
    path=Path(path)
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size<=8*1024*1024,'Bounded regular display metadata required')
    return json.loads(path.read_text('utf-8'))

def _admit_verdict(verdict,*,case_pin,request_pin):
    expected=dict(status='passed',endpoint_status='complete',manifest_sha256=case_pin,request_sha256=request_pin,
        producer_source_sha256=PRODUCER_PIN,actual_model_forwards=19,actual_input_backward_calls=1,
        actual_trained_parent_bound=True,frozen_cohort_source_authenticated=True,backend_profile_verified=True,
        model_state_verified=True,process_reaped_verified=True,controls_executed=True,identity_exact=True,
        full_gradient_certificate=False,ranking_certificate=False,IG_computed=False,paired_AV=False,cohort_complete=False,
        model_or_weight_reload=False,local_quality_scope='two_fixed_local_directions_two_assessment_scales_only')
    _require(all(verdict.get(k)==v for k,v in expected.items()),'Only exact source-pinned complete19/1 reader verdict may render')
    target=verdict.get('target_index')
    _require(type(target) is int and target in range(4) and verdict.get('target_class')==CLASSES[target]
        and verdict.get('source_sha256',{}).get(READER)==READER_PIN
        and verdict.get('source_sha256',{}).get(PRODUCER)==PRODUCER_PIN,'Frozen four-class target/reader differs')

def _closed(directory,expected):
    _require(_hex(expected) and _sha(directory/'manifest.json')==expected,'External final case manifest pin required')
    files=_json(directory/'manifest.json')['files'];actual=set()
    for p in directory.rglob('*'):
        _require(not p.is_symlink(),'Linked case evidence refused')
        if p.is_file():actual.add(p.relative_to(directory).as_posix())
    _require(actual==set(files)|{'manifest.json'} and len(files)<=256,'Closed finite actual case inventory required')
    total=0
    for name,item in files.items():
        rel=PurePosixPath(name);p=directory/name
        _require(not rel.is_absolute() and '..' not in rel.parts and ':' not in name and '\\' not in name
            and p.resolve().is_relative_to(directory) and p.stat().st_size==item['bytes']<=8*1024*1024
            and _sha(p)==item['sha256'],'Actual display evidence bytes differ')
        total+=item['bytes']
    _require(total<=128*1024*1024,'Finite display case size required')
    return files

def _display_functions(np):
    for name,pin in PINS.items():_require(_sha(ROOT/name)==pin,'Reviewed display source/template differs')
    from . import endpoint_control_payload as display
    namespace=dict(np=np,json=json,_display=display,_tensor_sha=_tensor_sha)
    reference=ROOT/'analysis/interpretability/endpoint_cohort_reference_view.py'
    tree=ast.parse(reference.read_text('utf-8'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_round_preview']
    _require(len(nodes)==1 and not nodes[0].decorator_list,'One undecorated pure rounding helper required')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(reference), 'exec'),namespace)
    namespace['_reference']=SimpleNamespace(_round_preview=namespace['_round_preview'])
    path=ROOT/'analysis/interpretability/endpoint_cohort_controls_view.py';tree=ast.parse(path.read_text('utf-8'))
    names={'_sequence','_condition','_compact'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    _require({n.name for n in nodes}==names and all(not n.decorator_list for n in nodes),'Three reviewed pure display functions required')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return display,namespace

def export_registered_endpoint_case_view(case_directory,verdict_path,output,*,expected_case_manifest_sha256,
        expected_verdict_sha256,expected_request_sha256,original_audio_path,full_payload_output=None):
    directory=Path(case_directory).resolve();output=Path(output).resolve()
    _require(not output.exists() and not output.is_relative_to(directory),'New view outside sealed case required')
    _require(_hex(expected_verdict_sha256) and _sha(verdict_path)==expected_verdict_sha256,'External accepted reader verdict pin differs')
    verdict=_json(verdict_path)
    _admit_verdict(verdict,case_pin=expected_case_manifest_sha256,request_pin=expected_request_sha256)
    inventory=_closed(directory,expected_case_manifest_sha256)
    _require(_sha(directory/'request.json')==expected_request_sha256,'Exact original execution request bytes required')
    request=_json(directory/'request.json');report=_json(directory/'case_report.json');bridge=_json(directory/'parent_input_binding.json')
    for name,pin in verdict['source_sha256'].items():
        _require(inventory['source_before_execution/'+name]['sha256']==pin,'Frozen reader-approved source map differs')
    for key in ['case_id','sample_id','partition','target_index','target_class','effects','actual_model_forwards','actual_input_backward_calls']:
        _require(report.get(key)==verdict.get(key),'Actual report differs from accepted reader verdict')
    _require(request['source_sha256']==verdict['source_sha256'] and request['binding']==report['parent_binding']
        and request['binding']['synthetic'] is False,'Actual trained parent/source identity required')
    import numpy as np
    display,helpers=_display_functions(np)
    def arrays(relative):
        path=directory/relative
        with zipfile.ZipFile(path) as archive:
            _require(sum(v.file_size for v in archive.infolist())<=8*1024*1024,'Bounded display NPZ required')
        with np.load(path,allow_pickle=False) as archive:values={k:np.array(archive[k],copy=True) for k in archive.files}
        _require(all(v.dtype.kind!='O' and (v.dtype.kind not in 'fc' or np.isfinite(v).all()) for v in values.values()),'Finite non-object display arrays required')
        return values
    control=_json(directory/'controls/report.json')
    _require(control['status']=='complete' and control['effects']==report['effects']
        and [r['condition'] for r in control['conditions']]==ORDER,'Actual own-condition control records required')
    conditions=[]
    for i,row in enumerate(control['conditions']):
        a=arrays('controls/'+row['npz_file'])
        _require(_sha(directory/'controls'/row['npz_file'])==row['npz_sha256'],'Condition array source differs')
        for key,identity in row['tensor_records'].items():
            _require(list(a[key].shape)==identity['shape'] and _tensor_sha(a[key])==identity['sha256'],'Raw condition tensor differs')
        witness=_json(directory/f'actual_after_{14+i:02d}.json')
        _require(all(_tensor_sha(a[k])==witness[k+'_sha256'] for k in ['logits','sequence','mask']),'Actual control-forward witness differs')
        conditions.append(dict(row,tensors=a))
    x=conditions[0]['tensors']['audio'][0];mask=conditions[0]['tensors']['audio_mask'][0]
    _require(mask.dtype==np.bool_ and mask.all() and len(x)==report['valid_samples']
        and _tensor_sha(conditions[0]['tensors']['audio'])==report['normalized_input_sha256'],'Actual normalized valid input differs')
    gradient=arrays('gradient/probe_arrays.npz');raw=gradient['raw_input_gradient']
    _require(raw.shape==x[None,:].shape,'Actual original-reference gradient shape differs')
    from .power8_replay_original_audio import verify_original_audio_crop
    context=dict(partition=report['partition'],fold=0,sample_ids=[report['sample_id']],
        protocol_id='iemocap_full4_audio_only_3train_1val_1test_v1',input_modalities=['audio'],eligible_as_paired_AV_parent=False,
        prepared_metadata=bridge['prepared_metadata'],source_audio_sha256=report['source_audio_sha256'],windows=bridge['windows'])
    original=verify_original_audio_crop(context,original_audio_path=original_audio_path,valid_samples=len(x))
    import base64,io,wave
    with wave.open(io.BytesIO(base64.b64decode(original['audio_data_uri'].split(',',1)[1])), 'rb') as stream:
        pcm=np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').astype(np.float32)/np.float32(32768.)
    normalized=(pcm-pcm.mean())/np.sqrt(pcm.var()+1e-7)
    _require(normalized.tobytes()==x.tobytes(),'Original PCM crop does not reproduce actual normalized model input')
    peak=float(np.abs(x).max());scale=1./max(1.,peak);bins=display._bins(len(x),maximum=480);target=report['target_index']
    logits,prob=(conditions[0]['tensors'][k][0] for k in ['logits','probabilities'])
    paths=[helpers['_condition'](c,scale,bins,target,logits,prob) for c in conditions]
    sources={c['condition']:display._playback(c['tensors']['audio'][0],scale)['audio_data_uri'] for c in conditions if c['condition']!='identity'}
    product=np.multiply(x,raw[0],dtype=np.float32);gbins=display._bins(len(x),maximum=320)
    payload=dict(schema_version=1,kind='real_endpoint_cohort_five_controls_v1',actual_trained_parent_bound=True,
        sample_id=report['sample_id'],case_id=report['case_id'],partition=report['partition'],fold=0,classes=CLASSES.copy(),
        fixed_target_index=target,fixed_target_class=report['target_class'],case_manifest_sha256=expected_case_manifest_sha256,
        phase_a_manifest_sha256=None,phase_b_manifest_sha256=expected_case_manifest_sha256,path_order=ORDER.copy(),paths=paths,original_audio=original,
        audio=dict(sample_rate=16000,valid_samples=len(x),duration_s=len(x)/16000,original_peak=peak,
            normalized_input_sha256=report['normalized_input_sha256'],model_input_playback_scale=scale,sources=sources,
            identity_audio_losslessly_shared_after_full_tensor_equality=True),
        sensitivity=dict(scope='original_reference_only',method='signed_endpoint_gradient_x_input',local_numerical_check_passed=True,
            numerical_scope=verdict['local_quality_scope'],signed_bin_sums=[float(product[a:b].sum(dtype=np.float64)) for a,b in gbins],
            times_s=[(a+b)/(2*16000) for a,b in gbins],index_ranges=gbins,raw_gradient_sha256=_tensor_sha(raw),ranking_certificate=False),
        role_windows={c['condition']:c['selected_window'] for c in conditions[2:]},effects=report['effects'],
        local_quality_assessed=True,candidate_sensitivity_displayed=True,controls_executed=True,paired_AV=False,
        provenance=dict(parent_run_id=request['binding']['run_id'],checkpoint_sha256=request['binding']['checkpoint_sha256'],
            original_manifest_sha256=request['binding']['manifest_sha256'],original_split_sha256=request['binding']['split_sha256'],
            original_execution_directory=request['case_directory'],published_case_directory=str(directory),
            case_format='generic_single_worker19_forward1_backward_not_splitphase',
            phase_b_field_is_template_compatibility_alias_for_generic_case=True,
            reader_verdict_sha256=expected_verdict_sha256,reader_source_sha256=READER_PIN,
            frozen_cohort_record_sha256=report['frozen_record_sha256'],execution_backend_profile=report['execution_backend_profile'],
            total_actual_model_forwards=19,total_actual_input_backward_calls=1,quality_manifest_sha256=report['quality_manifest_sha256'],
            controls_manifest_sha256=report['controls_manifest_sha256'],whole_gradient_or_ranking_certificate=False,faithfulness_verified=False))
    compact=helpers['_compact'](payload)
    template=(ROOT/'analysis/interpretability/endpoint_cohort_controls_viewer.html').read_text('utf-8')
    marker='__ENDPOINT_COHORT_CONTROLS_PAYLOAD__';_require(template.count(marker)==1,'One source-pinned display marker required')
    fragment=template.replace(marker,json.dumps(compact,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c'))
    _require(len(fragment.encode('utf-8'))<1000000,'Inline case view must remain below1MB')
    _require(_sha(directory/'manifest.json')==expected_case_manifest_sha256 and _sha(verdict_path)==expected_verdict_sha256,
        'Actual accepted source changed during display export')
    if full_payload_output is not None:
        target_path=Path(full_payload_output).resolve();_require(not target_path.exists() and not target_path.is_relative_to(directory),'New payload outside sealed case required')
        target_path.parent.mkdir(parents=True,exist_ok=True)
        with target_path.open('x',encoding='utf-8') as stream:json.dump(payload,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as stream:stream.write(fragment)
    return dict(output=str(output),bytes=output.stat().st_size,fragment_sha256=_sha(output),
        case_manifest_sha256=expected_case_manifest_sha256,reader_verdict_sha256=expected_verdict_sha256,
        request_sha256=expected_request_sha256,model_calls=0,actual_case_reader_calls=0,original_WAV_reads=1,
        pure_function_sources=PINS.copy(),isolated_functions=['_round_preview','_sequence','_condition','_compact'],
        namespace=['np','json','_display','_tensor_sha','_reference'],payload=compact)
