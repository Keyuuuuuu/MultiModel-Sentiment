"""One finite fresh-loaded 12F/0B diagnostic; saved gradient is only a candidate."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,math,os,struct,time
from . import visual_v0_dyadic_directional as D
from .visual_v0_loaded_pixel_contract import SOURCE_NAMES as CORE_SOURCES,validate_loaded_pixel_plan,validate_loaded_pixel_receipt
from .visual_v0_loaded_pixel_execution import _outer_guard
from .visual_v0_loaded_parent_execution import _prepare,_batch,_hash_file,_guard
from .visual_v0_pipeline_contract import load_visual_v0_pipeline_plan
from .visual_v0_pipeline_preflight import ROOT,_directory,_under,_pinned,_regular,_linked,_json
from .visual_v0_pixel_contract import validate_pixel_descriptor
from .visual_v0_mmap_contract import REAL_MODE,validate_materializer_report

SOURCE_NAMES=tuple(CORE_SOURCES)+('analysis/interpretability/visual_v0_dyadic_directional.py','analysis/interpretability/visual_v0_dyadic_execution.py')
WORK_PACKAGE='VISUAL-V0-DYADIC-DIRECTIONAL-EXECUTION-001'
COUNT_MAXIMA=dict(loader_dispatch_attempts=1,checkpoint_loads=1,meta_constructions=1,score_attempts=12,completed_scores=12,input_backward_calls=0)


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(raw):return hashlib.sha256(raw).hexdigest()
def write(path,value):
    raw=D.canonical_json(value)+b'\n'
    with path.open('xb') as stream:stream.write(raw)
    return raw
def pins():return {name:sha((ROOT/name).read_bytes()) for name in SOURCE_NAMES}


def _runtime():
    import torch
    from .input_attribution import model_state_sha256,model_buffers_sha256
    from .trace_recorder import _raw
    from .visual_v0_mmap_parent import load_mmap_visual_v0_parent
    require(torch.get_num_threads()==torch.get_num_interop_threads()==1 and torch.get_default_dtype()==torch.float32,'Owned one-thread FP32 CPU runtime required')
    return SimpleNamespace(torch=torch,load_parent=load_mmap_visual_v0_parent,state_sha=model_state_sha256,buffers_sha=model_buffers_sha256,raw=_raw)


def bind_prior(plan,prepared,deadline):
    """Read only the nine explicit prior inputs; never invoke prior consumers."""
    raw={};identities=[];paths={}
    for role,binding in plan['prior_pixel'].items():
        path=_under(ROOT,binding['path']);data,identity=_pinned(path,digest=binding['sha256'],size=binding['bytes'],maximum=2*1024**2,deadline=deadline)
        raw[role]=data;paths[role]=path;identities.append(dict(path=path,bytes=len(data),sha256=binding['sha256'],identity=identity))
    scope=_json(raw['scope_manifest']);case=_json(raw['case_manifest']);probe_manifest=_json(raw['probe_manifest'])
    old_plan=validate_loaded_pixel_plan(_json(raw['pixel_plan']))
    require(old_plan['file_preflight_plan']==plan['file_preflight_plan'],'This diagnostic reuses the exact prior zero-call file plan binding')
    receipt=validate_loaded_pixel_receipt(_json(raw['pixel_receipt']),old_plan)
    probe=validate_pixel_descriptor(_json(raw['probe_descriptor']));saved=_json(raw['independent_readback'])
    sample={k:plan['sample'][k] for k in ('sample_id','partition','label_index')}
    require(old_plan['sample']==receipt['sample']==sample and probe['context']['sample_id']==sample['sample_id']
        and probe['context']['partition']==sample['partition'] and probe['context']['target_index']==sample['label_index'], 'Prior fixed sample/target differs')
    require(probe['context']['origin']=='synthetic_fixture' and old_plan['evidence_origin']=='synthetic_fixture'
        and probe['context']['frame_mask']==[[True,True]],'Only prior untrained T2/TT candidate supported')
    scope_dir=paths['scope_manifest'].parent;case_dir=paths['case_manifest'].parent;probe_dir=paths['probe_manifest'].parent
    for role,path in paths.items():
        if role in ('scope_manifest','independent_readback'):continue
        require(path.resolve().is_relative_to(scope_dir.resolve()),'Prior payload escaped its pinned scope')
        require(scope['files'][path.relative_to(scope_dir).as_posix()]=={k:plan['prior_pixel'][role][k] for k in ('bytes','sha256')},'Prior scope row differs: '+role)
        if role!='case_manifest':require(case['files'][path.relative_to(case_dir).as_posix()]=={k:plan['prior_pixel'][role][k] for k in ('bytes','sha256')},'Prior case row differs')
    records={row['name']:row for row in probe['records']}
    require(paths['base_frames']==probe_dir/records['input/frames']['key'] and paths['gradient']==probe_dir/records['gradient/frames']['key'],'Prior raw roles do not identify child records')
    for name in ('input/frames','gradient/frames'):
        row=records[name];role='base_frames' if name=='input/frames' else 'gradient'
        require(probe_manifest['files'][row['key']]=={k:row[k] for k in ('bytes','sha256')}
            and row['sha256']==plan['prior_pixel'][role]['sha256'],'Prior tensor row differs')
    require(probe_manifest['files']['probe.json']=={k:plan['prior_pixel']['probe_descriptor'][k] for k in ('bytes','sha256')},'Prior descriptor manifest binding differs')
    pr=receipt['probe_record'];require(pr['manifest_sha256']==plan['prior_pixel']['probe_manifest']['sha256']
        and pr['probe_sha256']==plan['prior_pixel']['probe_descriptor']['sha256'] and pr['exact_forward_gate_accepted'] is True,'Prior producer record differs')
    expected=plan['expected_model'];require(all(receipt['loaded_guard'][key]==expected[key] for key in expected),'Prior state/buffer differs from frozen model')
    fixed_checkpoint=prepared['spec']['artifacts']['checkpoint']
    require(all(receipt['checkpoint'][key]==fixed_checkpoint[key] for key in ('bytes','sha256')),'Prior/current checkpoint container differs')
    require(all(probe['state_guards'][key]==expected['state_sha256'] for key in ('state_before_sha256','state_after_sha256'))
        and all(probe['state_guards'][key]==expected['buffers_sha256'] for key in ('buffers_before_sha256','buffers_after_sha256')),'Prior probe tensor guards differ')
    require(pr['source_sha256']==probe['source_sha256']==receipt['source_sha256']['analysis/interpretability/visual_v0_pixel_probe.py']
        and all(pr[key]==probe['state_guards'][key] for key in ('state_before_sha256','state_after_sha256','buffers_before_sha256','buffers_after_sha256')),
        'Prior producer probe source/tensor guard projections differ')
    four={name.split('/',1)[1]:row['sha256'] for name,row in records.items() if name.startswith('input/')}
    current={row['name']:row['sha256'] for row in prepared['descriptor']['records'] if row['name'] in four}
    require(four==pr['input_records_sha256']==current,'Prior/current four original input hashes differ')
    context=prepared['descriptor']['context']
    require(probe['context']['frame_mask']==[context['frame_mask']] and probe['context']['frame_times_s']==[context['frame_times_s']]
        and probe['context']['prepared_duration_s']==context['prepared_duration_s'],'Prior/current prepared timeline differs')
    require(saved['expected_manifest_sha256']==plan['prior_pixel']['scope_manifest']['sha256']
        and saved['pixel_case_readback']['expected_manifest_sha256']==plan['prior_pixel']['case_manifest']['sha256']
        and saved['pixel_case_readback']['declared_loaded_guard']==receipt['loaded_guard']
        and saved['pixel_case_readback']['pixel_plan_file_sha256']==plan['prior_pixel']['pixel_plan']['sha256']
        and saved['pixel_case_readback']['pixel_readback']['expected_manifest_sha256']==plan['prior_pixel']['probe_manifest']['sha256']
        and saved['pixel_case_readback']['pixel_readback']['probe_sha256']==plan['prior_pixel']['probe_descriptor']['sha256']
        and saved['pixel_case_readback']['pixel_readback']['probe']==probe
        and saved['pixel_case_readback']['pixel_readback']['capture_source_sha256']==probe['source_sha256']
        and saved['pixel_case_readback']['pixel_readback']['saved_ordinary_differentiable_exact'] is True
        and saved['gradient_numerical_quality_verified'] is False,'Prior independent saved report does not bind candidate scope')
    ref=dict(schema_version=1,prior_pixel=plan['prior_pixel'],sample=plan['sample'],target=plan['target'],expected_model=expected,
        input_records_sha256=four,gradient_sha256=records['gradient/frames']['sha256'],
        prior_scope_manifest_sha256=plan['prior_pixel']['scope_manifest']['sha256'],prior_case_manifest_sha256=plan['prior_pixel']['case_manifest']['sha256'],
        prior_probe_manifest_sha256=plan['prior_pixel']['probe_manifest']['sha256'],prior_readback_sha256=plan['prior_pixel']['independent_readback']['sha256'],
        saved_gradient_is_unverified_candidate=True,previous_product_readers_invoked=0)
    return ref,raw['base_frames'],raw['gradient'],identities


def execute_visual_v0_dyadic_diagnostics(plan_path,*,expected_plan_sha256,roots,bundle_root,new_directory,worker_check,max_seconds=120):
    require(callable(worker_check) and type(max_seconds) in (int,float) and math.isfinite(max_seconds) and 0<max_seconds<=120,'Finite independently supervised diagnostic required')
    started=time.monotonic();plan=D.load_dyadic_directional_plan(plan_path,expected_sha256=expected_plan_sha256)
    bundle=_directory(bundle_root);roots={key:_directory(value) for key,value in roots.items()};directory=Path(new_directory).absolute();plan_path=Path(plan_path).absolute()
    require(not directory.exists() and directory.parent.is_dir() and plan_path.resolve().is_relative_to(bundle.resolve())
        and directory.resolve().is_relative_to((ROOT/'artifacts/interpretability').resolve())
        and not any(_linked(p) for p in [directory,*directory.parents])
        and not any(directory.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(directory.resolve()) for p in [bundle,*roots.values()]),'Exclusive disjoint diagnostic output required')
    directory.mkdir(exist_ok=False);raw_plan=plan_path.read_bytes();require(sha(raw_plan)==expected_plan_sha256,'Diagnostic raw plan changed after validated load');write(directory/'diagnostic_plan.json',plan)
    source_pins=pins();counts={key:0 for key in COUNT_MAXIMA};phase='file_preflight';prepared=None;checkpoint=None;loaded=before=after=None;gb=ga=None
    point_records=[];rows=[];prior=None;prior_guards=[];file_path=None;raw_file=None
    def deadline():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Dyadic diagnostic cooperative deadline exceeded')
        value=worker_check();require(D.canonical_json(value)==D.canonical_json(dict(plan['resource'],worker_pid=os.getpid())),'Exact new diagnostic profile/current PID required')
    try:
        deadline();f=plan['file_preflight_plan'];file_path=_under(bundle,f['path']);raw_file,_=_pinned(file_path,digest=f['sha256'],size=f['bytes'],maximum=128*1024,deadline=deadline)
        file_plan=load_visual_v0_pipeline_plan(file_path,expected_sha256=f['sha256']);require(file_plan['mode']=='single_reference'
            and file_plan['sample']=={k:plan['sample'][k] for k in ('sample_id','partition','label_index')}
            and file_plan['bindings']['control_plan'] is None and file_plan['evidence_origin']=='synthetic_fixture','File preflight is only zero-call original evidence')
        prepared=_prepare(file_plan,file_path,f['sha256'],roots,bundle,directory,deadline)
        phase='prior_candidate_binding';prior,base_raw,gradient_raw,prior_guards=bind_prior(plan,prepared,deadline);prior_sha=sha(write(directory/'prior_reference.json',prior))
        fixed=prepared['spec']['artifacts']['checkpoint'];initial_id,initial_sha=_hash_file(prepared['checkpoint_path'],fixed['sha256'],fixed['bytes'],deadline)
        checkpoint=dict(sha256=fixed['sha256'],bytes=fixed['bytes'],identity_before=list(initial_id),identity_after=None,final_sha256=None)
        phase='strict_parent_loader';runtime=_runtime();deadline();counts.update(loader_dispatch_attempts=1,checkpoint_loads=None,meta_constructions=None)
        model,materializer=runtime.load_parent(prepared['inputs']['parent_spec']['path'],prepared['inputs']['architecture']['path'],
            expected_spec_sha256=file_plan['bindings']['parent_spec']['sha256'],roots=roots,expected_architecture_sha256=file_plan['bindings']['architecture']['sha256'],
            expected_architecture_bytes=file_plan['bindings']['architecture']['bytes'],max_seconds=min(90.,max_seconds-(time.monotonic()-started)))
        materializer=validate_materializer_report(materializer);require(materializer['mode']==REAL_MODE and materializer['checkpoint']['sha256']==fixed['sha256']
            and materializer['checkpoint']['bytes']==fixed['bytes']
            and all(materializer['architecture'][key]==file_plan['bindings']['architecture'][key] for key in ('bytes','sha256'))
            and all(materializer['source_sha256'][name]==source_pins[name] for name in materializer['source_sha256'])
            and materializer['materialization']['torch_load_calls']==materializer['materialization']['materialized_meta_branch_constructions']==1,'One strict original-geometry mapped loader required')
        counts.update(checkpoint_loads=1,meta_constructions=1);materializer_sha=sha(write(directory/'materializer_report.json',materializer))
        loaded=_guard(model,runtime,deadline);batch=_batch(prepared,file_plan,runtime,deadline);before=_guard(model,runtime,deadline)
        require(before==loaded and all(loaded[key]==plan['expected_model'][key] for key in plan['expected_model']),'Fresh loaded model does not match saved candidate tensor state/buffers')
        require(runtime.raw(batch['frames'])==base_raw,'Fresh original batch differs from prior gradient base')
        gb=_outer_guard(model,batch,runtime,deadline);torch=runtime.torch
        (directory/'points').mkdir();(directory/'scores').mkdir();phase='twelve_fresh_ordinary_scores'
        for seed in D.SEEDS:
            for h in D.H_VALUES:
                deadline();pair=D.build_dyadic_point_pair(base_raw,frame_mask=plan['sample']['frame_mask'],seed=seed,h=h);score_words=[]
                for side in ('plus','minus'):
                    spec=next(row for row in plan['points'] if row['seed']==seed and row['h']==h and row['side']==side)
                    point_raw=pair[side+'_raw'];path=directory/spec['point_path']
                    with path.open('xb') as stream:stream.write(point_raw)
                    variant=dict(batch,ids=list(batch['ids']),frames=torch.frombuffer(bytearray(point_raw),dtype=torch.float32).reshape(plan['sample']['frame_shape']))
                    deadline();counts['score_attempts']+=1
                    with torch.inference_mode(False),torch.no_grad(),torch.autocast('cpu',enabled=False):output=model(variant)
                    logits=output['logits'];require(logits.device.type=='cpu' and logits.dtype==torch.float32 and list(logits.shape)==[1,4]
                        and bool(torch.isfinite(logits).all()),'Finite four-class ordinary FP32 score required')
                    score_raw=runtime.raw(logits);require(len(score_raw)==16 and runtime.raw(variant['frames'])==point_raw,'Point input or score bytes differ')
                    for key in ('frame_mask','frame_times_s','labels'):require(runtime.raw(variant[key])==runtime.raw(batch[key]),'Point sidebuffer changed')
                    require(variant['ids']==batch['ids'] and set(variant)==set(batch),'Point sample identity changed')
                    with (directory/spec['score_path']).open('xb') as stream:stream.write(score_raw)
                    counts['completed_scores']+=1;score_words.append(struct.unpack('<4I',score_raw)[plan['target']['index']])
                    point_records.append(dict(spec,point_bytes=len(point_raw),point_sha256=sha(point_raw),score_bytes=16,score_sha256=sha(score_raw),
                        score_words_le_hex=[score_raw[i:i+4].hex() for i in range(0,16,4)]))
                    require(_outer_guard(model,batch,runtime,deadline)==gb,'Model/batch/grad/flags/hooks/RNG drift during fresh scores')
                rows.append(D.exact_dyadic_pair_metrics(base_raw,gradient_raw,pair['plus_raw'],pair['minus_raw'],frame_mask=plan['sample']['frame_mask'],seed=seed,h=h,
                    plus_score_word=score_words[0],minus_score_word=score_words[1]));deadline()
        require(counts==COUNT_MAXIMA and len(rows)==6 and len(point_records)==12,'Finite new diagnostic point/score count differs')
        after=_guard(model,runtime,deadline);ga=_outer_guard(model,batch,runtime,deadline);require(after==loaded and ga==gb,'Final model/guard drift')
        phase='final_original_files';final_id,final_sha=_hash_file(prepared['checkpoint_path'],fixed['sha256'],fixed['bytes'],deadline)
        checkpoint.update(identity_after=list(final_id),final_sha256=final_sha);require(initial_id==final_id and initial_sha==final_sha,'Original checkpoint changed')
        for item in prepared['guards']+prior_guards:
            if item['path']==prepared['checkpoint_path']:continue
            identity,_=_hash_file(item['path'],item['sha256'],item['bytes'],deadline);require(identity==item['identity'],'Original input/source identity changed')
        require(pins()==source_pins and plan_path.read_bytes()==raw_plan and file_path.read_bytes()==raw_file,'Source or plan changed')
        diagnostic=dict(schema_version=1,plan_file_sha256=expected_plan_sha256,fixed_target=plan['target'],prior_gradient_sha256=prior['gradient_sha256'],points=point_records,rows=rows,
            unknown_providers=plan['unknown_providers'],interpretation=plan['interpretation'],scope=plan['scope'],status=D.STATUS,gradient_numerical_quality_qualified=False)
        diagnostics_sha=sha(write(directory/'diagnostics.json',diagnostic))
        receipt=dict(schema_version=1,work_package=WORK_PACKAGE,status='fresh_loaded_12F0B_exact_dyadic_diagnostics_saved_all_rows_unresolved',
            plan_file_sha256=expected_plan_sha256,plan_semantic_sha256=D.dyadic_directional_plan_sha256(plan),file_preflight_plan_sha256=f['sha256'],
            source_sha256=source_pins,sample=plan['sample'],target=plan['target'],expected_model=plan['expected_model'],checkpoint=checkpoint,
            materializer_report_sha256=materializer_sha,loaded_guard=loaded,before_call_guard=before,after_call_guard=after,outer_global_guard=dict(before=gb,after=ga),
            reported_counts=counts,prior_reference_sha256=prior_sha,diagnostics_sha256=diagnostics_sha,point_record_count=12,pair_record_count=6,
            max_seconds=max_seconds,elapsed_seconds=time.monotonic()-started,scope=plan['scope'])
        write(directory/'execution_receipt.json',receipt);members={}
        for path in sorted(directory.rglob('*')):
            require(not _linked(path),'New output link refused')
            if path.is_file():data=path.read_bytes();members[path.relative_to(directory).as_posix()]=dict(bytes=len(data),sha256=sha(data))
        require(len(members)==35 and sum(row['bytes'] for row in members.values())+65536<=plan['resource']['maximum_output_bytes'],'Closed finite diagnostic output required')
        deadline();raw=write(directory/'manifest.json',dict(schema_version=1,files=members));deadline()
        return dict(status=receipt['status'],manifest_sha256=sha(raw),reported_counts=dict(checkpoint_loads=1,meta_constructions=1,forward_attempts=12,input_backward_calls=0),
            detailed_reported_counts=dict(counts),all_rows_unresolved=True,gradient_numerical_quality_qualified=False,trained_parent_bound=False)
    except Exception as error:
        marker=directory/'manifest.json'
        if marker.exists():marker.rename(directory/'incomplete_manifest.json')
        write(directory/'failure.json',dict(schema_version=1,status='incomplete_dyadic_diagnostic_no_acceptance',phase=phase,error_type=type(error).__name__,
            error=str(error)[:4096] or type(error).__name__,error_truncated=len(str(error))>4096,reported_counts=counts,loaded_guard=loaded,before_call_guard=before,after_call_guard=after,
            checkpoint=checkpoint,completed_point_records=point_records,completed_pair_rows=rows,source_sha256=source_pins,
            same_request_automatic_retry_allowed=False,gradient_numerical_quality_qualified=False,trained_parent_bound=False))
        raise
