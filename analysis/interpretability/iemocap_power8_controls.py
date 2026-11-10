"""Registered A000 power8 control execution against a saved CPU FP32 reference.

The raw five-forward tool remains unverified. This wrapper reopens the exact
completed parent and original prepared train/val input. Numerical qualification,
cohort membership, observed chronology and research admission stay separate.
"""
from pathlib import Path
import shutil
import time

import torch

from avemotion.models import build_model
from . import capture_iemocap_audio as audio
from . import iemocap_controls as registered
from . import iemocap_power8 as attribution
from . import power8_controls as controls
from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT, sha
from .window_controls import _write

WORK_PACKAGE = "IEMOCAP-POWER8-REGISTERED-CONTROLS-001"
REFERENCE_FILES = registered.REFERENCE_FILES
MAX_OUTPUT_BYTES = 160 * 1024 * 1024


def _sources():
    return dict(wrapper=sha(__file__), controls=sha(controls.__file__),
        planner=sha(controls.planner.__file__), parent_adapter=sha(audio.__file__),
        models=sha(audio.model_source.__file__), datasets=sha(audio.dataset_source.__file__),
        trace_recorder=sha(audio.trace_source.__file__), diagnostic=sha(controls.diagnostic.__file__),
        input_attribution=sha(controls.ia.__file__), window_controls=sha(controls._write.__code__.co_filename))


def preflight_iemocap_power8_controls(directory):
    """JSON-only refusal before manifests, array decoding, parent or media I/O."""
    directory=Path(directory)
    if (directory/'failure.json').exists(): raise ValueError("Failed registered controls refused")
    read=registered._read
    claim,report=read(directory/'execution_claim.json'),read(directory/'report.json')
    for value in (claim,report):
        audio._scope(value.get('fold'),value.get('partition'),value.get('sample_id'),120)
        if (value.get('schema_version')!=1 or value.get('work_package')!=WORK_PACKAGE
                or value.get('classes')!=audio.CLASSES or value.get('class_contract')!=IEMOCAP_AUDIO_ONLY_CONTRACT
                or type(value.get('synthetic')) is not bool or value.get('precision')!='fp32' or value.get('device')!='cpu'):
            raise ValueError("One explicit standalone registered CPU FP32 control package required")
    attribution._metadata_scope(directory/'reference')
    raw_claim=read(directory/'controls/execution_claim.json')
    raw_report=read(directory/'controls/report.json')
    for value in (raw_claim,raw_report):
        if (value.get('context',{}).get('partition') not in {'train','val'}
                or value.get('work_package')!=controls.WORK_PACKAGE or value.get('schema_version')!=2
                or value.get('class_contract')!=IEMOCAP_AUDIO_ONLY_CONTRACT or value.get('classes')!=audio.CLASSES
                or value.get('precision')!='fp32' or value.get('device')!='cpu'
                or value.get('actual_trained_parent_bound') is not False
                or value.get('context',{}).get('origin')!=('synthetic_fixture' if claim['synthetic'] else 'provided_model_unverified')
                or value.get('synthetic_engineering') is not claim['synthetic']):
            raise ValueError("Raw controls context or explicit unverified boundary differs")
    return dict(claim=claim,report=report,raw_claim=raw_claim)


def _admission(path,expected,*,binding,fold,partition,sample_id,execution):
    # Root owns this independent finite-CPU policy. Lazy import leaves old
    # synthetic readers compatible and keeps admission separate from raw math.
    from .power8_cpu_admission import verify_power8_cpu_admission
    return verify_power8_cpu_admission(path,expected_sha256=expected,phase='controls',binding=binding,
        fold=fold,partition=partition,sample_id=sample_id,execution=execution)


def run_iemocap_power8_controls(binding,manifest,splits,*,fold,partition,sample_id,
        reference_directory,derived_plan,directory,prepared_locator=None,max_seconds=120,
        model_factory=build_model,cpu_admission_path=None,expected_cpu_admission_sha256=None,
        on_model_ready=None,before_forward=None,after_forward=None):
    """Reopen one strict parent/input then execute only the five saved roles.

    A real run needs the independent finite CPU admission. The 120-second limit
    includes preparation/loading and is cooperative; a supervisor must enforce
    its hard process cutoff. An injected factory is always synthetic.
    """
    audio._scope(fold,partition,sample_id,max_seconds)
    if binding.get('fold')!=fold: raise ValueError("Requested fold differs from bound parent")
    synthetic=model_factory is not build_model
    if binding.get('synthetic') is not synthetic: raise ValueError("Injected factories require explicit synthetic parent")
    directory,reference_directory=Path(directory),Path(reference_directory)
    if directory.exists(): raise FileExistsError("Registered controls outputs cannot be reused")
    if directory.resolve().is_relative_to(reference_directory.resolve()) or reference_directory.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Reference and controls output must be disjoint")
    if any(h is not None and not callable(h) for h in (on_model_ready,before_forward,after_forward)):
        raise ValueError("Instrumentation hooks must be callable")
    # This scope check is deliberately ahead of any NPZ or current-parent load.
    attribution._metadata_scope(reference_directory)
    if not synthetic:
        if torch.get_num_threads()!=1: raise ValueError("Real controls require one CPU thread")
        if cpu_admission_path is None or expected_cpu_admission_sha256 is None:
            raise ValueError("Real controls require explicit independently pinned CPU admission")
        admission=_admission(cpu_admission_path,expected_cpu_admission_sha256,binding=binding,fold=fold,
            partition=partition,sample_id=sample_id,execution=False)
        if max_seconds>admission['max_controls_seconds']:raise ValueError("Controls exceed admitted cooperative duration")
    elif cpu_admission_path is not None or expected_cpu_admission_sha256 is not None:
        raise ValueError("Synthetic controls cannot consume a real CPU admission")
    started,sources=time.monotonic(),_sources()
    directory.mkdir(parents=True,exist_ok=False)
    _write(directory/'derived_plan.json',derived_plan)
    claim=dict(schema_version=1,work_package=WORK_PACKAGE,class_contract=IEMOCAP_AUDIO_ONLY_CONTRACT,
        classes=audio.CLASSES,dataset='iemocap',protocol_id=audio.PROTOCOL,input_modalities=['audio'],
        eligible_as_paired_AV_parent=False,parent_binding=binding,fold=fold,partition=partition,sample_id=sample_id,
        synthetic=synthetic,precision='fp32',device='cpu',execution_source_sha256=sources,
        derived_plan_sha256=sha(directory/'derived_plan.json'),requested_prepared_locator=prepared_locator,
        max_seconds=max_seconds,cpu_admission_sha256=None if synthetic else expected_cpu_admission_sha256,
        deadline_kind='cooperative_checks_not_native_operator_interrupt',pilot_execution_admitted=False)
    _write(directory/'execution_claim.json',claim)

    def remaining():
        value=max_seconds-(time.monotonic()-started)
        if value<=0: raise TimeoutError("Original registered control deadline exceeded")
        return value

    try:
        if not synthetic:
            shutil.copyfile(cpu_admission_path,directory/'cpu_admission.json')
            if sha(directory/'cpu_admission.json')!=expected_cpu_admission_sha256:raise ValueError("CPU admission changed during copy")
        reference_hashes=registered._reference_snapshot(reference_directory)
        reference=audio.verify_iemocap_audio(reference_directory)
        trace,context=reference['trace'],reference['trace']['context']
        expected_origin='verified_synthetic_registered_parent' if synthetic else 'verified_registered_parent'
        if (registered._reference_snapshot(reference_directory)!=reference_hashes
                or reference['adapter_report']['parent_binding']!=binding or context['origin']!=expected_origin
                or context['fold']!=fold or context['partition']!=partition or context['sample_ids']!=[sample_id]
                or trace['precision']!='fp32' or trace['device']!='cpu' or trace['torch_version']!=torch.__version__
                or trace['tf32_matmul']!=bool(torch.backends.cuda.matmul.allow_tf32)
                or trace['tf32_cudnn']!=bool(torch.backends.cudnn.allow_tf32)
                or context['model_source_sha256']!=sources['models'] or context['dataset_source_sha256']!=sources['datasets']
                or context['adapter_source_sha256']!=sources['parent_adapter'] or trace['source_sha256']!=sources['trace_recorder']):
            raise ValueError("Exact registered reference parent/source/sample/CPU FP32 contract differs")
        truth=int(reference['tensors']['input/labels'][0])
        if derived_plan.get('fixed_target_class')!=audio.CLASSES[truth] or derived_plan.get('fixed_target_index')!=truth:
            raise ValueError("Fixed control target must remain reference truth class")
        locator=context['prepared_locator'] if prepared_locator is None else prepared_locator
        case=audio.prepare_iemocap_audio_case(manifest,splits,fold=fold,partition=partition,sample_id=sample_id,
            expected_manifest_sha256=binding['manifest_sha256'],expected_split_sha256=binding['split_sha256'],
            prepared_locator=locator,synthetic=synthetic,max_seconds=remaining())
        if (case['identities']!=reference['adapter_report']['identities'] or case['windows']!=context['windows']
                or case['prepared_metadata']!=context['prepared_metadata'] or case['protocol_paths']!=context['protocol_paths']
                or case['prepared_locator']!=locator or locator!=context['prepared_locator']
                or case['time_coordinate']!=context['time_coordinate']):
            raise ValueError("Actual original prepared/source/time identity differs")
        attribution.registered._compare_input(reference['tensors'],case['batch'])
        raw_context=dict(context,origin='synthetic_fixture' if synthetic else 'provided_model_unverified')
        # Validate integer windows and exact input identities before model load.
        controls._validate(case['batch'],raw_context,derived_plan,controls.planner._policy(controls.POLICY_PATH))
        if not synthetic:
            admission=_admission(cpu_admission_path,expected_cpu_admission_sha256,binding=binding,fold=fold,
                partition=partition,sample_id=sample_id,execution=True)
            probe=admission['execution_probe']
            if probe['phase']!='controls':raise ValueError("Fresh controls loading phase required")
            _write(directory/'cpu_execution_probe.json',probe)
            _write(directory/'cpu_loading_claim.json',dict(execution_claim_sha256=sha(directory/'execution_claim.json'),
                cpu_admission_sha256=expected_cpu_admission_sha256,cpu_execution_probe_sha256=sha(directory/'cpu_execution_probe.json'),
                scope='fresh_resource_probe_saved_before_parent_load'))
        model,parent_paths,override,completion=audio._load_parent(binding,case,fold,'cpu',model_factory)
        if (override!=reference['adapter_report']['model_loading_override']
                or completion!=reference['adapter_report']['parent_completion_contract']):
            raise ValueError("Loaded parent completion/config execution override differs")
        model_identity=controls._source_identity(model,remaining)
        if not synthetic and model_identity['model_implementation_sha256']!=sources['models']:
            raise ValueError("Real loaded model implementation differs from parent source")
        for name in sorted(REFERENCE_FILES):
            remaining();destination=directory/'reference'/name;destination.parent.mkdir(parents=True,exist_ok=True)
            with (reference_directory/name).open('rb') as source,destination.open('xb') as target:
                for block in iter(lambda:source.read(1024*1024),b''):remaining();target.write(block)
            if sha(destination)!=reference_hashes[name]: raise ValueError("Reference changed during freezing")
        _write(directory/'prepared_binding.json',dict(parent_binding=binding,identities=case['identities'],
            prepared_locator=locator,protocol_paths=case['protocol_paths'],windows=case['windows'],
            prepared_metadata=case['prepared_metadata'],time_coordinate=case['time_coordinate'],
            parent_completion_contract=completion,model_loading_override=override,model_identity_sha256=model_identity))

        def unchanged():
            remaining()
            if (_sources()!=sources or registered._reference_snapshot(reference_directory)!=reference_hashes
                    or registered._reference_snapshot(directory/'reference')!=reference_hashes
                    or sha(manifest)!=binding['manifest_sha256'] or sha(splits)!=binding['split_sha256']
                    or any(sha(path)!=binding[key] for key,path in parent_paths.items())
                    or sha(locator['prepared_path'])!=case['identities']['prepared_sha256']
                    or sha(locator['source_audio_path'])!=case['identities']['source_audio_sha256']
                    or controls._source_identity(model,remaining)!=model_identity):
                raise ValueError("Parent/model/protocol/media/source/reference changed")
            if not synthetic and sha(directory/'cpu_admission.json')!=expected_cpu_admission_sha256:
                raise ValueError("Pinned CPU admission changed")
            remaining()

        unchanged()
        raw=controls.run_power8_controls(model,case['batch'],raw_context,derived_plan,directory/'controls',
            reference_logits=reference['tensors']['output/logits'],synthetic_engineering=synthetic,
            provided_model_unverified=not synthetic,max_seconds=remaining(),on_model_ready=on_model_ready,
            before_forward=before_forward,after_forward=after_forward)
        unchanged()
        report=dict(claim,status=raw['report']['status'],origin=expected_origin,actual_trained_parent_bound=not synthetic,
            parent_identity_verified=True,reference_files_sha256=reference_hashes,
            source_identities=case['identities'],reference_baseline_exact=raw['report']['reference_exact'],
            clone_exact=raw['report']['clone_exact'],total_forward_count=raw['report']['total_forward_count'],
            fixed_target_class=audio.CLASSES[truth],fixed_target_index=truth,model_identity_sha256=model_identity,
            raw_manifest_sha256=sha(directory/'controls/manifest.json'),raw_report_sha256=sha(directory/'controls/report.json'),
            execution_claim_sha256=sha(directory/'execution_claim.json'),effects=raw['report']['effects'],
            cpu_execution_probe_sha256=None if synthetic else sha(directory/'cpu_execution_probe.json'),
            cpu_loading_claim_sha256=None if synthetic else sha(directory/'cpu_loading_claim.json'),
            source_generation_verified=False,two_stage_chronology_verified=False,cohort_membership_verified=False,
            explanation_faithfulness_verified=False,human_emotion_causality_verified=False,test_or_fit_performed=False,
            historical_development_exposure_preserved=True,
            verification_scope='loaded_parent_and_input_control_execution_not_quality_cohort_or_chronology_admission')
        _write(directory/'report.json',report)
        _write(directory/'manifest.json',dict(schema_version=1,files=[dict(path=p.relative_to(directory).as_posix(),
            bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(directory.rglob('*')) if p.is_file()]))
        result=verify_iemocap_power8_controls(directory)
        unchanged()
        return result
    except BaseException as error:
        if not (directory/'failure.json').exists():
            _write(directory/'failure.json',dict(error_type=type(error).__name__,message=str(error),retry_same_directory_allowed=False))
        raise


def verify_iemocap_power8_controls(directory,reference_directory=None):
    """Read the complete sealed bundle without reloading a parent or media."""
    directory=Path(directory);preflight=preflight_iemocap_power8_controls(directory)
    claim,report=preflight['claim'],preflight['report'];read=registered._read
    if reference_directory is not None:attribution._metadata_scope(reference_directory)
    manifest_sha=sha(directory/'manifest.json');manifest=read(directory/'manifest.json')
    raw_manifest=read(directory/'controls/manifest.json')
    expected={'execution_claim.json','derived_plan.json','prepared_binding.json','report.json','controls/manifest.json'}
    expected|={'controls/'+name for name in raw_manifest['files_sha256']}
    expected|={'reference/'+name for name in REFERENCE_FILES}
    if not claim['synthetic']:expected|={'cpu_admission.json','cpu_execution_probe.json','cpu_loading_claim.json'}
    actual={p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
    if (manifest.get('schema_version')!=1 or not isinstance(manifest.get('files'),list)
            or len(manifest['files'])!=len(expected) or {r['path'] for r in manifest['files']}!=expected
            or actual!=expected|{'manifest.json'} or sum(r['bytes'] for r in manifest['files'])>MAX_OUTPUT_BYTES):
        raise ValueError("Exact bounded registered controls evidence inventory required")
    hashes={}
    for row in manifest['files']:
        name=row['path'];path=directory/name
        if (Path(name).is_absolute() or '..' in Path(name).parts or '\\' in name or path.is_symlink()
                or any(p.is_symlink() for p in path.parents) or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']):
            raise ValueError("Saved registered controls bytes changed or redirected")
        hashes[name]=row['sha256']
    reference=audio.verify_iemocap_audio(directory/'reference');raw=controls.verify_power8_controls(directory/'controls')
    context=reference['trace']['context'];binding=reference['adapter_report']['parent_binding']
    prepared=read(directory/'prepared_binding.json');derived=read(directory/'derived_plan.json');sources=claim['execution_source_sha256']
    reference_hashes={name:hashes['reference/'+name] for name in REFERENCE_FILES}
    synthetic=binding['synthetic']; raw_claim=preflight['raw_claim']
    if (report['parent_binding']!=binding or claim['parent_binding']!=binding or claim['synthetic'] is not synthetic
            or report['synthetic'] is not synthetic or report['actual_trained_parent_bound'] is not (not synthetic)
            or report['origin']!=context['origin'] or report['parent_identity_verified'] is not True
            or any(report[k]!=claim[k] or context[k]!=claim[k] for k in ('fold','partition'))
            or report['sample_id']!=claim['sample_id'] or context['sample_ids']!=[claim['sample_id']]
            or report['execution_source_sha256']!=sources or report['reference_files_sha256']!=reference_hashes
            or sources['models']!=context['model_source_sha256'] or sources['datasets']!=context['dataset_source_sha256']
            or sources['parent_adapter']!=context['adapter_source_sha256'] or sources['trace_recorder']!=reference['trace']['source_sha256']
            or any(not controls.planner._hex(v) for v in sources.values())
            or raw_claim['context']!=dict(context,origin='synthetic_fixture' if synthetic else 'provided_model_unverified')
            or raw_claim['source_sha256']!=sources['controls'] or raw_claim['planner_source_sha256']!=sources['planner']
            or raw_claim['diagnostic_source_sha256']!=sources['diagnostic'] or raw_claim['input_attribution_source_sha256']!=sources['input_attribution']
            or raw_claim['trace_recorder_source_sha256']!=sources['trace_recorder'] or raw_claim['window_controls_source_sha256']!=sources['window_controls']
            or report['model_identity_sha256']!=prepared['model_identity_sha256']
            or any(raw_claim.get(k)!=v for k,v in prepared['model_identity_sha256'].items())
            or (not synthetic and raw_claim['model_implementation_sha256']!=sources['models'])
            or report['execution_claim_sha256']!=hashes['execution_claim.json']
            or report['raw_manifest_sha256']!=hashes['controls/manifest.json'] or report['raw_report_sha256']!=hashes['controls/report.json']
            or claim['derived_plan_sha256']!=hashes['derived_plan.json'] or report['derived_plan_sha256']!=claim['derived_plan_sha256']
            or derived!=read(directory/'controls/derived_plan.json') or prepared['parent_binding']!=binding
            or prepared['identities']!=reference['adapter_report']['identities'] or report['source_identities']!=prepared['identities']
            or prepared['windows']!=context['windows'] or prepared['prepared_metadata']!=context['prepared_metadata']
            or prepared['protocol_paths']!=context['protocol_paths'] or prepared['prepared_locator']!=context['prepared_locator']
            or prepared['time_coordinate']!=context['time_coordinate']
            or prepared['parent_completion_contract']!=reference['adapter_report']['parent_completion_contract']
            or prepared['model_loading_override']!=reference['adapter_report']['model_loading_override']):
        raise ValueError("Saved registered parent/reference/input/source/control binding differs")
    attribution.registered._compare_input(reference['tensors'],dict(ids=context['sample_ids'],**{
        k:v for k,v in raw['tensors']['inputs.npz'].items() if k!='reference_logits'}))
    if not torch.equal(raw['tensors']['reference_logits'],reference['tensors']['output/logits']):
        raise ValueError("Saved control caller reference differs from actual reference trace")
    for key in ('status','reference_baseline_exact','clone_exact','total_forward_count','effects','fixed_target_class','fixed_target_index'):
        raw_key='reference_exact' if key=='reference_baseline_exact' else key
        if report[key]!=raw['report'][raw_key]:raise ValueError("Saved registered control outputs/target/gate differ")
    if (report['fixed_target_index']!=int(reference['tensors']['input/labels'][0])
            or any(report[k] is not False for k in ('pilot_execution_admitted','source_generation_verified','two_stage_chronology_verified',
                'cohort_membership_verified','explanation_faithfulness_verified','human_emotion_causality_verified','test_or_fit_performed',
                'eligible_as_paired_AV_parent')) or report['input_modalities']!=['audio']
            or report['verification_scope']!='loaded_parent_and_input_control_execution_not_quality_cohort_or_chronology_admission'):
        raise ValueError("Registered controls cannot promote quality/chronology/cohort/scientific scope")
    if synthetic:
        if any(value is not None for value in (claim['cpu_admission_sha256'],report['cpu_admission_sha256'],
                report['cpu_execution_probe_sha256'],report['cpu_loading_claim_sha256'])):raise ValueError("Synthetic admission promotion refused")
    else:
        if report['cpu_admission_sha256']!=claim['cpu_admission_sha256'] or hashes['cpu_admission.json']!=claim['cpu_admission_sha256']:
            raise ValueError("Saved CPU admission digest differs")
        admission=_admission(directory/'cpu_admission.json',claim['cpu_admission_sha256'],binding=binding,fold=claim['fold'],
            partition=claim['partition'],sample_id=claim['sample_id'],execution=False)
        from .power8_cpu_admission import verify_power8_cpu_execution_probe
        probe=read(directory/'cpu_execution_probe.json');loading=read(directory/'cpu_loading_claim.json')
        verify_power8_cpu_execution_probe(probe,admission)
        if (probe['phase']!='controls' or claim['max_seconds']>admission['max_controls_seconds']
                or report['cpu_execution_probe_sha256']!=hashes['cpu_execution_probe.json']
                or report['cpu_loading_claim_sha256']!=hashes['cpu_loading_claim.json']
                or loading!=dict(execution_claim_sha256=hashes['execution_claim.json'],cpu_admission_sha256=claim['cpu_admission_sha256'],
                    cpu_execution_probe_sha256=hashes['cpu_execution_probe.json'],scope='fresh_resource_probe_saved_before_parent_load')):
            raise ValueError("Saved controls loading resource probe/claim differs")
    if reference_directory is not None and registered._reference_snapshot(reference_directory)!=reference_hashes:
        raise ValueError("Supplied reference differs from saved registered control reference")
    if sha(directory/'manifest.json')!=manifest_sha or any(sha(directory/name)!=value for name,value in hashes.items()):
        raise ValueError("Registered control evidence changed during readback")
    return dict(adapter_report=report,raw_directory=directory/'controls',
        verification_scope='sealed_controls_parent_reference_binding_not_current_parent_reload',**raw)
