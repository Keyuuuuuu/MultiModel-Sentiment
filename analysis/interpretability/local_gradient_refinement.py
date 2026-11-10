"""Exploratory finer-scale directional checks after the preserved V1 failure.

No model is constructed or called. Numerical agreement does not authenticate
execution provenance, an entire gradient, IG completeness, ranking or faithfulness.
"""
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np

CLASSES=['ang','hap','neu','sad']
TARGET_INDEX=2
TARGET_CLASS='neu'
SEED=2026
H_DECIMALS=('0.0001','0.00003','0.00001')
ASSESSMENT_H=('0.00003','0.00001')
PLAN_FILES=('plan.json','inputs.npz','directions.npz','points.npz')
MAX_SAMPLES=48000
MAX_ARCHIVE_BYTES=8*1024*1024

def _canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def _sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()
def _tensor_sha(value):return hashlib.sha256(value.tobytes(order='C')).hexdigest()
def _read(path):
    path=Path(path)
    if path.stat().st_size>1024*1024:raise ValueError('Bounded directional JSON required')
    return json.loads(path.read_text('utf-8'))
def _write(path,value):
    with Path(path).open('xb') as stream:stream.write(_canonical(value)+b'\n')
def _hex(value):return isinstance(value,str) and len(value)==64 and all(x in '0123456789abcdef' for x in value)
def _npz(path,**arrays):
    with Path(path).open('xb') as stream:np.savez(stream,**arrays)
def _load_npz(path,keys):
    with zipfile.ZipFile(path) as zipped:
        if sum(item.file_size for item in zipped.infolist())>MAX_ARCHIVE_BYTES:raise ValueError('Directional archive exceeds bound')
    with np.load(path,allow_pickle=False) as archive:
        if len(archive.files)!=len(set(archive.files)) or set(archive.files)!=set(keys):raise ValueError('Directional archive fields differ')
        return {key:np.array(archive[key],copy=True) for key in archive.files}

def _validate_inputs(x,gradient,mask):
    if (not isinstance(x,np.ndarray) or not isinstance(gradient,np.ndarray) or not isinstance(mask,np.ndarray)
            or x.dtype!=np.float32 or gradient.dtype!=np.float32 or mask.dtype!=np.bool_
            or x.ndim!=2 or x.shape[0]!=1 or not 1<=x.shape[1]<=MAX_SAMPLES
            or gradient.shape!=x.shape or mask.shape!=x.shape or not mask.any()
            or not np.isfinite(x).all() or not np.isfinite(gradient).all()):
        raise ValueError('One aligned finite FP32 [1,T] input/gradient and nonempty bool mask required')

def _directions(mask):
    generator=np.random.Generator(np.random.PCG64(SEED))
    values=(generator.integers(0,2,size=(2,int(mask.sum())),dtype=np.int8)*2-1).astype(np.int8)
    result=np.zeros((2,)+mask.shape,dtype=np.int8);result[:,mask]=values
    return result

def _points(x,mask,directions):
    values=[];records=[]
    for direction in range(2):
        for h in H_DECIMALS:
            step=np.float32(h);offset=np.multiply(step,directions[direction].astype(np.float32),dtype=np.float32)
            for sign in ('plus','minus'):
                value=x.copy()
                value[mask]=(np.add(x[mask],offset[mask],dtype=np.float32) if sign=='plus'
                             else np.subtract(x[mask],offset[mask],dtype=np.float32))
                if not np.isfinite(value).all():raise ValueError('Nonfinite FP32 perturbed point')
                identifier=f'direction_{direction}_h_{h.replace(".","p")}_{sign}'
                records.append(dict(index=len(records),point_id=identifier,direction_index=direction,h_decimal=h,
                    h_float32_hex=step.tobytes().hex(),sign=sign,input_tensor_sha256=_tensor_sha(value)))
                values.append(value)
    return np.stack(values),records

def plan_directional_gradient_quality(x,raw_gradient,mask,directory,*,target_index=TARGET_INDEX):
    """Save two PCG64/2026 directions and all twelve exact FP32 model inputs."""
    if type(target_index) is not int or target_index!=TARGET_INDEX:raise ValueError('This predeclared probe fixes target2 / neu')
    _validate_inputs(x,raw_gradient,mask)
    directory=Path(directory)
    if directory.exists():raise FileExistsError('Directional plans are immutable; use a new directory')
    x=np.ascontiguousarray(x).copy();gradient=np.ascontiguousarray(raw_gradient).copy();mask=mask.copy()
    directions=_directions(mask);points,records=_points(x,mask,directions)
    plan=dict(schema_version=1,work_package='LOCAL-GRADIENT-REFINEMENT-001',study_scope='exploratory_after_V1_scale_failure',
        prior_V1_failure_preserved=True,V1_policy_promoted=False,target_index=TARGET_INDEX,target_class=TARGET_CLASS,
        classes=CLASSES,seed=SEED,bit_generator='PCG64',numpy_version=np.__version__,direction_count=2,
        h_decimals=list(H_DECIMALS),assessment_h=list(ASSESSMENT_H),diagnostic_h=['0.0001'],
        point_order='direction_then_h_then_plus_minus',point_count=12,input_shape=list(x.shape),valid_samples=int(mask.sum()),
        input_tensor_sha256=_tensor_sha(x),raw_gradient_sha256=_tensor_sha(gradient),mask_sha256=_tensor_sha(mask),
        direction_sha256=[_tensor_sha(value) for value in directions],points=records,
        padding_direction_zero=True,padding_input_original_bytes_preserved=True,renormalization_or_clipping=False,
        target_score='raw_target_logit',execution_provenance_authenticated=False,created_at=datetime.now(timezone.utc).isoformat())
    directory.mkdir(parents=True)
    _npz(directory/'inputs.npz',x=x,raw_gradient=gradient,mask=mask)
    _npz(directory/'directions.npz',directions=directions)
    _npz(directory/'points.npz',points=points)
    _write(directory/'plan.json',plan)
    inventory={name:dict(bytes=(directory/name).stat().st_size,sha256=_sha(directory/name)) for name in PLAN_FILES}
    _write(directory/'manifest.json',dict(schema_version=1,files=inventory))
    return dict(plan=plan,points=points,directions=directions,manifest_sha256=_sha(directory/'manifest.json'),directory=str(directory.resolve()))

def verify_directional_gradient_plan(directory,*,expected_manifest_sha256=None):
    """Read/recompute finite-point arithmetic, without authenticating the source gradient."""
    directory=Path(directory)
    if expected_manifest_sha256 is not None and (not _hex(expected_manifest_sha256) or _sha(directory/'manifest.json')!=expected_manifest_sha256):
        raise ValueError('Externally fixed directional plan manifest differs')
    plan=_read(directory/'plan.json');manifest=_read(directory/'manifest.json')
    if (plan.get('schema_version')!=1 or plan.get('work_package')!='LOCAL-GRADIENT-REFINEMENT-001'
            or plan.get('study_scope')!='exploratory_after_V1_scale_failure' or plan.get('prior_V1_failure_preserved') is not True
            or plan.get('V1_policy_promoted') is not False or plan.get('target_index')!=TARGET_INDEX or type(plan.get('target_index')) is not int
            or plan.get('target_class')!=TARGET_CLASS or plan.get('classes')!=CLASSES or plan.get('seed')!=SEED
            or plan.get('direction_count')!=2 or plan.get('bit_generator')!='PCG64' or plan.get('numpy_version')!=np.__version__
            or plan.get('h_decimals')!=list(H_DECIMALS) or plan.get('assessment_h')!=list(ASSESSMENT_H)
            or plan.get('point_count')!=12 or plan.get('point_order')!='direction_then_h_then_plus_minus'
            or set(manifest.get('files',{}))!=set(PLAN_FILES)):
        raise ValueError('Fixed directional plan scope differs before arrays')
    for name,item in manifest['files'].items():
        path=directory/name
        if path.is_symlink() or path.stat().st_size!=item['bytes'] or _sha(path)!=item['sha256']:raise ValueError('Directional plan input bytes changed')
    inputs=_load_npz(directory/'inputs.npz',('x','raw_gradient','mask'));x,g,mask=(inputs[k] for k in ('x','raw_gradient','mask'))
    _validate_inputs(x,g,mask)
    directions=_load_npz(directory/'directions.npz',('directions',))['directions']
    points=_load_npz(directory/'points.npz',('points',))['points']
    expected_directions=_directions(mask);expected_points,records=_points(x,mask,expected_directions)
    if (directions.dtype!=np.int8 or directions.shape!=expected_directions.shape or directions.tobytes()!=expected_directions.tobytes()
            or points.dtype!=np.float32 or points.shape!=expected_points.shape or points.tobytes()!=expected_points.tobytes()
            or plan['points']!=records or plan['input_shape']!=list(x.shape) or plan['valid_samples']!=int(mask.sum())
            or any(plan[k]!=_tensor_sha(v) for k,v in [('input_tensor_sha256',x),('raw_gradient_sha256',g),('mask_sha256',mask)])
            or plan['direction_sha256']!=[_tensor_sha(v) for v in directions]):
        raise ValueError('Directional seed/points/source gradient arithmetic differs')
    return dict(plan=plan,points=points,directions=directions,inputs=inputs,manifest_sha256=_sha(directory/'manifest.json'))

def _policy(value):
    _canonical(value)
    keys=('atol','rtol','direction_stability_atol','direction_stability_rtol','quantization_floor')
    if (value.get('schema_version')!=1 or not isinstance(value.get('policy_id'),str) or not value['policy_id']
            or any(type(value.get(k)) not in (int,float) or not math.isfinite(value[k]) or value[k]<0 for k in keys)):
        raise ValueError('Explicit finite declared numerical/stability/resolution policy required')
    return value

def _ulp(value):
    value=np.float32(value)
    with np.errstate(over='ignore',invalid='ignore'):
        adjacent=[np.nextafter(value,np.float32(np.inf)),np.nextafter(value,np.float32(-np.inf))]
    gaps=[abs(float(a)-float(value)) for a in adjacent if np.isfinite(a) and a!=value]
    return min(gaps) if gaps else 0.

def _assess(saved,logits,observations,policy):
    policy=_policy(policy);plan=saved['plan']
    if not isinstance(logits,np.ndarray) or logits.dtype!=np.float32 or logits.shape!=(12,4) or not np.isfinite(logits).all():
        raise ValueError('Twelve finite saved four-class FP32 logits required')
    if not isinstance(observations,list) or len(observations)!=12:raise ValueError('All twelve ordered point observations required')
    _canonical(observations)
    for record,expected in zip(observations,plan['points']):
        if (not isinstance(record,dict) or record.get('point_id')!=expected['point_id']
                or record.get('input_tensor_sha256')!=expected['input_tensor_sha256']
                or record.get('target_index')!=TARGET_INDEX or type(record.get('target_index')) is not int
                or record.get('target_class')!=TARGET_CLASS):
            raise ValueError('Observed point order/input SHA/fixed target differs from its planned input')
    x=saved['inputs']['x'].astype(np.float64);gradient=saved['inputs']['raw_gradient'].astype(np.float64)
    mask=saved['inputs']['mask'];points=saved['points'];pairs=[];directions=[]
    for direction in range(2):
        nominal=saved['directions'][direction].astype(np.float64)
        nominal_dot=float(np.sum(gradient*nominal,dtype=np.float64))
        local=[]
        for step,h_decimal in enumerate(H_DECIMALS):
            first=direction*6+step*2;h=float(h_decimal)
            plus=points[first].astype(np.float64);minus=points[first+1].astype(np.float64)
            effective=(plus-minus)/(2*h);center=(plus+minus)*.5-x
            effective_dot=float(np.sum(gradient*effective,dtype=np.float64))
            a,b=(float(logits[index,TARGET_INDEX]) for index in (first,first+1))
            difference=a-b;fd=difference/(2*h)
            residual=fd-effective_dot;reference_scale=max(abs(fd),abs(effective_dot))
            limit=policy['atol']+policy['rtol']*reference_scale
            agrees=abs(residual)<=limit;resolved=abs(effective_dot)>policy['quantization_floor']
            quantization_estimate=(_ulp(logits[first,TARGET_INDEX])+_ulp(logits[first+1,TARGET_INDEX]))/(4*h)
            record=dict(direction_index=direction,h_decimal=h_decimal,role='assessment' if h_decimal in ASSESSMENT_H else 'diagnostic_only',
                plus_point_id=plan['points'][first]['point_id'],minus_point_id=plan['points'][first+1]['point_id'],
                target_plus_logit=a,target_minus_logit=b,logit_difference_FP64=difference,
                nominal_gradient_dot=nominal_dot,effective_gradient_dot=effective_dot,finite_difference_FP64=fd,
                effective_minus_nominal_dot=effective_dot-nominal_dot,effective_direction_nominal_max_abs=float(np.max(np.abs(effective-nominal))),
                residual_FD_minus_effective_dot=residual,absolute_error=abs(residual),absolute_error_limit=limit,
                absolute_error_reference_scale=reference_scale,absolute_error_rule='atol_plus_rtol_times_max_abs_FD_effective_dot',
                numerical_agreement=bool(agrees),resolved_above_declared_floor=bool(resolved),
                pair_status='mismatch' if not agrees else ('locally_resolved_agreement' if resolved else 'absolute_agreement_only_unresolved'),
                center_shift_max_abs=float(np.max(np.abs(center))),center_shift_L1=float(np.sum(np.abs(center),dtype=np.float64)),
                center_shift_gradient_dot=float(np.sum(gradient*center,dtype=np.float64)),
                zero_effective_perturbation_valid_fraction=float(np.mean(effective[mask]==0)),
                plus_unchanged_valid_fraction=float(np.mean(plus[mask]==x[mask])),minus_unchanged_valid_fraction=float(np.mean(minus[mask]==x[mask])),
                output_FP32_half_ULP_FD_estimate=quantization_estimate,
                ULP_estimate_is_not_full_forward_error_bound=True,padding_direction_zero=bool((effective[~mask]==0).all()))
            pairs.append(record);local.append(record)
        last=[p for p in local if p['role']=='assessment'];first,last_point=last
        stability=abs(first['finite_difference_FP64']-last_point['finite_difference_FP64'])
        stability_limit=policy['direction_stability_atol']+policy['direction_stability_rtol']*max(abs(first['finite_difference_FP64']),abs(last_point['finite_difference_FP64']))
        directions.append(dict(direction_index=direction,last_two_h=list(ASSESSMENT_H),FD_difference=stability,stability_limit=stability_limit,
            stable=bool(stability<=stability_limit),all_assessment_pairs_agree=all(p['numerical_agreement'] for p in last),
            all_assessment_pairs_resolved=all(p['resolved_above_declared_floor'] for p in last),
            effective_prediction_last_two_change=abs(first['effective_gradient_dot']-last_point['effective_gradient_dot'])))
    agree=all(d['all_assessment_pairs_agree'] for d in directions);stable=all(d['stable'] for d in directions);resolved=all(d['all_assessment_pairs_resolved'] for d in directions)
    status=('numerical_mismatch_under_policy' if not agree else 'unstable_last_two_steps_under_policy' if not stable
            else 'absolute_agreement_only_unresolved' if not resolved else 'local_directional_agreement_under_policy')
    return dict(status=status,study_scope='exploratory_after_V1_scale_failure',prior_V1_failure_preserved=True,V1_policy_promoted=False,pairs=pairs,directions=directions,all_last_two_pairs_agree=agree,all_directions_stable=stable,
        all_last_two_pairs_resolved=resolved,numerically_supported_under_policy=agree and stable and resolved,
        numerical_scope='two_fixed_local_directions_and_two_assessment_step_sizes_only',
        quantization_floor_units='absolute_effective_target_logit_directional_derivative',
        diagnostic_step_affects_acceptance=False,rounding_diagnostics_do_not_adjust_policy=True,
        derivative_or_forward_execution_authenticated=False,full_gradient_certificate=False,
        IG_completeness_or_convergence_verified=False,ranking_eligible=False,explanation_faithfulness_verified=False)

def evaluate_directional_gradient_quality(plan_directory,logits,observations,policy,directory,*,expected_plan_manifest_sha256):
    """Consume ordered FP32 saved outputs; freeze inputs/policy and return numerical checks."""
    saved=verify_directional_gradient_plan(plan_directory,expected_manifest_sha256=expected_plan_manifest_sha256)
    logits=logits.copy() if isinstance(logits,np.ndarray) else logits
    observations=json.loads(_canonical(observations));policy=json.loads(_canonical(policy))
    numerical=_assess(saved,logits,observations,policy)
    directory=Path(directory);source=Path(plan_directory)
    if directory.exists():raise FileExistsError('Directional assessments are immutable')
    if directory.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(directory.resolve()):
        raise ValueError('Directional plan and assessment directories must be disjoint')
    directory.mkdir(parents=True);(directory/'plan_evidence').mkdir()
    for name in PLAN_FILES+('manifest.json',):shutil.copyfile(source/name,directory/'plan_evidence'/name)
    if _sha(source/'manifest.json')!=expected_plan_manifest_sha256 or _sha(directory/'plan_evidence/manifest.json')!=expected_plan_manifest_sha256:
        raise ValueError('Directional plan changed while freezing evidence')
    source_inventory=_read(directory/'plan_evidence/manifest.json')['files']
    for name,item in source_inventory.items():
        if _sha(directory/'plan_evidence'/name)!=item['sha256']:raise ValueError('Copied directional point evidence differs')
    _npz(directory/'logits.npz',logits=logits.copy())
    _write(directory/'observations.json',observations);_write(directory/'policy.json',policy)
    report=dict(schema_version=1,work_package='LOCAL-GRADIENT-REFINEMENT-001',study_scope='exploratory_after_V1_scale_failure',
        prior_V1_failure_preserved=True,V1_policy_promoted=False,created_at=datetime.now(timezone.utc).isoformat(),
        target_index=TARGET_INDEX,target_class=TARGET_CLASS,classes=CLASSES,plan_manifest_sha256=expected_plan_manifest_sha256,
        policy_sha256=_sha(directory/'policy.json'),logits_sha256=_sha(directory/'logits.npz'),observations_sha256=_sha(directory/'observations.json'),
        numerical_results=numerical,model_calls=0,actual_parent_or_execution_source_authenticated=False)
    _write(directory/'report.json',report)
    files=[p for p in directory.rglob('*') if p.is_file()]
    _write(directory/'manifest.json',dict(schema_version=1,files={p.relative_to(directory).as_posix():dict(bytes=p.stat().st_size,sha256=_sha(p)) for p in sorted(files)}))
    return report

def verify_directional_gradient_quality(directory):
    """Recompute saved arithmetic, with no model, parent reload or new point generation run."""
    directory=Path(directory);manifest=_read(directory/'manifest.json');report=_read(directory/'report.json')
    expected={'logits.npz','observations.json','policy.json','report.json'}|{'plan_evidence/'+name for name in PLAN_FILES+('manifest.json',)}
    if set(manifest.get('files',{}))!=expected:raise ValueError('Directional assessment manifest is incomplete or has extra files')
    for name,item in manifest['files'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe directional evidence path')
        path=directory/relative
        if path.is_symlink() or path.stat().st_size!=item['bytes'] or _sha(path)!=item['sha256']:raise ValueError('Directional assessment evidence changed')
    saved=verify_directional_gradient_plan(directory/'plan_evidence',expected_manifest_sha256=report['plan_manifest_sha256'])
    logits=_load_npz(directory/'logits.npz',('logits',))['logits'];observations=_read(directory/'observations.json');policy=_read(directory/'policy.json')
    computed=_assess(saved,logits,observations,policy)
    if (report.get('schema_version')!=1 or report.get('work_package')!='LOCAL-GRADIENT-REFINEMENT-001'
            or report.get('study_scope')!='exploratory_after_V1_scale_failure' or report.get('prior_V1_failure_preserved') is not True
            or report.get('V1_policy_promoted') is not False or report.get('target_index')!=TARGET_INDEX or report.get('target_class')!=TARGET_CLASS
            or report.get('classes')!=CLASSES or report.get('numerical_results')!=computed
            or report.get('policy_sha256')!=_sha(directory/'policy.json') or report.get('logits_sha256')!=_sha(directory/'logits.npz')
            or report.get('observations_sha256')!=_sha(directory/'observations.json') or report.get('model_calls')!=0
            or report.get('actual_parent_or_execution_source_authenticated') is not False):
        raise ValueError('Saved numerical directional result differs from independent arithmetic')
    return report
