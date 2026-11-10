"""Postfailure FP64 formula diagnosis of one saved synthetic directional case.

No model, Torch, NumPy, original media or old scientific reader is imported.
This exploratory decomposition leaves the frozen failed check unchanged. The
FP64 formula is the declared smooth arithmetic fixture, not a real CLIP model
or a proof about individual FP32 kernels or the derivative of rounded execution.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path,PurePosixPath
import struct
import sys

FIXTURE_SOURCE_SHA256='c4a96452e10ae219a30ae094f297f4a1781474f84beb0421296f98dd4bf6b075'
SIDE=224
CHANNEL_PIXELS=SIDE*SIDE
A=(.75,-.5,.25,-.5)
V=(.25,.5,-.25,-.5)
W=((1.,0.,-1.,0.),(0.,-1.,0.,1.),(1.,.5,-1.,-.5),(-.5,1.,.5,-1.))
BIAS=(-.125,.0625,0.,.03125)
EPS=1e-5

def _require(value,message):
    if not value:raise ValueError(message)

def _sha(raw):return hashlib.sha256(raw).hexdigest()

def _hex(value):return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)

def _json(path):
    path=Path(path)
    _require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=128*1024,'Bounded regular diagnostic JSON required')
    return json.loads(path.read_bytes())

def _hash_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            block=stream.read(65536)
            if not block:break
            digest.update(block)
    return digest.hexdigest()

def _round32(value):return struct.unpack('<f',struct.pack('<f',value))[0]

def _ulp32(value):
    bits=struct.unpack('<I',struct.pack('<f',value))[0]
    if value==0:return 2.**-149
    distances=[]
    for b in (bits-1,bits+1):
        if 0<=b<=0xffffffff:
            neighbor=struct.unpack('<f',struct.pack('<I',b))[0]
            if math.isfinite(neighbor):distances.append(abs(neighbor-value))
    return max(distances)

def fixture_formula_from_mean(mean,target_index=3):
    """Independent four-pattern reduction of the repeated768-channel formula."""
    _require(type(mean) in (int,float) and math.isfinite(mean),'Finite declared channel0 mean required')
    _require(type(target_index) is int and 0<=target_index<4,'One fixed fixture class0..3 required')
    z=[a+mean*v for a,v in zip(A,V)]
    zmean=math.fsum(z)/4;u=[value-zmean for value in z]
    vmean=math.fsum(V)/4;vc=[value-vmean for value in V]
    radius=math.sqrt(math.fsum(value*value for value in u)/4+EPS)
    # 768 channels are192 exact repetitions; weights are pattern/1024.
    factor=192/1024
    scores=[factor*math.fsum(w*x for w,x in zip(row,u))/radius+b for row,b in zip(W,BIAS)]
    row=W[target_index]
    wu=math.fsum(w*x for w,x in zip(row,u));wv=math.fsum(w*x for w,x in zip(row,vc))
    uv=math.fsum(x*v for x,v in zip(u,vc))/4
    derivative=factor*(wv/radius-wu*uv/(radius**3))
    return dict(logits=scores,target_logit=scores[target_index],derivative_wrt_valid_frame_mean=derivative,
        valid_frame_mean=float(mean),target_index=target_index)

def _iter_f32(path):
    with Path(path).open('rb') as stream:
        while True:
            block=stream.read(65536)
            if not block:break
            _require(len(block)%4==0,'Aligned FP32 raw bytes required')
            for value, in struct.iter_unpack('<f',block):
                _require(math.isfinite(value),'Finite saved FP32 data required')
                yield value

def _channel0_means(path,mask,side=SIDE):
    """One streaming pass; side override exists only for small parser tests."""
    pixels=side*side;values=_iter_f32(path);means=[]
    for keep in mask:
        for channel in range(3):
            section=itertools.islice(values,pixels)
            if keep and channel==0:
                count=0
                def checked():
                    nonlocal count
                    for value in section:count+=1;yield value
                total=math.fsum(checked());_require(count==pixels,'Input shape/raw length differs')
                means.append(total/pixels)
            else:
                count=sum(1 for _ in section);_require(count==pixels,'Input shape/raw length differs')
    _require(next(values,None) is None,'Unexpected input trailing values')
    return means

def _gradient_stats(path,mask,expected_pixel_derivative,side=SIDE):
    pixels=side*side;max_error=0.;max_nonvalid=0.;valid_values=[];count=0
    for index,value in enumerate(_iter_f32(path)):
        frame=index//(3*pixels);channel=(index//pixels)%3
        _require(frame<len(mask),'Unexpected gradient trailing values')
        relevant=mask[frame] and channel==0
        expected=expected_pixel_derivative if relevant else 0.
        max_error=max(max_error,abs(value-expected))
        if not relevant:max_nonvalid=max(max_nonvalid,abs(value))
        elif len(valid_values)<2:valid_values.append(value)
        count+=1
    _require(count==len(mask)*3*pixels,'Gradient shape/raw length differs')
    return dict(full_gradient_max_absolute_error=max_error,max_other_channel_or_invalid_gradient=max_nonvalid,
        expected_valid_channel0_pixel_derivative=expected_pixel_derivative,
        first_valid_channel0_gradient_samples=valid_values,total_gradient_elements=count)

def _gradient_effective_contraction(gradient_path,plus_path,minus_path,h):
    terms=(g*((p-m)/(2*h)) for g,p,m in zip(_iter_f32(gradient_path),_iter_f32(plus_path),_iter_f32(minus_path),strict=True))
    return math.fsum(terms)

def decompose_pair(*,score_plus,score_minus,formula_plus,formula_minus,h,closed_gradient_effective,saved_gradient_effective):
    """Algebraic residual decomposition, not a numerical pass/fail policy."""
    fd=(score_plus-score_minus)/(2*h)
    formula_fd=(formula_plus-formula_minus)/(2*h)
    error_plus=score_plus-formula_plus;error_minus=score_minus-formula_minus
    implementation_difference_fd=(error_plus-error_minus)/(2*h)
    smooth_function_central_difference_term=formula_fd-closed_gradient_effective
    gradient_difference_term=closed_gradient_effective-saved_gradient_effective
    direct=fd-saved_gradient_effective
    reconstructed=implementation_difference_fd+smooth_function_central_difference_term+gradient_difference_term
    return dict(recorded_FP32_score_FD=fd,FP64_formula_FD=formula_fd,
        recorded_minus_formula_score_plus=error_plus,recorded_minus_formula_score_minus=error_minus,
        FP32_implementation_minus_FP64_formula_FD_contribution=implementation_difference_fd,
        FP64_formula_central_difference_minus_closed_base_gradient=smooth_function_central_difference_term,
        closed_base_gradient_minus_saved_gradient_effective=gradient_difference_term,
        direct_FD_minus_saved_gradient=direct,reconstructed_residual=reconstructed,
        residual_decomposition_absolute_error=abs(direct-reconstructed))

def diagnose_saved_visual_directional(case_directory,*,expected_manifest_sha256,fixture_source_path):
    """Diagnose only the fixed new target3 synthetic case and its retained bytes."""
    case=Path(case_directory)
    _require(case.is_dir() and not case.is_symlink() and _hex(expected_manifest_sha256),'Fixed regular saved case and external pin required')
    case=case.resolve();manifest_raw=(case/'manifest.json').read_bytes()
    _require(_sha(manifest_raw)==expected_manifest_sha256,'Saved case manifest external pin differs')
    manifest=json.loads(manifest_raw);files=manifest['files']
    _require(type(files) is dict and 1<=len(files)<=64,'Finite case inventory required')
    actual={p.relative_to(case).as_posix() for p in case.rglob('*') if p.is_file()}
    _require(actual==set(files)|{'manifest.json'},'Closed case inventory required')
    total=0
    for name,item in files.items():
        relative=PurePosixPath(name);path=case/name
        _require(not relative.is_absolute() and '..' not in relative.parts and ':' not in name
            and '\\' not in name and relative.suffix in ('.bin','.json') and not path.is_symlink()
            and path.resolve().is_relative_to(case),'Safe nonlinked saved case member required')
        _require(path.stat().st_size==item['bytes']<=32*1024*1024 and _hash_file(path)==item['sha256'],'Saved member bytes differ')
        total+=item['bytes']
    _require(total<=256*1024*1024,'Finite total saved case required')
    source=Path(fixture_source_path)
    _require(source.is_file() and not source.is_symlink() and source.stat().st_size<=128*1024
        and _hash_file(source)==FIXTURE_SOURCE_SHA256,'Exact retained arithmetic fixture text required, not imported')
    report=_json(case/'directional_report.json');probe=_json(case/'gradient_probe/probe.json');worker=_json(case/'worker_metadata.json')
    _require(report['origin']=='synthetic_fixture' and report['target_index']==3 and report['target_class']=='sad'
        and report['sample_id']=='synthetic-visual-directional-004','Only the new fixed target3 synthetic case is diagnosed')
    _require(report['source_sha256']['tests/visual_v0_pixel_fixture.py']==FIXTURE_SOURCE_SHA256,'Recorded fixture source differs')
    context=probe['context'];mask=context['frame_mask'][0]
    _require(mask==[True,False,True] and context['target_index']==3 and context['origin']=='synthetic_fixture','Fixed T3 sparse synthetic input required')
    records={r['name']:r for r in probe['records']}
    for key in ['input/frames','gradient/frames']:
        _require(records[key]['shape']==[1,3,3,SIDE,SIDE] and records[key]['dtype']=='torch.float32','Fixed FP32 input/gradient geometry required')
    def raw_record(name):
        row=records[name];path=case/'gradient_probe'/row['key']
        _require(path.resolve().is_relative_to(case) and path.relative_to(case).as_posix() in files
            and files[path.relative_to(case).as_posix()]['sha256']==row['sha256'],'Probe record manifest binding differs')
        return path
    input_path=raw_record('input/frames');gradient_path=raw_record('gradient/frames')
    means=_channel0_means(input_path,mask);base_mean=math.fsum(means)/len(means)
    formula=fixture_formula_from_mean(base_mean,3)
    expected_pixel=formula['derivative_wrt_valid_frame_mean']/(sum(mask)*CHANNEL_PIXELS)
    gradient_summary=_gradient_stats(gradient_path,mask,expected_pixel)
    logits=list(_iter_f32(raw_record('reference/logits')))
    _require(len(logits)==4 and len(report['points'])==12 and len(report['rows'])==6 and len(worker['point_logits'])==12,'Complete retained new scalar observations required')
    point_rows=[]
    for index,point in enumerate(report['points']):
        path=case/point['key'];_require(point['key'] in files and files[point['key']]['sha256']==point['sha256'],'Point manifest binding differs')
        point_means=_channel0_means(path,mask);mean=math.fsum(point_means)/len(point_means)
        closed=fixture_formula_from_mean(mean,3)
        score=worker['point_logits'][index][3]
        _require(math.isfinite(score) and _round32(score)==score,'Recorded score must be finite exact FP32')
        rounded_formula=_round32(closed['target_logit'])
        point_rows.append(dict(index=index,direction_index=point['direction_index'],h=point['h'],sign=point['sign'],
            input_sha256=point['sha256'],valid_channel0_frame_means=point_means,valid_frame_mean=mean,
            recorded_FP32_target_score=score,FP64_formula_target_score=closed['target_logit'],
            recorded_minus_FP64_formula=score-closed['target_logit'],
            once_rounded_FP64_formula_to_FP32=rounded_formula,
            single_final_rounding_delta=rounded_formula-closed['target_logit'],
            recorded_minus_once_rounded_formula=score-rounded_formula,
            recorded_minus_FP64_formula_in_recorded_score_ULPs=(score-closed['target_logit'])/_ulp32(score)))
    pairs=[]
    for i,row in enumerate(report['rows']):
        plus,minus=point_rows[2*i:2*i+2];pmeta,mmeta=report['points'][2*i:2*i+2];h=row['h']
        _require(plus['sign']=='plus' and minus['sign']=='minus' and plus['h']==minus['h']==h
            and row['score_plus']==plus['recorded_FP32_target_score'] and row['score_minus']==minus['recorded_FP32_target_score'],
            'Retained point/row observation binding differs')
        saved_dot=_gradient_effective_contraction(gradient_path,case/pmeta['key'],case/mmeta['key'],h)
        delta_mean=(plus['valid_frame_mean']-minus['valid_frame_mean'])/(2*h)
        closed_dot=formula['derivative_wrt_valid_frame_mean']*delta_mean
        decomposition=decompose_pair(score_plus=row['score_plus'],score_minus=row['score_minus'],
            formula_plus=plus['FP64_formula_target_score'],formula_minus=minus['FP64_formula_target_score'],h=h,
            closed_gradient_effective=closed_dot,saved_gradient_effective=saved_dot)
        pairs.append(dict(direction_index=row['direction_index'],h=h,
            saved_gradient_dot_effective_streamed_FP64=saved_dot,
            saved_vs_original_report_gdot_absolute_difference=abs(saved_dot-row['gradient_dot_effective_direction']),
            closed_base_gradient_dot_effective=closed_dot,effective_valid_mean_direction=delta_mean,**decomposition))
    max_impl=max(abs(p['FP32_implementation_minus_FP64_formula_FD_contribution']) for p in pairs)
    max_trunc=max(abs(p['FP64_formula_central_difference_minus_closed_base_gradient']) for p in pairs)
    max_grad=max(abs(p['closed_base_gradient_minus_saved_gradient_effective']) for p in pairs)
    # The locked assessment is retained as evidence, not recalculated or changed.
    old=report['assessment']
    summary=dict(max_absolute_recorded_minus_FP64_formula_score=max(abs(p['recorded_minus_FP64_formula']) for p in point_rows),
        max_absolute_FP32_vs_formula_FD_contribution=max_impl,
        max_absolute_smooth_formula_central_difference_term=max_trunc,
        max_absolute_saved_vs_closed_gradient_effective_term=max_grad,
        max_absolute_decomposition_identity_error=max(p['residual_decomposition_absolute_error'] for p in pairs),
        max_absolute_saved_gdot_vs_original_report_difference=max(p['saved_vs_original_report_gdot_absolute_difference'] for p in pairs))
    return dict(schema_version=1,work_package='VISUAL-V0-DIRECTIONAL-SAVED-DIAGNOSTIC-001',
        status='postfailure_exploratory_saved_synthetic_formula_decomposition',
        saved_case_manifest_sha256=expected_manifest_sha256,fixture_text_sha256=FIXTURE_SOURCE_SHA256,
        target_index=3,target_quantity='fixed_initial_input_label_logit',valid_channel0_frame_means=means,
        base_FP64_formula=formula,base_recorded_FP32_logits=logits,
        base_logit_max_absolute_error=max(abs(a-b) for a,b in zip(logits,formula['logits'])),
        full_gradient_formula_comparison=gradient_summary,points=point_rows,pairs=pairs,summary=summary,
        original_failed_assessment=dict(status=old['status'],finite_declared_checks_passed=old['finite_declared_checks_passed'],
            unresolved_row_count=old['unresolved_row_count'],representability_failure_count=old['representability_failure_count'],
            gradient_mismatch_row_count=old['gradient_mismatch_row_count'],unstable_direction_count=old['unstable_direction_count']),
        original_failure_or_policy_or_seed_or_steps_modified=False,original_failed_result_remains_failed=True,
        diagnostic_is_not_reclassification_or_real_numeric_admission=True,
        observed_FP32_implementation_minus_FP64_difference_not_assigned_to_specific_kernel=True,
        FP64_formula_is_declared_smooth_fixture_not_derivative_of_discrete_FP32_rounding_function=True,
        new_model_forwards=0,new_input_backwards=0,old_reader_or_test_or_model_rerun=False,
        imported_model_Torch_or_NumPy=False,raw_data_read_is_only_new_saved_synthetic_case=True,
        real_parent_or_CLIP_quality_or_full_gradient_IG_ranking_ROI_AV_certificate=False)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-directory',required=True);parser.add_argument('--expected-manifest-sha256',required=True)
    parser.add_argument('--fixture-source',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args(argv);output=Path(args.output)
    _require(not output.exists() and not output.resolve().is_relative_to(Path(args.case_directory).resolve()),'New diagnostic output outside immutable case required')
    result=diagnose_saved_visual_directional(args.case_directory,expected_manifest_sha256=args.expected_manifest_sha256,
        fixture_source_path=args.fixture_source)
    _require(not any(name in sys.modules for name in ('torch','numpy','transformers','avemotion.models')),'Independent stdlib diagnostic process required')
    result['independent_process_import_inventory_observed']=dict(torch=False,numpy=False,transformers=False,avemotion_models=False)
    with output.open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=result['status'],summary=result['summary'],gradient=result['full_gradient_formula_comparison'],
        original_failed_result_remains_failed=True,new_model_forwards=0,new_input_backwards=0)))

if __name__=='__main__':main()
