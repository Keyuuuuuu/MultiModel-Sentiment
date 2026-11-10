"""Independent stdlib readback of saved synthetic visual directional checks.

It reproduces FP32 input arithmetic and FP64 contractions from saved bytes.
It never authenticates a trained parent, the reported model calls or gradient
derivative, a physical media edit, whole-gradient quality, ranking or IG.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path,PurePosixPath
import struct

from .visual_v0_pixel_readback import verify_visual_v0_pixel_probe
from .visual_v0_pixel_contract import STATE_GUARD_FIELDS
from .visual_v0_directional_protocol import (
    canonical_json,load_visual_directional_policy,patch_rademacher_signs,
    normalized_channel_quantum,assess_visual_directional_points,SEEDS,H_VALUES,
)

MAX_JSON_BYTES=128*1024
MAX_MEMBER_BYTES=32*1024*1024
MAX_TOTAL_BYTES=256*1024*1024
DOUBLE_REDUCTION_TOLERANCE=2.**-40
SIDE=224
PATCH=16
GRID=14
CHANNEL_PIXELS=SIDE*SIDE
FRAME_PIXELS=3*CHANNEL_PIXELS
WORK_PACKAGE='VISUAL-V0-DIRECTIONAL-ENGINEERING-001'
PROBE_MEMBERS={'gradient_probe/probe.json','gradient_probe/manifest.json'}|{
    f'gradient_probe/tensors/tensor_{i:04d}.bin' for i in range(10)}
POINT_MEMBERS={f'points/point_{i:04d}.bin' for i in range(12)}
META_MEMBERS={'method_policy.json','directional_report.json','worker_metadata.json'}
EXPECTED_MEMBERS=PROBE_MEMBERS|POINT_MEMBERS|META_MEMBERS
REPORT_FIELDS={'schema_version','work_package','origin','sample_id','target_index','target_class',
    'policy_sha256','gradient_probe_manifest_sha256','points','rows','assessment',
    'source_sha256','model_forward_calls','input_backward_calls','scope'}
POINT_FIELDS={'direction_index','direction_seed','h','sign','key','shape','bytes','sha256'}
WORKER_FIELDS={'schema_version','fixture_id','worker_pid','parent_pid','request_sha256',
    'actual_backbone_call_counter','torch_version','python_version','device','torch_num_threads',
    'state_guards','point_logits','source_checks_after','trained_parent_bound','execution_authorized'}
REQUIRED_SOURCES={
    'analysis/interpretability/visual_v0_directional_worker.py',
    'analysis/interpretability/visual_v0_directional_protocol.py',
    'analysis/interpretability/visual_v0_pixel_probe.py',
    'tests/visual_v0_pixel_fixture.py','src/avemotion/models.py',
    'configs/interpretability_visual_v0_directional_v1.json'}


def directional_readback_scope():
    return dict(synthetic_directional_engineering_only=True,
        perturbation_domain='continuous_normalized_FP32_model_input_not_physical_RGB_media_edit',
        real_parent_bound=False,actual_gradient_source_authenticated=False,
        real_visual_numeric_admission=False,
        full_gradient_IG_ranking_faithfulness_ROI_AV_certificate=False,
        execution_authorized=False,model_execution_authenticated=False,
        original_media_edit_performed=False)


def _require(value,message):
    if not value:raise ValueError(message)

def _hex(value):return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _finite(value):return type(value) in (int,float) and math.isfinite(value)

def _pairs(items):
    out={}
    for key,value in items:
        _require(key not in out,'Duplicate directional JSON keys refused');out[key]=value
    return out

def _json(raw):
    def constant(_value):raise ValueError('Nonfinite directional JSON refused')
    return json.loads(raw,object_pairs_hook=_pairs,parse_constant=constant)

def _regular(path,limit):
    _require(path.is_file() and not path.is_symlink(),'Regular nonlinked directional member required')
    before=path.stat();_require(0<before.st_size<=limit,'Directional member exceeds finite bound')
    raw=path.read_bytes();after=path.stat()
    _require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns) and len(raw)==before.st_size,
        'Directional member changed while reading')
    return raw,(after.st_size,after.st_mtime_ns)

def _tree(directory):
    _require(directory.is_dir() and not directory.is_symlink(),'Regular directional directory required')
    root=directory.resolve()
    top=list(itertools.islice(root.iterdir(),7))
    _require(len(top)==6 and {p.name for p in top}=={'gradient_probe','points','method_policy.json',
        'directional_report.json','worker_metadata.json','manifest.json'} and all(not p.is_symlink() for p in top),
        'Closed directional top-level entries differ')
    point_dir=root/'points';_require(point_dir.is_dir(),'Regular directional points directory required')
    points=list(itertools.islice(point_dir.iterdir(),13))
    _require(len(points)==12 and {'points/'+p.name for p in points}==POINT_MEMBERS
        and all(p.is_file() and not p.is_symlink() for p in points),'Exactly12 regular directional points required')
    gradient=root/'gradient_probe';_require(gradient.is_dir(),'Regular nested gradient probe directory required')
    nested=list(itertools.islice(gradient.iterdir(),4))
    _require(len(nested)==3 and {p.name for p in nested}=={'probe.json','manifest.json','tensors'}
        and all(not p.is_symlink() for p in nested),'Closed nested gradient probe entries differ')
    tensor_dir=gradient/'tensors';_require(tensor_dir.is_dir(),'Regular nested gradient tensors directory required')
    tensors=list(itertools.islice(tensor_dir.iterdir(),11))
    _require(len(tensors)==10 and {'gradient_probe/tensors/'+p.name for p in tensors}
        =={f'gradient_probe/tensors/tensor_{i:04d}.bin' for i in range(10)},'Exactly10 nested gradient raw members required')
    all_paths=top+points+nested+tensors
    _require(all(not p.is_symlink() and p.resolve().is_relative_to(root) for p in all_paths),'Directional member escaped root or is linked')
    observed={p.relative_to(root).as_posix() for p in all_paths if p.is_file()}
    _require(observed==EXPECTED_MEMBERS|{'manifest.json'},'Closed directional inventory differs')
    return root

def _manifest(raw):
    manifest=_json(raw)
    _require(type(manifest) is dict and set(manifest)=={'schema_version','files'}
        and type(manifest['schema_version']) is int and manifest['schema_version']==1,'Exact directional manifest schema1 required')
    files=manifest['files'];_require(type(files) is dict and set(files)==EXPECTED_MEMBERS,'Directional manifest exact27 members required')
    for name,item in files.items():
        _require(type(item) is dict and set(item)=={'bytes','sha256'} and type(item['bytes']) is int
            and 0<item['bytes']<=(MAX_JSON_BYTES if name.endswith('.json') else MAX_MEMBER_BYTES)
            and _hex(item['sha256']),'Exact bounded directional member bytes/SHA required')
    _require(sum(item['bytes'] for item in files.values())<=MAX_TOTAL_BYTES,'Directional total exceeds256MiB')
    return files

def _f32(value):
    try:rounded=struct.unpack('<f',struct.pack('<f',value))[0]
    except (OverflowError,struct.error) as error:raise ValueError('Nonrepresentable FP32 directional arithmetic') from error
    _require(math.isfinite(rounded),'Nonfinite rounded directional FP32 value')
    return rounded

def _fp32(value):
    _require(_finite(value) and _f32(value)==value,'Exact decoded finite FP32 scalar required')
    return value

def _close(declared,recomputed):
    return _finite(declared) and abs(declared-recomputed)<=DOUBLE_REDUCTION_TOLERANCE*max(1.,abs(recomputed))

def recompute_visual_point_pair(frames,gradient,plus,minus,*,frame_mask,direction_seed,h):
    """Reproduce one declared pair from raw bytes, with bounded chunk sums.

    Nominal means the actual rounded FP32 direction. Invalid frames retain all
    original four-byte patterns, including negative zero, without x+0.
    """
    _require(type(frame_mask) is list and 1<=len(frame_mask)<=16 and all(type(v) is bool for v in frame_mask)
        and any(frame_mask),'One to16 frame mask entries required')
    _require(direction_seed in SEEDS and type(direction_seed) is int and h in H_VALUES and _finite(h),'Locked direction/LSB step required')
    count=len(frame_mask)*FRAME_PIXELS;size=count*4
    _require(all(type(v) is bytes and len(v)==size for v in (frames,gradient,plus,minus)),'Exact finite raw point pair shape bytes required')
    signs=patch_rademacher_signs(direction_seed,len(frame_mask))
    quantum=tuple(_f32(v) for v in normalized_channel_quantum())
    products=[];squared_errors=[];product_chunks=[];error_chunks=[];invalid=0
    for index,(x,g,p,m) in enumerate(zip((v[0] for v in struct.iter_unpack('<f',frames)),
        (v[0] for v in struct.iter_unpack('<f',gradient)),(v[0] for v in struct.iter_unpack('<f',plus)),
        (v[0] for v in struct.iter_unpack('<f',minus)))):
        _require(all(math.isfinite(v) for v in (x,g,p,m)),'Nonfinite directional raw FP32 element')
        t,within=divmod(index,FRAME_PIXELS)
        if not frame_mask[t]:
            offset=index*4
            _require(plus[offset:offset+4]==frames[offset:offset+4]
                and minus[offset:offset+4]==frames[offset:offset+4],'Invalid-frame point bytes must exactly preserve original input')
            _require(g==0.,'Invalid-frame saved gradient must be zero');invalid+=1
            continue
        channel,pixel=divmod(within,CHANNEL_PIXELS);row,column=divmod(pixel,SIDE)
        patch_index=((t*3+channel)*GRID+row//PATCH)*GRID+column//PATCH
        d=quantum[channel] if signs[patch_index] else -quantum[channel]
        offset=_f32(h*d)
        wanted_p=_f32(x+offset);wanted_m=_f32(x-offset)
        _require(struct.pack('<f',p)==struct.pack('<f',wanted_p)
            and struct.pack('<f',m)==struct.pack('<f',wanted_m),'Point bytes differ from independent patch-coherent FP32 construction')
        effective=(p-m)/(2*h)
        products.append(g*effective);squared_errors.append((effective-d)**2)
        if len(products)==1024:
            product_chunks.append(math.fsum(products));error_chunks.append(math.fsum(squared_errors));products.clear();squared_errors.clear()
    if products:product_chunks.append(math.fsum(products));error_chunks.append(math.fsum(squared_errors))
    nominal_squared=sum(frame_mask)*CHANNEL_PIXELS*math.fsum(q*q for q in quantum)
    return dict(gradient_dot_effective_direction=math.fsum(product_chunks),
        nominal_direction_l2=math.sqrt(nominal_squared),effective_direction_error_l2=math.sqrt(math.fsum(error_chunks)),
        checked_pixel_count=count,invalid_original_byte_pixels=invalid)

def _source_map(value):
    _require(type(value) is dict and REQUIRED_SOURCES<=set(value) and len(value)<=48,'Finite source pin mapping with mandatory visual sources required')
    for name,pin in value.items():
        rel=PurePosixPath(name)
        _require(type(name) is str and not rel.is_absolute() and '..' not in rel.parts and ':' not in name
            and '\\' not in name and name.startswith(('analysis/interpretability/','tests/','src/avemotion/','configs/interpretability_'))
            and rel.suffix in ('.py','.json') and _hex(pin),'Safe relative declared source pins required')

def _worker_metadata(body,probe):
    _require(type(body) is dict and set(body)==WORKER_FIELDS,'Exact directional worker metadata required')
    _require(type(body['schema_version']) is int and body['schema_version']==1
        and body['fixture_id']=='visual_v0_arithmetic_v1' and body['device']=='cpu'
        and type(body['torch_num_threads']) is int and body['torch_num_threads']==1
        and type(body['actual_backbone_call_counter']) is int and body['actual_backbone_call_counter']==14,
        'Fixed synthetic CPU1/14-forward worker declaration required')
    _require(type(body['worker_pid']) is int and body['worker_pid']>0
        and type(body['parent_pid']) is int and body['parent_pid']>0 and _hex(body['request_sha256']),
        'Bounded worker/parent/request identities required')
    _require(all(type(body[k]) is str and 0<len(body[k])<=512 for k in ('torch_version','python_version')),
        'Bounded environment declarations required')
    _require(body['source_checks_after'] is True and body['trained_parent_bound'] is False
        and body['execution_authorized'] is False,'Source-check declaration may not promote parent or execution authority')
    guards=body['state_guards']
    _require(type(guards) is dict and set(guards)==STATE_GUARD_FIELDS
        and canonical_json(guards)==canonical_json(probe['state_guards']),
        'Whole-worker model state/grad/flag declarations differ from unchanged pixel probe')
    logits=body['point_logits']
    _require(type(logits) is list and len(logits)==12 and all(type(row) is list and len(row)==4 for row in logits),
        'Exactly12 point four-class logit declarations required')
    for row in logits:
        for value in row:_fp32(value)

def verify_visual_v0_directional(directory,*,expected_manifest_sha256):
    _require(_hex(expected_manifest_sha256),'External lowercase directional manifest SHA required')
    root=_tree(Path(directory));manifest_raw,manifest_stat=_regular(root/'manifest.json',MAX_JSON_BYTES)
    _require(_sha(manifest_raw)==expected_manifest_sha256,'External directional manifest SHA differs')
    files=_manifest(manifest_raw);stats={name:(root/name).stat() for name in EXPECTED_MEMBERS}
    metadata={};raw_metadata={}
    for name in META_MEMBERS:
        raw,observed=_regular(root/name,MAX_JSON_BYTES)
        _require(len(raw)==files[name]['bytes'] and _sha(raw)==files[name]['sha256'],'Directional metadata bytes/SHA differ')
        metadata[name]=_json(raw);raw_metadata[name]=raw
    report=metadata['directional_report.json']
    _require(type(report) is dict and set(report)==REPORT_FIELDS,'Exact directional report fields required')
    _require(type(report['schema_version']) is int and report['schema_version']==1
        and report['work_package']==WORK_PACKAGE and report['origin']=='synthetic_fixture',
        'Only synthetic directional engineering report accepted')
    _require(_hex(report['policy_sha256']) and report['policy_sha256']==_sha(raw_metadata['method_policy.json']),
        'Directional policy external pin differs')
    policy=load_visual_directional_policy(root/'method_policy.json',expected_sha256=report['policy_sha256'])
    _require(canonical_json(report['scope'])==canonical_json(directional_readback_scope()),'Directional scope cannot grant real quality/parent/AV authority')
    _source_map(report['source_sha256'])
    _require(report['source_sha256']['configs/interpretability_visual_v0_directional_v1.json']==report['policy_sha256'],
        'Source policy pin differs')
    _require(type(report['model_forward_calls']) is int and report['model_forward_calls']==14
        and type(report['input_backward_calls']) is int and report['input_backward_calls']==1,
        'Fixed14-score/one-backward declarations required')
    nested_manifest_raw,nested_stat=_regular(root/'gradient_probe/manifest.json',MAX_JSON_BYTES)
    _require(_hex(report['gradient_probe_manifest_sha256']) and _sha(nested_manifest_raw)==report['gradient_probe_manifest_sha256']
        and len(nested_manifest_raw)==files['gradient_probe/manifest.json']['bytes']
        and _sha(nested_manifest_raw)==files['gradient_probe/manifest.json']['sha256'],'Nested pixel manifest differs')
    nested_manifest=_json(nested_manifest_raw)
    _require(type(nested_manifest) is dict and set(nested_manifest)=={'schema_version','files'}
        and type(nested_manifest['schema_version']) is int and nested_manifest['schema_version']==1
        and type(nested_manifest['files']) is dict,'Exact nested pixel manifest structure required')
    for name,item in nested_manifest['files'].items():
        _require(files.get('gradient_probe/'+name)==item,'Outer/nested pixel inventories differ')
    pixel=verify_visual_v0_pixel_probe(root/'gradient_probe',expected_manifest_sha256=report['gradient_probe_manifest_sha256'])
    probe=pixel['probe'];context=probe['context'];records={r['name']:r for r in probe['records']}
    _require(report['sample_id']==context['sample_id'] and type(report['target_index']) is int
        and report['target_index']==context['target_index']==3 and report['target_class']==context['target_class']=='sad'
        and context['origin']=='synthetic_fixture' and context['partition']=='train',
        'Directional identity/fixed initial target differs from nested probe')
    _require(report['source_sha256']['analysis/interpretability/visual_v0_pixel_probe.py']==probe['source_sha256'],
        'Nested pixel producer source pin differs')
    worker=metadata['worker_metadata.json'];_worker_metadata(worker,probe)
    raw_frames={}
    for name in ('input/frames','gradient/frames'):
        record=records[name];raw,_observed=_regular(root/'gradient_probe'/record['key'],MAX_MEMBER_BYTES)
        _require(len(raw)==record['bytes'] and _sha(raw)==record['sha256'],'Directional input/gradient bytes changed')
        raw_frames[name]=raw
    points=report['points'];_require(type(points) is list and len(points)==12,'Exactly12 directional points required')
    expected_order=[(d,h,sign) for d in range(2) for h in H_VALUES for sign in ('plus','minus')]
    wanted_shape=records['input/frames']['shape'];wanted_bytes=records['input/frames']['bytes']
    for index,(point,(direction,h,sign)) in enumerate(zip(points,expected_order)):
        key=f'points/point_{index:04d}.bin'
        _require(type(point) is dict and set(point)==POINT_FIELDS and type(point['direction_index']) is int
            and point['direction_index']==direction and type(point['direction_seed']) is int and point['direction_seed']==SEEDS[direction]
            and _finite(point['h']) and point['h']==h and point['sign']==sign and point['key']==key
            and type(point['shape']) is list and all(type(n) is int for n in point['shape'])
            and point['shape']==wanted_shape and type(point['bytes']) is int and point['bytes']==wanted_bytes
            and _hex(point['sha256']),'Directional point canonical identity/shape differs')
        _require(files[key]==dict(bytes=point['bytes'],sha256=point['sha256']),'Directional point record and manifest differ')
    # Read and retain only the current pair, not all twelve input byte strings.
    rows=report['rows'];declared=assess_visual_directional_points(rows,policy)
    _require(canonical_json(declared)==canonical_json(report['assessment']),'Saved directional assessment differs from supplied scalar arithmetic')
    recomputed=[];max_metric_error=0.;checked=invalid=0
    for index,row in enumerate(rows):
        direction,h=row['direction_index'],row['h'];first=index*2;plus_record=points[first];minus_record=points[first+1]
        _require(row['input_plus_sha256']==plus_record['sha256'] and row['input_minus_sha256']==minus_record['sha256'],
            'Directional row point pins differ')
        _require(row['score_plus']==worker['point_logits'][first][report['target_index']]
            and row['score_minus']==worker['point_logits'][first+1][report['target_index']],
            'Directional scalar fixed-target scores differ from point logits')
        pair=[]
        for point in (plus_record,minus_record):
            raw,_observed=_regular(root/point['key'],MAX_MEMBER_BYTES)
            _require(len(raw)==point['bytes'] and _sha(raw)==point['sha256'],'Directional point raw bytes/SHA differ')
            pair.append(raw)
        numbers=recompute_visual_point_pair(raw_frames['input/frames'],raw_frames['gradient/frames'],pair[0],pair[1],
            frame_mask=context['frame_mask'][0],direction_seed=SEEDS[direction],h=h)
        updated=dict(row)
        for name in ('gradient_dot_effective_direction','nominal_direction_l2','effective_direction_error_l2'):
            _require(_close(row[name],numbers[name]),'Saved directional FP64 contraction/norm differs from independent byte recomputation')
            max_metric_error=max(max_metric_error,abs(row[name]-numbers[name]));updated[name]=numbers[name]
        checked+=numbers['checked_pixel_count'];invalid+=numbers['invalid_original_byte_pixels'];recomputed.append(updated)
    from_bytes=assess_visual_directional_points(recomputed,policy)
    _require(from_bytes['finite_declared_checks_passed']==declared['finite_declared_checks_passed']
        and [r['status'] for r in from_bytes['points']]==[r['status'] for r in declared['points']]
        and [d['residual_step_stability_passed'] for d in from_bytes['directions']]==[d['residual_step_stability_passed'] for d in declared['directions']],
        'FP64 recomputed metrics cross a directional decision boundary')
    _require(_tree(root)==root,'Directional inventory changed during readback')
    for name,before in stats.items():
        p=root/name;after=p.stat()
        _require(p.is_file() and not p.is_symlink() and (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),
            'Directional member changed after consumption')
    _require((root/'manifest.json').read_bytes()==manifest_raw and all((root/name).read_bytes()==raw for name,raw in raw_metadata.items()),
        'Directional metadata changed during readback')
    return dict(schema_version=1,work_package='VISUAL-V0-DIRECTIONAL-READBACK-001',
        status='verified_saved_patch_directions_and_scalar_checks_unverified_parent',directory=str(root),
        expected_manifest_sha256=expected_manifest_sha256,policy_sha256=report['policy_sha256'],
        sample_id=report['sample_id'],fixed_target_index=3,fixed_target_class='sad',origin='synthetic_fixture',
        nested_pixel_probe_readback=pixel,saved_point_bytes_and_FP32_generation_verified=True,
        invalid_frame_original_bytes_preserved=True,FP64_effective_gradient_contraction_and_norms_verified=True,
        metric_reduction_absolute_scaled_tolerance=DOUBLE_REDUCTION_TOLERANCE,
        reduction_tolerance_is_not_FD_quality_threshold=True,maximum_declared_recomputed_metric_error=max_metric_error,
        checked_pixel_elements_across_pairs=checked,invalid_byte_preserved_elements_across_pairs=invalid,
        finite_declared_checks_passed=from_bytes['finite_declared_checks_passed'],assessment_from_recomputed_rows=from_bytes,
        recorded_model_forward_calls=14,recorded_input_backward_calls=1,
        model_execution_authenticated=False,trained_parent_bound=False,actual_gradient_source_authenticated=False,
        real_visual_numeric_admission=False,full_gradient_IG_ranking_faithfulness_ROI_AV_certificate=False,
        execution_authorized=False,reader_imported_Torch_NumPy_or_model=False,
        original_media_or_checkpoint_read=False,reader_source_sha256=_sha(Path(__file__).read_bytes()))

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',required=True);parser.add_argument('--expected-manifest-sha256',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args(argv);output=Path(args.output)
    _require(not output.exists() and not output.resolve().is_relative_to(Path(args.directory).resolve()),'New readback output outside immutable directional case required')
    result=verify_visual_v0_directional(args.directory,expected_manifest_sha256=args.expected_manifest_sha256)
    with output.open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=result['status'],finite_declared_checks_passed=result['finite_declared_checks_passed'],
        trained_parent_bound=False,execution_authorized=False)))

if __name__=='__main__':main()
