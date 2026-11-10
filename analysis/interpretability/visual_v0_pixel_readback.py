"""Pure-stdlib byte/arithmetic readback for unverified V0 pixel probes.

Saved GxI products can be checked without establishing that the saved gradient
is a model derivative. Parent, numerical-quality, ranking and AV flags stay false.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct

from .visual_v0_pixel_contract import canonical_json,validate_pixel_descriptor,MAX_TENSOR_BYTES

MAX_JSON_BYTES=128*1024
TENSOR_KEYS={f'tensors/tensor_{i:04d}.bin' for i in range(10)}
EXPECTED_MEMBERS=TENSOR_KEYS|{'probe.json'}
SOFTMAX_ABSOLUTE_TOLERANCE=1e-6

def _require(value,message):
    if not value:raise ValueError(message)
def _hex(value):return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _pairs(items):
    out={}
    for key,value in items:
        _require(key not in out,'Duplicate JSON keys refused');out[key]=value
    return out
def _json(raw):
    def constant(_value):raise ValueError('Nonfinite JSON refused')
    return json.loads(raw,object_pairs_hook=_pairs,parse_constant=constant)
def _regular(path,limit):
    _require(path.is_file() and not path.is_symlink(),'Regular nonlinked probe member required')
    before=path.stat();_require(0<before.st_size<=limit,'Probe member exceeds finite bound')
    raw=path.read_bytes();after=path.stat()
    _require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns) and len(raw)==before.st_size,
        'Probe member changed while reading')
    return raw,(after.st_size,after.st_mtime_ns)
def _inventory(directory):
    _require(directory.is_dir() and not directory.is_symlink(),'Regular probe directory required')
    root=directory.resolve();top=list(itertools.islice(root.iterdir(),4))
    _require(len(top)==3 and {p.name for p in top}=={'probe.json','manifest.json','tensors'}
        and all(not p.is_symlink() for p in top),'Closed probe top-level entries differ')
    tensor_directory=root/'tensors';_require(tensor_directory.is_dir(),'Regular tensors directory required')
    members=list(itertools.islice(tensor_directory.iterdir(),11))
    _require(len(members)==10 and {'tensors/'+p.name for p in members}==TENSOR_KEYS
        and all(p.is_file() and not p.is_symlink() for p in members),'Exactly10 regular raw tensors required')
    _require(all(p.resolve().is_relative_to(root) for p in top+members),'Probe member escaped its root')
    return root
def _manifest(raw):
    body=_json(raw);_require(type(body) is dict and set(body)=={'schema_version','files'}
        and type(body['schema_version']) is int and body['schema_version']==1,'Exact pixel manifest schema1 required')
    files=body['files'];_require(type(files) is dict and set(files)==EXPECTED_MEMBERS,'Pixel manifest closed inventory differs')
    for name,item in files.items():
        _require(type(item) is dict and set(item)=={'bytes','sha256'} and type(item['bytes']) is int
            and 0<item['bytes']<=(MAX_JSON_BYTES if name=='probe.json' else MAX_TENSOR_BYTES) and _hex(item['sha256']),
            'Exact bounded pixel member bytes and SHA required')
    _require(sum(files[k]['bytes'] for k in TENSOR_KEYS)<=MAX_TENSOR_BYTES,'Combined tensor budget exceeds32MiB')
    return files
def _floats(raw):return (item[0] for item in struct.iter_unpack('<f',raw))
def _f32(value):
    try:return struct.unpack('<f',struct.pack('<f',value))[0]
    except (OverflowError,struct.error) as error:raise ValueError('FP32 GxI multiplication overflow') from error

def verify_visual_v0_pixel_probe(directory,*,expected_manifest_sha256):
    _require(_hex(expected_manifest_sha256),'External lowercase pixel manifest SHA required')
    root=_inventory(Path(directory));manifest_raw,manifest_stat=_regular(root/'manifest.json',MAX_JSON_BYTES)
    _require(_sha(manifest_raw)==expected_manifest_sha256,'External pixel manifest SHA differs')
    files=_manifest(manifest_raw);probe_raw,probe_stat=_regular(root/'probe.json',MAX_JSON_BYTES)
    _require(len(probe_raw)==files['probe.json']['bytes'] and _sha(probe_raw)==files['probe.json']['sha256'],
        'Pixel descriptor differs from manifest')
    probe=_json(probe_raw);validate_pixel_descriptor(probe)
    _require(probe_raw==canonical_json(probe)+b'\n','Canonical pixel probe JSON with one newline required')
    records=probe['records'];_require({r['key'] for r in records}==TENSOR_KEYS,'Pixel record keys differ')
    retained={};stats={'manifest.json':manifest_stat,'probe.json':probe_stat}
    for record in records:
        key=record['key'];item=files[key]
        _require(record['bytes']==item['bytes'] and record['sha256']==item['sha256'],'Record and manifest bytes/SHA differ')
        raw,observed=_regular(root/key,MAX_TENSOR_BYTES);stats[key]=observed
        _require(len(raw)==record['bytes'] and _sha(raw)==record['sha256'],'Saved pixel tensor bytes/SHA differ')
        if record['dtype']=='torch.float32':_require(all(math.isfinite(v) for v in _floats(raw)),'Nonfinite saved FP32 tensor')
        elif record['dtype']=='torch.bool':_require(all(v in (0,1) for v in raw),'Boolean pixel mask bytes must be0 or1')
        retained[record['name']]=raw
    context=probe['context'];mask=context['frame_mask'][0];times=context['frame_times_s'][0]
    _require(retained['input/frame_mask']==bytes(int(v) for v in mask),'Saved mask differs from pixel context')
    _require(list(_floats(retained['input/frame_times_s']))==times,'Saved exact FP32 frame times differ from context')
    label=struct.unpack('<q',retained['input/labels'])[0]
    _require(label==context['target_index'] and 0<=label<4,'Fixed target differs from saved input label')
    _require(retained['reference/logits']==retained['differentiable/logits']
        and retained['reference/probabilities']==retained['differentiable/probabilities'],
        'Ordinary and differentiable logits/probabilities must agree byte-for-byte')
    logits=list(_floats(retained['reference/logits']));probabilities=list(_floats(retained['reference/probabilities']))
    largest=max(logits);exponents=[math.exp(v-largest) for v in logits];total=sum(exponents)
    expected=[v/total for v in exponents];errors=[abs(a-b) for a,b in zip(probabilities,expected)]
    _require(all(0<=p<=1 for p in probabilities) and abs(sum(probabilities)-1)<=SOFTMAX_ABSOLUTE_TOLERANCE
        and max(errors)<=SOFTMAX_ABSOLUTE_TOLERANCE,'Stable four-class softmax serialization consistency failed')
    prediction=max(range(4),key=lambda i:logits[i])
    _require(max(range(4),key=lambda i:probabilities[i])==prediction,'Saved logit/probability argmax differs')
    per_frame=3*224*224;checked=0;invalid=0
    frames=retained['input/frames'];gradient=retained['gradient/frames'];gxi=retained['attribution/signed_gradient_times_input']
    for i,(x,g,a) in enumerate(zip(_floats(frames),_floats(gradient),_floats(gxi))):
        wanted=_f32(x*g)
        _require(math.isfinite(wanted) and a==wanted,'Saved signed GxI differs from rounded FP32 input times gradient')
        if not mask[i//per_frame]:
            _require(g==0. and a==0.,'Invalid-frame gradient and GxI must be numerical zero');invalid+=1
        checked+=1
    _require(checked==len(mask)*per_frame,'Pixel arithmetic element count differs')
    _require(_inventory(root)==root,'Probe inventory changed during readback')
    for key,observed in stats.items():
        path=root/key
        _require(path.is_file() and not path.is_symlink() and (path.stat().st_size,path.stat().st_mtime_ns)==observed,
            'Probe member changed after being consumed')
    _require((root/'manifest.json').read_bytes()==manifest_raw and (root/'probe.json').read_bytes()==probe_raw,
        'Pixel metadata changed during readback')
    return dict(schema_version=1,work_package='VISUAL-V0-PIXEL-READBACK-001',
        status='verified_saved_pixel_probe_bytes_and_GxI_arithmetic_unverified_parent',directory=str(root),
        expected_manifest_sha256=expected_manifest_sha256,probe_sha256=_sha(probe_raw),tensor_count=10,
        total_tensor_bytes=probe['total_tensor_bytes'],sample_id=context['sample_id'],partition=context['partition'],origin=context['origin'],
        fixed_target_index=label,fixed_target_class=context['target_class'],planned_classes=probe['classes'],
        gradient_target_quantity=probe['scope']['gradient_target_quantity'],
        attribution_method=probe['scope']['attribution_method'],baseline=probe['scope']['baseline'],
        saved_bytes_integrity_verified=True,saved_ordinary_differentiable_exact=True,
        saved_GxI_FP32_numeric_product_verified=True,signed_zero_variants_are_numerically_equivalent=True,
        checked_pixel_elements=checked,invalid_zero_pixel_elements=invalid,
        softmax_max_absolute_error=max(errors),softmax_serialization_absolute_tolerance=SOFTMAX_ABSOLUTE_TOLERANCE,
        softmax_tolerance_is_not_gradient_numeric_quality_policy=True,logits=logits,probabilities=probabilities,prediction_index=prediction,
        recorded_model_forward_calls=probe['model_forward_calls'],recorded_input_backward_calls=probe['input_backward_calls'],
        model_execution_independently_authenticated=False,capture_source_sha256=probe['source_sha256'],
        capture_source_file_or_process_image_independently_authenticated=False,
        trained_parent_bound=False,actual_parent_class_order_authenticated=False,source_media_bound=False,
        execution_authorized=False,gradient_is_model_derivative_verified=False,gradient_numerical_quality_verified=False,
        ranking_or_IG_qualified=False,faithfulness_verified=False,ROI_identity_verified=False,physical_or_global_AV_verified=False,
        reader_imported_model_torch_or_numpy=False,model_or_raw_media_or_checkpoint_read=False,
        reader_source_sha256=_sha(Path(__file__).read_bytes()),probe=probe)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',required=True);parser.add_argument('--expected-manifest-sha256',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args(argv);output=Path(args.output)
    _require(not output.exists() and not output.resolve().is_relative_to(Path(args.directory).resolve()),'New readback output outside probe directory required')
    report=verify_visual_v0_pixel_probe(args.directory,expected_manifest_sha256=args.expected_manifest_sha256)
    with output.open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=report['status'],output=str(output.resolve()),tensor_count=10,trained_parent_bound=False,execution_authorized=False)))

if __name__=='__main__':main()
