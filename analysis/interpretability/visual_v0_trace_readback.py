"""Bounded stdlib readback of saved V0 raw-frame reference traces.

This verifies saved bytes and selected arithmetic identities. It does not
rerun a model or authenticate a trained parent, original RGB/video, class
order, attribution, ROI or physical AV alignment.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct

from .visual_v0_trace_contract import canonical_json,validate_descriptor

MAX_JSON_BYTES=128*1024
MAX_TENSOR_BYTES=32*1024*1024
TENSOR_KEYS={f'tensors/tensor_{i:04d}.bin' for i in range(11)}
EXPECTED_MEMBERS=TENSOR_KEYS|{'trace.json'}
SOFTMAX_ABSOLUTE_TOLERANCE=1e-6

def _require(value,message):
    if not value:raise ValueError(message)

def _hex(value):
    return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)

def _sha(raw):return hashlib.sha256(raw).hexdigest()

def _pairs(items):
    result={}
    for key,value in items:
        _require(key not in result,'Duplicate JSON keys refused')
        result[key]=value
    return result

def _json(raw):
    def constant(_value):raise ValueError('Nonfinite JSON metadata refused')
    return json.loads(raw,object_pairs_hook=_pairs,parse_constant=constant)

def _regular(path,limit):
    _require(path.is_file() and not path.is_symlink(),'Regular nonlinked trace member required')
    before=path.stat();_require(0<before.st_size<=limit,'Trace member exceeds its finite byte bound')
    raw=path.read_bytes();after=path.stat()
    _require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        and len(raw)==before.st_size,'Trace member changed while being read')
    return raw,(after.st_size,after.st_mtime_ns)

def _inventory(directory):
    _require(directory.is_dir() and not directory.is_symlink(),'Regular trace directory required')
    root=directory.resolve()
    top=list(itertools.islice(root.iterdir(),4))
    _require(len(top)==3 and {p.name for p in top}=={'trace.json','manifest.json','tensors'}
        and all(not p.is_symlink() for p in top),'Closed trace directory has unexpected or linked entries')
    tensor_directory=root/'tensors'
    _require(tensor_directory.is_dir(),'Regular tensor directory required')
    tensors=list(itertools.islice(tensor_directory.iterdir(),12))
    _require(len(tensors)==11 and {'tensors/'+p.name for p in tensors}==TENSOR_KEYS
        and all(p.is_file() and not p.is_symlink() for p in tensors),'Exactly11 regular raw tensor members required')
    _require(all(p.resolve().is_relative_to(root) for p in top+tensors),'Trace member escaped the declared directory')
    return root

def _manifest(raw):
    body=_json(raw)
    _require(type(body) is dict and set(body)=={'schema_version','files'}
        and type(body['schema_version']) is int and body['schema_version']==1,
        'Exact visual trace manifest schema1 required')
    files=body['files']
    _require(type(files) is dict and set(files)==EXPECTED_MEMBERS,'Closed trace manifest inventory differs')
    for name,item in files.items():
        bound=MAX_JSON_BYTES if name=='trace.json' else MAX_TENSOR_BYTES
        _require(type(item) is dict and set(item)=={'bytes','sha256'}
            and type(item['bytes']) is int and 0<item['bytes']<=bound and _hex(item['sha256']),
            'Exact bounded trace member length and SHA required')
    _require(sum(files[k]['bytes'] for k in TENSOR_KEYS)<=MAX_TENSOR_BYTES,'Total raw tensor byte budget exceeded')
    return files

def _finite_fp32(raw):
    _require(len(raw)%4==0 and all(math.isfinite(value[0]) for value in struct.iter_unpack('<f',raw)),
        'All saved FP32 values must be finite')

def _small_fp32(raw):return [value[0] for value in struct.iter_unpack('<f',raw)]

def verify_visual_v0_trace(directory,*,expected_manifest_sha256):
    """Verify a closed external-pin snapshot without tensor/model libraries.

    Large pixel and encoder tensors are inspected one at a time and discarded;
    only bounded masks/times/pooled/sequence/four-class outputs are retained.
    """
    _require(_hex(expected_manifest_sha256),'External lowercase manifest SHA256 required')
    root=_inventory(Path(directory))
    manifest_raw,manifest_stat=_regular(root/'manifest.json',MAX_JSON_BYTES)
    _require(_sha(manifest_raw)==expected_manifest_sha256,'External trace manifest SHA differs')
    files=_manifest(manifest_raw)
    trace_raw,trace_stat=_regular(root/'trace.json',MAX_JSON_BYTES)
    _require(len(trace_raw)==files['trace.json']['bytes'] and _sha(trace_raw)==files['trace.json']['sha256'],
        'Saved trace descriptor differs from the external manifest')
    trace=_json(trace_raw);validate_descriptor(trace)
    _require(trace_raw==canonical_json(trace)+b'\n','Canonical trace JSON with exactly one trailing newline required')
    records=trace['records']
    _require({r['key'] for r in records}==TENSOR_KEYS,'Trace tensor keys differ from the closed manifest')
    retained={};stats={'manifest.json':manifest_stat,'trace.json':trace_stat}
    large={'input/frames','module/backbone.vision_model.encoder.layers.0'}
    for record in records:
        key=record['key'];declared=files[key]
        _require(record['bytes']==declared['bytes'] and record['sha256']==declared['sha256'],
            'Tensor record and external manifest disagree')
        raw,observed=_regular(root/key,MAX_TENSOR_BYTES);stats[key]=observed
        _require(len(raw)==record['bytes'] and _sha(raw)==record['sha256'],'Saved tensor bytes or SHA differ')
        if record['dtype']=='torch.float32':_finite_fp32(raw)
        elif record['dtype']=='torch.bool':_require(all(v in (0,1) for v in raw),'Boolean tensor bytes must be0 or1')
        if record['name'] not in large:retained[record['name']]=raw
        del raw
    context=trace['context'];mask=context['frame_mask'][0];times=context['frame_times_s'][0]
    mask_raw=bytes(int(v) for v in mask)
    _require(retained['input/frame_mask']==mask_raw and retained['output/mask']==mask_raw,
        'Input/output masks differ from the descriptor or each other')
    actual_times=_small_fp32(retained['input/frame_times_s'])
    _require(actual_times==times,'Recorded FP32 frame times differ from exact descriptor values')
    label=struct.unpack('<q',retained['input/labels'])[0]
    _require(0<=label<4,'Saved planned-class label must be0..3')
    logits_raw=retained['output/logits'];probability_raw=retained['output/probabilities']
    _require(logits_raw==retained['module/classifier'],'Classifier hook and output logits differ byte-for-byte')
    logits=_small_fp32(logits_raw);probabilities=_small_fp32(probability_raw)
    maximum=max(logits);exponents=[math.exp(value-maximum) for value in logits];denominator=sum(exponents)
    expected=[value/denominator for value in exponents]
    errors=[abs(a-b) for a,b in zip(probabilities,expected)]
    _require(all(0<=p<=1 for p in probabilities) and abs(sum(probabilities)-1)<=SOFTMAX_ABSOLUTE_TOLERANCE
        and max(errors)<=SOFTMAX_ABSOLUTE_TOLERANCE,'Saved probabilities disagree with stable fixed-class softmax')
    prediction=max(range(4),key=lambda i:logits[i])
    _require(max(range(4),key=lambda i:probabilities[i])==prediction,'Saved logit/probability argmax differs')
    pooled=retained['module/backbone.vision_model.post_layernorm'];sequence=retained['output/sequence']
    row_bytes=768*4;valid_index=0
    for frame_index,keep in enumerate(mask):
        actual=sequence[frame_index*row_bytes:(frame_index+1)*row_bytes]
        if keep:
            wanted=pooled[valid_index*row_bytes:(valid_index+1)*row_bytes];valid_index+=1
            _require(actual==wanted,'V0 sequence does not preserve flattened valid-frame pooled bytes')
        else:_require(actual==bytes(row_bytes),'Invalid frame must remain exact zero in the V0 sequence')
    # Metadata and file identities are checked again without repeating any model
    # or scientific tensor-reader execution.
    _require(_inventory(root)==root,'Trace inventory changed during readback')
    for key,observed in stats.items():
        path=root/key
        _require(path.is_file() and not path.is_symlink() and (path.stat().st_size,path.stat().st_mtime_ns)==observed,
            'Trace member changed after being consumed')
    _require((root/'manifest.json').read_bytes()==manifest_raw and (root/'trace.json').read_bytes()==trace_raw,
        'Trace metadata changed during readback')
    return dict(schema_version=1,work_package='VISUAL-V0-TRACE-READBACK-001',
        status='verified_saved_visual_v0_bytes_and_outputs_unverified_parent',
        directory=str(root),expected_manifest_sha256=expected_manifest_sha256,
        trace_sha256=_sha(trace_raw),tensor_count=11,total_tensor_bytes=trace['total_tensor_bytes'],
        sample_id=context['sample_id'],partition=context['partition'],origin=context['origin'],
        saved_bytes_integrity_verified=True,saved_V0_mask_and_sequence_copy_verified=True,
        saved_logits_probabilities_consistent=True,softmax_max_absolute_error=max(errors),
        softmax_absolute_tolerance=SOFTMAX_ABSOLUTE_TOLERANCE,
        planned_classes=trace['classes'],actual_parent_class_order_authenticated=False,
        label_index=label,logits=logits,probabilities=probabilities,prediction_index=prediction,
        valid_frame_count=sum(mask),frame_times_s=times,
        recorded_model_forward_calls=trace['model_forward_calls'],recorded_input_backward_calls=trace['input_backward_calls'],
        model_execution_independently_authenticated=False,capture_source_sha256=trace['source_sha256'],
        capture_source_file_or_process_image_independently_authenticated=False,
        trained_parent_bound=False,source_media_bound=False,execution_authorized=False,
        attribution_computed=False,faithfulness_verified=False,ROI_identity_verified=False,
        physical_or_global_AV_verified=False,reader_imported_model_torch_or_numpy=False,
        model_or_raw_media_or_checkpoint_read=False,reader_source_sha256=_sha(Path(__file__).read_bytes()),
        trace=trace)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',required=True)
    parser.add_argument('--expected-manifest-sha256',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    output=Path(args.output)
    _require(not output.exists() and not output.resolve().is_relative_to(Path(args.directory).resolve()),
        'Readback output must be new and outside the immutable trace directory')
    report=verify_visual_v0_trace(args.directory,expected_manifest_sha256=args.expected_manifest_sha256)
    with output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=report['status'],output=str(output.resolve()),
        tensor_count=11,trained_parent_bound=False,execution_authorized=False)))

if __name__=='__main__':main()
