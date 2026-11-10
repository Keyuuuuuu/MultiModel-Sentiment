"""Frozen software-binary32 directional diagnostics and exact dyadic reductions.

No tensor/model imports or file execution. RN32 points are defined by this
software integer program, not by all Torch kernels or Dataset uint8 neighbors.
Every result remains UNRESOLVED without model-specific forward/smoothness
providers; no numerical qualification path is implemented, even at residual0.
"""
from __future__ import annotations
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import struct

from .visual_v0_parent_contract import _portable_path

SOURCE_NAMES=('analysis/interpretability/visual_v0_dyadic_directional.py','analysis/interpretability/visual_v0_parent_contract.py')
WORK_PACKAGE='VISUAL-V0-DYADIC-DIRECTIONAL-DIAGNOSTIC-001'
PROFILE_ID='VISUAL_V0_DYADIC_DIRECTIONAL_12F0B_CPU_V1'
SAMPLE_ID='SYNTHETIC_B16_T2_Session3_hap_000'
SEEDS=(61031,61043)
H_VALUES=(1,2,4)
STD_DECIMALS=('0.26862954','0.26130258','0.27577711')
SIGN_PREFIX=b'VISUAL_V0_DYADIC_PATCH16_V1\0'
STATE_SHA='2dcee8bb339a35297f099acca85cd397e1a41de9e52b30fc1e9372fe74f9dab3'
BUFFER_SHA='848114a27b46f2461d5e52b67c88469b2f1558c5a7aecbf8799b9718411da6b1'
PRIOR_ROLES=('scope_manifest','case_manifest','pixel_plan','pixel_receipt','probe_manifest','probe_descriptor','base_frames','gradient','independent_readback')
LIMITS=dict(cooperative_worker_seconds=120,maximum_worker_seconds=150,maximum_process_commit_bytes=2*1024**3,maximum_output_bytes=256*1024**2)
PLAN_FIELDS={'schema_version','work_package','plan_id','origin','sample','file_preflight_plan','prior_pixel','expected_model',
    'target','directions','points','outputs','resource','unknown_providers','interpretation','scope'}
STATUS='unresolved_no_model_forward_error_or_smoothness_provider'


def require(ok,message):
    if not ok:raise ValueError(message)


def canonical_json(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
def _hex(v):return type(v) is str and len(v)==64 and all(c in '0123456789abcdef' for c in v)
def _id(v):return _portable_path(v) and '/' not in v


def word_to_units(word):
    """Finite F32 word -> signed integer U with exact value U*2^-149.

    Both zero signs decode to integer0. Byte-preserving callers retain original
    words for invalid elements; this numeric mapping does not encode zero sign.
    """
    require(type(word) is int and 0<=word<2**32,'Unsigned32-bit exact word required')
    exponent=(word>>23)&255;fraction=word&0x7fffff
    require(exponent!=255,'NaN/infinity are outside finite software point domain')
    magnitude=fraction if exponent==0 else ((1<<23)|fraction)<<(exponent-1)
    return -magnitude if word>>31 else magnitude


def round_units_to_word(units,*,zero_sign=0):
    """Exact integer units -> RNE finite F32 word, no binary64 intermediate.

    Cancellation uses +0 unless explicit zero_sign=1. Overflow is refused,
    including the nearest-even overflow tie; infinity is never emitted.
    """
    require(type(units) is int and type(zero_sign) is int and zero_sign in (0,1),'Integer dyadic units and explicit zero sign required')
    if units==0:return zero_sign<<31
    sign=0x80000000 if units<0 else 0;magnitude=abs(units)
    if magnitude<(1<<23):return sign|magnitude
    shift=max(0,magnitude.bit_length()-24);quantum=1<<shift;q,r=divmod(magnitude,quantum)
    if shift and (r>quantum//2 or (r==quantum//2 and q&1)):q+=1
    if q==(1<<24):q>>=1;shift+=1
    exponent=shift+1
    if exponent>=255:raise OverflowError('Software RN32 point overflows the finite domain')
    return sign|(exponent<<23)|(q-(1<<23))


def round_fraction_to_word(numerator,denominator=1,*,zero_sign=0):
    """Exact rational -> RNE finite F32, including underflow and signed zero.

    Binary search compares integer distances to the two neighboring finite
    words. It never rounds the rational through binary64.
    """
    require(type(numerator) is int and type(denominator) is int and denominator>0,'Exact rational integer numerator/positive denominator required')
    require(type(zero_sign) is int and zero_sign in (0,1),'Explicit zero sign required')
    if numerator==0:return zero_sign<<31
    sign=0x80000000 if numerator<0 else 0;target=abs(numerator)<<149
    maximum=0x7f7fffff;max_units=word_to_units(maximum)
    # Half the top finite ULP is2^252 units. The tie rounds to infinity.
    if target>=(max_units+(1<<252))*denominator:raise OverflowError('Rational rounds outside finite binary32')
    if target>=max_units*denominator:return sign|maximum
    low,high=0,maximum
    while low+1<high:
        middle=(low+high)//2
        if word_to_units(middle)*denominator<=target:low=middle
        else:high=middle
    left=target-word_to_units(low)*denominator;right=word_to_units(high)*denominator-target
    chosen=low if left<right or (left==right and low&1==0) else high
    return sign|chosen


def dyadic(coefficient,power_of_two_exponent):
    require(type(coefficient) is int and type(power_of_two_exponent) is int,'Exact integer coefficient/exponent required')
    if coefficient==0:return dict(coefficient='0',power_of_two_exponent=0)
    trailing=(abs(coefficient)&-abs(coefficient)).bit_length()-1
    return dict(coefficient=str(coefficient>>trailing),power_of_two_exponent=power_of_two_exponent+trailing)


def quantum_words():
    words=[]
    for text in STD_DECIMALS:
        value=Fraction(1,255)/Fraction(text)
        words.append(round_fraction_to_word(value.numerator,value.denominator))
    return tuple(words)


def quantum_words_le_hex():return [struct.pack('<I',word).hex() for word in quantum_words()]


def patch_sign(seed,frame,patch_y,patch_x):
    require(type(seed) is int and seed in SEEDS and all(type(v) is int and 0<=v<2**32 for v in (frame,patch_y,patch_x)),
        'Frozen seed and unsigned patch coordinates required')
    raw=SIGN_PREFIX+struct.pack('<4I',seed,frame,patch_y,patch_x)
    return -1 if hashlib.sha256(raw).digest()[0]&1 else 1


def _layout(raw,frame_mask):
    require(type(raw) is bytes and type(frame_mask) is list and 1<=len(frame_mask)<=16
        and all(type(v) is bool for v in frame_mask) and any(frame_mask),'One to16 explicit frame mask entries and immutable raw bytes required')
    require(len(raw)==len(frame_mask)*3*224*224*4,'Exact little-endian F32[1,T,3,224,224] bytes required')


def _nominal_words(frame_mask,seed):
    require(type(seed) is int and seed in SEEDS,'Frozen new seed required')
    quanta=quantum_words()
    signs={(t,py,px):patch_sign(seed,t,py,px) for t in range(len(frame_mask)) for py in range(14) for px in range(14)}
    for t,keep in enumerate(frame_mask):
        for c in range(3):
            for y in range(224):
                for x in range(224):
                    yield (quanta[c] | (0x80000000 if signs[t,y//16,x//16]<0 else 0)) if keep else 0


def build_dyadic_point_pair(base_raw,*,frame_mask,seed,h):
    _layout(base_raw,frame_mask);require(type(h) is int and h in H_VALUES,'Frozen integer h1/2/4 required')
    plus=bytearray(len(base_raw));minus=bytearray(len(base_raw));valid=invalid=0
    per_frame=3*224*224
    for i,((word,),nominal) in enumerate(zip(struct.iter_unpack('<I',base_raw),_nominal_words(frame_mask,seed))):
        base=word_to_units(word)
        if not frame_mask[i//per_frame]:p=m=word;invalid+=1
        else:
            offset=h*word_to_units(nominal);p=round_units_to_word(base+offset);m=round_units_to_word(base-offset);valid+=1
        struct.pack_into('<I',plus,4*i,p);struct.pack_into('<I',minus,4*i,m)
    p,m=bytes(plus),bytes(minus)
    return dict(plus_raw=p,minus_raw=m,plus_sha256=hashlib.sha256(p).hexdigest(),minus_sha256=hashlib.sha256(m).hexdigest(),
        valid_scalar_count=valid,invalid_scalar_count=invalid,invalid_original_bytes_preserved=True,
        software_definition='exact_units_RN32_base_plus_or_minus_h_times_nominal_F32_direction')


def _aggregate(rows,*,h,plus_score_word,minus_score_word):
    require(type(h) is int and h in H_VALUES,'Frozen dyadic h required')
    dot=chord_sq=nominal_sq=deviation_sq=mid_sq=max_mid=0;valid=invalid=mid_nonzero=changed_plus=changed_minus=0
    for base_word,gradient_word,plus_word,minus_word,nominal_word,keep in rows:
        base=word_to_units(base_word);gradient=word_to_units(gradient_word)
        p=word_to_units(plus_word);m=word_to_units(minus_word);d=word_to_units(nominal_word)
        require(type(keep) is bool,'Explicit scalar validity required')
        if not keep:
            require(plus_word==minus_word==base_word and gradient==0,'Invalid source bytes must be preserved and saved gradient numerically zero')
            invalid+=1;continue
        require(plus_word==round_units_to_word(base+h*d) and minus_word==round_units_to_word(base-h*d),'Point differs from frozen software RN32 definition')
        valid+=1;chord=p-m;mid=p+m-2*base;dot+=gradient*chord;chord_sq+=chord*chord;nominal_sq+=d*d
        deviation=chord-2*h*d;deviation_sq+=deviation*deviation;mid_sq+=mid*mid;max_mid=max(max_mid,abs(mid))
        mid_nonzero+=mid!=0;changed_plus+=plus_word!=base_word;changed_minus+=minus_word!=base_word
    require(valid>0,'At least one valid scalar required')
    delta_y=word_to_units(plus_score_word)-word_to_units(minus_score_word)
    log2_2h=(2*h).bit_length()-1;denominator_power=298+log2_2h;residual=(delta_y<<149)-dot
    return dict(valid_scalar_count=valid,invalid_scalar_count=invalid,score_difference_integer=str(delta_y),
        gradient_dot_chord_integer=str(dot),residual_numerator_integer=str(residual),shared_denominator_power=denominator_power,
        finite_difference=dyadic(delta_y,-149-log2_2h),gradient_dot_effective_direction=dyadic(dot,-denominator_power),
        residual=dyadic(residual,-denominator_power),midpoint_shift_max_abs=dyadic(max_mid,-150),
        midpoint_shift_l2_squared=dyadic(mid_sq,-300),effective_direction_l2_squared=dyadic(chord_sq,-298-2*log2_2h),
        nominal_direction_l2_squared=dyadic(nominal_sq,-298),effective_minus_nominal_l2_squared=dyadic(deviation_sq,-298-2*log2_2h),
        midpoint_nonzero_scalar_count=mid_nonzero,changed_plus_scalar_count=changed_plus,changed_minus_scalar_count=changed_minus,
        invalid_original_bytes_preserved=True,software_point_definition_verified=True,
        model_forward_error_provider=None,Hessian_norm_provider=None,third_derivative_norm_provider=None,
        diagnostic_status=STATUS,gradient_numerical_quality_qualified=False)


def exact_scalar_pair_metrics(base_words,gradient_words,plus_words,minus_words,nominal_words,valid_mask,*,h,plus_score_word,minus_score_word):
    """Small-vector primitive for independent Fraction-oracle tests, no shape claim."""
    values=(base_words,gradient_words,plus_words,minus_words,nominal_words,valid_mask)
    require(all(type(v) in (list,tuple) for v in values) and len({len(v) for v in values})==1,'Equal-length explicit scalar vectors required')
    return _aggregate(zip(*values),h=h,plus_score_word=plus_score_word,minus_score_word=minus_score_word)


def exact_dyadic_pair_metrics(base_raw,gradient_raw,plus_raw,minus_raw,*,frame_mask,seed,h,plus_score_word,minus_score_word):
    for raw in (base_raw,gradient_raw,plus_raw,minus_raw):_layout(raw,frame_mask)
    per_frame=3*224*224
    words=zip(*(struct.iter_unpack('<I',raw) for raw in (base_raw,gradient_raw,plus_raw,minus_raw)),_nominal_words(frame_mask,seed))
    rows=((b[0],g[0],p[0],m[0],d,frame_mask[i//per_frame]) for i,(b,g,p,m,d) in enumerate(words))
    result=_aggregate(rows,h=h,plus_score_word=plus_score_word,minus_score_word=minus_score_word)
    return dict(seed=seed,h=h,plus_point_sha256=hashlib.sha256(plus_raw).hexdigest(),minus_point_sha256=hashlib.sha256(minus_raw).hexdigest(),
        plus_score_word_le_hex=struct.pack('<I',plus_score_word).hex(),minus_score_word_le_hex=struct.pack('<I',minus_score_word).hex(),**result)


def point_specifications():
    rows=[]
    for seed in SEEDS:
        for h in H_VALUES:
            for side in ('plus','minus'):
                name=f's{seed}_h{h}_{side}'
                rows.append(dict(point_id=name,seed=seed,h=h,side=side,point_path=f'points/{name}.bin',score_path=f'scores/{name}.bin'))
    return rows


def unknown_providers():return dict(model_forward_error_provider=None,Hessian_norm_provider=None,third_derivative_norm_provider=None)


def scope_flags():
    return dict(diagnostic_only=True,software_RN32_point_definition_not_all_Torch_kernels=True,
        nominal_model_input_LSB_not_Dataset_uint8_neighbor_or_physical_edit=True,exact_saved_F32_dyadic_reduction_only=True,
        full_model_forward_error_or_smoothness_provider_available=False,gradient_numerical_quality_qualified=False,
        trained_parent_bound=False,original_media_or_RGB_authenticated=False,source_ROI_identity_verified=False,
        physical_or_global_AV_verified=False,real_visual_numeric_admission=False,resource_admitted=False,execution_authorized=False,
        old_V1_failures_reassessed=False,zero_residual_is_not_qualification=True)


def interpretation():
    return dict(status=STATUS,conditional_only=True,qualifying_path_implemented=False,
        projected_candidate_error_upper_bound='abs(R)+(eps_plus+eps_minus)/(2h)+M2*norm(delta)*norm(v)+(h*h/6)*M3*norm(v)^3',
        R='saved_FP32_secant_minus_saved_FP32_gradient_dot_effective_chord',
        delta='(software_plus+software_minus)/2-base',v='(software_plus-software_minus)/(2h)',
        smooth_reference_and_full_model_forward_error_model='not_provided',
        residual_attributed_solely_to_rounding_or_truncation=False,saved_gradient_assumed_exact_derivative=False)


def _binding(value,*,prior=False,raw=False):
    require(type(value) is dict and set(value)=={'path','bytes','sha256'} and _portable_path(value['path'])
        and type(value['bytes']) is int and 0<value['bytes']<=(2*1024**2 if raw else 256*1024) and _hex(value['sha256']),
        'Exact bounded relative path/file size/lowercase SHA binding required')
    if prior:require(value['path'].startswith('artifacts/interpretability/'),'Prior evidence locators are ROOT-relative research artifact paths')
    if raw:require(value['bytes']==2*3*224*224*4,'Prior T2 base/gradient exactly301056 F32 elements required')
    return dict(value)


def build_dyadic_directional_plan(*,plan_id,sample_id,partition,label_index,file_preflight_plan,prior_pixel,
        expected_state_sha256,expected_buffers_sha256,case_id,resource_limits):
    require(_id(plan_id) and _id(case_id) and sample_id==SAMPLE_ID and partition=='train' and type(label_index) is int and label_index==1,
        'This frozen diagnostic uses only the prior untrained T2 train/hap1 fixture')
    require(type(prior_pixel) is dict and set(prior_pixel)==set(PRIOR_ROLES),'Nine separately externally pinned prior evidence files required')
    prior={name:_binding(prior_pixel[name],prior=True,raw=name in ('base_frames','gradient')) for name in PRIOR_ROLES}
    require(len({row['path'].casefold() for row in prior.values()})==len(prior),'Prior evidence files must not alias')
    require(expected_state_sha256==STATE_SHA and expected_buffers_sha256==BUFFER_SHA,'Frozen original untrained state/allbuffer identity required')
    require(type(resource_limits) is dict and canonical_json(resource_limits)==canonical_json(LIMITS),'Independent120/150s2GiB256MiB limits required')
    return dict(schema_version=1,work_package=WORK_PACKAGE,plan_id=plan_id,origin='synthetic_untrained_B16_T2_diagnostic_only',
        sample=dict(sample_id=sample_id,partition=partition,label_index=label_index,frame_shape=[1,2,3,224,224],frame_mask=[True,True]),
        file_preflight_plan=dict(_binding(file_preflight_plan),usage='file_preflight_only_zero_calls'),prior_pixel=prior,
        expected_model=dict(state_sha256=expected_state_sha256,buffers_sha256=expected_buffers_sha256),
        target=dict(index=1,name='hap',quantity='initial_input_label_logit_not_probability'),
        directions=dict(seeds=list(SEEDS),h_values=list(H_VALUES),patch_size=16,channel_std_exact_decimals=list(STD_DECIMALS),
            nominal_quantum_definition='RN32(1/(255*exact_decimal_std)); not RN32(std) first',nominal_quantum_words_le_hex=quantum_words_le_hex(),
            hash_prefix_hex=SIGN_PREFIX.hex(),hash_payload='little_endian_uint32(seed,frame,patch_y,patch_x)',
            sign_bit='SHA256(payload_with_prefix)[0]&1: zero=>plus,one=>minus; RGB_channels_share_patch_sign',
            support='every valid pixel; invalid raw words preserved',point_definition='RNE_binary32(exact(base_F32) +/- h*exact(nominal_direction_F32))',
            cancellation_zero='+0',clipping_or_requantizing_or_renormalizing=False),points=point_specifications(),outputs=dict(case_id=case_id),
        resource=dict(profile_id=PROFILE_ID,maximum_checkpoint_loads=1,maximum_meta_branch_constructions=1,maximum_model_forwards=12,
            maximum_input_backward_calls=0,maximum_torch_threads=1,maximum_torch_interop_threads=1,**LIMITS),
        unknown_providers=unknown_providers(),interpretation=interpretation(),scope=scope_flags())


def validate_dyadic_directional_plan(value):
    require(type(value) is dict and set(value)==PLAN_FIELDS,'Exact frozen dyadic diagnostic plan fields required')
    sample=value['sample'];model=value['expected_model'];f=value['file_preflight_plan']
    require(type(sample) is dict and set(sample)=={'sample_id','partition','label_index','frame_shape','frame_mask'}
        and type(model) is dict and set(model)=={'state_sha256','buffers_sha256'}
        and type(f) is dict and set(f)=={'path','bytes','sha256','usage'},'Exact diagnostic sample/model/preflight roles required')
    expected=build_dyadic_directional_plan(plan_id=value['plan_id'],**{k:sample[k] for k in ('sample_id','partition','label_index')},
        file_preflight_plan={k:f[k] for k in ('path','bytes','sha256')},prior_pixel=value['prior_pixel'],
        expected_state_sha256=model['state_sha256'],expected_buffers_sha256=model['buffers_sha256'],case_id=value['outputs']['case_id'],
        resource_limits={k:value['resource'][k] for k in LIMITS})
    require(canonical_json(value)==canonical_json(expected),'Frozen diagnostic scope/counts/points/providers or input metadata changed')
    return json.loads(canonical_json(expected))


def dyadic_directional_plan_sha256(value):return hashlib.sha256(canonical_json(validate_dyadic_directional_plan(value))).hexdigest()


def load_dyadic_directional_plan(path,*,expected_sha256):
    require(_hex(expected_sha256),'External raw diagnostic plan SHA required');path=Path(path).absolute()
    def linked(p):return p.is_symlink() or bool(getattr(p,'is_junction',lambda:False)())
    def ident(s):return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns
    require(path.is_file() and not linked(path) and not any(linked(p) for p in path.parents) and 0<path.stat().st_size<=128*1024,
        'Bounded unlinked frozen plan file required')
    before=ident(path.stat())
    with path.open('rb') as stream:
        opened=ident(os.fstat(stream.fileno()));require(opened[:4]==before[:4],'Plan changed before open')
        raw=stream.read(128*1024+1);require(ident(os.fstat(stream.fileno()))==opened,'Plan stream changed')
    require(ident(path.stat())==before and hashlib.sha256(raw).hexdigest()==expected_sha256,'Plan external byte pin/identity differs')
    def pairs(rows):
        result={}
        for k,v in rows:require(k not in result,'Duplicate diagnostic plan keys refused');result[k]=v
        return result
    def bad(_):raise ValueError('Nonfinite diagnostic JSON refused')
    value=validate_dyadic_directional_plan(json.loads(raw,object_pairs_hook=pairs,parse_constant=bad))
    require(raw==canonical_json(value)+b'\n','Canonical diagnostic plan with exactly one LF required')
    return value
