"""Independent saved FP32 directional diagnostics, never a quality certificate.

Finite FP32 values are integers in units of 2**-149. All contraction and
midpoint arithmetic uses integers; saved scores are not treated as exact
smooth-model values. Unknown forward/smoothness bounds remain unknown.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import struct
import time

from .visual_v0_loaded_scope_readback import (
    _hex, _sha, _json, canonical_loaded_scope_json as canonical,
    _stable, _inventory, _unlinked,
)
from .visual_v0_loaded_pixel_contract import validate_loaded_pixel_plan,validate_loaded_pixel_receipt,SOURCE_NAMES as PIXEL_SOURCE_NAMES
from .visual_v0_pixel_contract import validate_pixel_descriptor
from .visual_v0_mmap_contract import REAL_MODE,validate_materializer_report
from .visual_v0_parent_contract import _portable_path
from .visual_v0_loaded_parent_readback import _join_preflight,PREFLIGHT_SOURCE_NAMES
from .visual_v0_pipeline_contract import validate_visual_v0_pipeline_plan
from .visual_v0_control_comparison_contract import GUARD_NAMES

WORK_PACKAGE = 'VISUAL-V0-DYADIC-DIRECTIONAL-SAVED-READBACK-001'
MAX_JSON_BYTES = 1024*1024
MAX_CASE_BYTES = 32*1024**2
FRAME_BYTES = 2*3*224*224*4
STATUS = 'unresolved_no_model_forward_error_or_smoothness_provider'
STATE_SHA = '2dcee8bb339a35297f099acca85cd397e1a41de9e52b30fc1e9372fe74f9dab3'
BUFFER_SHA = '848114a27b46f2461d5e52b67c88469b2f1558c5a7aecbf8799b9718411da6b1'
PRIOR_ROLES = ('scope_manifest','case_manifest','pixel_plan','pixel_receipt','probe_manifest','probe_descriptor','base_frames','gradient','independent_readback')
CASE_TOP = {'diagnostic_plan.json','materializer_report.json','prior_reference.json','diagnostics.json','execution_receipt.json'}
PREFLIGHT = {'plan_snapshot.json','parent_file_evidence.json','RGB_readback.json','resource_inventory.json','preflight_report.json','manifest.json'}


def _same(left,right,message):
    _require(canonical(left)==canonical(right),message)


def _safe_relative(name):
    return _portable_path(name)


def _point_specs():
    return [dict(point_id=f's{seed}_h{h}_{side}',seed=seed,h=h,side=side,
        point_path=f'points/s{seed}_h{h}_{side}.bin',score_path=f'scores/s{seed}_h{h}_{side}.bin')
        for seed in SEEDS for h in H_VALUES for side in ('plus','minus')]


def _unknown_providers():
    return dict(model_forward_error_provider=None,Hessian_norm_provider=None,third_derivative_norm_provider=None)


def _scope_flags():
    return dict(diagnostic_only=True,software_RN32_point_definition_not_all_Torch_kernels=True,
        nominal_model_input_LSB_not_Dataset_uint8_neighbor_or_physical_edit=True,exact_saved_F32_dyadic_reduction_only=True,
        full_model_forward_error_or_smoothness_provider_available=False,gradient_numerical_quality_qualified=False,
        trained_parent_bound=False,original_media_or_RGB_authenticated=False,source_ROI_identity_verified=False,
        physical_or_global_AV_verified=False,real_visual_numeric_admission=False,resource_admitted=False,execution_authorized=False,
        old_V1_failures_reassessed=False,zero_residual_is_not_qualification=True)


def _interpretation():
    return dict(status=STATUS,conditional_only=True,qualifying_path_implemented=False,
        projected_candidate_error_upper_bound='abs(R)+(eps_plus+eps_minus)/(2h)+M2*norm(delta)*norm(v)+(h*h/6)*M3*norm(v)^3',
        R='saved_FP32_secant_minus_saved_FP32_gradient_dot_effective_chord',delta='(software_plus+software_minus)/2-base',
        v='(software_plus-software_minus)/(2h)',smooth_reference_and_full_model_forward_error_model='not_provided',
        residual_attributed_solely_to_rounding_or_truncation=False,saved_gradient_assumed_exact_derivative=False)


def validate_plan(value):
    """Independent fixed plan schema; producer arithmetic is never imported."""
    fields={'schema_version','work_package','plan_id','origin','sample','file_preflight_plan','prior_pixel','expected_model',
        'target','directions','points','outputs','resource','unknown_providers','interpretation','scope'}
    _require(type(value) is dict and set(value)==fields,'Exact diagnostic plan fields required')
    _require(type(value['plan_id']) is str and _safe_relative(value['plan_id']) and '/' not in value['plan_id']
        and type(value['outputs']) is dict and set(value['outputs'])=={'case_id'} and _safe_relative(value['outputs']['case_id'])
        and '/' not in value['outputs']['case_id'],'Single safe diagnostic plan/case IDs required')
    _require(type(value['prior_pixel']) is dict and set(value['prior_pixel'])==set(PRIOR_ROLES),'Exact9 prior pins required')
    paths=[]
    for name,row in value['prior_pixel'].items():
        limit=FRAME_BYTES if name in ('base_frames','gradient') else 256*1024
        _require(type(row) is dict and set(row)=={'path','bytes','sha256'} and _safe_relative(row['path'])
            and row['path'].startswith('artifacts/interpretability/') and type(row['bytes']) is int and 0<row['bytes']<=limit
            and _hex(row['sha256']),'Exact bounded prior ROOT-relative pin required')
        if name in ('base_frames','gradient'):_require(row['bytes']==FRAME_BYTES,'Exact T2 prior raw bytes required')
        paths.append(row['path'].casefold())
    _require(len(set(paths))==9,'Distinct prior paths required')
    f=value['file_preflight_plan']
    _require(type(f) is dict and set(f)=={'path','bytes','sha256','usage'} and _safe_relative(f['path'])
        and type(f['bytes']) is int and 0<f['bytes']<=256*1024 and _hex(f['sha256'])
        and f['usage']=='file_preflight_only_zero_calls','Exact pinned zero-call file plan required')
    directions=dict(seeds=list(SEEDS),h_values=list(H_VALUES),patch_size=16,channel_std_exact_decimals=list(STD_DECIMALS),
        nominal_quantum_definition='RN32(1/(255*exact_decimal_std)); not RN32(std) first',
        nominal_quantum_words_le_hex=[struct.pack('<I',v).hex() for v in quantum_bits()],hash_prefix_hex=b'VISUAL_V0_DYADIC_PATCH16_V1\0'.hex(),
        hash_payload='little_endian_uint32(seed,frame,patch_y,patch_x)',
        sign_bit='SHA256(payload_with_prefix)[0]&1: zero=>plus,one=>minus; RGB_channels_share_patch_sign',
        support='every valid pixel; invalid raw words preserved',point_definition='RNE_binary32(exact(base_F32) +/- h*exact(nominal_direction_F32))',
        cancellation_zero='+0',clipping_or_requantizing_or_renormalizing=False)
    fixed=dict(schema_version=1,work_package='VISUAL-V0-DYADIC-DIRECTIONAL-DIAGNOSTIC-001',origin='synthetic_untrained_B16_T2_diagnostic_only',
        sample=dict(sample_id='SYNTHETIC_B16_T2_Session3_hap_000',partition='train',label_index=1,frame_shape=[1,2,3,224,224],frame_mask=[True,True]),
        expected_model=dict(state_sha256=STATE_SHA,buffers_sha256=BUFFER_SHA),target=dict(index=1,name='hap',quantity='initial_input_label_logit_not_probability'),
        directions=directions,points=_point_specs(),resource=dict(profile_id='VISUAL_V0_DYADIC_DIRECTIONAL_12F0B_CPU_V1',maximum_checkpoint_loads=1,
            maximum_meta_branch_constructions=1,maximum_model_forwards=12,maximum_input_backward_calls=0,maximum_torch_threads=1,
            maximum_torch_interop_threads=1,cooperative_worker_seconds=120,maximum_worker_seconds=150,
            maximum_process_commit_bytes=2*1024**3,maximum_output_bytes=256*1024**2),
        unknown_providers=_unknown_providers(),interpretation=_interpretation(),scope=_scope_flags())
    for name,expected in fixed.items():_same(value[name],expected,'Frozen diagnostic plan changed: '+name)
    return value

SEEDS = (61031, 61043)
H_VALUES = (1, 2, 4)
STD_DECIMALS = ('0.26862954', '0.26130258', '0.27577711')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def fp32_integer(bits):
    """Exact finite binary32 value / 2**-149; both zeros map to integer zero.

    The caller retains raw bytes separately to distinguish signed zeros.
    """
    _require(type(bits) is int and 0 <= bits <= 0xffffffff, 'Exact uint32 bits required')
    exponent = (bits >> 23) & 255
    _require(exponent != 255, 'NaN and infinity refused')
    significand = bits & 0x7fffff
    value = significand if exponent == 0 else ((1 << 23) | significand) << (exponent - 1)
    return -value if bits >> 31 else value


def _rounded_quotient(numerator, denominator):
    quotient, remainder = divmod(numerator, denominator)
    return quotient + (2*remainder > denominator or (2*remainder == denominator and quotient % 2 == 1))


def round_integer_units_to_fp32_bits(value, *, zero_sign=0):
    """RN-ties-even of exact integer*2**-149, independently of producer code."""
    _require(type(value) is int and type(zero_sign) is int and zero_sign in (0, 1), 'Exact integer units and zero sign required')
    if value == 0:
        return zero_sign << 31
    sign = 0x80000000 if value < 0 else 0
    magnitude = abs(value)
    if magnitude < 1 << 23:
        return sign | magnitude
    shift = max(0, magnitude.bit_length()-24)
    significand = _rounded_quotient(magnitude, 1 << shift)
    if significand == 1 << 24:
        significand >>= 1
        shift += 1
    exponent = shift+1
    _require(exponent < 255, 'Perturbation overflows finite binary32')
    return sign | (exponent << 23) | (significand-(1 << 23))


def _round_fraction_to_fp32_bits(value):
    """Exact rational RN32 used only for the three preregistered quanta."""
    _require(type(value) is Fraction and value > 0, 'Positive exact quantum required')
    n, d = value.numerator, value.denominator
    exponent = n.bit_length()-d.bit_length()
    below = n < d << exponent if exponent >= 0 else n << -exponent < d
    if below:
        exponent -= 1
    if exponent < -126:
        return _rounded_quotient(n << 149, d)
    scale = 23-exponent
    significand = _rounded_quotient(n << scale, d) if scale >= 0 else _rounded_quotient(n, d << -scale)
    if significand == 1 << 24:
        significand >>= 1
        exponent += 1
    _require(-126 <= exponent <= 127, 'Finite normal quantum required')
    return ((exponent+127) << 23) | (significand-(1 << 23))


@lru_cache(maxsize=1)
def quantum_bits():
    return tuple(_round_fraction_to_fp32_bits(Fraction(1, 255)/Fraction(std)) for std in STD_DECIMALS)


@lru_cache(maxsize=6272, typed=True)
def patch_sign(seed, frame, patch_y, patch_x):
    _require(type(seed) is int and seed in SEEDS and all(type(v) is int and 0 <= v < bound
        for v, bound in ((frame, 16), (patch_y, 14), (patch_x, 14))), 'Frozen seed and bounded patch coordinates required')
    digest = hashlib.sha256(b'VISUAL_V0_DYADIC_PATCH16_V1\0'+struct.pack('<4I', seed, frame, patch_y, patch_x)).digest()
    return -1 if digest[0] & 1 else 1


def expected_point_word(base_word, *, seed, h, frame, channel, y, x, keep, polarity):
    _require(type(h) is int and h in H_VALUES and type(channel) is int and 0 <= channel < 3
        and type(y) is int and 0 <= y < 224 and type(x) is int and 0 <= x < 224
        and type(keep) is bool and type(polarity) is int and polarity in (-1, 1), 'Exact registered point coordinates required')
    base = fp32_integer(base_word)
    sign = patch_sign(seed, frame, y//16, x//16)
    if not keep:
        return base_word
    delta = fp32_integer(quantum_bits()[channel])
    return round_integer_units_to_fp32_bits(base+polarity*h*sign*delta)


def _fraction_record(numerator, denominator=1):
    value = Fraction(numerator, denominator)
    _require(value.numerator.bit_length() <= 4096 and value.denominator.bit_length() <= 4096,
        'Bounded exact dyadic fraction required')
    return dict(numerator=str(value.numerator), denominator=str(value.denominator))


def _dyadic_record(coefficient, exponent):
    _require(type(coefficient) is int and type(exponent) is int and coefficient.bit_length() <= 4096
        and -4096 <= exponent <= 4096, 'Bounded exact dyadic integer/exponent required')
    if coefficient == 0:
        return dict(coefficient='0',power_of_two_exponent=0)
    shift=(abs(coefficient)&-abs(coefficient)).bit_length()-1
    return dict(coefficient=str(coefficient>>shift),power_of_two_exponent=exponent+shift)


def _manifest(raw):
    body=_json(raw)
    _require(type(body) is dict and set(body)=={'schema_version','files'} and type(body['schema_version']) is int
        and body['schema_version']==1 and type(body['files']) is dict and 1 <= len(body['files']) <= 64,
        'Exact bounded diagnostic manifest required')
    rows=body['files'];total=0
    for name,row in rows.items():
        _require(type(name) is str and name and not name.startswith('/') and '\\' not in name and ':' not in name
            and all(part not in ('','.','..') for part in name.split('/')),
            'Safe relative diagnostic member required')
        _require(type(row) is dict and set(row)=={'bytes','sha256'} and type(row['bytes']) is int and 0 <= row['bytes'] <= MAX_CASE_BYTES
            and _hex(row['sha256']), 'Exact bounded diagnostic member bytes/SHA required')
        total+=row['bytes']
    _require(0 < total <= MAX_CASE_BYTES and len({name.casefold() for name in rows})==len(rows), 'Diagnostic byte limit/case aliases refused')
    return rows


def _words(raw):
    _require(type(raw) is bytes and len(raw)>0 and len(raw)%4==0, 'Aligned nonempty little-endian FP32 bytes required')
    return (item[0] for item in struct.iter_unpack('<I',raw))


def _read_pinned(path, row, deadline, *, maximum=MAX_JSON_BYTES):
    _require(type(row) is dict and set(row)=={'bytes','sha256'} and type(row['bytes']) is int
        and 0 < row['bytes'] <= maximum and _hex(row['sha256']), 'Exact explicit bounded input pin required')
    raw,identity=_stable(Path(path).absolute(),row['bytes'],deadline)
    _require(len(raw)==row['bytes'] and _sha(raw)==row['sha256'], 'Saved diagnostic input bytes/SHA differ')
    return raw,identity


def exact_pair_arithmetic(base_bits, gradient_bits, plus_bits, minus_bits, *, score_plus_bits, score_minus_bits, h):
    """Independent exact contraction, residual and midpoint geometry.

    Four iterables must have identical nonzero lengths. The production reader
    supplies streaming uint32 file walks; no FP64 summation is used. Squared
    midpoint displacement is separated from the pure central-difference term.
    """
    _require(type(h) is int and h in (1, 2, 4), 'Frozen integer h in {1,2,4} required')
    dot = midpoint_square = delta_square = midpoint_max = 0
    count = changed_plus = changed_minus = 0
    for x, g, plus, minus in zip(base_bits, gradient_bits, plus_bits, minus_bits, strict=True):
        xv, gv, pv, mv = (fp32_integer(v) for v in (x, g, plus, minus))
        delta = pv - mv
        mid_twice = pv + mv - 2 * xv
        dot += gv * delta
        midpoint_square += mid_twice * mid_twice
        midpoint_max = max(midpoint_max, abs(mid_twice))
        delta_square += delta * delta
        changed_plus += plus != x
        changed_minus += minus != x
        count += 1
    _require(count > 0, 'Nonempty equal-length FP32 streams required')
    yp, ym = fp32_integer(score_plus_bits), fp32_integer(score_minus_bits)
    residual_numerator = ((yp - ym) << 149) - dot
    return dict(
        scalar_count=count, changed_plus_raw_scalar_count=changed_plus, changed_minus_raw_scalar_count=changed_minus,
        gradient_dot_raw_endpoint_delta=_fraction_record(dot, 1 << 298),
        gradient_dot_effective_direction=_fraction_record(dot, (2*h) << 298),
        score_central_difference=_fraction_record(yp-ym, (2*h) << 149),
        central_difference_minus_gradient_dot_effective_direction=_fraction_record(residual_numerator, (2*h) << 298),
        midpoint_minus_base_l2_squared=_fraction_record(midpoint_square, 1 << 300),
        midpoint_minus_base_linf=_fraction_record(midpoint_max, 1 << 150),
        effective_direction_l2_squared=_fraction_record(delta_square, (2*h)**2 << 298),
        raw_gradient_endpoint_dot_integer=str(dot),raw_score_delta_integer=str(yp-ym),
        raw_residual_integer=str(residual_numerator),
        score_plus_bits_le=struct.pack('<I', score_plus_bits).hex(),
        score_minus_bits_le=struct.pack('<I', score_minus_bits).hex(),
        exact_saved_arithmetic_reprojection=True,
        actual_CLIP_forward_error_bound=None, actual_model_second_derivative_bound=None,
        actual_model_third_derivative_bound=None, decision='unresolved',
        gradient_numerical_quality_verified=False)


def independent_pair_metrics(base_raw,gradient_raw,plus_raw,minus_raw,*,frame_mask,seed,h,plus_score_word,minus_score_word,deadline=lambda:None):
    """Integer streaming reduction plus byte-exact software point reconstruction.

    This implementation imports no producer arithmetic. Fractions are absent
    from the scalar loop; canonical dyadics are emitted after exact reductions.
    """
    _require(type(frame_mask) is list and 1<=len(frame_mask)<=16 and all(type(v) is bool for v in frame_mask)
        and any(frame_mask) and type(seed) is int and seed in SEEDS and type(h) is int and h in H_VALUES,
        'Frozen seed/h and explicit valid-frame mask required')
    size=len(frame_mask)*3*224*224*4
    _require(all(type(raw) is bytes and len(raw)==size for raw in (base_raw,gradient_raw,plus_raw,minus_raw)),
        'Exact original TCHW finite FP32 payload geometry required')
    quantum=tuple(fp32_integer(word) for word in quantum_bits())
    signs={(t,py,px):patch_sign(seed,t,py,px) for t in range(len(frame_mask)) for py in range(14) for px in range(14)}
    dot=mid_square=delta_square=nominal_square=deviation_square=max_mid=0
    valid=invalid=changed_plus=changed_minus=mid_nonzero=0
    for index,(x,g,p,m) in enumerate(zip(_words(base_raw),_words(gradient_raw),_words(plus_raw),_words(minus_raw),strict=True)):
        if index%4096==0:deadline()
        xv,gv,pv,mv=(fp32_integer(v) for v in (x,g,p,m))
        frame=index//(3*224*224)
        if not frame_mask[frame]:
            _require(p==m==x and gv==0,'Invalid frame bytes must be preserved and saved gradient numerically zero')
            invalid+=1
            continue
        channel=(index//(224*224))%3;y=(index%(224*224))//224;column=index%224
        nominal=quantum[channel]*signs[frame,y//16,column//16]
        _require(p==round_integer_units_to_fp32_bits(xv+h*nominal)
            and m==round_integer_units_to_fp32_bits(xv-h*nominal),'Saved point differs from independent RN32 reconstruction')
        delta=pv-mv;mid=pv+mv-2*xv;deviation=delta-2*h*nominal
        dot+=gv*delta;delta_square+=delta*delta;mid_square+=mid*mid;max_mid=max(max_mid,abs(mid))
        nominal_square+=nominal*nominal;deviation_square+=deviation*deviation
        changed_plus+=p!=x;changed_minus+=m!=x;mid_nonzero+=mid!=0;valid+=1
    delta_score=fp32_integer(plus_score_word)-fp32_integer(minus_score_word)
    log=(2*h).bit_length()-1;power=298+log;residual=(delta_score<<149)-dot
    return dict(seed=seed,h=h,plus_point_sha256=_sha(plus_raw),minus_point_sha256=_sha(minus_raw),
        plus_score_word_le_hex=struct.pack('<I',plus_score_word).hex(),minus_score_word_le_hex=struct.pack('<I',minus_score_word).hex(),
        valid_scalar_count=valid,invalid_scalar_count=invalid,score_difference_integer=str(delta_score),
        gradient_dot_chord_integer=str(dot),residual_numerator_integer=str(residual),shared_denominator_power=power,
        finite_difference=_dyadic_record(delta_score,-149-log),gradient_dot_effective_direction=_dyadic_record(dot,-power),
        residual=_dyadic_record(residual,-power),midpoint_shift_max_abs=_dyadic_record(max_mid,-150),
        midpoint_shift_l2_squared=_dyadic_record(mid_square,-300),effective_direction_l2_squared=_dyadic_record(delta_square,-298-2*log),
        nominal_direction_l2_squared=_dyadic_record(nominal_square,-298),effective_minus_nominal_l2_squared=_dyadic_record(deviation_square,-298-2*log),
        midpoint_nonzero_scalar_count=mid_nonzero,changed_plus_scalar_count=changed_plus,changed_minus_scalar_count=changed_minus,
        invalid_original_bytes_preserved=True,software_point_definition_verified=True,
        model_forward_error_provider=None,Hessian_norm_provider=None,third_derivative_norm_provider=None,
        diagnostic_status=STATUS,gradient_numerical_quality_qualified=False)


def _join_prior_probe(probe,receipt):
    for name in ('state_before_sha256','state_after_sha256','buffers_before_sha256','buffers_after_sha256'):
        _require(probe['state_guards'][name]==receipt['probe_record'][name], 'Prior actual probe state/buffer differs from loaded receipt')
    _require(probe['source_sha256']==receipt['probe_record']['source_sha256']
        ==receipt['source_sha256']['analysis/interpretability/visual_v0_pixel_probe.py'], 'Prior actual probe source differs from loaded receipt')


def _read_prior(plan,*,project_root,expected_scope_sha256,expected_readback_sha256,deadline):
    _require(_hex(expected_scope_sha256) and _hex(expected_readback_sha256),'External prior scope and independent-report pins required')
    pins=plan['prior_pixel']
    _require(pins['scope_manifest']['sha256']==expected_scope_sha256 and pins['independent_readback']['sha256']==expected_readback_sha256,
        'Plan prior declarations differ from external reader pins')
    root=Path(project_root).absolute();_unlinked(root,directory=True)
    blobs={};identities={};paths={}
    for role,row in pins.items():
        path=root/row['path'];paths[role]=path
        _require(path.absolute().is_relative_to(root),'Prior evidence escaped project root')
        blobs[role],identities[role]=_read_pinned(path,{k:row[k] for k in ('bytes','sha256')},deadline,
            maximum=FRAME_BYTES if role in ('base_frames','gradient') else 256*1024)
    metadata={name:_json(raw) for name,raw in blobs.items() if name not in ('base_frames','gradient')}
    scope=_manifest(blobs['scope_manifest']);case=_manifest(blobs['case_manifest']);probe_manifest=_manifest(blobs['probe_manifest'])
    _require(len(scope)==39 and len(case)==21 and len(probe_manifest)==11,'Prior39/21/11 manifest declarations required')
    pixel_plan=validate_loaded_pixel_plan(metadata['pixel_plan']);receipt=validate_loaded_pixel_receipt(metadata['pixel_receipt'],pixel_plan)
    probe=validate_pixel_descriptor(metadata['probe_descriptor']);saved=metadata['independent_readback']
    case_report=saved['pixel_case_readback'];pixel_report=case_report['pixel_readback']
    _require(saved['expected_manifest_sha256']==expected_scope_sha256 and saved['saved_member_count']==39
        and saved['loaded_pixel_case_reader_invocations']==saved['pixel_probe_reader_invocations']==saved['checkpoint_stream_hash_passes_by_case']==1
        and saved['wrapper_checkpoint_hash_or_deserialization_passes']==0 and saved['gradient_numerical_quality_verified'] is False
        and saved['trained_parent_bound'] is False,'Prior external independent saved-report scope differs')
    _require(case_report['expected_manifest_sha256']==pins['case_manifest']['sha256'] and case_report['saved_member_count']==21
        and case_report['pixel_plan_file_sha256']==pins['pixel_plan']['sha256'] and pixel_report['expected_manifest_sha256']==pins['probe_manifest']['sha256']
        and pixel_report['probe_sha256']==pins['probe_descriptor']['sha256'] and pixel_report['gradient_numerical_quality_verified'] is False,
        'Prior external independent case/probe record pins differ')
    _same(pixel_report['probe'],probe,'Prior independently saved descriptor projection differs')
    _same(case_report['declared_loaded_guard'],receipt['loaded_guard'],'Prior saved loaded guard differs')
    _require(receipt['loaded_guard']['state_sha256']==STATE_SHA and receipt['loaded_guard']['buffers_sha256']==BUFFER_SHA,
        'Prior frozen untrained state/buffer identity differs')
    scope_prefix=Path(pins['scope_manifest']['path']).parent.as_posix()
    case_prefix=scope_prefix+'/case';probe_prefix=case_prefix+'/output/'+pixel_plan['outputs']['probe_id']
    expected_paths=dict(case_manifest=case_prefix+'/manifest.json',pixel_plan=case_prefix+'/pixel_plan.json',
        pixel_receipt=case_prefix+'/pixel_receipt.json',probe_manifest=probe_prefix+'/manifest.json',probe_descriptor=probe_prefix+'/probe.json')
    records={row['name']:row for row in probe['records']};input_pins={name:records['input/'+name]['sha256'] for name in ('frames','frame_mask','frame_times_s','labels')}
    for role,name in (('base_frames','input/frames'),('gradient','gradient/frames')):
        row=records[name];expected_paths[role]=probe_prefix+'/'+row['key']
        _require(row['bytes']==FRAME_BYTES and row['sha256']==pins[role]['sha256'],'Prior base/gradient descriptor pin differs')
    for role,path in expected_paths.items():
        _require(pins[role]['path']==path,'Prior role path differs from original39-member layout: '+role)
        member=path[len(scope_prefix)+1:]
        _same(scope[member],{k:pins[role][k] for k in ('bytes','sha256')},'Prior role/outer scope manifest row differs')
        if role!='case_manifest':
            _same(case[path[len(case_prefix)+1:]],{k:pins[role][k] for k in ('bytes','sha256')},'Prior role/case manifest row differs')
        if role in ('probe_descriptor','base_frames','gradient'):
            _same(probe_manifest[path[len(probe_prefix)+1:]],{k:pins[role][k] for k in ('bytes','sha256')},'Prior role/probe manifest row differs')
    _require(receipt['probe_record']['manifest_sha256']==pins['probe_manifest']['sha256']
        and receipt['probe_record']['probe_sha256']==pins['probe_descriptor']['sha256'],'Prior receipt/probe pin differs')
    _join_prior_probe(probe,receipt)
    _same(receipt['probe_record']['input_records_sha256'],input_pins,'Prior fixed input4 pin projection differs')
    _same(pixel_plan['sample'],{k:plan['sample'][k] for k in ('sample_id','partition','label_index')},'Prior sample/label differs')
    context=probe['context']
    _require(context['sample_id']==plan['sample']['sample_id'] and context['partition']=='train' and context['origin']=='synthetic_fixture'
        and context['target_index']==1 and context['target_class']=='hap' and context['frame_mask']==[[True,True]],'Prior fixed target/TT context differs')
    _require(receipt['checkpoint']['sha256']==case_report['checkpoint_current_file_readback']['observed_file_sha256']
        and receipt['checkpoint']['bytes']==case_report['checkpoint_current_file_readback']['observed_file_bytes'],
        'Prior external checkpoint readback declaration differs')
    return dict(blobs=blobs,metadata=metadata,paths=paths,identities=identities,plan=pixel_plan,receipt=receipt,probe=probe,
        input_records_sha256=input_pins,checkpoint=receipt['checkpoint'])


def _prior_reference(plan,prior):
    return dict(schema_version=1,prior_pixel=plan['prior_pixel'],sample=plan['sample'],target=plan['target'],expected_model=plan['expected_model'],
        input_records_sha256=prior['input_records_sha256'],gradient_sha256=plan['prior_pixel']['gradient']['sha256'],
        prior_scope_manifest_sha256=plan['prior_pixel']['scope_manifest']['sha256'],prior_case_manifest_sha256=plan['prior_pixel']['case_manifest']['sha256'],
        prior_probe_manifest_sha256=plan['prior_pixel']['probe_manifest']['sha256'],prior_readback_sha256=plan['prior_pixel']['independent_readback']['sha256'],
        saved_gradient_is_unverified_candidate=True,previous_product_readers_invoked=0)


def _same_saved_metric(saved,expected):
    _same(saved,expected,'Saved exact row differs from independent integer reduction or promotes an unknown provider')


def _join_preflight_inputs(rgb,prior):
    context=prior['probe']['context'];inputs=prior['input_records_sha256']
    _require(type(rgb['frame_count']) is int and rgb['frame_count']==2 and rgb['frame_mask']==[True,True]
        and all(type(v) is bool for v in rgb['frame_mask']) and type(rgb['fixed_label_index']) is int and rgb['fixed_label_index']==1,
        'New preflight fixed T2/TT/hap1 metadata differs')
    _require(type(rgb['frame_times_s']) is list and len(rgb['frame_times_s'])==2
        and all(type(v) in (int,float) and math.isfinite(v) and struct.unpack('<f',struct.pack('<f',v))[0]==v for v in rgb['frame_times_s']),
        'New preflight exact finite FP32 frame times required')
    _same(context['frame_mask'],[rgb['frame_mask']],'Current/preexisting gradient frame mask differs')
    _same(context['frame_times_s'],[rgb['frame_times_s']],'Current/preexisting gradient times differ')
    _same(context['prepared_duration_s'],rgb['prepared_duration_s'],'Current/preexisting gradient prepared duration differs')
    _require(rgb['sample_id']==context['sample_id'] and rgb['partition']==context['partition']=='train'
        and rgb['fixed_label_index']==context['target_index']==1 and context['target_class']=='hap',
        'Current/preexisting gradient sample/fixed label differs')
    _require(rgb['normalized_frames_sha256']==inputs['frames'],'New preflight original frames differ from prior gradient base')
    sides=dict(frame_mask=bytes(rgb['frame_mask']),frame_times_s=b''.join(struct.pack('<f',v) for v in rgb['frame_times_s']),labels=struct.pack('<q',1))
    for name,raw in sides.items():_require(_sha(raw)==inputs[name],'Current/preexisting gradient original sidebuffer bytes differ: '+name)


def _validate_execution_receipt(receipt,*,plan,plan_raw,prior,materializer,files,preflight,diagnostics):
    fields={'schema_version','work_package','status','plan_file_sha256','plan_semantic_sha256','file_preflight_plan_sha256','source_sha256',
        'sample','target','expected_model','checkpoint','materializer_report_sha256','loaded_guard','before_call_guard','after_call_guard',
        'outer_global_guard','reported_counts','prior_reference_sha256','diagnostics_sha256','point_record_count','pair_record_count',
        'max_seconds','elapsed_seconds','scope'}
    _require(type(receipt) is dict and set(receipt)==fields and type(receipt['schema_version']) is int and receipt['schema_version']==1
        and receipt['work_package']=='VISUAL-V0-DYADIC-DIRECTIONAL-EXECUTION-001'
        and receipt['status']=='fresh_loaded_12F0B_exact_dyadic_diagnostics_saved_all_rows_unresolved','Exact saved12F0B producer receipt required')
    expected_source=set(PIXEL_SOURCE_NAMES)|{'analysis/interpretability/visual_v0_dyadic_directional.py','analysis/interpretability/visual_v0_dyadic_execution.py'}
    source=receipt['source_sha256']
    _require(type(source) is dict and set(source)==expected_source and all(_hex(pin) for pin in source.values()),'Exact34 source pins required')
    for name,pin in prior['receipt']['source_sha256'].items():_require(source[name]==pin,'Prior/current common gradient source differs')
    for name,pin in materializer['source_sha256'].items():_require(source[name]==pin,'Materializer/current source differs')
    for name in ('sample','target','expected_model','scope'):_same(receipt[name],plan[name],'Execution receipt/plan projection differs: '+name)
    expected_pins=dict(plan_file_sha256=_sha(plan_raw),plan_semantic_sha256=_sha(canonical(plan)),file_preflight_plan_sha256=plan['file_preflight_plan']['sha256'],
        materializer_report_sha256=files['materializer_report.json']['sha256'],prior_reference_sha256=files['prior_reference.json']['sha256'],diagnostics_sha256=files['diagnostics.json']['sha256'])
    for name,pin in expected_pins.items():_require(receipt[name]==pin,'Raw versus semantic execution file pin differs: '+name)
    count=dict(loader_dispatch_attempts=1,checkpoint_loads=1,meta_constructions=1,score_attempts=12,completed_scores=12,input_backward_calls=0)
    _require(type(receipt['reported_counts']) is dict and set(receipt['reported_counts'])==set(count)
        and all(type(receipt['reported_counts'][name]) is int and receipt['reported_counts'][name]==n for name,n in count.items()),'Exact typed1load/1meta/12score/0B declarations required')
    _require(type(receipt['point_record_count']) is int and receipt['point_record_count']==12 and type(receipt['pair_record_count']) is int
        and receipt['pair_record_count']==6,'Exact12points/6pairs receipt required')
    cp=receipt['checkpoint'];old=prior['checkpoint']
    _require(type(cp) is dict and set(cp)=={'sha256','bytes','identity_before','identity_after','final_sha256'}
        and cp['sha256']==cp['final_sha256']==old['sha256'] and type(cp['bytes']) is int and cp['bytes']==old['bytes']
        and type(cp['identity_before']) is list and len(cp['identity_before'])==5
        and all(type(v) is int and v>=0 for v in cp['identity_before']) and cp['identity_before'][2]==cp['bytes']
        and type(cp['identity_after']) is list and len(cp['identity_after'])==5 and all(type(v) is int and v>=0 for v in cp['identity_after'])
        and cp['identity_after']==cp['identity_before'],'Stable original checkpoint hash/identity declarations required')
    _require(materializer['checkpoint']['sha256']==cp['sha256'] and materializer['checkpoint']['bytes']==cp['bytes']
        and materializer['materialization']['torch_load_calls']==materializer['materialization']['materialized_meta_branch_constructions']==1
        and materializer['materialization']['fixture_CPU_branch_constructions']==0,'One fresh strict mapped meta declaration required')
    for name in ('loaded_guard','before_call_guard','after_call_guard'):
        guard=receipt[name]
        _require(type(guard) is dict and set(guard)=={'model_identity_token','state_sha256','buffers_sha256'}
            and type(guard['model_identity_token']) is int and guard['model_identity_token']>0
            and guard['state_sha256']==STATE_SHA and guard['buffers_sha256']==BUFFER_SHA,'Fixed source-loaded state/buffer guard required')
    _same(receipt['loaded_guard'],receipt['before_call_guard'],'Fresh model guard drifted before scores')
    _same(receipt['loaded_guard'],receipt['after_call_guard'],'Fresh model guard drifted after scores')
    outer=receipt['outer_global_guard']
    _require(type(outer) is dict and set(outer)=={'before','after'} and all(type(outer[side]) is dict and set(outer[side])==set(GUARD_NAMES)
        and all(_hex(pin) for pin in outer[side].values()) for side in ('before','after')),'Exact10 global guards required')
    _same(outer['before'],outer['after'],'Fresh12score outer global guard drift')
    _require(outer['before']['state_sha256']==STATE_SHA and outer['before']['buffers_sha256']==BUFFER_SHA,'Fresh global guard not bound to saved gradient model')
    _require(type(receipt['elapsed_seconds']) in (int,float) and type(receipt['max_seconds']) in (int,float)
        and math.isfinite(receipt['elapsed_seconds']) and math.isfinite(receipt['max_seconds'])
        and 0<=receipt['elapsed_seconds']<=receipt['max_seconds']<=120,'Finite producer cooperative duration required')
    file_plan=validate_visual_v0_pipeline_plan(_json(preflight['plan_snapshot.json']))
    preflight_metadata={name:raw if name=='plan_snapshot.json' else _json(raw) for name,raw in preflight.items() if name!='manifest.json'}
    joined=_join_preflight(file_plan,preflight['plan_snapshot.json'],preflight_metadata,materializer,cp['sha256'],cp['bytes'])
    for name in PREFLIGHT_SOURCE_NAMES:_require(joined['report']['source_sha256'][name]==source[name],'Preflight/current source differs')
    _join_preflight_inputs(joined['rgb'],prior)
    _same(file_plan['sample'],prior['plan']['sample'],'New zero-call file preflight target/sample differs')


def verify_visual_v0_dyadic_directional(directory,*,expected_manifest_sha256,expected_prior_scope_manifest_sha256,
        expected_prior_readback_sha256,project_root=None,max_seconds=120):
    """Read one NEW35-member diagnostic case, never replay old product consumers.

    Prior base/gradient bytes are explicit readonly inputs. Checkpoint bytes
    are not opened; loader/final-checkpoint and OS lifecycle remain producer
    declarations bound to the externally pinned prior report, not attestation.
    """
    _require(_hex(expected_manifest_sha256) and _hex(expected_prior_scope_manifest_sha256) and _hex(expected_prior_readback_sha256)
        and type(max_seconds) in (int,float) and math.isfinite(max_seconds) and 0<max_seconds<=120,
        'External case/prior pins and finite cooperative reader deadline required')
    started=time.monotonic()
    def deadline():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Independent dyadic saved readback deadline exceeded')
    root=Path(directory).absolute();_unlinked(root,directory=True)
    marker,marker_identity=_stable(root/'manifest.json',128*1024,deadline)
    _require(_sha(marker)==expected_manifest_sha256,'External diagnostic manifest differs')
    files=_manifest(marker);seen={'manifest.json':marker_identity}
    def member(name,maximum=MAX_JSON_BYTES):
        _require(name in files,'Diagnostic member missing: '+name)
        blob,identity=_read_pinned(root/name,files[name],deadline,maximum=maximum);seen[name]=identity
        return blob
    plan_raw=member('diagnostic_plan.json');plan=validate_plan(_json(plan_raw));specs=_point_specs()
    expected=CASE_TOP|{'preflight/'+name for name in PREFLIGHT}|{s[key] for s in specs for key in ('point_path','score_path')}
    _require(len(expected)==35 and set(files)==expected,'Exact35-member diagnostic closure required')
    initial=_inventory(root,expected|{'manifest.json'})
    _require(all(initial[n]==identity for n,identity in seen.items()) and all(initial[n][2]==row['bytes'] for n,row in files.items()),
        'Diagnostic initial member identity/size differs')
    materializer=validate_materializer_report(_json(member('materializer_report.json')))
    _require(materializer['mode']==REAL_MODE,'Original B16 state-only materializer geometry required')
    prior=_read_prior(plan,project_root=Path(__file__).resolve().parents[2] if project_root is None else project_root,
        expected_scope_sha256=expected_prior_scope_manifest_sha256,expected_readback_sha256=expected_prior_readback_sha256,deadline=deadline)
    reference=_json(member('prior_reference.json'));_same(reference,_prior_reference(plan,prior),'Prior input/gradient reference binding differs')
    preflight={name:member('preflight/'+name) for name in PREFLIGHT};preflight_files=_manifest(preflight['manifest.json'])
    _require(set(preflight_files)==PREFLIGHT-{'manifest.json'},'Exact5 preflight metadata plus marker required')
    for name,row in preflight_files.items():_same(row,files['preflight/'+name],'Preflight inner/outer member row differs')
    _require(_sha(preflight['plan_snapshot.json'])==plan['file_preflight_plan']['sha256']
        and len(preflight['plan_snapshot.json'])==plan['file_preflight_plan']['bytes'],'Zero-call file preflight plan binding differs')
    _same({k:plan['file_preflight_plan'][k] for k in ('bytes','sha256','usage')},
        {k:prior['plan']['file_preflight_plan'][k] for k in ('bytes','sha256','usage')},'Prior/new zero-call file plan binding differs')
    diagnostics=_json(member('diagnostics.json'));receipt=_json(member('execution_receipt.json'))
    point_records=[];rebuilt_rows=[]
    for pair in range(0,12,2):
        payloads={};scores={}
        for specification in specs[pair:pair+2]:
            point=member(specification['point_path'],FRAME_BYTES);score=member(specification['score_path'],16)
            _require(len(point)==FRAME_BYTES and len(score)==16,'Exact T2 point and4 FP32 score bytes required')
            score_words=list(_words(score))
            for word in score_words:fp32_integer(word)
            record=dict(specification,point_bytes=len(point),point_sha256=_sha(point),score_bytes=16,score_sha256=_sha(score),
                score_words_le_hex=[struct.pack('<I',word).hex() for word in score_words])
            point_records.append(record);payloads[specification['side']]=point;scores[specification['side']]=score_words[1]
        specification=specs[pair]
        rebuilt_rows.append(independent_pair_metrics(prior['blobs']['base_frames'],prior['blobs']['gradient'],payloads['plus'],payloads['minus'],
            frame_mask=[True,True],seed=specification['seed'],h=specification['h'],plus_score_word=scores['plus'],minus_score_word=scores['minus'],deadline=deadline))
    expected_diagnostics=dict(schema_version=1,plan_file_sha256=_sha(plan_raw),fixed_target=plan['target'],
        prior_gradient_sha256=plan['prior_pixel']['gradient']['sha256'],points=point_records,rows=rebuilt_rows,
        unknown_providers=_unknown_providers(),interpretation=_interpretation(),scope=_scope_flags(),status=STATUS,
        gradient_numerical_quality_qualified=False)
    _same_saved_metric(diagnostics,expected_diagnostics)
    _validate_execution_receipt(receipt,plan=plan,plan_raw=plan_raw,prior=prior,materializer=materializer,
        files=files,preflight=preflight,diagnostics=diagnostics)
    _require(_inventory(root,expected|{'manifest.json'})==initial,'Diagnostic case closure/identity changed')
    _require(_stable(root/'manifest.json',128*1024,deadline)[0]==marker,'Diagnostic manifest changed')
    from .visual_v0_loaded_scope_readback import _identity
    for role,path in prior['paths'].items():
        _unlinked(path);_require(_identity(path.stat())==prior['identities'][role],'Readonly prior input changed during diagnostic readback')
    deadline()
    return dict(schema_version=1,work_package=WORK_PACKAGE,status='exact_saved_dyadic_arithmetic_and_software_points_verified_all_rows_unresolved',
        expected_manifest_sha256=expected_manifest_sha256,plan_file_sha256=_sha(plan_raw),prior_scope_manifest_sha256=expected_prior_scope_manifest_sha256,
        prior_independent_readback_sha256=expected_prior_readback_sha256,saved_member_count=35,total_saved_member_bytes=sum(row['bytes'] for row in files.values()),
        sample=plan['sample'],fixed_target=plan['target'],prior_gradient_sha256=plan['prior_pixel']['gradient']['sha256'],
        prior_input_records_sha256=prior['input_records_sha256'],expected_model=plan['expected_model'],point_records=point_records,exact_rows=rebuilt_rows,
        exact_point_pairs_reconstructed=6,actual_score_vectors_saved=12,point_scalar_words_checked=12*301056,
        all_rows_unresolved=True,unresolved_row_count=6,qualified_row_count=0,unknown_providers=_unknown_providers(),
        midpoint_displacement_explicit=True,residual_is_not_pure_third_order_truncation=True,
        saved_gradient_is_unverified_candidate=True,gradient_numerical_quality_qualified=False,full_gradient_IG_ranking_or_faithfulness_verified=False,
        trained_parent_bound=False,original_media_ROI_or_AV_authenticated=False,general_resource_capacity_admitted=False,
        producer_model_or_OS_execution_independently_attested=False,checkpoint_current_file_rehashed=False,checkpoint_deserialized=False,
        prior_product_readers_invoked=0,prior_base_frames_read_passes=1,prior_gradient_read_passes=1,new_checkpoint_loads=0,new_model_constructions=0,
        new_model_forwards=0,new_input_backwards=0,reader_imported_producer_arithmetic=False,reader_imported_Torch_NumPy_or_native_broker=False,
        elapsed_seconds=time.monotonic()-started)
