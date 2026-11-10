"""Locked patch-coherent RGB-LSB directional engineering checks, stdlib only.

These finite scalar rules do not authenticate supplied point scores or input
bytes, a gradient's provenance, a real parent, an entire gradient, IG or ranking.
The ULP terms describe FP32 score representation, not a formal forward-error
bound for a neural network. Original media edits and execution are absent.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import re
import struct

CLIP_STD=(.26862954,.26130258,.27577711)
SEEDS=(2026110601,2026110602)
H_VALUES=(1.,.5,.25)
GRID=14
PATCH_SIDE=16
SIDE=224
MAX_FRAMES=16
POLICY_ID='VISUAL_V0_PATCH_RGB_LSB_DIRECTIONAL_ENGINEERING_V1'
ROW_FIELDS={
    'direction_index','h','score_plus','score_minus',
    'gradient_dot_effective_direction','nominal_direction_l2',
    'effective_direction_error_l2','input_plus_sha256','input_minus_sha256',
}
_POLICY=dict(
    schema_version=1,policy_id=POLICY_ID,work_package='VISUAL-V0-DIRECTIONAL-PROTOCOL-001',
    status='locked_engineering_finite_checks_not_real_visual_admission',
    planned_classes=['ang','hap','neu','sad'],target_quantity='fixed_initial_input_label_logit',
    direction_count=2,direction_seeds=list(SEEDS),
    direction_kind='patch_coherent_Rademacher_SHA256_counter_lsb_first_v1',
    direction_index_order='frame_channel_patchrow_patchcolumn',
    prepared_image_side=SIDE,patch_side=PATCH_SIDE,patch_grid=[GRID,GRID],maximum_frames=MAX_FRAMES,
    signs_returned_as='bytes_of_0_or_1_to_expand_to_minus1_or_plus1',
    invalid_frames_have_generated_signs_but_offset_must_be_zero=True,
    CLIP_std=list(CLIP_STD),normalized_quantum='1/(255*CLIP_std[channel])',
    h_values_raw_RGB_LSB=list(H_VALUES),all_three_steps_are_assessment=True,
    clipping_requantization_or_renormalization=False,
    perturbation_domain='continuous_normalized_FP32_model_input_not_physical_RGB_media_edit',
    point_order='direction_then_h_then_plus_minus',finite_difference_points=12,
    maximum_total_forward_calls=14,maximum_input_backward_calls=1,
    effective_direction_definition='(x_plus_FP32_minus_x_minus_FP32)/(2*h)_computed_in_FP64',
    representability_error_l2_maximum_fraction_of_nominal_l2=1/1024,
    fp32_score_ulp='maximum_finite_adjacent_gap_including_binade_boundaries',
    score_ulp_floor='(ulp(score_plus)+ulp(score_minus))/(2*h)',
    resolution_multiplier=32.,agreement_ulp_multiplier=4.,agreement_relative_tolerance=1/64,
    stability_measure='pairwise_spread_of_FD_minus_gradient_dot_effective_direction',
    stability_ulp_multiplier=4.,stability_relative_tolerance=1/128,
    raw_FD_spread_is_diagnostic_only=True,
    ULP_budget_and_relative_rules_are_preregistered_engineering_heuristics_not_formal_error_bounds=True,
    actual_input_and_score_or_gradient_source_authenticated=False,
    trained_parent_bound=False,real_visual_numeric_admission=False,
    full_gradient_IG_ranking_faithfulness_ROI_AV_certificate=False,
    execution_authorized=False,
)

def _require(value,message):
    if not value:raise ValueError(message)

def canonical_json(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')

def default_visual_directional_policy():
    return json.loads(canonical_json(_POLICY))

def validate_visual_directional_policy(policy):
    _require(type(policy) is dict and canonical_json(policy)==canonical_json(_POLICY),
        'Exact locked visual patch/LSB engineering policy required; new rules need a new version')
    return default_visual_directional_policy()

def load_visual_directional_policy(path,*,expected_sha256):
    _require(type(expected_sha256) is str and re.fullmatch('[0-9a-f]{64}',expected_sha256) is not None,
        'External visual policy SHA256 required')
    path=Path(path)
    _require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=32*1024,
        'Bounded regular policy JSON required')
    raw=path.read_bytes();_require(hashlib.sha256(raw).hexdigest()==expected_sha256,'Visual policy SHA differs')
    def pairs(items):
        value={}
        for key,item in items:
            _require(key not in value,'Duplicate policy JSON keys refused')
            value[key]=item
        return value
    return validate_visual_directional_policy(json.loads(raw,object_pairs_hook=pairs))

def normalized_channel_quantum():
    """Declared continuous normalized-input step for one raw RGB8-bit LSB."""
    return tuple(1/(255*std) for std in CLIP_STD)

def patch_rademacher_signs(seed,frame_count):
    """Return version-independent bytes0/1 in T,C,patchrow,patchcol order.

    Caller expands each sign over its16x16 patch and zeros invalid-frame offsets.
    The seed is one of the two locked seeds; no search for a favorable seed exists.
    """
    _require(type(seed) is int and seed in SEEDS,'One of two locked visual direction seeds required')
    _require(type(frame_count) is int and 1<=frame_count<=MAX_FRAMES,'One to16 declared frames required')
    count=frame_count*3*GRID*GRID;result=bytearray();counter=0
    prefix=b'visual-v0-patch-rademacher-v1\0'+seed.to_bytes(8,'little')
    while len(result)<count:
        digest=hashlib.sha256(prefix+counter.to_bytes(8,'little')).digest()
        for value in digest:
            result.extend((value>>bit)&1 for bit in range(8))
        counter+=1
    return bytes(result[:count])

def _finite(value):return type(value) in (int,float) and math.isfinite(value)

def _score(value):
    _require(_finite(value),'Finite FP32 score scalar required')
    try:rounded=struct.unpack('<f',struct.pack('<f',value))[0]
    except (OverflowError,struct.error) as error:raise ValueError('Score outside finite FP32') from error
    _require(math.isfinite(rounded) and rounded==value,'Scores must be exact decoded FP32 values')
    return rounded

def fp32_score_ulp(value):
    """Largest finite neighboring spacing; conservatively handles powers of2."""
    value=_score(value);bits=struct.unpack('<I',struct.pack('<f',value))[0]
    neighbors=[]
    # Adjacent raw-bit patterns are numeric neighbors away from +/-zero.
    if value==0:return 2.**-149
    for other_bits in (bits-1,bits+1):
        if 0<=other_bits<=0xffffffff:
            other=struct.unpack('<f',struct.pack('<I',other_bits))[0]
            if math.isfinite(other) and other!=value:neighbors.append(abs(other-value))
    _require(bool(neighbors),'Finite FP32 neighbor spacing required')
    return max(neighbors)

def _validate_rows(rows):
    _require(type(rows) is list and len(rows)==6,'Two directions times three step-pair rows required')
    for row,(direction,h) in zip(rows,[(d,h) for d in range(2) for h in H_VALUES]):
        _require(type(row) is dict and set(row)==ROW_FIELDS,'Exact visual scalar row fields required')
        _require(type(row['direction_index']) is int and row['direction_index']==direction
            and _finite(row['h']) and row['h']==h,'Canonical direction/step row order required')
        _score(row['score_plus']);_score(row['score_minus'])
        _require(_finite(row['gradient_dot_effective_direction'])
            and _finite(row['nominal_direction_l2']) and row['nominal_direction_l2']>0
            and _finite(row['effective_direction_error_l2']) and row['effective_direction_error_l2']>=0,
            'Finite declared effective gradient and nonnegative step-error norms required')
        for key in ('input_plus_sha256','input_minus_sha256'):
            _require(type(row[key]) is str and re.fullmatch('[0-9a-f]{64}',row[key]) is not None,
                'Explicit point-byte SHA declaration required')
        _require(row['input_plus_sha256']!=row['input_minus_sha256'],'Plus/minus input bytes must be declared distinct')

def assess_visual_directional_points(rows,policy):
    """Evaluate supplied scalars only; source truth and execution stay unverified."""
    policy=validate_visual_directional_policy(policy);_validate_rows(rows)
    points=[]
    for row in rows:
        h=float(row['h']);fd=(row['score_plus']-row['score_minus'])/(2*h)
        effective=float(row['gradient_dot_effective_direction'])
        floor=(fp32_score_ulp(row['score_plus'])+fp32_score_ulp(row['score_minus']))/(2*h)
        resolved=abs(fd)>policy['resolution_multiplier']*floor
        representation=row['effective_direction_error_l2']<=row['nominal_direction_l2']*policy['representability_error_l2_maximum_fraction_of_nominal_l2']
        tolerance=policy['agreement_ulp_multiplier']*floor+policy['agreement_relative_tolerance']*max(abs(fd),abs(effective))
        error=abs(fd-effective)
        agreement=error<=tolerance if resolved and representation else None
        point=dict(row,finite_difference=fd,gradient_dot_effective_direction=effective,
            score_ulp_floor=floor,resolution_threshold=policy['resolution_multiplier']*floor,
            resolved=resolved,representability_passed=representation,
            agreement_error=error,agreement_tolerance=tolerance,agreement_passed=agreement,
            residual_FD_minus_effective=fd-effective,
            status='excluded_input_representability' if not representation else 'unresolved_score_floor' if not resolved
                else 'agreement_passed' if agreement else 'gradient_direction_mismatch')
        points.append(point)
    directions=[]
    for direction in range(2):
        selected=[p for p in points if p['direction_index']==direction]
        ready=all(p['resolved'] and p['representability_passed'] for p in selected)
        comparisons=[]
        if ready:
            for i,a in enumerate(selected):
                for b in selected[i+1:]:
                    spread=abs(a['residual_FD_minus_effective']-b['residual_FD_minus_effective'])
                    tolerance=policy['stability_ulp_multiplier']*(a['score_ulp_floor']+b['score_ulp_floor'])+policy['stability_relative_tolerance']*max(abs(a['gradient_dot_effective_direction']),abs(b['gradient_dot_effective_direction']))
                    comparisons.append(dict(h_first=a['h'],h_second=b['h'],residual_spread=spread,
                        stability_tolerance=tolerance,passed=spread<=tolerance))
        stable=all(p['passed'] for p in comparisons) if ready else None
        directions.append(dict(direction_index=direction,all_rows_resolved_and_representable=ready,
            residual_step_stability_passed=stable,comparisons=comparisons,
            raw_FD_spread_diagnostic=max(p['finite_difference'] for p in selected)-min(p['finite_difference'] for p in selected),
            finite_declared_checks_passed=ready and stable is True and all(p['agreement_passed'] is True for p in selected)))
    unresolved=sum(not p['resolved'] for p in points)
    representation_failures=sum(not p['representability_passed'] for p in points)
    mismatches=sum(p['agreement_passed'] is False for p in points)
    unstable=sum(d['residual_step_stability_passed'] is False for d in directions)
    passed=all(d['finite_declared_checks_passed'] for d in directions)
    return dict(schema_version=1,work_package='VISUAL-V0-DIRECTIONAL-DECLARED-CHECKS-001',policy_id=POLICY_ID,
        status='provided_finite_checks_passed' if passed else 'provided_finite_checks_not_passed',
        finite_declared_checks_passed=passed,points=points,directions=directions,
        unresolved_row_count=unresolved,representability_failure_count=representation_failures,
        gradient_mismatch_row_count=mismatches,unstable_direction_count=unstable,
        source_points_declared_SHA_only_not_reread=True,provided_scalar_truth_authenticated=False,
        target_quantity='fixed_initial_input_label_logit',numerical_scope='two_patch_coherent_directions_three_RGB_LSB_steps_only',
        ULP_terms_are_not_network_forward_error_bounds=True,
        real_parent_bound=False,actual_gradient_source_authenticated=False,real_visual_numeric_admission=False,
        full_gradient_IG_ranking_faithfulness_ROI_AV_certificate=False,execution_authorized=False,
        model_or_tensor_or_media_imported_or_called=False)
