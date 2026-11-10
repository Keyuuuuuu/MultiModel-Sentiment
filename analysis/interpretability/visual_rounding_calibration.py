"""Exact-Fraction calibration of a small, explicitly rounded FP32 affine program.

This is software round-to-nearest-even arithmetic, not a Torch kernel or neural
network. A priori normal-domain forward budgets never use observed score error.
The new cases do not reclassify the earlier visual directional V1 failure.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import struct
from fractions import Fraction

U=Fraction(1,2**24)
N=8
WEIGHTS=(1.,-.5,.25,-.125,.0625,.5,-.25,.125)
BASES=((4.,7.5,-2.,.25,3.25,-1.,.5,-2.5),(-3.5,-7.,1.5,.75,-.125,.5,-.25,2.))
H=(Fraction(1),Fraction(1,2),Fraction(1,4))
STD=('0.26862954','0.26130258','0.27577711')
POLICY_ID='VISUAL_EXPLICIT_FP32_AFFINE8_ROUNDING_CALIBRATION_V1'
MIN_NORMAL=Fraction(1,2**126)
MAX_F32=Fraction.from_float(struct.unpack('<f',bytes.fromhex('ffff7f7f'))[0])

def _require(value,message):
    if not value:raise ValueError(message)

def canonical_json(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')

def encode_fraction(value):
    value=Fraction(value)
    return dict(numerator=str(value.numerator),denominator=str(value.denominator))

def decode_fraction(value):
    if isinstance(value,Fraction):return value
    if type(value) is dict and set(value)=={'numerator','denominator'}:
        _require(type(value['numerator']) is str and type(value['denominator']) is str,'String numerator/denominator required')
        return Fraction(int(value['numerator']),int(value['denominator']))
    if type(value) is int:return Fraction(value)
    if type(value) is float and math.isfinite(value):return Fraction.from_float(value)
    raise ValueError('Finite exact numeric value or fraction record required')

def _from_bits(bits):return struct.unpack('<f',struct.pack('<I',bits))[0]
def _bits(value):return struct.unpack('<I',struct.pack('<f',value))[0]

def round_fraction_to_fp32_bits(value):
    """Select nearest finite F32 by exact distances, including tie-to-even.

    Binary64 is only a candidate locator. Checking its two adjacent F32 values
    avoids Fraction->binary64->binary32 double rounding at midpoint boundaries.
    Normal-or-zero input is required; overflow and subnormal domains are absent.
    """
    value=decode_fraction(value)
    _require(value==0 or MIN_NORMAL<=abs(value)<=MAX_F32,'Normal finite or exact-zero rounding domain required')
    if value==0:return 0
    approximate=float(value)
    try:center=_bits(approximate)
    except (OverflowError,struct.error) as error:raise ValueError('Outside finite F32 domain') from error
    candidates=[]
    for bits in (center-1,center,center+1):
        if 0<=bits<=0xffffffff:
            number=_from_bits(bits)
            if math.isfinite(number):
                candidates.append((abs(Fraction.from_float(number)-value),bits&1,bits))
    _require(bool(candidates),'No finite F32 rounding candidate')
    return min(candidates)[2]

def round_fraction_to_fp32(value):
    return Fraction.from_float(_from_bits(round_fraction_to_fp32_bits(value)))

def default_calibration_policy():
    return dict(schema_version=1,policy_id=POLICY_ID,work_package='VISUAL-ROUNDING-CALIBRATION-001',
        family='explicit_FP32_affine_8d_v1',dimension=8,weights=list(WEIGHTS),bias=1.,
        cases=[dict(case_id='synthetic-scalar-affine-005',base=list(BASES[0])),
               dict(case_id='synthetic-scalar-affine-006',base=list(BASES[1]))],
        channels=[0,1,2,0,1,2,0,1],CLIP_std_decimal_strings=list(STD),
        direction_names=['all_positive_quantum','weight_sign_quantum'],
        direction_quantum='nearest_F32_of_exact_decimal_1_over_255_std',
        h_values=[1.,.5,.25],point_order='case_then_direction_then_h_then_plus_minus',
        program='acc=RN32(b); for_i: p=RN32(a_i*x_i); acc=RN32(acc+p); no_FMA',
        rounding='software_exact_Fraction_nearest_FP32_ties_to_even',
        signed_zero_bit_semantics_covered=False,numeric_zero_only=True,
        input_domain_minimum_absolute=1/64,input_domain_maximum_absolute=16.,
        coefficients_bias_and_inputs_exact_FP32=True,all_exact_and_rounded_intermediates_normal_or_zero=True,
        forward_budget='gamma_(2n+1)*(abs(b)+sum(abs(a_i*x_i)))',
        unit_roundoff=encode_fraction(U),gamma_operation_allowance=17,
        budget_computed_before_score=True,budget_uses_observed_score_error=False,
        runtime_identifiability_multiplier=32,pre_score_signal_margin_multiplier=34,
        negative_gradient_gain=1.5,negative_control_reuses_new_points_without_score_evaluation=True,
        guaranteed_negative_separation='abs((gain-1)*D_exact)>2*FD_error_budget',
        agreement='abs(FD-candidate_gradient_dot_effective)<=FD_error_budget',
        curvature_Hessian_bound=0.,curvature_third_derivative_bound=0.,
        affine_midpoint_shift_contribution_exactly_zero=True,
        stability_is_not_a_substitute_for_point_agreement=True,
        expected_software_FP32_score_evaluations=26,expected_exact_affine_oracle_evaluations=26,
        expected_point_pairs=12,expected_positive_pair_decisions=12,expected_negative_pair_decisions=12,
        neural_model_forwards=0,input_backwards=0,old_V1_or_R1_reclassification=False,
        trained_parent_or_real_CLIP_rounding_budget_available=False,real_visual_numeric_admission=False,
        full_gradient_IG_ranking_faithfulness_ROI_AV_certificate=False,execution_authorized=False)

def validate_calibration_policy(value):
    _require(type(value) is dict and canonical_json(value)==canonical_json(default_calibration_policy()),
        'Exact new affine calibration policy required; changes need a separate version')
    return default_calibration_policy()

def load_calibration_policy(path,*,expected_sha256):
    path=Path(path);_require(path.is_file() and not path.is_symlink() and path.stat().st_size<64*1024,'Bounded regular policy required')
    raw=path.read_bytes();_require(hashlib.sha256(raw).hexdigest()==expected_sha256,'External calibration policy SHA differs')
    def pairs(items):
        result={}
        for key,value in items:
            _require(key not in result,'Duplicate calibration policy key');result[key]=value
        return result
    return validate_calibration_policy(json.loads(raw,object_pairs_hook=pairs))

def _inputs(x):
    _require(type(x) in (tuple,list) and len(x)==N,'Eight explicit scalar inputs required')
    result=[]
    for value in x:
        q=decode_fraction(value)
        _require(Fraction(1,64)<=abs(q)<=16,'Declared affine input-domain bound required')
        _require(round_fraction_to_fp32(q)==q,'All affine inputs must already be exact finite F32')
        result.append(q)
    return result

def gamma_bound():return 17*U/(1-17*U)

def forward_error_budget(x,policy):
    validate_calibration_policy(policy);values=_inputs(x)
    a=[Fraction.from_float(v) for v in WEIGHTS]
    magnitude=Fraction(1)+sum(abs(w*v) for w,v in zip(a,values))
    return gamma_bound()*magnitude

def _display_up(value):
    value=Fraction(value)
    return math.nextafter(float(value),math.inf)

def evaluate_fp32_affine(x,policy):
    """One completed software-FP32 score and one exact affine oracle evaluation."""
    policy=validate_calibration_policy(policy);values=_inputs(x)
    a=[Fraction.from_float(v) for v in WEIGHTS];bias=Fraction(1)
    budget=forward_error_budget(values,policy)  # Locked before program outputs.
    accumulator=bias;steps=[]
    for index,(weight,value) in enumerate(zip(a,values)):
        exact_product=weight*value
        _require(exact_product==0 or MIN_NORMAL<=abs(exact_product)<=MAX_F32,'Multiplication left normal finite domain')
        product=round_fraction_to_fp32(exact_product)
        exact_sum=accumulator+product
        _require(exact_sum==0 or MIN_NORMAL<=abs(exact_sum)<=MAX_F32,'Addition left normal finite domain')
        rounded=round_fraction_to_fp32(exact_sum)
        for exact,actual in [(exact_product,product),(exact_sum,rounded)]:
            _require(actual==0 or MIN_NORMAL<=abs(actual)<=MAX_F32,'Rounded intermediate left normal domain')
            _require(abs(actual-exact)<=U*abs(exact),'Single-step roundoff exceeds declared normal-domain model')
        steps.append(dict(index=index,exact_product=encode_fraction(exact_product),rounded_product=encode_fraction(product),
            exact_sum=encode_fraction(exact_sum),rounded_sum=encode_fraction(rounded)))
        accumulator=rounded
    oracle=bias+sum(weight*value for weight,value in zip(a,values))
    error=abs(accumulator-oracle)
    return dict(score=float(accumulator),score_bits_hex=f'{_bits(float(accumulator)):08x}',
        score_fraction=encode_fraction(accumulator),exact_affine_oracle=encode_fraction(oracle),
        absolute_error_fraction=encode_fraction(error),forward_error_budget_fraction=encode_fraction(budget),
        forward_error_budget_float_upward=_display_up(budget),budget_computed_before_score=True,
        actual_error_not_used_to_size_budget=True,forward_error_budget_holds=error<=budget,
        all_intermediates_normal_or_zero=True,software_FP32_multiplications=8,software_FP32_additions=8,steps=steps,
        neural_model_forwards=0,input_backwards=0)

def assess_calibration_pair(row,policy):
    """Exact scalar agreement; wide/unknown budgets cannot create a pass."""
    validate_calibration_policy(policy)
    fields=('score_plus_fraction','score_minus_fraction','forward_error_plus_fraction',
        'forward_error_minus_fraction','h_fraction','candidate_gradient_dot_effective_fraction')
    _require(type(row) is dict and set(row)==set(fields),'Exact calibration scalar row fields required')
    missing=[key for key in fields if row[key] is None]
    if missing:return dict(status='unresolved_missing_evidence',missing_fields=missing,resolved=False,agreement_passed=False,
        real_visual_numeric_admission=False)
    values={key:decode_fraction(row[key]) for key in fields}
    h=values['h_fraction'];ep=values['forward_error_plus_fraction'];em=values['forward_error_minus_fraction']
    _require(h>0 and ep>=0 and em>=0,'Positive step and nonnegative forward error budgets required')
    fd=(values['score_plus_fraction']-values['score_minus_fraction'])/(2*h)
    budget=(ep+em)/(2*h);defect=abs(fd-values['candidate_gradient_dot_effective_fraction'])
    resolved=abs(fd)>32*budget;passed=resolved and defect<=budget
    return dict(status='agreement_passed' if passed else 'gradient_disagreement_detected' if resolved else 'unresolved_budget_too_wide',
        resolved=resolved,agreement_passed=passed,fd_fraction=encode_fraction(fd),
        fd_error_budget_fraction=encode_fraction(budget),resolution_threshold_fraction=encode_fraction(32*budget),
        agreement_defect_fraction=encode_fraction(defect),agreement_limit_fraction=encode_fraction(budget),
        exact_Fraction_decision=True,real_visual_numeric_admission=False)

def prepare_calibration(policy):
    """Construct all new inputs/budgets/identifiability checks before scores."""
    policy=validate_calibration_policy(policy)
    a=[Fraction.from_float(v) for v in WEIGHTS]
    quantum=[round_fraction_to_fp32(Fraction(1)/(255*Fraction(s))) for s in STD]
    directions=[[quantum[c] for c in policy['channels']],
        [quantum[c]*(1 if w>0 else -1) for c,w in zip(policy['channels'],a)]]
    cases=[];pairs=[]
    for case in policy['cases']:
        x=_inputs(case['base']);cases.append(dict(case_id=case['case_id'],base_fraction=[encode_fraction(v) for v in x]))
        for direction_index,direction in enumerate(directions):
            for h in H:
                offset=[round_fraction_to_fp32(h*v) for v in direction]
                plus=[round_fraction_to_fp32(v+delta) for v,delta in zip(x,offset)]
                minus=[round_fraction_to_fp32(v-delta) for v,delta in zip(x,offset)]
                _inputs(plus);_inputs(minus)
                effective=[(p-m)/(2*h) for p,m in zip(plus,minus)]
                midpoint=[(p+m)/2-v for p,m,v in zip(plus,minus,x)]
                ep=forward_error_budget(plus,policy);em=forward_error_budget(minus,policy);budget=(ep+em)/(2*h)
                true_dot=sum(w*d for w,d in zip(a,effective));corrupt_dot=Fraction(3,2)*true_dot
                guaranteed_signal=abs(true_dot)>34*budget
                guaranteed_separation=abs(corrupt_dot-true_dot)>2*budget
                pairs.append(dict(case_id=case['case_id'],direction_index=direction_index,h_fraction=encode_fraction(h),
                    x_plus_fraction=[encode_fraction(v) for v in plus],x_minus_fraction=[encode_fraction(v) for v in minus],
                    nominal_direction_fraction=[encode_fraction(v) for v in direction],
                    effective_direction_fraction=[encode_fraction(v) for v in effective],midpoint_shift_fraction=[encode_fraction(v) for v in midpoint],
                    forward_error_plus_fraction=encode_fraction(ep),forward_error_minus_fraction=encode_fraction(em),
                    fd_error_budget_fraction=encode_fraction(budget),true_gradient_dot_effective_fraction=encode_fraction(true_dot),
                    corrupted_gradient_dot_effective_fraction=encode_fraction(corrupt_dot),
                    pre_score_signal_margin_fraction=encode_fraction(abs(true_dot)-34*budget),
                    guaranteed_runtime_identifiability_from_34_budget_margin=guaranteed_signal,
                    guaranteed_gain1p5_negative_separation=guaranteed_separation,
                    affine_midpoint_shift_contribution_fraction=encode_fraction(Fraction(0)),
                    midpoint_zero_contribution_justified_by_constant_gradient_not_assumed_for_nonlinear_models=True))
    return dict(schema_version=1,work_package='VISUAL-ROUNDING-CALIBRATION-PREREGISTRATION-001',policy_id=POLICY_ID,
        cases=cases,pairs=pairs,all_pre_score_identifiability_checks_passed=all(p['guaranteed_runtime_identifiability_from_34_budget_margin'] for p in pairs),
        all_pre_score_gain_controls_separable=all(p['guaranteed_gain1p5_negative_separation'] for p in pairs),
        software_FP32_score_evaluations=0,observed_score_errors_used=False,
        neural_model_forwards=0,input_backwards=0,old_V1_R1_reclassified=False,real_visual_numeric_admission=False)

def run_calibration(policy,*,plan=None):
    policy=validate_calibration_policy(policy);expected=prepare_calibration(policy)
    if plan is None:plan=expected
    _require(canonical_json(plan)==canonical_json(expected),'Pre-registered calibration plan differs')
    bases=[];pairs=[];evaluations=0;coverage=[]
    for case in plan['cases']:
        result=evaluate_fp32_affine([decode_fraction(v) for v in case['base_fraction']],policy)
        bases.append(dict(case_id=case['case_id'],evaluation=result));evaluations+=1;coverage.append(result['forward_error_budget_holds'])
    for pair in plan['pairs']:
        plus=evaluate_fp32_affine([decode_fraction(v) for v in pair['x_plus_fraction']],policy)
        minus=evaluate_fp32_affine([decode_fraction(v) for v in pair['x_minus_fraction']],policy)
        evaluations+=2;coverage.extend([plus['forward_error_budget_holds'],minus['forward_error_budget_holds']])
        _require(plus['forward_error_budget_fraction']==pair['forward_error_plus_fraction']
            and minus['forward_error_budget_fraction']==pair['forward_error_minus_fraction'],'Pre-score error budget changed')
        row=dict(score_plus_fraction=plus['score_fraction'],score_minus_fraction=minus['score_fraction'],
            forward_error_plus_fraction=pair['forward_error_plus_fraction'],forward_error_minus_fraction=pair['forward_error_minus_fraction'],
            h_fraction=pair['h_fraction'],candidate_gradient_dot_effective_fraction=pair['true_gradient_dot_effective_fraction'])
        positive=assess_calibration_pair(row,policy)
        negative=assess_calibration_pair(dict(row,candidate_gradient_dot_effective_fraction=pair['corrupted_gradient_dot_effective_fraction']),policy)
        pairs.append(dict(pair,score_plus=plus,score_minus=minus,positive_assessment=positive,negative_gain1p5_assessment=negative))
    _require(evaluations==26,'Fixed new calibration evaluation count differs')
    positive_pass=sum(p['positive_assessment']['agreement_passed'] for p in pairs)
    negative_reject=sum(p['negative_gain1p5_assessment']['status']=='gradient_disagreement_detected' for p in pairs)
    return dict(schema_version=1,work_package='VISUAL-ROUNDING-CALIBRATION-001',policy_id=POLICY_ID,
        status='new_scalar_calibration_completed' if all(coverage) and positive_pass==12 and negative_reject==12 else 'new_scalar_calibration_not_passed',
        base_evaluations=bases,pairs=pairs,
        summary=dict(software_FP32_score_evaluations=evaluations,exact_affine_oracle_evaluations=evaluations,
            forward_budget_coverage_evaluations=sum(coverage),positive_pairs=12,positive_pairs_passed=positive_pass,
            negative_pairs=12,negative_pairs_detected=negative_reject,
            positive_unresolved_pairs=sum(not p['positive_assessment']['resolved'] for p in pairs),
            negative_unresolved_pairs=sum(not p['negative_gain1p5_assessment']['resolved'] for p in pairs),
            gain_control_extra_score_evaluations=0),
        all_pre_score_identifiability_checks_passed=plan['all_pre_score_identifiability_checks_passed'],
        all_pre_score_gain_controls_separable=plan['all_pre_score_gain_controls_separable'],
        only_explicit_software_FP32_scalar_program=True,neural_model_forwards=0,input_backwards=0,
        no_Torch_NumPy_or_media_or_checkpoint_import_or_read=True,old_V1_R1_reclassified=False,
        smooth_affine_gradient_is_not_derivative_of_discrete_FP32_rounding_program=True,
        affine_curvature_zero_not_transferable_to_nonlinear_models=True,
        trained_parent_or_real_CLIP_rounding_budget_available=False,real_visual_numeric_admission=False,
        full_gradient_IG_ranking_faithfulness_ROI_AV_certificate=False,execution_authorized=False)
