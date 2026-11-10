"""Exact-rational composition of declared finite-difference error envelopes.

The Hessian bound must hold from base x to point midpoint m; the third-derivative
bound must hold on the x-minus/x-plus segment. These assumptions and forward
error bounds are caller declarations, never a model/source/real-quality proof.
Unknown bounds are not zero. All decisions use Fraction, not display floats.
"""
from fractions import Fraction
import math

INPUTS=('h','forward_error_plus','forward_error_minus','midpoint_norm_upper',
    'effective_direction_norm_upper','hessian_operator_norm_upper','third_derivative_operator_norm_upper')

def _require(value,message):
    if not value:raise ValueError(message)

def _fraction(value,*,positive=False):
    _require(type(value) in (int,float,Fraction),'Finite integer, binary64 value or exact Fraction required')
    if type(value) is float:_require(math.isfinite(value),'Nonfinite declaration refused')
    number=Fraction(value)
    _require(number>0 if positive else number>=0,'Positive h / nonnegative error-bound declarations required')
    _require(number.numerator.bit_length()<=4096 and number.denominator.bit_length()<=4096,'Bounded rational declaration required')
    return number

def fraction_record(value):
    if value is None:return None
    _require(type(value) is Fraction and value.numerator.bit_length()<=4096
        and value.denominator.bit_length()<=4096,'Bounded rational record required; derived expressions may not exceed4096bits')
    return dict(numerator=str(value.numerator),denominator=str(value.denominator))

def fraction_from_record(value):
    _require(type(value) is dict and set(value)=={'numerator','denominator'}
        and all(type(v) is str and 1<=len(v)<=2048 for v in value.values()),'Exact bounded fraction record required')
    try:result=Fraction(int(value['numerator']),int(value['denominator']))
    except (ValueError,ZeroDivisionError) as error:raise ValueError('Invalid fraction record') from error
    _require(fraction_record(result)==value,'Canonical reduced fraction record required')
    return result

def _scope():
    return dict(declared_bounds_only=True,forward_envelopes_and_smoothness_domains_independently_verified=False,
        real_parent_bound=False,real_visual_numeric_admission=False,full_gradient_IG_ranking_faithfulness_certificate=False,
        source_ROI_or_AV_verified=False,execution_authorized=False,
        midpoint_domain='Hessian_operator_bound_on_base_to_midpoint_path',
        third_derivative_domain='third_derivative_operator_bound_on_perturbed_point_segment')

def compose_visual_fd_budget(*,h,forward_error_plus,forward_error_minus,midpoint_norm_upper,
        effective_direction_norm_upper,hessian_operator_norm_upper,third_derivative_operator_norm_upper):
    """Compose E/(2h) + M2*||m-x||*||d|| + M3*h²*||d||³/6 exactly.

    m=(x_plus+x_minus)/2, d=(x_plus-x_minus)/(2h). A nonzero midpoint
    displacement is distinct from the central-difference curvature remainder.
    """
    values=locals().copy();normalized={}
    for name in INPUTS:
        value=values[name]
        _require(name!='h' or value is not None,'Explicit positive step required')
        normalized[name]=None if value is None else _fraction(value,positive=name=='h')
    missing=[name for name in INPUTS if normalized[name] is None]
    components=None;total=None
    if not missing:
        step=normalized['h'];distance=normalized['midpoint_norm_upper'];direction=normalized['effective_direction_norm_upper']
        components=dict(forward_evaluation=(normalized['forward_error_plus']+normalized['forward_error_minus'])/(2*step),
            midpoint_displacement=normalized['hessian_operator_norm_upper']*distance*direction,
            central_difference_third_order=normalized['third_derivative_operator_norm_upper']*step**2*direction**3/6)
        total=sum(components.values(),Fraction(0))
    return dict(schema_version=1,work_package='VISUAL-FD-DECLARED-ERROR-BUDGET-001',
        status='declared_budget_composed' if not missing else 'unresolved_missing_error_envelope',
        declared_inputs={key:fraction_record(value) for key,value in normalized.items()},
        missing_envelopes=missing,budget_available=not missing,
        components=None if components is None else {key:fraction_record(value) for key,value in components.items()},
        total_bound=fraction_record(total),arithmetic='exact_rational_no_binary64_comparison_rounding',scope=_scope())

def assess_visual_fd_candidate(*,score_plus,score_minus,gradient_dot_effective,budget,resolution_multiplier=32):
    """Test a declared candidate against envelopes; never authenticate them."""
    _require(type(budget) is dict and type(budget.get('declared_inputs')) is dict,'Composed declared budget required')
    declarations={key:None if value is None else fraction_from_record(value) for key,value in budget['declared_inputs'].items()}
    try:expected=compose_visual_fd_budget(**declarations)
    except TypeError as error:raise ValueError('Exact declared budget keys required') from error
    _require(budget==expected,'Changed budget or provenance flags refused')
    _require(type(resolution_multiplier) is int and 1<=resolution_multiplier<=1024,'Explicit bounded integer signal multiplier required')
    scores=[]
    for value in (score_plus,score_minus,gradient_dot_effective):
        _require(type(value) in (int,float,Fraction) and (type(value) is not float or math.isfinite(value)),'Finite exact scalar score/contraction required')
        scores.append(Fraction(value))
    fd=(scores[0]-scores[1])/(2*declarations['h']);defect=abs(fd-scores[2])
    available=budget['budget_available'];bound=None if not available else fraction_from_record(budget['total_bound'])
    resolved=False if bound is None else abs(fd)>resolution_multiplier*bound
    agrees=None if bound is None else defect<=bound
    passed=available and resolved and agrees
    status=('unresolved_missing_error_envelope' if not available else 'unresolved_budget_dominates_signal'
        if not resolved else 'candidate_agrees_with_declared_budget' if agrees else 'candidate_exceeds_declared_budget')
    return dict(schema_version=1,status=status,budget_available=available,signal_resolved=resolved,
        candidate_defect_within_budget=agrees,finite_declared_candidate_check_passed=passed,
        finite_difference=fraction_record(fd),candidate_defect=fraction_record(defect),total_bound=fraction_record(bound),
        resolution_multiplier=resolution_multiplier,decisions_use_exact_rationals=True,scope=_scope())
