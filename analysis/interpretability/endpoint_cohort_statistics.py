"""Unit-safe descriptive endpoint-cohort arithmetic over provided numeric rows.

The unchanged pilot arithmetic is reused twice. Its historical IG policy labels
are arithmetic provenance only, never an endpoint method or source certificate.
No model, media, outcome authenticity, confidence interval or p-value is inferred.
"""
import hashlib
import json
import math
from pathlib import Path

from . import pilot_statistics as legacy

WORK_PACKAGE = 'ENDPOINT-COHORT-STATISTICS-001'
POLICY_ID = 'IEMOCAP_A000_ENDPOINT_GXI_COHORT_V1'
LEGACY_SOURCE_SHA256 = '7d8aa0886b9cdc1fbc48f4a6771cc5a0250e6da3ccec7fbf638add6238e051c6'
LOGIT_FIELDS = ('target_logit_drop', 'low_logit_drop', 'random_logit_drop')
PP_FIELDS = ('target_probability_drop_pp', 'low_probability_drop_pp', 'random_probability_drop_pp')
DROP_FIELDS = LOGIT_FIELDS + PP_FIELDS
EXCLUDED = ('excluded_quality_gate', 'excluded_insufficient_complete_blocks', 'excluded_no_positive_support')
FAILED = ('media_binding_failure', 'reference_drift', 'identity_clone_drift',
          'execution_failure', 'parent_protocol_or_source_drift')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _policy(path, expected_sha256, legacy_path):
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(c not in '0123456789abcdef' for c in expected_sha256)
            or _sha(path) != expected_sha256):
        raise ValueError('Externally fixed new endpoint-cohort policy differs')
    if _sha(legacy_path) != legacy.POLICY_SHA256 or _sha(legacy.__file__) != LEGACY_SOURCE_SHA256:
        raise ValueError('Unchanged frozen legacy descriptive arithmetic policy/source required')
    new = json.loads(Path(path).read_text('utf-8'))
    old = json.loads(Path(legacy_path).read_text('utf-8'))
    if (new.get('schema_version') != 1 or new.get('policy_id') != POLICY_ID
            or new.get('classes') != old['classes']
            or new.get('prior_design', {}).get('policy_sha256') != legacy.POLICY_SHA256
            or any(new.get(key) != old[key] for key in ('dataset', 'protocol_id', 'fold', 'seed', 'manifest_sha256', 'split_sha256'))
            or any(new.get('statistics', {}).get(key) != value for key, value in old['statistics'].items())
            or new.get('progression') != old['progression']
            or any(new.get('cohort', {}).get(key) != old['cohort'][key]
                   for key in ('expected_selected_counts', 'expected_speakers'))):
        raise ValueError('New method must preserve the declared fixed-cohort descriptive rules')
    pp = new['statistics'].get('probability_endpoints', {})
    if pp != dict(primary='target_probability_drop_pp_minus_random_probability_drop_pp',
                  secondary='target_probability_drop_pp_minus_low_probability_drop_pp',
                  drop='100*(original_fixed_target_probability-edited_fixed_target_probability)',
                  units='percentage_points', result_unit_names_must_not_reuse_logit_fields=True):
        raise ValueError('Explicit percentage-point endpoint definitions required')
    return new


def _metric(part):
    """Remove all legacy drop names and status labels from a unit-bound block."""
    def groups(rows, key):
        metadata = (key, 'selected_n', 'complete_n', 'session', 'complete_by_target',
                    'selected_speakers', 'contributing_speakers')
        return [dict(**{k: row[k] for k in metadata if k in row},
                     primary_target_minus_random_mean=row['primary_mean'],
                     secondary_target_minus_low_mean=row['secondary_mean']) for row in rows]
    return dict(primary_target_minus_random=dict(speaker_macro_mean=part['primary_speaker_macro_mean'],
                    speaker_mean_range=part['speaker_primary_range'],
                    leave_one_speaker_out_mean_range=part['leave_one_speaker_out_primary_range']),
                secondary_target_minus_low=dict(speaker_macro_mean=part['secondary_speaker_macro_mean']),
                speakers=groups(part['speaker_results'], 'speaker'),
                sessions=groups(part['session_results'], 'session'))


def summarize_endpoint_cohort(cases, outcomes, *, policy_path, legacy_policy_path,
                              expected_policy_sha256):
    """Describe all32 rows, keeping logit/pp units and noncompletion distinct.

    Input rows have case_id/status/reason and six scalar drop fields. Missing
    rows remain not_executed; failed/excluded values must be None. Real source
    and fixed-roster authentication belongs to the independent outer registry.
    """
    policy = _policy(policy_path, expected_policy_sha256, legacy_policy_path)
    if not isinstance(outcomes, list):
        raise ValueError('Explicit provided outcome list required')
    projected = [[], []]
    for row in outcomes:
        if (not isinstance(row, dict) or set(row) != {'case_id', 'status', 'reason', *DROP_FIELDS}
                or row['status'] not in legacy.STATUSES):
            raise ValueError('Exact unique case/status/reason plus six endpoint drop fields required')
        if row['status'] == 'complete':
            if any(type(row[key]) not in (int, float) or not math.isfinite(row[key]) for key in DROP_FIELDS):
                raise ValueError('Complete rows require six finite non-boolean drops')
            pp = [row[key] for key in PP_FIELDS]
            if any(not -100 <= value <= 100 for value in pp):
                raise ValueError('Probability drops must be percentage points within[-100,100]')
            # Common baseline feasibility; the1e-10 margin is only FP64 bookkeeping.
            if max([0., *pp]) - min([0., *pp]) > 100. + 1e-10:
                raise ValueError('Probability drops cannot share an original probability')
        elif any(row[key] is not None for key in DROP_FIELDS):
            raise ValueError('Noncomplete endpoint effects must all be None, never zero-imputed')
        for destination, fields in zip(projected, (LOGIT_FIELDS, PP_FIELDS)):
            destination.append(dict(case_id=row['case_id'], status=row['status'], reason=row['reason'],
                                    **dict(zip(LOGIT_FIELDS, (row[key] for key in fields)))))
    logit = legacy.summarize_pilot_cases(cases, projected[0], policy_path=legacy_policy_path)
    pp = legacy.summarize_pilot_cases(cases, projected[1], policy_path=legacy_policy_path)
    if (logit['progression_gate'] != pp['progression_gate']
            or logit['protocol_violations'] != pp['protocol_violations']):
        raise ValueError('Logit and pp calls must have the same cases/statuses/coverage gates')
    rows = []
    for a, b in zip(logit['case_rows'], pp['case_rows']):
        identity = ('case_id', 'status', 'reason', 'partition', 'speaker', 'session', 'target_class')
        if any(a[key] != b[key] for key in identity):
            raise ValueError('Unit projections have inconsistent case membership')
        rows.append(dict(**{key: a[key] for key in identity},
            **{key: a[key] for key in LOGIT_FIELDS},
            **dict(zip(PP_FIELDS, (b[key] for key in LOGIT_FIELDS))),
            target_minus_random_logit_drop=a['primary_difference'],
            target_minus_low_logit_drop=a['secondary_difference'],
            target_minus_random_probability_drop_pp=b['primary_difference'],
            target_minus_low_probability_drop_pp=b['secondary_difference']))
    partitions = {}
    for name in ('train', 'val'):
        a, b = logit['partitions'][name], pp['partitions'][name]
        same = ('selected_n', 'complete_n', 'status_counts', 'evaluated_n', 'complete_by_target', 'contributing_speakers')
        if any(a[key] != b[key] for key in same):
            raise ValueError('Logit and pp denominators differ')
        counts = a['status_counts']; excluded_n = sum(counts[key] for key in EXCLUDED)
        failed_n = sum(counts[key] for key in FAILED)
        if a['selected_n'] != a['complete_n'] + excluded_n + failed_n + counts['not_executed']:
            raise ValueError('Complete/excluded/failed/not-executed denominator does not close')
        partitions[name] = dict(**{key: a[key] for key in same},
            excluded_n=excluded_n, execution_or_binding_failure_n=failed_n,
            not_executed_n=counts['not_executed'],
            noncomplete_evaluated_n=a['observed_failure_n'],
            execution_or_binding_failure_fraction_selected=failed_n / a['selected_n'] if a['evaluated_n'] else None,
            complete_fraction_selected=a['complete_fraction_selected'],
            not_executed_fraction_selected=a['not_executed_fraction_selected'],
            selected_speakers=len(policy['cohort']['expected_speakers'][name]),
            selected_sessions=len({row['session'] for row in rows if row['partition'] == name}),
            units=dict(logit='raw_fixed_target_logit_difference', probability_pp='percentage_points'),
            logit=_metric(a), probability_pp=_metric(b))
    # Detect policy/source edits while the two independent arithmetic calls ran.
    _policy(policy_path, expected_policy_sha256, legacy_policy_path)
    return dict(schema_version=1, work_package=WORK_PACKAGE,
        status='provided_endpoint_rows_described_no_authenticity_verification',
        policy_id=POLICY_ID, policy_sha256=expected_policy_sha256,
        source_sha256=_sha(__file__),
        arithmetic_reuse=dict(module='analysis.interpretability.pilot_statistics', calls=2,
            source_sha256=LEGACY_SOURCE_SHA256, legacy_policy_sha256=legacy.POLICY_SHA256,
            scope='same_fixed32_descriptive_rules_only_no_IG_method_or_source_qualification',
            pp_projection_legacy_logit_field_names_removed_from_canonical_results=True),
        supplied_outcome_rows=len(outcomes), missing_rows_recorded_not_executed=logit['missing_rows_recorded_not_executed'],
        estimand=policy['statistics']['estimand'], weighting=policy['statistics']['weighting'],
        partitions=partitions, case_rows=rows, progression_gate=logit['progression_gate'],
        protocol_violations=logit['protocol_violations'],
        authenticity_verified=False, cohort_membership_authenticated=False, input_truth_authenticated=False,
        model_execution_performed=False, actual_trained_parent_bound=False,
        confidence_intervals=None, p_values=None, descriptive_ranges_are_confidence_intervals=False,
        failed_or_missing_effects_imputed=False, real_endpoint_case_readback_required=True,
        local_directional_numerics_are_full_coordinate_ranking_proof=False,
        IG_or_power8_qualification=False, cohort_faithfulness_or_population_claim=False,
        AV_alignment_verified=False, execution_or_resource_admission_authorized=False)
