"""Pure validation-only promotion and conservative GPU-session budget rules.

No power, SSH, model inference or test-artifact reads take place here. The
operator still verifies source metrics/IDs/hashes before applying a decision.
"""
from datetime import datetime
import math
import statistics


ROW_KEYS = {'experiment_id', 'fold', 'split', 'metrics', 'parameters', 'fit_seconds',
            'protocol_sha256', 'validation_ids_sha256', 'config_sha256'}


def _metric(row, reference=False):
    if set(row) != ROW_KEYS or row['split'] != 'val':
        raise ValueError('Only the explicit validation evidence schema is accepted')
    m = row['metrics']
    if set(m) != {'n', 'uar', 'wa', 'macro_f1'} or type(m['n']) is not int or m['n'] < 1:
        raise ValueError('Complete validation metrics required')
    if any(not math.isfinite(m[k]) or not 0 <= m[k] <= 1 for k in ('uar', 'wa', 'macro_f1')):
        raise ValueError('Validation metrics must be finite fractions')
    if (type(row['parameters']) is not int or row['parameters'] < (0 if reference else 1)
            or not math.isfinite(row['fit_seconds']) or row['fit_seconds'] < 0
            or (not reference and row['fit_seconds'] == 0)):
        raise ValueError('Measured complexity and fit timing required')
    for key in ('protocol_sha256', 'validation_ids_sha256', 'config_sha256'):
        value = row[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Evidence must identify exact protocol/IDs/config SHA256')


def select_validation(rows, references, candidate_ids, folds=(0, 2),
                      min_mean_uar_gain=.005, max_fold_uar_drop=.01, max_mean_f1_drop=.005):
    if len(set(candidate_ids)) != len(candidate_ids) or not candidate_ids or len(set(folds)) != len(folds) or not folds:
        raise ValueError('Distinct registered candidates and folds required')
    for value in (min_mean_uar_gain, max_fold_uar_drop, max_mean_f1_drop):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Promotion thresholds must be finite and nonnegative')
    base, observed = {}, {}
    for row in references:
        _metric(row, reference=True)
        if row['experiment_id'] != 'AV003' or row['fold'] not in folds or row['fold'] in base:
            raise ValueError('One AV003 validation reference per screening fold required')
        base[row['fold']] = row
    if set(base) != set(folds):
        raise ValueError('Missing reference fold')
    if len({row['protocol_sha256'] for row in references}) != 1:
        raise ValueError('References use different protocols')
    for row in rows:
        _metric(row)
        key = row['experiment_id'], row['fold']
        if key in observed or key[0] not in candidate_ids or key[1] not in folds:
            raise ValueError('Duplicate/unregistered screening run')
        b = base[key[1]]
        if any(row[k] != b[k] for k in ('protocol_sha256', 'validation_ids_sha256')) or row['metrics']['n'] != b['metrics']['n']:
            raise ValueError('Screening and reference cohorts differ')
        observed[key] = row
    if set(observed) != {(c, f) for c in candidate_ids for f in folds}:
        raise ValueError('All registered validation comparisons must finish before selection')
    candidates = []
    for candidate in candidate_ids:
        items = [observed[candidate, f] for f in folds]
        if len({r['config_sha256'] for r in items}) != 1 or len({r['parameters'] for r in items}) != 1:
            raise ValueError('A candidate must use one fixed configuration and architecture')
        gains = [r['metrics']['uar'] - base[r['fold']]['metrics']['uar'] for r in items]
        f1_gain = statistics.fmean(r['metrics']['macro_f1'] - base[r['fold']]['metrics']['macro_f1'] for r in items)
        mean_gain = statistics.fmean(gains)
        eligible = mean_gain >= min_mean_uar_gain - 1e-12 and min(gains) >= -max_fold_uar_drop - 1e-12 and f1_gain >= -max_mean_f1_drop - 1e-12
        candidates.append(dict(experiment_id=candidate, eligible=eligible, mean_uar_gain_pp=mean_gain * 100,
            fold_uar_gain_pp=[g * 100 for g in gains], mean_uar=statistics.fmean(r['metrics']['uar'] for r in items),
            mean_macro_f1=statistics.fmean(r['metrics']['macro_f1'] for r in items),
            parameters=items[0]['parameters'], fit_seconds=sum(r['fit_seconds'] for r in items)))
    ranked = sorted((r for r in candidates if r['eligible']), key=lambda r:(-r['mean_uar'], -r['mean_macro_f1'], r['parameters'], r['fit_seconds'], r['experiment_id']))
    return dict(action='promote_fixed_candidate' if ranked else 'analyze_and_revise',
                winner=ranked[0]['experiment_id'] if ranked else None, candidates=candidates,
                selection_uses='validation_only', test_evaluations_during_screening=0)


def budget_admission(sessions, now, requested_seconds, total_limit_seconds=43200,
                     session_limit_seconds=21600, archive_reserve_seconds=1800, max_sessions=2,
                     excluded_failed_start_ids=()):
    """Measure whole GPU-on sessions, including initialization and archive waits.

    An unresolved running session forbids a second start; an unknown/invalid
    timestamp is an error instead of silently assigning zero cost.
    """
    limits = (total_limit_seconds, session_limit_seconds, archive_reserve_seconds)
    if any(not math.isfinite(v) or v <= 0 for v in limits) or type(max_sessions) is not int or max_sessions < 1:
        raise ValueError('Positive finite campaign limits required')
    clock = datetime.fromisoformat(now)
    if clock.tzinfo is None or not 0 < requested_seconds <= session_limit_seconds - archive_reserve_seconds:
        raise ValueError('Timezone and bounded fit/extraction plus archive reserve required')
    if not isinstance(excluded_failed_start_ids,(tuple,list)) or len(set(excluded_failed_start_ids))!=len(excluded_failed_start_ids):
        raise ValueError('Distinct explicitly confirmed failed-start IDs required')
    excluded=set(excluded_failed_start_ids)
    used, reserved, active, seen = 0., 0., False, set()
    for session in sessions:
        if set(session) != {'id', 'gpu_started_at', 'shutdown_confirmed_at'} or session['id'] in seen:
            raise ValueError('Exact unique GPU-session ledger required')
        seen.add(session['id'])
        if session['id'] in excluded and not session['shutdown_confirmed_at']:
            raise ValueError('An unresolved start cannot be excluded from the session cap')
        start = datetime.fromisoformat(session['gpu_started_at'])
        end = datetime.fromisoformat(session['shutdown_confirmed_at']) if session['shutdown_confirmed_at'] else clock
        if start.tzinfo is None or end.tzinfo is None or not start <= end <= clock:
            raise ValueError('Invalid or unconfirmed session clock')
        duration = (end - start).total_seconds()
        used += duration
        reserved += math.ceil(duration / 3600) * 3600
        active |= session['shutdown_confirmed_at'] is None
    if not excluded<=seen:raise ValueError('Failed-start exclusion names an unknown session')
    counted=len(sessions)-len(excluded)
    remaining = max(0., total_limit_seconds - reserved)
    forecast = math.ceil((requested_seconds + archive_reserve_seconds) / 3600) * 3600
    return dict(admitted=not active and counted < max_sessions and remaining >= forecast,
                active_session=active, used_gpu_on_seconds=used, remaining_seconds=remaining,
                conservatively_reserved_seconds=reserved, proposed_session_reserved_seconds=forecast,
                archive_reserve_seconds=archive_reserve_seconds, sessions_remaining=max(0, max_sessions-counted),
                counted_start_sessions=counted,failed_start_count_exclusions=sorted(excluded),
                failed_start_wait_time_still_included=True,
                billing_scope='Conservative per-session hourly ceiling requested by user; not an actual invoice')
