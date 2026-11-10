"""Publish a new cohort from a completed audit and explicit reviewed exclusions.

The original v1 audit, errors, successes and immutable NPZs are retained. This
script never trains; a separate media review is required before model fitting.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from avemotion.manifest import (CLASSES, build_crema, sha256_file, validate_records,
                               write_manifest)
from avemotion.splits import make_splits
from prepare_crema_stream import StreamPreparer, read_json, save_json, is_saved_quality_error


def validate_exclusion_plan(reviewed_path, identity_path, errors_dir, failed):
    reviewed = read_json(reviewed_path)
    if reviewed.get('parent_identity_sha256') != sha256_file(identity_path):
        raise ValueError('Reviewed exclusion plan references a different source audit')
    entries = reviewed.get('exclusions', [])
    if len(entries) != len(failed) or {e['sample_id'] for e in entries} != set(failed):
        raise ValueError('Every failed sample needs exactly one explicit reviewed exclusion')
    for entry in entries:
        sid = entry['sample_id']
        if (not entry.get('reason', '').strip() or entry.get('observed_error') != failed[sid]['error']
                or entry.get('failure_sha256') != sha256_file(Path(errors_dir) / (sid + '.json'))):
            raise ValueError('Reviewed exclusion lacks matching error evidence: ' + sid)
    return reviewed, entries


def publish(project, root, setup, reviewed_path):
    project, root, setup = map(lambda p: Path(p).resolve(), (project, root, setup))
    data = project / 'data'
    state = read_json(setup / 'crema_preprocessing_status.json')
    if (state.get('stage') != 'full_quality_audit_completed_with_failures'
            or state.get('audited_count') != state.get('expected_count')):
        raise ValueError('Full immutable quality audit must finish before publishing a new cohort')
    identity = read_json(data / 'crema_stream_v1/identity.json')
    runner = StreamPreparer(root, project, setup / 'crema_preprocessing_status.json',
                           setup / 'crema_full_status.json', audit_all=True,
                           face_model_sha256=identity['settings']['face_model_sha256'])
    runner._load_results()
    receipt = read_json(runner.receipt_path)
    runner._receipt_files(receipt)
    if receipt.get('all_verified') is not True:
        raise ValueError('Full official source download is not verified')
    failed = {item['sample_id']: item for item in runner.failures}
    if len(failed) != len(runner.failures) or not all(is_saved_quality_error(i) for i in failed.values()):
        raise ValueError('Unexpected, duplicate or non-quality failure; do not exclude')
    if set(runner.results) & set(failed) or set(runner.results) | set(failed) != runner.expected_ids:
        raise ValueError('Audit does not exactly partition the frozen source cohort')
    reviewed, entries = validate_exclusion_plan(reviewed_path, data / 'crema_stream_v1/identity.json',
                                               runner.errors_dir, failed)
    if sha256_file(runner.index_path) != identity['source_pointer_index_sha256']:
        raise ValueError('Official source index changed')
    for item in runner.files.values():
        runner._check_file(item)
    original, known_bad = build_crema(root)
    if original != [runner.rows[s] for s in sorted(runner.expected_ids)] or known_bad != runner.exclusions:
        raise ValueError('Frozen original paired cohort changed')
    raw = [runner.rows[s] for s in sorted(runner.results)]
    prepared = [runner.results[s] for s in sorted(runner.results)]
    validate_records(prepared, require_prepared=True)
    stage = data / 'crema_reviewed_v2'
    stage.mkdir(parents=True, exist_ok=True)
    if list(stage.iterdir()):
        raise ValueError('New cohort staging directory must be empty; retained old artifacts')
    save_json(stage / 'crema_quality_exclusions_v2.json', reviewed, immutable=True)
    write_manifest(stage / 'crema_raw_v2.jsonl', raw)
    write_manifest(stage / 'crema_prepared_v2.jsonl', prepared)
    manifest_hash = sha256_file(stage / 'crema_prepared_v2.jsonl')
    splits = make_splits(prepared, manifest_hash, seed=2026)
    splits['cohort_version'] = 'crema_paired_quality_v2'
    splits['parent_audit_identity_sha256'] = reviewed['parent_identity_sha256']
    save_json(stage / 'crema_splits_v2.json', splits, immutable=True)
    def distribution(rows):
        return {'labels': dict(Counter(r['label_name'] for r in rows)),
                'actors': dict(Counter(r['speaker'] for r in rows))}
    audit = {'cohort_version': 'crema_paired_quality_v2', 'source_identity': identity,
             'retained': len(prepared), 'source_pairs': len(runner.rows), 'known_bad': known_bad,
             'explicit_quality_exclusions': entries, 'manifest_sha256': manifest_hash,
             'exclusion_plan_sha256': sha256_file(stage / 'crema_quality_exclusions_v2.json'),
             'retained_distribution': distribution(raw),
             'excluded_distribution': distribution([runner.rows[s] for s in sorted(failed)]),
             'selection': 'fixed media quality criteria before model results; same cohort for A0/V0',
             'preprocessing': identity['settings'], 'media_review_status': 'awaiting_actual_review'}
    save_json(stage / 'crema_prepared_v2.jsonl.audit.json', audit, immutable=True)
    from avemotion.inspect_data import make_gallery
    gallery = make_gallery(prepared, stage / 'crema_review_v2.html', limit=60,
                           seed=2026, with_audio=True, manifest_hash=manifest_hash)
    if gallery.get('errors'):
        raise ValueError('Media gallery creation failed; formal cohort unpublished')
    save_json(stage / 'crema_review_v2.html.audit.json', gallery, immutable=True)
    plan = [{'path': p.name, 'sha256': sha256_file(p)} for p in sorted(stage.iterdir()) if p.is_file()]
    save_json(stage / 'publication_plan.json', plan, immutable=True)
    for item in plan:
        if (data / item['path']).exists():
            raise ValueError('New v2 formal artifact already exists; retained without overwrite')
    for item in plan:
        os.link(stage / item['path'], data / item['path'])
    print(json.dumps({'retained': len(raw), 'quality_excluded': len(failed),
                      'known_bad': len(known_bad), 'manifest_sha256': manifest_hash,
                      'review_pending': True}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--root', default='/root/autodl-tmp/ser-data/CREMA-D-full')
    parser.add_argument('--setup', default='/root/autodl-tmp/ser-setup')
    parser.add_argument('--reviewed-exclusions', required=True)
    args = parser.parse_args()
    publish(args.project, args.root, args.setup, args.reviewed_exclusions)
