"""Ten new pure receipt contracts; synthetic dictionaries are not native runs."""
from copy import deepcopy
import hashlib
import subprocess
import sys
import unittest

from analysis.interpretability.visual_v0_loaded_parent_contract import (
    FAILURE_STATUS, SOURCE_NAMES, SUCCESS_STATUS, build_loaded_parent_failure,
    build_loaded_parent_receipt, canonical_loaded_parent_json,
    validate_loaded_parent_failure, validate_loaded_parent_receipt,
)
from analysis.interpretability.visual_v0_pipeline_contract import build_visual_v0_pipeline_plan, canonical_pipeline_json


def digest(value):
    return hashlib.sha256(value.encode('ascii')).hexdigest()


def plan_fixture(mode='six_manual_controls'):
    bindings = dict(parent_spec=dict(path='parent.json', bytes=1024, sha256=digest('parent_file')),
        architecture=dict(path='architecture.json', bytes=1024, sha256=digest('architecture_file')),
        rgb_export=dict(directory='RGB_export', manifest_bytes=1024, manifest_sha256=digest('RGB_manifest')),
        control_plan=dict(path='control.json', bytes=1024, sha256=digest('control_file')) if mode == 'six_manual_controls' else None)
    return build_visual_v0_pipeline_plan(plan_id='loaded-parent-contract-013', mode=mode,
        evidence_origin='synthetic_fixture', sample_id='symbolic-loaded-parent-013', partition='val',
        label_index=1, bindings=bindings, case_id='loaded-case-013',
        resource_limits=dict(cooperative_worker_seconds=60, maximum_worker_seconds=90,
            maximum_process_commit_bytes=1024**3, maximum_output_bytes=(32 if mode == 'single_reference' else 256) * 1024**2))


def success_arguments(mode='six_manual_controls'):
    plan = plan_fixture(mode)
    count = plan['resource']['maximum_model_forwards']
    guard = dict(model_identity_token=12345, state_sha256=digest('loaded_state'), buffers_sha256=digest('all_buffers_including_position_ids'))
    projected = dict(state_before_sha256=guard['state_sha256'], state_after_sha256=guard['state_sha256'],
        buffers_before_sha256=guard['buffers_sha256'], buffers_after_sha256=guard['buffers_sha256'])
    return dict(plan=plan, plan_file_sha256=hashlib.sha256(canonical_pipeline_json(plan) + b'\n').hexdigest(),
        preflight_manifest_sha256=digest('preflight_manifest_file'), preflight_report_sha256=digest('preflight_report_file'),
        materializer_report_sha256=digest('materializer_report_file'), parent_spec_file_sha256=plan['bindings']['parent_spec']['sha256'],
        parent_spec_semantic_sha256=digest('parent_semantic_no_LF'),
        checkpoint=dict(sha256=digest('checkpoint'), bytes=10000, identity_before=[1, 2, 10000, 100, 100],
            identity_after=[1, 2, 10000, 100, 100], final_sha256=digest('checkpoint')),
        loaded_guard=dict(guard), before_call_guard=dict(guard), after_calls_guard=dict(guard),
        records=[dict(trace_id=name, manifest_sha256=digest(name), **projected) for name in plan['outputs']['reference_trace_ids']],
        control_global_guard=dict(projected) if mode == 'six_manual_controls' else None,
        reported_counts=dict(loader_dispatch_attempts=1, checkpoint_loads=1, meta_constructions=1,
            forward_attempts=count, forward_attempts_known_lower_bound=count, completed_capture_count=count, input_backward_calls=0),
        source_sha256={name: digest(name) for name in SOURCE_NAMES}, elapsed_seconds=0., max_seconds=120.)


def failure_arguments():
    plan = plan_fixture()
    return dict(plan=plan, plan_file_sha256=hashlib.sha256(canonical_pipeline_json(plan) + b'\n').hexdigest(),
        phase='load_parent', error_type='ValueError', error='Synthetic metadata-only loader exception',
        reported_counts=dict(loader_dispatch_attempts=1, checkpoint_loads=None, meta_constructions=None,
            forward_attempts=0, forward_attempts_known_lower_bound=0, completed_capture_count=0, input_backward_calls=0),
        source_sha256={name: digest(name) for name in SOURCE_NAMES})


class LoadedParentContractTests(unittest.TestCase):
    def test_complete_single_and_six_producer_declarations_match_frozen_mode(self):
        for mode, count in (('single_reference', 1), ('six_manual_controls', 6)):
            arguments = success_arguments(mode)
            original = deepcopy(arguments)
            receipt = build_loaded_parent_receipt(**arguments)
            self.assertEqual(validate_loaded_parent_receipt(receipt, arguments['plan']), receipt)
            self.assertEqual(arguments, original)
            self.assertEqual(receipt['status'], SUCCESS_STATUS)
            self.assertEqual(receipt['reported_counts']['forward_attempts'], count)
            self.assertEqual(len(receipt['records']), count)
            self.assertFalse(receipt['scope']['physical_execution_independently_authenticated'])
            self.assertFalse(receipt['scope']['native_scope_implemented'])

    def test_external_and_semantic_plan_parent_pins_are_distinct_and_closed(self):
        arguments = success_arguments()
        receipt = build_loaded_parent_receipt(**arguments)
        self.assertNotEqual(receipt['plan_file_sha256'], receipt['plan_semantic_sha256'])
        for key, value in (('plan_semantic_sha256', receipt['plan_file_sha256']),
                ('plan_file_sha256', receipt['plan_semantic_sha256']),
                ('parent_spec_file_sha256', receipt['parent_spec_semantic_sha256']),
                ('preflight_manifest_sha256', None), ('materializer_report_sha256', 'A' * 64)):
            changed = deepcopy(receipt)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_loaded_parent_receipt(changed, arguments['plan'])

    def test_checkpoint_final_hash_identity_and_size_guard_are_required_for_success(self):
        arguments = success_arguments()
        receipt = build_loaded_parent_receipt(**arguments)
        for kind in ('final_SHA', 'identity', 'size', 'boolean', 'unknown'):
            changed = deepcopy(receipt)
            if kind == 'final_SHA':
                changed['checkpoint']['final_sha256'] = digest('changed_checkpoint')
            elif kind == 'identity':
                changed['checkpoint']['identity_after'][-1] += 1
            elif kind == 'size':
                changed['checkpoint']['bytes'] += 1
            elif kind == 'boolean':
                changed['checkpoint']['identity_before'][0] = True
            else:
                changed['checkpoint']['identity_after'] = None
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_loaded_parent_receipt(changed, arguments['plan'])

    def test_same_object_state_and_all_buffer_SHA_chain_must_match(self):
        arguments = success_arguments()
        receipt = build_loaded_parent_receipt(**arguments)
        for stage in ('before_call_guard', 'after_calls_guard'):
            for field, value in (('model_identity_token', 12346), ('state_sha256', digest('changed_state')),
                    ('buffers_sha256', digest('changed_position_buffer'))):
                changed = deepcopy(receipt)
                changed[stage][field] = value
                with self.subTest(stage=stage, field=field), self.assertRaises(ValueError):
                    validate_loaded_parent_receipt(changed, arguments['plan'])

    def test_every_new_trace_and_six_global_guard_bind_loaded_model(self):
        arguments = success_arguments()
        receipt = build_loaded_parent_receipt(**arguments)
        for index in range(6):
            changed = deepcopy(receipt)
            changed['records'][index]['buffers_after_sha256'] = digest('wrong_buffer')
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_loaded_parent_receipt(changed, arguments['plan'])
        changed = deepcopy(receipt)
        changed['control_global_guard']['state_before_sha256'] = digest('other_parent')
        with self.assertRaises(ValueError):
            validate_loaded_parent_receipt(changed, arguments['plan'])
        changed = deepcopy(receipt)
        changed['records'][0]['trace_id'] = 'reused_reference'
        with self.assertRaises(ValueError):
            validate_loaded_parent_receipt(changed, arguments['plan'])

    def test_complete_counts_are_one_load_one_meta_exact_captures_zero_backwards(self):
        arguments = success_arguments()
        receipt = build_loaded_parent_receipt(**arguments)
        for key, value in (('checkpoint_loads', None), ('checkpoint_loads', 2), ('meta_constructions', 0),
                ('forward_attempts', 7), ('completed_capture_count', 5), ('input_backward_calls', True)):
            changed = deepcopy(receipt)
            changed['reported_counts'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_loaded_parent_receipt(changed, arguments['plan'])

    def test_loader_failure_preserves_unknown_native_counts_and_refuses_retry(self):
        arguments = failure_arguments()
        receipt = build_loaded_parent_failure(**arguments)
        self.assertEqual(validate_loaded_parent_failure(receipt, arguments['plan']), receipt)
        self.assertEqual(receipt['status'], FAILURE_STATUS)
        self.assertIsNone(receipt['reported_counts']['checkpoint_loads'])
        self.assertIsNone(receipt['reported_counts']['meta_constructions'])
        self.assertTrue(receipt['unknown_counts_present'])
        self.assertFalse(receipt['same_request_automatic_retry_allowed'])
        for key, value in (('same_request_automatic_retry_allowed', True), ('unknown_counts_present', False)):
            changed = deepcopy(receipt)
            changed[key] = value
            with self.assertRaises(ValueError):
                validate_loaded_parent_failure(changed, arguments['plan'])

    def test_missing_forward_receipt_uses_lower_bound_not_an_assumed_zero(self):
        arguments = failure_arguments()
        arguments['phase'] = 'capture_controls'
        arguments['reported_counts'] = dict(loader_dispatch_attempts=1, checkpoint_loads=1, meta_constructions=1,
            forward_attempts=None, forward_attempts_known_lower_bound=2, completed_capture_count=2, input_backward_calls=0)
        receipt = build_loaded_parent_failure(**arguments)
        self.assertIsNone(receipt['reported_counts']['forward_attempts'])
        self.assertTrue(receipt['unknown_counts_present'])
        changed = deepcopy(receipt)
        changed['reported_counts']['forward_attempts'] = 0
        with self.assertRaises(ValueError):
            validate_loaded_parent_failure(changed, arguments['plan'])
        changed = deepcopy(receipt)
        changed['reported_counts']['forward_attempts_known_lower_bound'] = 1
        with self.assertRaises(ValueError):
            validate_loaded_parent_failure(changed, arguments['plan'])

    def test_failure_retains_actual_guard_checkpoint_drift_without_success_qualification(self):
        success = success_arguments()
        arguments = failure_arguments()
        arguments.update(phase='final_checkpoint_guard', checkpoint=deepcopy(success['checkpoint']),
            loaded_guard=deepcopy(success['loaded_guard']), after_calls_guard=deepcopy(success['after_calls_guard']))
        arguments['checkpoint']['identity_after'][-1] += 1
        arguments['checkpoint']['final_sha256'] = digest('drifted_checkpoint')
        arguments['after_calls_guard']['buffers_sha256'] = digest('drifted_buffer')
        receipt = build_loaded_parent_failure(**arguments)
        self.assertNotEqual(receipt['checkpoint']['identity_before'], receipt['checkpoint']['identity_after'])
        self.assertNotEqual(receipt['loaded_guard'], receipt['after_calls_guard'])
        self.assertFalse(receipt['scope']['trained_parent_bound'])
        arguments = failure_arguments()
        arguments['reported_counts']['loader_dispatch_attempts'] = 0
        with self.assertRaises(ValueError):
            build_loaded_parent_failure(**arguments)
        arguments['reported_counts'].update(checkpoint_loads=0, meta_constructions=0)
        self.assertFalse(build_loaded_parent_failure(**arguments)['unknown_counts_present'])

    def test_fixed_truth_layers_sources_and_no_native_OS_scientific_authority_promotion(self):
        arguments = success_arguments('single_reference')
        receipt = build_loaded_parent_receipt(**arguments)
        changes = []
        for key, value in (('target', dict(selector='original_prediction_argmax', index=1)),
                ('named_layers', ['temporal']), ('unknown', True)):
            changed = deepcopy(receipt)
            changed[key] = value
            changes.append(changed)
        for key in ('trained_parent_bound', 'real_visual_numeric_admission', 'resource_admission',
                'execution_authorized', 'OS_scope_independently_authenticated', 'composed_heavy_real_execution_ready'):
            changed = deepcopy(receipt)
            changed['scope'][key] = True
            changes.append(changed)
        changed = deepcopy(receipt)
        del changed['source_sha256'][SOURCE_NAMES[0]]
        changes.append(changed)
        for changed in changes:
            with self.assertRaises(ValueError):
                validate_loaded_parent_receipt(changed, arguments['plan'])
        subprocess.run([sys.executable, '-c', """
import sys
from analysis.interpretability import visual_v0_loaded_parent_contract, visual_v0_pipeline_contract

prefixes = ('torch', 'numpy', 'transformers', 'avemotion.models')
assert not any(name == prefix or name.startswith(prefix + '.')
               for name in sys.modules for prefix in prefixes)
"""], check=True, timeout=30)
        self.assertFalse(canonical_loaded_parent_json(receipt).endswith(b'\n'))


if __name__ == '__main__':
    unittest.main()
