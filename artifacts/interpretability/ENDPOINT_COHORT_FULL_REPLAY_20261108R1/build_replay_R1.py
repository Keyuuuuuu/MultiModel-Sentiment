"""Make the frozen audio cohort browsable from its accepted saved cases."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

from analysis.interpretability.endpoint_cohort_browser_index_v4 import (
    _closed, _document, freeze_endpoint_cohort_browser_index,
)
from analysis.interpretability.endpoint_cohort_registered_case_view import (
    PINS, export_registered_endpoint_case_view,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = ROOT / 'artifacts/interpretability'
TERMINAL = ARTIFACTS / 'RUNTIME_V4_PROGRESS_20261106R1'
SUMMARY = TERMINAL / 'summary_70_R1'
SUMMARY_PIN = 'c8842a445965ac6f6cd6e05a836c1ebafc1e957a095849489faee84f511a67a7'
OLD_BROWSER = TERMINAL / 'browser_70_R1'
OLD_BROWSER_PIN = 'f38cfc4b1c88a10b5f390fbf917f68fbc9c8efbb57072344c71a2d2016cad026'
EXECUTION = ARTIFACTS / 'ENDPOINT_COHORT_TRAIN_EXECUTION_001_20261105'
WAV_ROOT = ARTIFACTS / 'ENDPOINT_COHORT_LOCALITY_001_20261105/source_audio_R1'
QUEUE = ARTIFACTS / 'ENDPOINT_COHORT_PROTOCOL_001_20261105/source_bound_queue_R1.json'
QUEUE_PIN = '265b00fc32a3f3b31c3fa84cbb5737f75d9c0115c01ce27152419f23f8bfd303'
VISUALIZATIONS = Path('C:/Users/20111/.codex/visualizations/2026/11/02/01a19e9f-9fd0-77d2-9633-82a112b8a131')
ENGINEERING_ID = 'fold0:train:Ses03F_impro02_F007:hap'
ENGINEERING_VIEW = VISUALIZATIONS / 'cohort-hap-five-controls-r2.html'
ENGINEERING_VIEW_PIN = 'f65775c2cd9e35f3f39b616eb25e33aad9432d5dbbdabb22cfa98de644615644'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan():
    _, inventory = _closed(SUMMARY, SUMMARY_PIN)
    require(sha(OLD_BROWSER / 'manifest.json') == OLD_BROWSER_PIN, 'Old browser manifest pin differs')
    old_index = read(OLD_BROWSER / 'manifest.json')['files']
    require(sha(OLD_BROWSER / 'catalogue.json') == old_index['catalogue.json']['sha256'], 'Old catalogue bytes differ')
    require(sha(QUEUE) == QUEUE_PIN, 'Original queue pin differs')
    summary = read(SUMMARY / 'summary.json')
    outer = summary['outer']
    rows = summary['statistics']['case_rows']
    require(Counter((row['partition'], row['status'] == 'complete') for row in rows) ==
            {('train', True): 17, ('train', False): 7, ('val', False): 8}, 'Frozen cohort coverage differs')
    require(summary['validation_execution_authorized'] is False, 'Validation gate differs')
    bindings = {row['case_id']: row for row in outer['row_bindings']}
    snapshots = {row['sha256']: row['path'] for row in outer['registered_verdict_snapshots']}
    requests = {row['sha256']: row['path'] for row in outer['registered_request_snapshots']}
    queue = {row['case_id']: row for row in read(QUEUE)['cases']}
    events = {}
    for line in (SUMMARY / 'events_snapshot.jsonl').read_text('utf-8').splitlines():
        event = json.loads(line)
        events[event['event_sha256']] = event

    reused = {}
    for row in read(OLD_BROWSER / 'catalogue.json')['rows']:
        view = row['view']
        if view is None:
            continue
        bundled = view['bundled_page']
        reused[row['case_id']] = dict(path=view['source_path'], sha256=view['source_sha256'],
            case_manifest_sha256=view['case_manifest_sha256'], reader_verdict_sha256=view['reader_verdict_sha256'],
            prior_browser_page=bundled, prior_browser_page_sha256=old_index[bundled]['sha256'])
    require(len(reused) == 2, 'Exactly two prior catalogue pages expected')
    engineering = bindings[ENGINEERING_ID]
    reused[ENGINEERING_ID] = dict(path=str(ENGINEERING_VIEW), sha256=ENGINEERING_VIEW_PIN,
        case_manifest_sha256=engineering['case_manifest_sha256'], reader_verdict_sha256=engineering['reader_verdict_sha256'])
    for view in reused.values():
        source = Path(view['path'])
        require(source.parent == VISUALIZATIONS and sha(source) == view['sha256'], 'Prior accepted fragment differs')

    jobs = []
    for index, row in enumerate(rows, start=1):
        case_id = row['case_id']
        if row['status'] != 'complete' or case_id in reused:
            continue
        binding = bindings[case_id]
        event = events[binding['event_sha256']]
        require(binding['binding_level'] == 'registered_strict_reader_verdict' and event['case_id'] == case_id,
                'Complete display needs the registered terminal event')
        relative = Path(event['case_path'])
        require(len(relative.parts) == 2 and relative.parts[0] == 'p' and relative.name.isdecimal(),
                'Registered case publication path differs')
        case = EXECUTION / relative
        case_pin, verdict_pin, request_pin = (binding[key] for key in (
            'case_manifest_sha256', 'reader_verdict_sha256', 'request_sha256'))
        verdict_relative = snapshots[verdict_pin]
        request_relative = requests[request_pin]
        require(inventory[verdict_relative]['sha256'] == verdict_pin and
                inventory[request_relative]['sha256'] == request_pin, 'Frozen registration snapshots differ')
        require(sha(case / 'manifest.json') == case_pin and sha(case / 'request.json') == request_pin,
                'Published case or original request differs')
        locator = read(case / 'parent_input_binding.json')['prepared_locator']
        sample = case_id.split(':')[2]
        wav = WAV_ROOT / f'{sample}.wav'
        require(Path(locator['source_audio_path']) == wav and Path(queue[case_id]['source_audio_path']) == wav and wav.is_file(),
                'Original audio must follow the frozen locality binding')
        manifest = read(case / 'manifest.json')['files']
        jobs.append(dict(case_id=case_id, sample_id=sample, registry_index=index,
            case_directory=str(case), verdict_path=str(SUMMARY / verdict_relative),
            original_audio_path=str(wav), case_manifest_sha256=case_pin,
            reader_verdict_sha256=verdict_pin, request_sha256=request_pin,
            case_manifest_members=len(manifest), case_member_bytes=sum(r['bytes'] for r in manifest.values())))
    require(len(jobs) == 14 and sum(job['case_member_bytes'] for job in jobs) <= 400 * 1024**2,
            'Frozen new display batch exceeds its case count or byte budget')
    return dict(summary_manifest_sha256=SUMMARY_PIN, original_queue_sha256=QUEUE_PIN,
        old_browser_manifest_sha256=OLD_BROWSER_PIN, new_exports=jobs, reused_views=reused,
        validation_execution_authorized=False, new_model_calls_authorized=False)


def run(plan_path):
    started = time.monotonic()
    frozen = read(plan_path)
    require(frozen == plan(), 'Display plan changed after the metadata preflight')
    write(HERE / 'projection_claim_R1.json', dict(plan_sha256=sha(plan_path),
          started_at=datetime.now(timezone.utc).isoformat(), retries_allowed=False))
    views = dict(frozen['reused_views'])
    completed = []
    for job in frozen['new_exports']:
        require(time.monotonic() - started < 120, 'Cooperative saved export deadline exceeded')
        require('torch' not in sys.modules, 'Model runtime imported outside display scope')
        target = HERE / 'fragments' / f"case-{job['registry_index']:02d}.html"
        result = export_registered_endpoint_case_view(job['case_directory'], job['verdict_path'], target,
            expected_case_manifest_sha256=job['case_manifest_sha256'],
            expected_verdict_sha256=job['reader_verdict_sha256'], expected_request_sha256=job['request_sha256'],
            original_audio_path=job['original_audio_path'])
        require(result['model_calls'] == result['actual_case_reader_calls'] == 0 and 'torch' not in sys.modules,
                'Saved display performed an unauthorized runtime action')
        view = dict(path=str(target), sha256=result['fragment_sha256'],
            case_manifest_sha256=job['case_manifest_sha256'], reader_verdict_sha256=job['reader_verdict_sha256'])
        views[job['case_id']] = view
        completed.append(dict(case_id=job['case_id'], bytes=result['bytes'], original_WAV_reads=result['original_WAV_reads'], **view))
        print(f"Saved replay {len(completed)}/14 {job['sample_id']}", flush=True)

    browser_dir = HERE / 'browser_R1'
    browser = freeze_endpoint_cohort_browser_index(SUMMARY, browser_dir,
        expected_summary_manifest_sha256=SUMMARY_PIN, view_bindings=views)
    require(browser['complete_views'] == 17 and browser['rows'] == 32, 'Full accepted replay coverage required')
    catalogue = read(browser_dir / 'catalogue.json')
    for row in catalogue['rows']:
        view = row['view']
        if view:
            old = frozen['reused_views'].get(row['case_id'], {})
            if 'prior_browser_page_sha256' in old:
                require(sha(browser_dir / view['bundled_page']) == old['prior_browser_page_sha256'],
                        'The prior two wrapped pages must be reused byte for byte')
            view['bundled_page'] = 'browser_R1/' + view['bundled_page']
        if row['partition'] == 'val':
            row['source_reason'] = row['reason']
            row['reason'] = '冻结训练覆盖门槛未通过，验证暂缓'
        if row['case_id'] == ENGINEERING_ID:
            row['source_reason'] = row['reason']
            row['reason'] = '先导页的来源区保留当时的进度，当前覆盖见上方总览'
    document = _document(catalogue['rows'], SUMMARY_PIN)
    require(document.count('</style>') == 1 and document.count('</header>') == 1,
            'Expected shared browser template anchors required')
    document = document.replace('</style>', 'iframe[hidden]{display:none}</style>', 1)
    document = document.replace('</header>', '</header><p>已训练音频模型的固定样本回放。'
        '17 例可查看，7 例保留排除原因，8 例验证暂缓。</p>', 1)
    with (HERE / 'index.html').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(document)
    write(HERE / 'projection_receipt_R1.json', dict(status='full_saved_audio_replay_exported_pending_new_browser_QA',
        elapsed_seconds=time.monotonic() - started, completed=completed, prior_catalogue_pages_reused=2,
        prior_engineering_page_attached=1, new_case_exports=14, complete_views=17, quality_excluded=7,
        validation_withheld=8, model_calls=0, backward_calls=0, checkpoint_reads=0, old_case_reader_calls=0,
        original_WAV_reads=sum(r['original_WAV_reads'] for r in completed), old_view_QA_runs=0,
        shared_display_sources=PINS, browser=browser, source_plan_sha256=sha(plan_path)))


if __name__ == '__main__':
    plan_path = HERE / 'input_plan_R1.json'
    if sys.argv[1:] == ['--freeze']:
        write(plan_path, plan())
    elif sys.argv[1:] == ['--export']:
        run(plan_path)
    else:
        raise SystemExit('Choose --freeze or --export')
