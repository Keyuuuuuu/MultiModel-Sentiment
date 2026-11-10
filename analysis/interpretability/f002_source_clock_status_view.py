"""Add a source-clock status to the exact accepted F002 display bytes.

Only pinned manifests, source text and small metadata are consumed. No audio,
lag-array, model, renderer or alignment calculation is executed here.
"""
import argparse
import hashlib
from html import escape
import json
import math
from pathlib import Path, PurePosixPath
import re

ROOT=Path(__file__).resolve().parents[2]
OLD_VIEW=ROOT/'artifacts/interpretability/F002_AV_REFERENCE_VIEW_001_20261105/f002-av-reference-r2.html'
OLD_VIEW_PIN='11c287d383e2a35b03c2b24d7e6f5094d6ca01a167fc2bd9d143913e65df450b'
EXPERIMENT=ROOT/'artifacts/interpretability/F002_SOURCE_AUDIO_CLOCK_001_20261105'
EXPERIMENT_PIN='a8bb0e8ced459e8657eb269302e15f4eb88676b59fd3b20796e9d9d0876ab6c5'
REGISTRATION_PIN='4e25051a687722b300926d9778d18a48115c568fa326d104270c875bf62a7820'
RESULT_PIN='efdda477dc3613a276cf4c9ce25151d9b242f5f1586add71633ee2f7fa6a99a7'
PRODUCER_PIN='e8b7cd8c5445cb11612de649d359241af92768f2caa9cf98a42aee2982fae3be'
POLICY_PIN='fd3c851c19d58b7d63a14fd0ac52900491989920d3a9699730e601165ae3e2a1'
TEMPLATE=Path(__file__).with_name('f002_source_clock_status_slot.html')
PAIR_IDS={'avi0_vs_utterance','avi0_vs_dialogue0','avi0_vs_dialogue1',
          'avi1_vs_utterance','avi1_vs_dialogue0','avi1_vs_dialogue1'}
PRIMARY=['avi1_vs_utterance','avi1_vs_dialogue1']
SCOPE='F002_fixed_reference_interval_18.22_to20.075_seconds_only'

def require(value,message):
    if not value:raise ValueError(message)

def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def bounded(path,maximum=4*1024*1024):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=maximum,'Bounded regular accepted metadata/view required')
    before=path.stat();raw=path.read_bytes();after=path.stat()
    require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Accepted source changed during read')
    return raw

def checked_member(root,manifest,name):
    rel=PurePosixPath(name)
    require(not rel.is_absolute() and '..' not in rel.parts and ':' not in name and '\\' not in name,'Closed metadata member required')
    path=Path(root)/name;require(path.resolve().is_relative_to(Path(root).resolve()),'Metadata member escapes input root')
    item=manifest['files'][name];raw=bounded(path)
    require(len(raw)==item['bytes'] and sha(raw)==item['sha256'],'Accepted metadata member byte pin differs')
    return raw

def _validate_clock_records(registration,report,receipt,handshake,request,readback):
    p=registration['policy'];decision=report['decision']
    require(registration['schema_version']==1 and p['sample_id']=='Ses03F_impro01_F002'
        and p['policy_id']=='F002_SOURCE_AUDIO_CLOCK_LOCAL_WINDOW_V1'
        and registration['policy_sha256']==report['policy_sha256']==POLICY_PIN
        and report['registration_manifest_sha256']==request['registration_manifest_sha256']==REGISTRATION_PIN,
        'Fixed sample, registration and policy binding required')
    source=registration['source_sha256']
    require(source==report['source_sha256']==request['source_sha256']
        and source.get('analysis/interpretability/f002_source_audio_clock.py')==PRODUCER_PIN
        and source.get('configs/interpretability_f002_source_audio_clock_v1.json')==POLICY_PIN,
        'Registered/executed producer and source identity differs')
    require((p['signed_peak_correlation_minimum'],p['absolute_best_lag_maximum_samples'],p['minimum_peak_minus_secondary'],
             p['maximum_primary_lag_difference_samples'])==(.98,16,.05,16)
        and p['comparison_pairs']==['avi0_vs_utterance','avi0_vs_dialogue0','avi0_vs_dialogue1','avi1_vs_utterance','avi1_vs_dialogue0','avi1_vs_dialogue1']
        and p['primary_dialogue_channel_zero_based']==1 and p['output_rate']==16000
        and p['annotation_start_s']=='911/50' and p['reference_duration_s']=='371/200',
        'Frozen local interval/threshold/channel policy differs')
    for owner,keys in [(registration,['AV_alignment_verified','ROI_identity_verified','visual_trained_parent_bound']),
                       (p,['AV_alignment_verified','ROI_identity_verified','visual_trained_parent_bound','physical_lip_audio_synchrony_verified']),
                       (report,['AV_alignment_verified','ROI_identity_verified','visual_trained_parent_bound']),
                       (decision,['AV_alignment_verified','ROI_identity_verified','visual_trained_parent_bound','physical_lip_audio_synchrony_verified',
                                  'unique_speaker_or_ROI_identity_verified','whole_dialogue_clock_agreement_verified','automatic_clock_correction_applied'])]:
        require(all(owner.get(k) is False for k in keys),'Global AV/ROI/visual-parent/lip/whole-dialogue claims must remain False')
    require(report['status']=='registered_local_source_audio_comparison_completed'
        and report['source_audio_clock_agreement'] is True and decision['source_audio_clock_agreement'] is True
        and decision['status']=='single_selected_track_local_clock_agreement' and decision['scope']==SCOPE
        and decision['canonical_recorded_avi_channel']==decision['initial_max_correlation_selected_avi_channel']==1
        and decision['qualified_avi_channels']==[1] and decision['single_qualifying_audio_track'] is True
        and decision['diagnostic_pairs_can_rescue_primary_failure'] is False,
        'Actual selected-track local source-clock result must be True')
    require(report['model_or_case_reader_calls']==0 and report['frame_or_video_payload_decode_calls']==0,
        'Source-clock comparison must not imply a model/video decode')
    pairs=report['pairs'];require(len(pairs)==6 and {x['pair_id'] for x in pairs}==PAIR_IDS,'All six unique comparisons must be retained')
    by_id={x['pair_id']:x for x in pairs}
    for pair in pairs:
        correlation=pair['signed_peak_correlation'];lag=pair['best_lag_samples'];gap=pair['peak_minus_secondary']
        require(type(correlation) in (int,float) and math.isfinite(correlation) and -1<=correlation<=1
            and type(lag) is int and type(gap) in (int,float) and math.isfinite(gap)
            and pair['all_lag_positions_resolved'] is True
            and pair['correlation_pass'] is (correlation>=.98) and pair['lag_pass'] is (abs(lag)<=16)
            and pair['uniqueness_pass'] is (gap>=.05)
            and pair['thresholds_pass'] is (correlation>=.98 and abs(lag)<=16 and gap>=.05 and not pair['peak_on_search_boundary']),
            'Saved six-pair threshold arithmetic or finite values differ')
    primary=[by_id[name] for name in PRIMARY]
    require(all(x['thresholds_pass'] is True for x in primary)
        and max(x['best_lag_samples'] for x in primary)-min(x['best_lag_samples'] for x in primary)<=16
        and decision['qualified_primary_lag_span_samples']==max(x['best_lag_samples'] for x in primary)-min(x['best_lag_samples'] for x in primary),
        'Both predeclared primary correlations/lags/uniqueness must pass')
    require(receipt['status']=='completed' and receipt['exit_code']==0 and receipt['worker_spawned'] is True
        and receipt['worker_reaped'] is True and receipt['termination_reason'] is None
        and type(receipt['worker_pid']) is int and receipt['worker_pid']>0
        and receipt['worker_pid']==handshake['handshake']['worker_pid']==handshake['job']['assigned_pid']==receipt['job']['assigned_pid']
        and receipt['job']['configured_process_commit_limit_bytes']==handshake['job']['configured_process_commit_limit_bytes']==1073741824
        and receipt['job']['maximum_active_processes']==1 and receipt['job']['kill_on_close'] is True,
        'Source-clock worker exit/reaping/exact-PID resource receipt differs')
    require(readback['status']=='saved_clock_curves_and_direct_Pearson_readback_passed'
        and readback['execution_manifest_sha256']==RESULT_PIN and readback['registration_manifest_sha256']==REGISTRATION_PIN
        and readback['source_audio_clock_agreement'] is True and readback['selected_avi_channel']==1
        and readback['AV_alignment_verified'] is False and readback['ROI_or_visual_parent_verified'] is False
        and type(readback['max_direct_error']) in (int,float) and math.isfinite(readback['max_direct_error'])
        and 0<=readback['max_direct_error']<=1e-10 and len(readback['direct_checks'])==12,
        'Accepted independent saved-array readback must already have passed')
    return dict(sample_id='Ses03F_impro01_F002',source_audio_clock_agreement=True,scope=SCOPE,
        primary_pairs=[dict(pair_id=x['pair_id'],correlation=x['signed_peak_correlation'],lag_samples=x['best_lag_samples'],peak_minus_secondary=x['peak_minus_secondary']) for x in primary],
        output_rate=16000,all_six_comparisons_retained=True,AV_alignment_verified=False,ROI_identity_verified=False,
        visual_trained_parent_bound=False,physical_lip_audio_synchrony_verified=False,whole_dialogue_clock_agreement_verified=False,
        automatic_clock_correction_applied=False)

def verify_source_clock_status_inputs(experiment_directory,*,expected_experiment_manifest_sha256):
    require(expected_experiment_manifest_sha256==EXPERIMENT_PIN,'Fixed accepted source-clock experiment pin required')
    root=Path(experiment_directory);manifest_raw=bounded(root/'manifest_R1.json')
    require(sha(manifest_raw)==EXPERIMENT_PIN,'Accepted source-clock experiment manifest bytes differ')
    m=json.loads(manifest_raw);consumed={}
    names=['registration_R1/manifest.json','registration_R1/registration.json','registration_R1/sources/policy.json',
           'registration_R1/sources/producer.py','execution_R1/result/manifest.json','execution_R1/result/report.json',
           'execution_R1/process_receipt.json','execution_R1/OS_job_before_import.json','execution_R1/request.json',
           'actual_saved_array_readback_R1.json']
    for name in names:consumed[name]=checked_member(root,m,name)
    require(sha(consumed['registration_R1/manifest.json'])==REGISTRATION_PIN
        and sha(consumed['execution_R1/result/manifest.json'])==RESULT_PIN
        and sha(consumed['registration_R1/sources/policy.json'])==POLICY_PIN
        and sha(consumed['registration_R1/sources/producer.py'])==PRODUCER_PIN,'Registered source/result pins differ')
    result_manifest=json.loads(consumed['execution_R1/result/manifest.json'])
    report_raw=consumed['execution_R1/result/report.json'];report_identity=result_manifest['files']['report.json']
    require(len(report_raw)==report_identity['bytes'] and sha(report_raw)==report_identity['sha256'],'Result report byte binding differs')
    request_raw=consumed['execution_R1/request.json'];job=json.loads(consumed['execution_R1/OS_job_before_import.json'])
    require(sha(request_raw)==job['handshake']['request_sha256'],'Original exact-PID handshake request pin differs')
    status=_validate_clock_records(json.loads(consumed['registration_R1/registration.json']),json.loads(report_raw),
        json.loads(consumed['execution_R1/process_receipt.json']),job,json.loads(request_raw),json.loads(consumed['actual_saved_array_readback_R1.json']))
    return dict(status=status,consumed_metadata={name:dict(bytes=len(raw),sha256=sha(raw)) for name,raw in consumed.items()},
        experiment_manifest_sha256=EXPERIMENT_PIN,registration_manifest_sha256=REGISTRATION_PIN,result_manifest_sha256=RESULT_PIN,
        scientific_arrays_or_media_reread=False,model_or_case_reader_calls=0)

def _inject_status_bar(original,status,provenance,template):
    require('id="f002-source-clock-status"' not in original and 'id="f002-source-clock-status-payload"' not in original,'No status slot may already exist')
    anchor=list(re.finditer(r'<div\b[^>]*\bid="f002-av-reference-replay"[^>]*>',original))
    require(len(anchor)==1,'Exactly one fixed accepted F002 root anchor required')
    require(template.count('__SOURCE_CLOCK_STATUS_JSON__')==template.count('__PRIMARY_CORRELATIONS__')==template.count('__PRIMARY_LAGS__')==1,'One independent status slot template required')
    pairs=status['primary_pairs']
    slot=template.replace('__PRIMARY_CORRELATIONS__',' / '.join(f"{x['correlation']:.6f}" for x in pairs))
    slot=slot.replace('__PRIMARY_LAGS__',' / '.join(str(x['lag_samples']).replace('-','−') for x in pairs))
    slot=slot.replace('__SOURCE_CLOCK_STATUS_JSON__',canonical(dict(**status,provenance=provenance)).decode('utf-8').replace('<','\\u003c'))
    position=anchor[0].end();joined=original[:position]+'\n'+slot+original[position:]
    require(joined.replace('\n'+slot,'',1)==original,'Original scientific display bytes must remain exactly recoverable')
    return joined,slot

def build_f002_source_clock_status_view(output,*,accepted_av_html=OLD_VIEW,expected_av_html_sha256,
        experiment_directory=EXPERIMENT,expected_experiment_manifest_sha256,report_output=None):
    require(expected_av_html_sha256==OLD_VIEW_PIN,'Only the accepted R2 F002 view may be extended')
    raw=bounded(accepted_av_html,1_000_000);require(sha(raw)==OLD_VIEW_PIN,'Accepted R2 view byte pin differs')
    validation=verify_source_clock_status_inputs(experiment_directory,expected_experiment_manifest_sha256=expected_experiment_manifest_sha256)
    provenance={key:validation[key] for key in ['experiment_manifest_sha256','registration_manifest_sha256','result_manifest_sha256']}
    template=bounded(TEMPLATE,16*1024).decode('utf-8')
    joined,slot=_inject_status_bar(raw.decode('utf-8'),validation['status'],provenance,template);new=joined.encode('utf-8')
    require(len(new)<1_000_000,'Status-extended fragment must remain below one million bytes')
    output=Path(output);report_output=Path(report_output) if report_output is not None else output.with_suffix('.clock-report.json')
    require(not output.exists() and not report_output.exists(),'New unique view and independent report required')
    output.parent.mkdir(parents=True,exist_ok=True);report_output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as stream:stream.write(new)
    report=dict(schema_version=1,status='accepted_local_source_audio_clock_status_added',path=str(output.resolve()),bytes=len(new),sha256=sha(new),
        previous_view_sha256=OLD_VIEW_PIN,source_clock=validation['status'],input_provenance=provenance,
        consumed_metadata=validation['consumed_metadata'],original_view_removed_slot_recovers_previous_bytes=True,
        original_audio_JPEG_model_outputs_GxI_and_layer_preview_bytes_unchanged=True,old_zero_offset_hypothesis_unchanged=True,
        new_model_or_case_reader_or_related_array_calls=0,original_media_or_numpy_array_reads=0,browser_runtime_QA_performed=False,
        source_sha256=sha(bounded(__file__)),slot_template_sha256=sha(template.encode('utf-8')),
        contains_private_original_media=True)
    with report_output.open('xb') as stream:stream.write(canonical(report)+b'\n')
    require(output.read_bytes()==new,'New status view byte readback differs')
    return dict(report=report,report_path=str(report_output.resolve()))

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args(argv)
    result=build_f002_source_clock_status_view(args.output,expected_av_html_sha256=OLD_VIEW_PIN,expected_experiment_manifest_sha256=EXPERIMENT_PIN)
    print(json.dumps(result,ensure_ascii=True))

if __name__=='__main__':main()
