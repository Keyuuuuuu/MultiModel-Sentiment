from copy import deepcopy
from pathlib import Path
import csv
import importlib.util
import io
import json
import struct
import zlib
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('adaptive_result_adapter',ROOT/'scripts/ser_adaptive_result_adapter.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def write_json(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def png():
    def chunk(k,data):return struct.pack('>I',len(data))+k+data+struct.pack('>I',zlib.crc32(k+data)&0xffffffff)
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1,1,8,6,0,0,0))+chunk(b'IDAT',zlib.compress(b'\0\0\0\0\xff'))+chunk(b'IEND',b'')


@pytest.fixture
def fitted(tmp_path):
    root=tmp_path/'fit';root.mkdir()
    classes=m.CLASSES['iemocap'];records=[]
    for session in range(5):
        for label,c in enumerate(classes):
            records.append(dict(sample_id=f's{session}c{label}',dataset='iemocap',label=label,label_name=c,
                session=f'Session{session+1}',group_id=f'Session{session+1}',speaker=f'speaker{session}',dialog_id=f'dialog{session}'))
    manifest=''.join(json.dumps(x,sort_keys=True)+'\n' for x in records).encode()
    (root/'protocol').mkdir();(root/'protocol/manifest.jsonl').write_bytes(manifest)
    split=dict(schema_version=1,classes=classes,manifest_sha256=m.digest(manifest),protocol='full4-fixture',folds=[])
    for f in range(5):
        ids=lambda groups:[r['sample_id'] for r in records if int(r['session'][-1])-1 in groups]
        split['folds'].append(dict(fold=f,train=ids(set(range(5))-{f,(f+1)%5}),val=ids({(f+1)%5}),test=ids({f})))
    write_json(root/'protocol/splits.json',split)
    config=dict(dataset='iemocap',experiment_name='frozen_audio_config',seed=2026,
                training=dict(epochs=3,patience=1,selection_metric='uar'))
    write_json(root/'config.json',config)
    sources={}
    for name in ('train','metrics','models','reporting','manifest','splits'):
        target=root/f'source/avemotion/{name}.py';target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/f'src/avemotion/{name}.py').read_bytes());sources[target.relative_to(root).as_posix()]=m.digest(target.read_bytes())
    job=dict(schema_version=1,run_id='synthetic-independent-run',experiment_id='IEMO4-A001',config_experiment_name=config['experiment_name'],
             dataset='iemocap',protocol=split['protocol'],classes=classes,fold=0,seed=2026,partition='val',fit_only=True,
             test_enabled=False,training_entry='avemotion.train.run_training',manifest_sha256=m.digest(manifest),
             split_sha256=m.digest((root/'protocol/splits.json').read_bytes()),config_sha256=m.digest((root/'config.json').read_bytes()),
             source_files=sources,source_sha256=m.digest(m.canonical(sources)))
    meta={k:job[k] for k in ('manifest_sha256','split_sha256','fold','classes','protocol')}
    meta.update(config=config,train_samples=12,val_samples=4,training_metric_mode='online optimization; augmented',
                environment=dict(source_sha256={Path(k).name:v for k,v in sources.items()}))
    write_json(root/'metadata.json',meta)
    write_json(root/'run_status.json',dict(stage='run_training',status='completed',started_at_utc='2026-11-04T00:00:00+00:00',finished_at_utc='2026-11-04T00:01:00+00:00'))
    actual=dict(n=4,wa=1.,uar=1.,macro_f1=1.,precision=[1.]*4,recall=[1.]*4,f1=[1.]*4,support=[1]*4,
                confusion_matrix=[[int(i==j) for j in range(4)] for i in range(4)],loss=.1)
    history=[]
    for epoch,uar in ((1,1.),(2,.75)):
        history.append(dict(epoch=epoch,train=dict(n=12,wa=.8,uar=.8,macro_f1=.8,loss=.5),
            val=dict(n=4,wa=uar,uar=uar,macro_f1=uar,loss=.1),seconds=10.,lr=[.001],selected=epoch==1))
    (root/'epochs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in history))
    write_json(root/'fit_summary.json',dict(best_epoch=1,selection_metric='uar',best_validation_value=1.,epochs_completed=2,test_evaluated=False,checkpoint_sha256='b'*64))
    write_json(root/'best_validation/metrics.json',dict(fold=0,epoch=1,classes=classes,metrics=actual))
    with (root/'best_validation/predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['sample_id','label','prediction',*['p_'+c for c in classes]])
        for r in records:
            if r['sample_id'] not in split['folds'][0]['val']:continue
            y=r['label'];w.writerow([r['sample_id'],y,y,*[float(k==y) for k in range(4)]])
    with (root/'best_validation/per_class.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['class','precision','recall','f1','support'])
        for c in classes:w.writerow([c,1.,1.,1.,1])
    with (root/'best_validation/confusion_matrix.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['true/predicted',*classes])
        for k,c in enumerate(classes):w.writerow([c,*actual['confusion_matrix'][k]])
    for name in m.REQUIRED:
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
        if name.endswith('.png'):p.write_bytes(png())
        elif not p.exists():p.write_text('synthetic complete report/log\n')
    return root,job


def test_completed_fit_normalizes_to_existing_planner_without_touching_test_or_weights(fitted):
    root,job=fitted;(root/'test').mkdir();(root/'test/metrics.json').write_text('invalid forbidden test content')
    result=m.adapt_fit(root,job,m.freeze_fit(root,job))
    assert result['metrics']['uar']==1. and result['metrics']['n']==4 and result['best_epoch']==1
    assert result['evidence_verified'] and not result['dispatch_allowed']
    assert not result['checkpoint_bytes_verified_by_adapter'] and not result['parent_gate_passed']
    assert 'gpu_seconds' not in result['timing'] and not result['timing']['gpu_utilization_measured']
    assert not any('test/' in p for p in result['artifact_sha256'])
    import sys;sys.path.insert(0,str(ROOT/'scripts'))
    from ser_adaptive_batch_planner import review_result
    decision=review_result(result)
    assert decision['action']=='register_reference_then_continue_prepared_comparisons'
    assert not decision['dispatch_allowed'] and 'train_val_UAR_gap_pp' not in decision


@pytest.mark.parametrize('change',['test_enabled','partition','dataset','classes','source_sha256'])
def test_wrong_job_cannot_become_a_validation_fit(fitted,change):
    root,job=fitted
    job[change]={'test_enabled':True,'partition':'test','dataset':'crema','classes':list(reversed(job['classes'])),'source_sha256':'0'*64}[change]
    with pytest.raises(ValueError):m.freeze_fit(root,job)


@pytest.mark.parametrize('change',['metric','probability','argmax','coverage','label','best_epoch','epoch_gap','early_stop','running','config','runtime_source','source_file','plot','class_report','confusion_csv','speaker_leak','seed','protocol'])
def test_semantic_changes_refused_even_after_refreezing_valid_transport(fitted,change):
    root,job=fitted
    if change=='metric':
        p=root/'best_validation/metrics.json';d=json.loads(p.read_text());d['metrics']['uar']=.9;write_json(p,d)
    elif change in ('probability','argmax','coverage','label'):
        p=root/'best_validation/predictions.csv';rows=list(csv.reader(io.StringIO(p.read_text())))
        if change=='probability':rows[1][3]='nan'
        elif change=='argmax':rows[1][2]='1'
        elif change=='label':rows[1][1]='1'
        else:rows.pop()
        with p.open('w',newline='') as f:csv.writer(f).writerows(rows)
    elif change=='best_epoch':
        p=root/'fit_summary.json';d=json.loads(p.read_text());d['best_epoch']=2;write_json(p,d)
    elif change in ('epoch_gap','early_stop'):
        p=root/'epochs.jsonl';rows=[json.loads(s) for s in p.read_text().splitlines()]
        if change=='epoch_gap':rows[1]['epoch']=4
        else:rows.pop()
        p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    elif change=='running':
        p=root/'run_status.json';d=json.loads(p.read_text());d['status']='running';write_json(p,d)
    elif change=='config':
        p=root/'config.json';d=json.loads(p.read_text());d['seed']=7;write_json(p,d)
    elif change=='runtime_source':
        p=root/'metadata.json';d=json.loads(p.read_text());d['environment']['source_sha256']['train.py']='0'*64;write_json(p,d)
    elif change=='source_file':(root/'source/avemotion/train.py').write_text('different source')
    elif change=='plot':(root/'learning_curves.png').write_bytes(b'fake PNG')
    elif change=='class_report':
        p=root/'best_validation/per_class.csv';p.write_text(p.read_text().replace('1.0,1.0,1.0,1','0.5,1.0,1.0,1',1))
    elif change=='confusion_csv':
        p=root/'best_validation/confusion_matrix.csv';p.write_text(p.read_text().replace('ang,1,0','ang,0,1',1))
    elif change=='speaker_leak':
        p=root/'protocol/manifest.jsonl';rows=[json.loads(s) for s in p.read_text().splitlines()];rows[0]['speaker']='speaker1';p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        job['manifest_sha256']=m.digest(p.read_bytes());sp=root/'protocol/splits.json';d=json.loads(sp.read_text());d['manifest_sha256']=job['manifest_sha256'];write_json(sp,d);job['split_sha256']=m.digest(sp.read_bytes())
        mp=root/'metadata.json';d=json.loads(mp.read_text());d.update(manifest_sha256=job['manifest_sha256'],split_sha256=job['split_sha256']);write_json(mp,d)
    elif change in ('seed','protocol'):
        p=root/'metadata.json';d=json.loads(p.read_text());d['config' if change=='seed' else 'protocol']= {} if change=='seed' else 'other';write_json(p,d)
    with pytest.raises(ValueError):m.adapt_fit(root,job,m.freeze_fit(root,job))


def test_changed_bytes_after_snapshot_refused(fitted):
    root,job=fitted;snapshot=m.freeze_fit(root,job)
    (root/'run.log').write_text('mutated during collection')
    with pytest.raises(ValueError,match='Frozen artifact'):m.adapt_fit(root,job,snapshot)


@pytest.mark.parametrize('name',['../private/config.json','/other/file','test/../metrics.json','source\\x.py','a//b'])
def test_unsafe_artifact_paths_refused(name):
    with pytest.raises(ValueError):m.member(name)


def test_mixed_run_or_unlisted_test_artifact_refused(fitted):
    root,job=fitted;snap=m.freeze_fit(root,job);snap['run_id']='another-run'
    with pytest.raises(ValueError):m.adapt_fit(root,job,snap)
    snap=m.freeze_fit(root,job);snap['files']['test/metrics.json']={'bytes':0,'sha256':'0'*64}
    with pytest.raises(ValueError):m.adapt_fit(root,job,snap)


def test_output_is_immutable(tmp_path):
    p=tmp_path/'decision.json';m.write_new(p,dict(actual=False))
    with pytest.raises(FileExistsError):m.write_new(p,dict(actual=True))
@pytest.mark.parametrize('change',['meta_bool_fold','saved_bool_epoch','history_bool_epoch','nan_best_score','bool_patience','future_run_start','bad_PNG_CRC','zero_epoch_wall'])
def test_numeric_time_and_PNG_edge_cases_do_not_create_verified_evidence(fitted,change):
    root,job=fitted
    if change=='meta_bool_fold':
        p=root/'metadata.json';d=json.loads(p.read_text());d['fold']=False;write_json(p,d)
    elif change=='saved_bool_epoch':
        p=root/'best_validation/metrics.json';d=json.loads(p.read_text());d['epoch']=True;write_json(p,d)
    elif change in ('history_bool_epoch','zero_epoch_wall'):
        p=root/'epochs.jsonl';rows=[json.loads(s) for s in p.read_text().splitlines()]
        if change=='history_bool_epoch':rows[0]['epoch']=True
        else:
            for row in rows:row['seconds']=0.
        p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    elif change=='nan_best_score':
        p=root/'fit_summary.json';d=json.loads(p.read_text());d['best_validation_value']=float('nan');write_json(p,d)
    elif change=='bool_patience':
        p=root/'config.json';d=json.loads(p.read_text());d['training']['patience']=True;write_json(p,d)
        job['config_sha256']=m.digest(p.read_bytes());p=root/'metadata.json';meta=json.loads(p.read_text());meta['config']=d;write_json(p,meta)
    elif change=='future_run_start':
        p=root/'run_status.json';d=json.loads(p.read_text());d['started_at_utc']='2026-11-05T00:00:00+00:00';write_json(p,d)
    else:
        p=root/'learning_curves.png';data=bytearray(p.read_bytes());data[-1]^=1;p.write_bytes(data)
    with pytest.raises(ValueError):m.adapt_fit(root,job,m.freeze_fit(root,job))


def test_explicit_synthetic_marker_is_retained_and_cannot_drive_promotion(fitted):
    root,job=fitted;p=root/'config.json';cfg=json.loads(p.read_text());cfg['evidence_kind']='synthetic_offline_smoke_only';write_json(p,cfg)
    job['config_sha256']=m.digest(p.read_bytes());p=root/'metadata.json';meta=json.loads(p.read_text());meta['config']=cfg;write_json(p,meta)
    result=m.adapt_fit(root,job,m.freeze_fit(root,job))
    assert result['validation_artifacts_verified'] and not result['evidence_verified']
    assert not result['scientific_promotion_allowed']
    import sys;sys.path.insert(0,str(ROOT/'scripts'))
    from ser_adaptive_batch_planner import review_result
    assert review_result(result)['action']=='collect_missing_evidence'


def test_CLI_freeze_adapt_binds_exact_inputs_and_refuses_overwrite(fitted,tmp_path):
    import subprocess,sys
    root,job=fitted;job_path=tmp_path/'job.json';write_json(job_path,job)
    snapshot=tmp_path/'snapshot.json';output=tmp_path/'normalized.json'
    cmd=[sys.executable,'-B',str(ROOT/'scripts/ser_adaptive_result_adapter.py')]
    subprocess.run([*cmd,'freeze','--fit',str(root),'--job',str(job_path),'--output',str(snapshot)],check=True,capture_output=True,text=True)
    run=[*cmd,'adapt','--fit',str(root),'--job',str(job_path),'--snapshot',str(snapshot),
         '--snapshot-sha256',m.digest(snapshot.read_bytes()),'--output',str(output)]
    subprocess.run(run,check=True,capture_output=True,text=True)
    result=json.loads(output.read_text());before=output.read_bytes()
    assert result['job_input_file_sha256']==m.digest(job_path.read_bytes())
    assert result['snapshot_file_sha256']==m.digest(snapshot.read_bytes())
    assert result['next_round_decision']['dispatch_allowed'] is False
    assert result['next_round_decision']['action']=='register_reference_then_continue_prepared_comparisons'
    assert subprocess.run(run,capture_output=True).returncode!=0 and output.read_bytes()==before