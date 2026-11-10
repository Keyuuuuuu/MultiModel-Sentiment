"""Bounded file/evidence consistency checks before any visual-parent load.

Hashing a checkpoint file never deserializes its metadata/tensors or proves
training. Even complete file consistency returns no model/resource authority.
"""
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from .visual_v0_parent_contract import validate_visual_v0_parent_spec,parent_spec_sha256,canonical_parent_json,ROLE_ROOTS

REVIEWED_SOURCES={
    'models.py':'f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952',
    'datasets.py':'4c904d79de24ff07afe827e14e493b9d37845196cea5a7a947354110a058dc79',
    'train.py':'0c9d54454e704f6e1bf4301f6543f802f2304a949bace6f7179227dc06bdffa9',
}
CLASSES=['ang','hap','neu','sad']
CLIP_REVISION='57c216476eefef5ab752ec549e440a49ae4ae5f3'
PROTOCOL='iemocap_full4_3train_1val_1test_sessions_v1'

def _require(value,message):
    if not value:raise ValueError(message)
def _hex(value):return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _finite(value):return type(value) in (int,float) and math.isfinite(value)
def _linked(path):return path.is_symlink() or getattr(path,'is_junction',lambda:False)()
def _identity(path):
    st=path.stat();return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns
def _pairs(items):
    result={}
    for key,value in items:
        _require(key not in result,'Duplicate evidence JSON key refused');result[key]=value
    return result
def _json(raw):
    def bad(_):raise ValueError('Nonfinite evidence JSON refused')
    value=json.loads(raw,object_pairs_hook=_pairs,parse_constant=bad)
    def walk(item):
        if type(item) is float:_require(math.isfinite(item),'Overflowed evidence number refused')
        elif type(item) is dict:
            for element in item.values():walk(element)
        elif type(item) is list:
            for element in item:walk(element)
    walk(value);return value
def _lines(raw):
    text=raw.decode('utf-8-sig');rows=[_json(line) for line in text.splitlines() if line.strip()]
    _require(0<len(rows)<=100000,'Bounded nonempty JSONL evidence required');return rows

def _config(cfg,parent):
    _require(type(cfg) is dict and type(cfg.get('schema_version')) is int and cfg['schema_version']==1
        and cfg.get('dataset')=='iemocap' and cfg.get('experiment_name')=='IEMO4-V001'
        and type(cfg.get('seed')) is int and cfg['seed']==parent['seed'],'Actual original V001 configuration differs')
    expected=dict(branch='visual',variant='v0',pretrained_name='openai/clip-vit-base-patch16',revision=CLIP_REVISION,
        freeze_backbone=True,unfreeze_last_n=0,classifier_hidden_dim=0,dropout=.2)
    model=cfg.get('model',{})
    _require(type(model) is dict and all(type(model.get(k)) is type(v) and model[k]==v for k,v in expected.items()),
        'Exact reviewed frozen V0 linear768to4 head/CLIP revision required, not default hidden MLP or CREMA V1')
    training=cfg.get('training',{})
    _require(type(training) is dict and training.get('precision')=='bf16' and training.get('cache_visual_features') is True
        and training.get('selection_metric')=='uar' and type(training.get('epochs')) is int and 1<=training['epochs']<=200
        and type(training.get('patience')) is int and 1<=training['patience']<=training['epochs'],
        'Original BF16 frozen-feature-cache validation-selection configuration required')
    return training

def _protocol(records,split,parent,sample):
    _require(type(split) is dict and type(split.get('schema_version')) is int and split['schema_version']==1
        and split.get('dataset')=='iemocap' and split.get('seed')==2026 and type(split.get('seed')) is int
        and split.get('classes')==CLASSES and split.get('protocol')==parent['protocol_id']==PROTOCOL,
        'Actual original four-class visual protocol/split identity differs')
    if 'input_modalities' in split:_require(type(split['input_modalities']) is list and 'visual' in split['input_modalities'],
        'Explicit audio-only protocol cannot supply visual inputs')
    by_id={}
    for row in records:
        _require(type(row) is dict and all(key in row for key in ['sample_id','dataset','label','label_name','speaker','session','group_id']),
            'Original cohort row lacks producer fields')
        sid=row['sample_id'];label=row['label']
        _require(type(sid) is str and re.fullmatch('[A-Za-z0-9_.-]+',sid) is not None and sid not in by_id and row['dataset']=='iemocap'
            and type(label) is int and 0<=label<4 and row['label_name']==CLASSES[label], 'Cohort IDs/dataset/original class order differ')
        _require(all(type(row[k]) is str and row[k] for k in ['speaker','session','group_id'])
            and row['group_id']==row['session'] and row['session'] in [f'Session{i}' for i in range(1,6)], 'Original session grouping differs')
        if 'dialog_id' in row:_require(type(row['dialog_id']) is str and bool(row['dialog_id']),'Original dialog identity must be a nonempty string')
        if 'input_modalities' in row:_require(type(row['input_modalities']) is list and 'visual' in row['input_modalities'],
            'Explicit audio-only row cannot supply visual RGB')
        by_id[sid]=row
    folds=split.get('folds')
    _require(type(folds) is list and len(folds)==5 and all(type(f) is dict and type(f.get('fold')) is int for f in folds)
        and sorted(f['fold'] for f in folds)==list(range(5)),'Exactly original folds0..4 required')
    test_counts={sid:0 for sid in by_id};chosen=None
    for fold in folds:
        ids=[];groups=[];speakers=[];dialogs=[];actual_groups={}
        for partition in ('train','val','test'):
            values=fold.get(partition)
            _require(type(values) is list and values and all(type(v) is str and v in by_id for v in values)
                and len(values)==len(set(values)),'Invalid original partition IDs')
            ids.append(set(values));groups.append({by_id[v]['group_id'] for v in values})
            speakers.append({by_id[v]['speaker'] for v in values});dialogs.append({by_id[v].get('dialog_id',v) for v in values})
            _require({by_id[v]['label'] for v in values}==set(range(4)),'Original partition missing classes')
            actual_groups[partition]=sorted(groups[-1])
            if partition=='test':
                for sid in values:test_counts[sid]+=1
        for sets in [ids,groups,speakers,dialogs]:
            _require(all(not sets[a].intersection(sets[b]) for a,b in [(0,1),(0,2),(1,2)]),'Original sample/session/speaker/dialog leakage')
        _require(set.union(*ids)==set(by_id) and fold.get('group_assignments')==actual_groups,'Original fold coverage/group assignments differ')
        test_session=f'Session{fold["fold"]+1}';val_session=f'Session{(fold["fold"]+1)%5+1}'
        expected_groups=dict(train=sorted({f'Session{i}' for i in range(1,6)}-{test_session,val_session}),
            val=[val_session],test=[test_session])
        _require(actual_groups==expected_groups,'Original three-train/one-val/one-test session rotation differs')
        if fold['fold']==parent['fold']:chosen=fold
    _require(set(test_counts.values())=={1},'Every original sample must appear in test metadata once across five folds')
    _require(sample['sample_id'] in chosen[sample['partition']],'Selected sample is outside fixed train/val partition')
    return by_id[sample['sample_id']],chosen

def _fit(fit,status,epochs,training):
    _require(type(status) is dict and status.get('stage')=='run_training' and status.get('status')=='completed',
        'Actual run_training terminal report is not completed')
    try:
        start=datetime.fromisoformat(status['started_at_utc']);finish=datetime.fromisoformat(status['finished_at_utc'])
        _require(start.tzinfo is not None and finish.tzinfo is not None and start.utcoffset().total_seconds()==0
            and finish.utcoffset().total_seconds()==0 and finish>=start,'Original producer UTC run times required')
    except (KeyError,TypeError,ValueError) as error:raise ValueError('Original run terminal timestamps required') from error
    _require(type(fit) is dict and fit.get('selection_metric')=='uar' and fit.get('test_evaluated') is False
        and type(fit.get('best_epoch')) is int and type(fit.get('epochs_completed')) is int
        and 1<=fit['best_epoch']<=fit['epochs_completed']==len(epochs)<=training['epochs'], 'Actual fit selection summary is inconsistent')
    best=-1.;best_epoch=None;stale=0
    for index,row in enumerate(epochs,1):
        _require(type(row) is dict and type(row.get('epoch')) is int and row['epoch']==index
            and type(row.get('val')) is dict and _finite(row['val'].get('uar')) and 0<=row['val']['uar']<=1
            and type(row.get('selected')) is bool,'Original ordered validation epoch record required')
        value=row['val']['uar'];selected=value>best
        _require(row['selected'] is selected,'Selected epoch flags disagree with first strict validation maximum')
        _require(stale<training['patience'],'Epoch continued past original early-stop guard')
        if selected:best=value;best_epoch=index;stale=0
        else:stale+=1
    _require(best_epoch==fit['best_epoch'] and _finite(fit.get('best_validation_value'))
        and 0<=fit['best_validation_value']<=1 and fit['best_validation_value']==best,'Selected validation maximum/epoch differs')
    _require(len(epochs)==training['epochs'] or stale>=training['patience'],'Short fit has no original early-stop completion evidence')
    return dict(best_epoch=best_epoch,epochs_completed=len(epochs),reported_best_validation_value=best,
        early_stop_consistent=stale>=training['patience'],terminal_reports_are_not_physical_training_authentication=True)

def verify_visual_v0_parent_files(spec_path,*,expected_spec_sha256,roots,max_seconds=30):
    """Verify twelve original file bindings; return no loaded/authenticated model."""
    _require(_hex(expected_spec_sha256),'External parent spec SHA256 required')
    _require(_finite(max_seconds) and 0<max_seconds<=120,'Finite evidence-check deadline required')
    started=time.monotonic()
    def deadline():_require(time.monotonic()-started<max_seconds,'Parent evidence deadline exceeded')
    def regular(path,bound):
        _require(path.is_file() and not _linked(path) and not any(_linked(p) for p in path.parents)
            and 0<path.stat().st_size<=bound,'Bounded regular unlinked parent evidence required')
    path=Path(spec_path);regular(path,128*1024);before=_identity(path);spec_raw=path.read_bytes()
    _require(_identity(path)==before and hashlib.sha256(spec_raw).hexdigest()==expected_spec_sha256,'External parent spec bytes differ')
    spec=validate_visual_v0_parent_spec(_json(spec_raw));parent=spec['parent'];sample=spec['sample']
    _require(type(roots) is dict and set(roots)==set(ROLE_ROOTS.values()),'Four explicit local evidence locator roots required')
    locations={}
    for name,value in roots.items():
        root=Path(value)
        _require(root.is_absolute() and not str(root).startswith('\\\\') and root.is_dir() and not _linked(root)
            and not any(_linked(p) for p in root.parents),'Absolute local unlinked evidence roots required')
        locations[name]=root.resolve()
    _require(locations['run'].name==parent['run_id'],'Actual run locator directory must bind frozen run ID')
    paths={};identities={};buffers={};seen=[];observed={}
    for role,item in spec['artifacts'].items():
        candidate=locations[item['root']]/item['path'];regular(candidate,item['bytes'])
        _require(candidate.resolve().is_relative_to(locations[item['root']]),'Evidence member escaped its explicit root')
        _require(all(not os.path.samefile(candidate,previous) for previous in seen),'Physical same-file/hardlink artifact alias refused')
        seen.append(candidate);paths[role]=candidate;identities[role]=_identity(candidate)
        _require(identities[role][2]==item['bytes'],'Actual evidence file length differs')
        if role in ('prepared_npz','checkpoint'):continue
        digest=hashlib.sha256();retained=[];count=0
        with candidate.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                deadline();count+=len(block);_require(count<=item['bytes'],'Evidence file grew while read')
                digest.update(block)
                if role!='checkpoint':retained.append(block)
        _require(count==item['bytes'] and digest.hexdigest()==item['sha256'] and _identity(candidate)==identities[role],
            'Evidence SHA/length/file identity differs')
        observed[role]=dict(bytes=count,sha256=digest.hexdigest())
        if role!='checkpoint':buffers[role]=b''.join(retained)
    cfg=_json(buffers['configuration']);training=_config(cfg,parent)
    metadata=_json(buffers['training_metadata']);split=_json(buffers['splits']);records=_lines(buffers['manifest'])
    _require(split.get('manifest_sha256')==spec['artifacts']['manifest']['sha256'],'Split does not bind original manifest bytes')
    row,parts=_protocol(records,split,parent,sample)
    _require(type(metadata) is dict and canonical_parent_json(metadata.get('config'))==canonical_parent_json(cfg) and type(metadata.get('fold')) is int
        and metadata['fold']==parent['fold'] and metadata.get('classes')==CLASSES and metadata.get('protocol')==parent['protocol_id']
        and metadata.get('manifest_sha256')==spec['artifacts']['manifest']['sha256']
        and metadata.get('split_sha256')==spec['artifacts']['splits']['sha256']
        and metadata.get('group_assignments')==parts['group_assignments']
        and metadata.get('train_samples')==len(parts['train']) and type(metadata.get('train_samples')) is int
        and metadata.get('val_samples')==len(parts['val']) and type(metadata.get('val_samples')) is int,
        'Original metadata/config/protocol/selected fold counts differ')
    _require(type(metadata.get('environment')) is dict and type(metadata['environment'].get('source_sha256')) is dict,
        'Original source environment mapping required')
    environment=metadata['environment']['source_sha256']
    for role,name in [('model_source','models.py'),('dataset_source','datasets.py'),('train_source','train.py')]:
        _require(environment.get(name)==spec['artifacts'][role]['sha256']==REVIEWED_SOURCES[name],
            'Original source/environment bytes differ from reviewed V001 adapter')
    fit=_json(buffers['fit_summary']);status=_json(buffers['run_status']);epochs=_lines(buffers['epochs'])
    selection=_fit(fit,status,epochs,training)
    _require(fit.get('checkpoint_sha256')==spec['artifacts']['checkpoint']['sha256'],'Selection summary checkpoint file SHA differs')
    prepared=spec['artifacts']['prepared_npz']
    _require(row.get('prepared_sha256')==prepared['sha256'] and type(row.get('prepared_path')) is str
        and row['prepared_path'].replace('\\','/').rsplit('/',1)[-1]==sample['sample_id']+'.npz'
        and type(row.get('preparation')) is dict and type(row.get('num_frames')) is int,
        'Selected original manifest row does not bind actual prepared RGB identity')
    if 'prepared_bytes' in row:_require(row['prepared_bytes']==prepared['bytes'],'Original manifest prepared length differs')
    # Cheap original metadata/split/source consistency precedes large weight IO.
    checkpoint=spec['artifacts']['checkpoint'];digest=hashlib.sha256();count=0
    with paths['checkpoint'].open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            deadline();count+=len(block);_require(count<=checkpoint['bytes'],'Checkpoint file grew during bounded hash')
            digest.update(block)
    _require(count==checkpoint['bytes'] and digest.hexdigest()==checkpoint['sha256']
        and _identity(paths['checkpoint'])==identities['checkpoint'],'Checkpoint file SHA/identity differs')
    observed['checkpoint']=dict(bytes=count,sha256=digest.hexdigest())
    from .visual_v0_prepared_npz import inspect_visual_prepared_npz
    deadline()
    rgb=inspect_visual_prepared_npz(paths['prepared_npz'],expected_sha256=prepared['sha256'],expected_bytes=prepared['bytes'],
        sample_id=sample['sample_id'],expected_preparation=row['preparation'],expected_num_frames=row['num_frames'],
        max_seconds=min(10,max_seconds-(time.monotonic()-started)))
    observed['prepared_npz']=dict(bytes=rgb['observed_file_bytes'],sha256=rgb['observed_file_sha256'])
    for role,candidate in paths.items():
        regular(candidate,spec['artifacts'][role]['bytes']);_require(_identity(candidate)==identities[role],'Evidence member changed after consumption')
    _require(path.read_bytes()==spec_raw and _identity(path)==before,'Parent spec changed during evidence checks');deadline()
    return dict(schema_version=1,work_package='VISUAL-V0-PARENT-FILE-EVIDENCE-001',
        status='twelve_file_bindings_and_internal_evidence_consistent_checkpoint_not_deserialized',
        external_spec_sha256=expected_spec_sha256,parent_spec_sha256=parent_spec_sha256(spec),
        parent=parent,sample=sample,observed_file_bindings=observed,selection_consistency=selection,
        run_id_is_external_declaration_bound_to_locator=True,run_identity_independently_authenticated=False,
        selected_original_label=row['label'],selected_original_label_name=row['label_name'],
        selected_partition_metadata_membership_verified=True,original_five_fold_metadata_disjointness_checked=True,
        prepared_RGB_header_and_small_provenance=rgb,
        analysis_view=spec['analysis_view'],training_cache_precision='bf16',analysis_raw_precision='fp32',
        historical_training_input_or_probability_reproduced=False,
        checkpoint_file_hashed=True,checkpoint_payload_deserialized=False,checkpoint_tensor_metadata_inspected=False,
        strict_model_state_loading_verified=False,trained_parent_bound=False,actual_parent_classes_authenticated=False,
        original_media_authenticated=False,training_prepared_RGB_authenticated=False,normalized_FP32_input_exported=False,
        source_ROI_identity_verified=False,physical_or_global_AV_verified=False,real_visual_numeric_admission=False,
        resource_admission=False,execution_authorized=False,model_forwards=0,input_backwards=0,
        file_consistency_is_not_physical_training_or_data_provenance_authentication=True,
        next_required='original_source_and_ROI_evidence_fixed_RGB_normalization_export_and_separately_admitted_checkpoint_payload_strict_CLIP_materialization')
