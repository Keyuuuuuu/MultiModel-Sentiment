"""A new quality cohort must account for every error with immutable evidence."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from publish_crema_reviewed_cohort import publish, validate_exclusion_plan
from avemotion.manifest import sha256_file


def evidence(tmp_path):
    identity=tmp_path/'identity.json';identity.write_text('{"settings":{}}')
    errors=tmp_path/'errors';errors.mkdir()
    failed={sid:{'sample_id':sid,'error':'ValueError: CREMA WAV/video duration mismatch: 2 vs 3s'}
            for sid in ('1001_DFA_ANG_XX','1002_DFA_ANG_XX')}
    entries=[]
    for sid,item in failed.items():
        path=errors/(sid+'.json');path.write_text(json.dumps(item))
        entries.append({'sample_id':sid,'reason':'Shared source timeline is unverified under fixed .25 s criterion',
                        'observed_error':item['error'],'failure_sha256':sha256_file(path)})
    plan={'parent_identity_sha256':sha256_file(identity),'exclusions':entries}
    return identity,errors,failed,plan


def test_complete_exclusion_plan_preserves_evidence(tmp_path):
    identity,errors,failed,plan=evidence(tmp_path)
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    before={p.name:p.read_bytes() for p in errors.iterdir()}
    assert validate_exclusion_plan(path,identity,errors,failed)==(plan,plan['exclusions'])
    assert before=={p.name:p.read_bytes() for p in errors.iterdir()}


@pytest.mark.parametrize('change', ['omit','duplicate','error','hash','reason','identity'])
def test_exclusion_plan_rejects_incomplete_or_changed_evidence(tmp_path,change):
    identity,errors,failed,plan=evidence(tmp_path)
    if change=='omit':plan['exclusions'].pop()
    elif change=='duplicate':plan['exclusions'][1]=copy.deepcopy(plan['exclusions'][0])
    elif change=='identity':plan['parent_identity_sha256']='0'*64
    else:
        key={'error':'observed_error','hash':'failure_sha256','reason':'reason'}[change]
        plan['exclusions'][0][key]='' if change=='reason' else 'changed'
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):validate_exclusion_plan(path,identity,errors,failed)


def test_running_audit_cannot_publish_new_artifacts(tmp_path):
    setup=tmp_path/'setup';setup.mkdir()
    (setup/'crema_preprocessing_status.json').write_text(json.dumps(
        {'stage':'streaming_pairs','audited_count':100,'expected_count':7442}))
    project=tmp_path/'project';project.mkdir()
    with pytest.raises(ValueError,match='must finish'):
        publish(project,tmp_path/'source',setup,tmp_path/'missing-plan.json')
    assert list(project.iterdir())==[]
