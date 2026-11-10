import hashlib,io,sys,zipfile
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import iemocap_npz_platform as p


def sample(creator=0,names=p.NAMES):
    f=io.BytesIO()
    with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for i,name in enumerate(names):
            info=zipfile.ZipInfo(name);info.create_system=creator;info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,b'SYNTHETIC_NPY_BOUNDARY_ONLY'+bytes([i]))
    return f.getvalue()


def test_only_creator_metadata_changes_and_whole_original_SHA_and_all_member_bytes_are_restored():
    original=sample(0);linux=sample(3);assert original!=linux
    result,report=p.normalize_to_locked_sha(linux,hashlib.sha256(original).hexdigest())
    assert result==original and report['changed_bytes']==3 and report['original_payloads_identical']
    assert not report['scientific_promotion_allowed']


def test_already_locked_container_is_unchanged():
    data=sample(0);result,r=p.normalize_to_locked_sha(data,hashlib.sha256(data).hexdigest());assert result==data and r['changed_bytes']==0


@pytest.mark.parametrize('change',['unknown_creator','wrong_sha','schema','truncated','oversize','payload_changed'])
def test_no_wrong_payload_or_unbounded_or_unrelated_archive_can_be_accepted(change):
    original=sample(0);data=sample(3);wanted=hashlib.sha256(original).hexdigest()
    if change=='unknown_creator':data=sample(7)
    elif change=='wrong_sha':wanted='f'*64
    elif change=='schema':data=sample(3,['../audio.npy','sample_rate.npy','metadata_json.npy'])
    elif change=='truncated':data=data[:-10]
    elif change=='oversize':data=b'x'*(p.MAX_BYTES+1)
    else:
        data=bytearray(data);data[45]^=1;data=bytes(data)
    with pytest.raises((ValueError,zipfile.BadZipFile,RuntimeError)):p.normalize_to_locked_sha(data,wanted)
