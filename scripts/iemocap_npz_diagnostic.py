"""Byte-level diagnosis of one preserved failed NPZ; not model evaluation."""
import hashlib,io,zipfile
from iemocap_npz_platform import normalize_to_locked_sha,MAX_BYTES,NAMES


def diagnose_failed_bytes(raw,reference,*,synthetic=False):
    if type(raw) is not bytes or not 0<len(raw)<=MAX_BYTES or len(raw)!=reference.get('expected_bytes'):
        raise ValueError('Preserve unexpected failed NPZ size; no normalization admission')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if archive.testzip() is not None or archive.namelist()!=NAMES:raise ValueError('Original failed NPZ schema/CRC invalid')
        members=[dict(name=i.filename,bytes=i.file_size,sha256=hashlib.sha256(archive.read(i)).hexdigest(),creator_OS=i.create_system,crc32=i.CRC) for i in archive.infolist()]
    expected=reference['members']
    if len(expected)!=3 or any({k:m[k] for k in ('name','bytes','sha256','crc32')}!={k:e[k] for k in ('name','bytes','sha256','crc32')} for m,e in zip(members,expected)):
        raise ValueError('Actual original NPY payload differs from fixed local reference')
    restored,normalization=normalize_to_locked_sha(raw,reference['expected_sha256'])
    if not normalization['changed_bytes']:raise ValueError('Recorded legacy mismatch is not reproduced; preserve and stop')
    report=dict(sample_id=reference['sample_id'],actual_bytes=len(raw),actual_sha256=hashlib.sha256(raw).hexdigest(),members=members,
        original_expected_sha256=reference['expected_sha256'],normalized_sha256=hashlib.sha256(restored).hexdigest(),
        all_NPY_members_exactly_match_local_reference=True,creator_only_root_cause_verified=True,normalization=normalization,
        synthetic=synthetic,scientific_promotion_allowed=False,contains_raw_media=True)
    return report
