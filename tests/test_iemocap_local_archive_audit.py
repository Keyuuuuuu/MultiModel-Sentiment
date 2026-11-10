import importlib.util
import io
from pathlib import Path
import struct
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('local_audit', ROOT / 'scripts/audit_iemocap_local_archive.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_actual_root_appledouble_is_metadata():
    member = tarfile.TarInfo('./._IEMOCAP_full_release')
    assert module.member_identity(member, set()) == ('._IEMOCAP_full_release', 'appledouble_metadata')


@pytest.mark.parametrize('path', ['../outside', '/absolute', 'other/file', './._unrelated',
                                  './IEMOCAP_full_release/../outside'])
def test_other_root_or_traversal_is_rejected(path):
    with pytest.raises(ValueError):
        module.member_identity(tarfile.TarInfo(path), set())


def test_sidecar_named_like_video_is_not_counted_as_video(tmp_path):
    archive = tmp_path / 'fixture.tar.gz'
    metadata = struct.pack('>II16sH', 0x00051607, 0x00020000, b'Mac OS X        ', 0)
    with tarfile.open(archive, 'w:gz') as out:
        for name, content in [('._IEMOCAP_full_release', metadata),
                              ('IEMOCAP_full_release/Session1/._clip.avi', metadata),
                              ('IEMOCAP_full_release/Session1/clip.avi', b'RIFF0000AVI '),
                              ('IEMOCAP_full_release/Session1/clip.wav', b'RIFF0000WAVE')]:
            member = tarfile.TarInfo('./' + name)
            member.size = len(content)
            out.addfile(member, io.BytesIO(content))
    result = module.audit(archive, tmp_path / 'audit', require_sessions=False)
    assert result['files'] == 4 and result['metadata_files'] == 2
    assert result['sessions']['1']['avi'] == result['sessions']['1']['wav'] == 1
    assert result['all_member_bytes_read'] and result['gzip_CRC_checked']
    assert not result['remote_ready'] and not result['extracted']


def test_invalid_appledouble_and_duplicate_or_link_rejected():
    with pytest.raises(ValueError):
        module.check_appledouble(b'x' * 26, 26)
    member = tarfile.TarInfo('./IEMOCAP_full_release/file')
    with pytest.raises(ValueError):
        module.member_identity(member, {'IEMOCAP_full_release/file'})
    member.type = tarfile.SYMTYPE
    with pytest.raises(ValueError):
        module.member_identity(member, set())
