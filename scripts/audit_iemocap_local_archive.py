"""Read the complete official archive, including AppleDouble metadata; extract nothing."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct
import tarfile
import time

DATA_ROOT = 'IEMOCAP_full_release'
ROOT_METADATA = '._' + DATA_ROOT
BLOCK = 8 * 1024 * 1024


def member_identity(member, names):
    name = member.name.removeprefix('./').rstrip('/')
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or '..' in path.parts or '\\' in name
            or ':' in name or name in names
            or (path.parts[0] != DATA_ROOT and name != ROOT_METADATA)):
        raise ValueError('Unsafe, duplicate or unexpected archive path: ' + name)
    if not member.isdir() and not member.isfile():
        raise ValueError('Links and special files refused: ' + name)
    if name == ROOT_METADATA and not member.isfile():
        raise ValueError('Root AppleDouble sidecar must be a regular file')
    names.add(name)
    role = 'appledouble_metadata' if path.name.startswith('._') else (
        'macos_metadata' if path.name == '.DS_Store' else 'dataset')
    return name, role


def check_appledouble(prefix, size):
    # AppleDouble v2: magic 0x00051607, version 0x00020000, 26-byte header.
    if size < 26 or len(prefix) < 26:
        raise ValueError('Truncated AppleDouble metadata')
    magic, version = struct.unpack('>II', prefix[:8])
    entries = struct.unpack('>H', prefix[24:26])[0]
    if magic != 0x00051607 or version != 0x00020000 or 26 + 12 * entries > size:
        raise ValueError('Invalid AppleDouble metadata header')


def audit(path, directory, *, require_sessions=True):
    path, directory = Path(path), Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    before = path.stat()
    started = last = time.monotonic()
    sessions = {str(i): dict(avi=0, wav=0, emotion_annotation=0, transcription=0,
                            files=0, bytes=0) for i in range(1, 6)}
    names = set()
    files = expanded = metadata_files = 0
    def progress(phase, **fields):
        value = dict(at=datetime.now(timezone.utc).isoformat(), phase=phase,
                     files=files, expanded_bytes=expanded, metadata_files=metadata_files,
                     extracted=False, remote_ready=False, **fields)
        temporary = directory / 'progress.tmp'
        temporary.write_text(json.dumps(value) + '\n', encoding='utf-8')
        temporary.replace(directory / 'progress.json')
        print(json.dumps(value), flush=True)
    progress('local_archive_audit_started')
    with (directory / 'archive_members.csv').open('x', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(['path', 'bytes', 'kind', 'sha256', 'role'])
        with tarfile.open(path, 'r|gz') as archive:
            for member in archive:
                name, role = member_identity(member, names)
                if member.isdir():
                    writer.writerow([name, 0, 'directory', '', role])
                    continue
                digest, prefix, seen = hashlib.sha256(), b'', 0
                with archive.extractfile(member) as stream:
                    for chunk in iter(lambda: stream.read(BLOCK), b''):
                        digest.update(chunk)
                        seen += len(chunk)
                        if len(prefix) < 26:
                            prefix = (prefix + chunk)[:26]
                if seen != member.size:
                    raise ValueError('Truncated archive member: ' + name)
                if role == 'appledouble_metadata':
                    check_appledouble(prefix, seen)
                writer.writerow([name, seen, 'file', digest.hexdigest(), role])
                files += 1
                expanded += seen
                if role != 'dataset':
                    metadata_files += 1
                else:
                    match = re.search(r'(?:^|/)Session([1-5])/', name)
                    if match:
                        row = sessions[match[1]]
                        row['files'] += 1
                        row['bytes'] += seen
                        if name.lower().endswith('.avi'):
                            if seen < 12 or prefix[:4] != b'RIFF' or prefix[8:12] != b'AVI ':
                                raise ValueError('Invalid AVI container signature: ' + name)
                            row['avi'] += 1
                        if name.lower().endswith('.wav') and seen:
                            row['wav'] += 1
                        if '/EmoEvaluation/' in name and name.endswith('.txt') and seen:
                            row['emotion_annotation'] += 1
                        if '/transcriptions/' in name and name.endswith('.txt') and seen:
                            row['transcription'] += 1
                if time.monotonic() - last >= 10:
                    out.flush()
                    progress('auditing_local_archive_members')
                    last = time.monotonic()
    checked = 0
    with gzip.open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b''):
            checked += len(chunk)
            if time.monotonic() - last >= 10:
                progress('checking_complete_gzip_CRC', gzip_expanded_bytes_checked=checked)
                last = time.monotonic()
    if require_sessions and any(any(row[k] < 1 for k in (
            'avi', 'wav', 'emotion_annotation', 'transcription')) for row in sessions.values()):
        raise ValueError('All five Sessions require nonempty actual AVI/WAV/annotation/transcription')
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Archive changed during audit')
    report = dict(checked_at=datetime.now(timezone.utc).isoformat(), path=str(path),
                  files=files, expanded_bytes=expanded, metadata_files=metadata_files,
                  sessions=sessions, all_member_bytes_read=True, gzip_CRC_checked=True,
                  video_container_headers_checked=True, video_full_decode_verified=False,
                  AV_alignment_verified=False, unchanged_during_audit=True,
                  extracted=False, source_location='user_local_archive', remote_ready=False,
                  seconds=time.monotonic() - started)
    (directory / 'audit_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    progress('local_archive_audit_complete')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.archive, args.output)), flush=True)
    except Exception as error:
        folder = Path(args.output)
        if folder.is_dir() and not (folder / 'audit_failure.json').exists():
            (folder / 'audit_failure.json').write_text(json.dumps(dict(
                error_class=type(error).__name__, error=str(error), remote_ready=False)) + '\n', encoding='utf-8')
        raise
