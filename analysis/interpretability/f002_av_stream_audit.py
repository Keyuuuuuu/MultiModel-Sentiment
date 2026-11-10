"""Bounded RIFF/AVI header audit, without reading/decompressing stream payloads.

This binds previously accepted source inventory metadata, not a fresh whole-AVI
hash. Container stream clocks alone never verify physical audiovisual sync.
"""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import time

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / 'configs/interpretability_f002_media_time_reference_v1.json'
POLICY_PIN = 'ecf5859250c2de585c7fb44208b5338701a328475dc6f33410e0504bce1c0a7b'
SOURCE_MANIFEST_PIN = 'cee6654cb821a0fd756a83b20cab2141a15c67d96584d3d9deab29820ec7f9d0'
PRIOR_RECEIPT = ROOT / 'artifacts/interpretability/F002_MEDIA_TIME_BINDING_001_20261105/local_acceptance_receipt_R1.json'
PRIOR_RECEIPT_PIN = '5d01527ec4282c3760f953a71e29b2bcf5686dcb29d76edb85bb57cfbb024b9f'
SOURCE_MEMBER = 'IEMOCAP_full_release/Session3/dialog/avi/DivX/Ses03F_impro01.avi'
MAX_BYTES = 65536
MAX_CHUNKS = 4096
MAX_SECONDS = 5
SPECS = [
 'https://learn.microsoft.com/en-us/windows/win32/directshow/avi-riff-file-reference',
 'https://learn.microsoft.com/en-us/previous-versions/ms779638(v=vs.85)',
 'https://github.com/MicrosoftDocs/win32/blob/docs/desktop-src/DirectShow/dv-data-in-the-avi-file-format.md',
]


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _four(raw):
    return raw.decode('latin-1')


def _stat(path):
    value = path.stat()
    return dict(bytes=value.st_size, mtime_ns=value.st_mtime_ns, inode=value.st_ino, device=value.st_dev)


class _Reader:
    def __init__(self, stream, size, maximum_bytes, maximum_chunks, maximum_seconds):
        self.stream, self.size = stream, size
        self.maximum_bytes, self.maximum_chunks, self.maximum_seconds = maximum_bytes, maximum_chunks, maximum_seconds
        self.bytes = 0; self.chunks = 0; self.ranges = []; self.skipped = []; self.started = time.monotonic()

    def read(self, offset, count, reason):
        _require(type(count) is int and count >= 0 and 0 <= offset <= self.size and offset + count <= self.size,
                 'Read exceeds declared file bounds')
        _require(self.bytes + count <= self.maximum_bytes and time.monotonic() - self.started <= self.maximum_seconds,
                 'Header byte or cooperative deadline bound exceeded')
        self.stream.seek(offset); raw = self.stream.read(count)
        _require(len(raw) == count, 'Truncated header read')
        self.bytes += count; self.ranges.append(dict(offset=offset, bytes=count, reason=reason))
        return raw

    def children(self, start, end):
        position = start
        while position < end:
            _require(end - position >= 8 and self.chunks < self.maximum_chunks, 'Truncated or excessive RIFF chunks')
            raw = self.read(position, 8, 'chunk_header'); tag, size = raw[:4], struct.unpack_from('<I', raw, 4)[0]
            payload, limit = position + 8, position + 8 + size
            padded = limit + (size & 1)
            _require(limit <= end and padded <= end, 'Chunk payload/padding exceeds its RIFF parent')
            self.chunks += 1
            yield tag, payload, size
            position = padded
        _require(position == end, 'Unparsed RIFF parent bytes')

    def skip(self, tag, payload, size):
        self.skipped.append(dict(fourcc=_four(tag), payload_offset=payload, payload_bytes=size))


def _stream_header(raw):
    _require(len(raw) == 56, 'Exact AVI stream-header payload required')
    value = struct.unpack('<4s4sIHH8I4h', raw)
    kind, handler = _four(value[0]), _four(value[1])
    initial, scale, rate, start, length, buffer_size, quality, sample_size = value[5:13]
    _require(scale > 0 and rate > 0, 'Positive AVI stream scale/rate required')
    return dict(type=kind, handler=handler, flags=value[2], priority=value[3], language=value[4],
                initial_frames=initial, scale=scale, rate=rate, start=start, length=length,
                suggested_buffer_size=buffer_size, quality=quality, sample_size=sample_size,
                frame_rectangle=list(value[13:]), seconds_per_unit=str(Fraction(scale, rate)),
                units_per_second=str(Fraction(rate, scale)), declared_start_seconds=str(Fraction(start * scale, rate)),
                declared_duration_seconds=str(Fraction(length * scale, rate)))


def _stream_format(kind, raw):
    if kind == 'auds':
        _require(len(raw) >= 16, 'Audio WAVEFORMAT payload too short')
        fmt, channels, sample_rate, average_bytes, block_align, bits = struct.unpack_from('<HHIIHH', raw)
        _require(channels > 0 and sample_rate > 0 and block_align > 0, 'Invalid declared audio format')
        return dict(format='WAVEFORMAT_or_WAVEFORMATEX',format_tag=fmt, channels=channels, samples_per_second=sample_rate,
                    average_bytes_per_second=average_bytes, block_align=block_align, bits_per_sample=bits,
                    extension_bytes=struct.unpack_from('<H', raw, 16)[0] if len(raw) >= 18 else None)
    if kind == 'vids':
        _require(len(raw) >= 40, 'Video BITMAPINFOHEADER payload too short')
        size, width, height, planes, bits = struct.unpack_from('<IiiHH', raw)
        _require(size >= 40 and width > 0 and height != 0, 'Invalid declared video bitmap')
        return dict(format='BITMAPINFOHEADER', header_bytes=size, width=width, height=height,
                    planes=planes, bit_count=bits, compression_fourcc=_four(raw[16:20]),
                    image_size_bytes=struct.unpack_from('<I', raw, 20)[0])
    return dict(format='uninterpreted_stream_format', bytes=len(raw), sha256=_sha(raw))


def audit_avi_headers(path, *, maximum_bytes=MAX_BYTES, maximum_chunks=MAX_CHUNKS, maximum_seconds=MAX_SECONDS):
    """Read every declared stream header; skip movi and index payloads by seek."""
    path = Path(path)
    _require(path.is_file() and not path.is_symlink(), 'Regular nonsymlink AVI required')
    _require(type(maximum_bytes) is int and 1 <= maximum_bytes <= MAX_BYTES
             and type(maximum_chunks) is int and 1 <= maximum_chunks <= MAX_CHUNKS
             and type(maximum_seconds) in (int,float) and 0 < maximum_seconds <= MAX_SECONDS,
             'Finite fixed upper audit bounds required')
    before = _stat(path); main = None; streams = []; forms = []; movi = []; hdrl_count = 0
    with path.open('rb') as stream:
        reader = _Reader(stream, before['bytes'], maximum_bytes, maximum_chunks, maximum_seconds)
        def parse_strl(start, end):
            header = fmt = None
            for tag, payload, size in reader.children(start, end):
                if tag == b'strh':
                    _require(header is None and size == 56, 'Duplicate or unsupported stream header')
                    header = _stream_header(reader.read(payload, size, 'stream_header'))
                elif tag == b'strf':
                    _require(header is not None and fmt is None and 0 < size <= 4096, 'Missing header or oversized/duplicate stream format')
                    fmt = _stream_format(header['type'], reader.read(payload, size, 'stream_format'))
                else:
                    reader.skip(tag, payload, size)
            _require(header is not None and fmt is not None, 'Every declared strl requires strh and strf')
            return dict(index=len(streams), **header, stream_format=fmt)
        def parse_hdrl(start, end):
            nonlocal main
            for tag, payload, size in reader.children(start, end):
                if tag == b'avih':
                    _require(main is None and size == 56, 'Exact unique main AVI header required')
                    values = struct.unpack('<14I', reader.read(payload,size,'main_header'))
                    main = dict(microseconds_per_frame=values[0], maximum_bytes_per_second=values[1],
                                padding_granularity=values[2], flags=values[3], total_frames=values[4],
                                initial_frames=values[5], declared_streams=values[6], suggested_buffer_size=values[7],
                                width=values[8],height=values[9])
                elif tag == b'LIST':
                    _require(size >= 4, 'LIST has no type')
                    kind = reader.read(payload,4,'header_list_type')
                    if kind == b'strl': streams.append(parse_strl(payload+4,payload+size))
                    else: reader.skip(kind,payload+4,size-4)
                else: reader.skip(tag,payload,size)
        position = 0
        while position < before['bytes']:
            raw = reader.read(position,12,'riff_form_header')
            _require(raw[:4] == b'RIFF' and raw[8:] in (b'AVI ',b'AVIX'), 'AVI/AVIX RIFF form required')
            size = struct.unpack_from('<I',raw,4)[0]; end = position + 8 + size
            _require(size >= 4 and end <= before['bytes'], 'RIFF form exceeds file bounds')
            forms.append(dict(type=_four(raw[8:]),offset=position,bytes=size+8))
            _require((len(forms)==1 and raw[8:]==b'AVI ') or (len(forms)>1 and raw[8:]==b'AVIX'), 'Main AVI must precede AVIX segments')
            for tag,payload,count in reader.children(position+12,end):
                if tag == b'LIST':
                    _require(count >= 4, 'LIST has no type')
                    kind=reader.read(payload,4,'top_list_type')
                    if kind == b'hdrl':
                        hdrl_count+=1;_require(hdrl_count==1 and len(forms)==1,'Unique first-form hdrl required')
                        parse_hdrl(payload+4,payload+count)
                    elif kind == b'movi':
                        movi.append(dict(payload_offset=payload+4,payload_bytes=count-4));reader.skip(kind,payload+4,count-4)
                    else:reader.skip(kind,payload+4,count-4)
                else:reader.skip(tag,payload,count)
            position=end+(size&1)
        _require(position==before['bytes'] and hdrl_count==1 and main is not None and movi,
                 'Complete bounded AVI container and movi inventory required')
        _require(1 <= len(streams) <= 16 and main['declared_streams']==len(streams), 'Declared stream count differs from complete stream-header lists')
    after=_stat(path);_require(before==after,'AVI stat changed during header audit')
    for span in reader.ranges:
        for payload in movi:
            _require(span['offset']+span['bytes']<=payload['payload_offset'] or span['offset']>=payload['payload_offset']+payload['payload_bytes'],
                     'Audit must never read stream payload bytes')
    audio=[s for s in streams if s['type']=='auds'];unknown=[s['type'] for s in streams if s['type']!='vids' and s['type']!='auds']
    status='declared_audio_stream_present_not_yet_aligned' if audio else 'audio_content_unknown_nonvideo_stream_present' if unknown else 'declared_video_only_no_inband_audio_track'
    return dict(schema_version=1,status='bounded_AVI_stream_header_audit_completed',main_header=main,streams=streams,riff_forms=forms,
                declared_audio_stream_count=len(audio),other_nonvideo_stream_types=unknown,inband_audio_status=status,
                all_declared_stream_headers_parsed=True,stat_before=before,stat_after=after,stat_unchanged=True,
                bytes_actually_read=reader.bytes,maximum_bytes_read=maximum_bytes,chunks_visited=reader.chunks,
                maximum_chunks=maximum_chunks,cooperative_seconds_limit=maximum_seconds,elapsed_seconds=time.monotonic()-reader.started,
                read_ranges=reader.ranges,seek_skipped_payloads=reader.skipped,movi_payloads=movi,
                movi_payload_bytes_read=0,index_payload_bytes_read=0,full_media_sha256_recomputed=False,
                stream_payload_decoded=False,model_or_case_reader_called=False,
                AV_alignment_verified=False,video_origin_verified=False,target_speaker_ROI_verified=False,
                visual_trained_parent_bound=False,eligible_as_paired_AV_parent=False,format_reference_urls=SPECS)


def build_f002_stream_audit(directory):
    directory=Path(directory);_require(not directory.exists(),'New immutable audit directory required')
    policy_raw=POLICY.read_bytes();_require(_sha(policy_raw)==POLICY_PIN,'Frozen F002 media-reference policy differs')
    policy=json.loads(policy_raw);manifest_info=policy['source_evidence']['source_cache_manifest.json']
    manifest_path=ROOT/manifest_info['path'];manifest_raw=manifest_path.read_bytes()
    _require(len(manifest_raw)==manifest_info['bytes'] and _sha(manifest_raw)==manifest_info['sha256']==SOURCE_MANIFEST_PIN,
             'Previously accepted source inventory differs')
    prior_raw=PRIOR_RECEIPT.read_bytes();_require(_sha(prior_raw)==PRIOR_RECEIPT_PIN,'Accepted media-binding receipt differs')
    prior=json.loads(prior_raw);_require(prior['source_files']['configs/interpretability_f002_media_time_reference_v1.json']['sha256']==POLICY_PIN,
                                       'Prior accepted policy binding differs')
    item=json.loads(manifest_raw)['files'][SOURCE_MEMBER]
    _require(item['path']=='Ses03F_impro01.avi' and item['bytes']==15035094 and item['sha256']==policy['source_video_sha256'],
             'Exact registered F002 source inventory required')
    media=manifest_path.parent/'source_cache'/item['path'];_require(media.stat().st_size==item['bytes'],'Current AVI size differs from prior inventory')
    report=audit_avi_headers(media)
    report.update(sample_id='Ses03F_impro01_F002',source_member=SOURCE_MEMBER,source_path=str(media.resolve()),
                  prior_source_sha256=item['sha256'],source_identity_scope='prior_pinned_inventory_SHA_plus_current_size_and_during_read_stat_only_not_current_full_media_hash',
                  prior_media_binding_receipt_sha256=PRIOR_RECEIPT_PIN,policy_sha256=POLICY_PIN,
                  current_entire_source_identity_reverified=False,created_at=datetime.now(timezone.utc).isoformat(),
                  source_module_sha256=_sha(Path(__file__).read_bytes()),
                  minimum_next_step=('register_separate_bounded_audio_packet_extraction_then_compare_to_dialogue_WAV_and_preserved_video_timebase' if report['declared_audio_stream_count'] else
                                     'inband_audio_unavailable_for_direct_AV_clock_comparison_keep_zero_offset_as_hypothesis_and_require_separate_sync_evidence'))
    directory.mkdir(parents=True);sources=directory/'sources';sources.mkdir()
    for name,raw in {'policy.json':policy_raw,'source_cache_manifest.json':manifest_raw,'accepted_media_binding_receipt.json':prior_raw}.items():
        (sources/name).write_bytes(raw)
    (directory/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    files={p.relative_to(directory).as_posix():dict(bytes=p.stat().st_size,sha256=_sha(p.read_bytes())) for p in sorted(directory.rglob('*')) if p.is_file()}
    (directory/'manifest.json').write_text(json.dumps(dict(schema_version=1,files=files),indent=2)+'\n',encoding='utf-8')
    return dict(report=report,manifest_sha256=_sha((directory/'manifest.json').read_bytes()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-directory',required=True);args=parser.parse_args()
    result=build_f002_stream_audit(args.output_directory)
    print(json.dumps(dict(status=result['report']['status'],manifest_sha256=result['manifest_sha256'],
                          streams=result['report']['streams'],bytes_actually_read=result['report']['bytes_actually_read'],
                          inband_audio_status=result['report']['inband_audio_status']),ensure_ascii=True))
