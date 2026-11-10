"""Read the already sealed F021 source dialogue and make one exact-window video proxy."""

import gzip
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = HERE.parent / 'F007_REAL_AV_REPLAY_20261109R1'
SOURCE_MANIFEST_SHA = '5521a17c4d072a32bf850e5f5c4921aed3155e2fc2892313aca52dbb02b635c0'
COMP = HERE.parent / 'FROZEN_COHORT_COMPARISON_20261109R1'
COMP_MANIFEST_SHA = 'a62debc1c1fcc3dca0ba8703e7a5ff9a4b23dbf99465f0a186182e1faef004a8'
ENCODER = HERE.parent / 'FROZEN_VAL_REMAINING_MEDIA_20261109R1/build_video.py'
ENCODER_SHA = 'fc0fbe66d93aa80c91a1b3c58937a7562dd25123888035c8c99f7550c30d4858'
SAMPLE = 'Ses03F_impro02_F021'
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
CROP = [28960, 76960]
VIDEO = HERE / 'original.mp4'
RECEIPT = HERE / 'video_receipt_R1.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(path, digest):
    raw = path.read_bytes()
    require(sha(raw) == digest, f'File pin differs: {path.name}')
    return raw


def binding(encoder):
    media = encoder['media']
    queue = json.loads(pin(media.QUEUE, media.QUEUE_SHA))
    case, = (row for row in queue['cases'] if row['sample_id'] == SAMPLE)
    require(case['case_id'] == CASE and case['partition'] == 'train' and case['fixed_target_class'] == 'sad'
            and case['fixed_target_index'] == 3 and case['sample_rate'] == 16000
            and [case['source_crop_first_sample'], case['source_crop_end_sample_exclusive']] == CROP,
            'Frozen F021 identity differs')
    comp_manifest = json.loads(pin(COMP / 'manifest_R1.json', COMP_MANIFEST_SHA))
    comparison_pin = comp_manifest['files']['comparison_R1.json']['sha256']
    comparison = json.loads(pin(COMP / 'comparison_R1.json', comparison_pin))
    finished, = (row for row in comparison['rows'] if row['case_id'] == CASE)
    require(finished['status'] == 'complete' and finished['sample_id'] == SAMPLE and finished['target_class'] == 'sad',
            'F021 saved trained audio result is absent')

    interval = []
    for role, digest in media.ANNOTATION_SHA.items():
        path = media.ANNOTATIONS / role / (media.DIALOGUE + '.txt')
        lines = pin(path, digest).decode('utf-8-sig').splitlines()
        row, = (line for line in lines if re.search(rf'(?<![\w]){SAMPLE}(?![\w])', line))
        match = re.search(r'\[\s*(\d+\.\d+)\s*-\s*(\d+\.\d+)\s*\]', row)
        require(match is not None, 'F021 annotation interval absent')
        interval.append(tuple(map(Fraction, match.groups())))
    require(interval[0] == interval[1] == (Fraction('134.99'), Fraction('141.61')), 'F021 original annotations differ')
    origin = interval[0][0]
    start, end = (origin + Fraction(sample, case['sample_rate']) for sample in CROP)
    require((start, end) == (Fraction('136.8'), Fraction('139.8')), 'Frozen video interval differs')

    manifest = json.loads(pin(SOURCE / 'manifest_R1.json', SOURCE_MANIFEST_SHA))
    member_path = 'media_source/extraction_receipt_R1.json'
    extraction_sha = manifest['files'][member_path]['sha256']
    extraction = json.loads(pin(SOURCE / member_path, extraction_sha))
    selected, = (item for item in extraction['members'] if item['member'] == media.MEMBER)
    avi, size, digest = media.SOURCES['avi']
    require(avi.resolve().parent == (SOURCE / 'media_source').resolve() and avi.name == selected['path']
            and (selected['bytes'], selected['sha256']) == (size, digest), 'Original F021 source member differs')
    identity = media.stat(avi)
    require(identity['bytes'] == size and media.sha(avi) == digest and media.stat(avi) == identity,
            'Source AVI bytes or identity differ')
    history_raw = pin(encoder['ACCOUNTING'], encoder['ACCOUNTING_SHA'])
    accounting, = (row for row in map(json.loads, history_raw.splitlines()) if row['member'] == media.MEMBER)
    require(accounting['passed'] and accounting['source_sha256'] == digest and accounting['source_bytes'] == size
            and accounting['coded_bitstream_images_fully_decoded'] and accounting['decoder_presentation_order_matches_VOP_types']
            and accounting['timeline_sha256'] == media.TIMELINE_SHA, 'Source DivX accounting differs')
    with gzip.GzipFile(fileobj=io.BytesIO(pin(media.TIMELINE, media.TIMELINE_SHA))) as stream:
        raw = stream.read(3 * 1024**2 + 1)
    require(len(raw) <= 3 * 1024**2, 'Presentation timeline exceeded cap')
    timeline = json.loads(raw)
    require(timeline['member'] == media.MEMBER and timeline['source_sha256'] == digest
            and len(timeline['frames']) == accounting['decoded_images'], 'Presentation timeline identity differs')
    cameras = json.loads(pin(encoder['CAMERAS'], encoder['CAMERAS_SHA']))
    camera, = (row for row in cameras['reviews'] if row['dialog_id'] == media.DIALOGUE)
    require(camera['camera_identity_mapping_verified'] and camera['speaker_to_camera'][case['speaker']] == 'left'
            and not camera['target_speaker_ROI_verified'], 'F021 target camera scope differs')
    return case, start, end, dict(path=avi, identity=identity, native=timeline['frames'],
        packet_slots=accounting['declared_AVI_packet_slots'], historical_tail_control=accounting['packed_tail_control_injected'],
        sha256=digest, extraction_receipt_sha256=extraction_sha)


def run():
    started = time.monotonic()
    require(not VIDEO.exists() and not RECEIPT.exists(), 'A new F021 media output is required')
    pin(ENCODER, ENCODER_SHA)
    encoder = runpy.run_path(str(ENCODER))
    media = encoder['media']
    case, start, end, source = binding(encoder)
    av = media.load_av()
    raw, frames, base, packets = encoder['encode'](av, source, start, end, started + 45)
    require(media.stat(source['path']) == source['identity'], 'Original source changed during decode')
    require(len(frames) == 91 and [frames[0]['display_ordinal'], frames[-1]['display_ordinal']] == [4099, 4189],
            'F021 exact source frame coverage differs')
    with VIDEO.open('xb') as stream:
        stream.write(raw)
    require(VIDEO.read_bytes() == raw, 'Saved video differs from verified bytes')
    media.write_json(RECEIPT, dict(schema_version=1, case_id=CASE, sample_id=SAMPLE, partition='train',
        fixed_target_class='sad', fixed_target_index=3, target_camera_side='left', camera_identity_verified=True,
        target_speaker_ROI_verified=False, reference_time_half_open=[str(start), str(end)],
        approximate_reference_seconds=[float(start), float(end)], crop_half_open_samples=CROP,
        source_avi_sha256=source['sha256'], source_video_archive_member=media.MEMBER,
        source_extraction_receipt_sha256=source['extraction_receipt_sha256'], source_timeline_sha256=media.TIMELINE_SHA,
        source_clock_accounting_sha256=encoder['ACCOUNTING_SHA'], camera_review_sha256=encoder['CAMERAS_SHA'],
        original_crop_wave_sha256=case['source_audio_sha256'], frozen_queue_sha256=media.QUEUE_SHA,
        training_audio_result_manifest_sha256=COMP_MANIFEST_SHA, encoder_sha256=ENCODER_SHA,
        video=dict(path=VIDEO.name, bytes=len(raw), sha256=sha(raw), frame_count=len(frames), duration_s=float(end - start),
            track_time_base=str(base), frames=frames, source_packets=packets, audio_stream_count=0,
            source_frames_interpolated=False, original_picture_proxy=True),
        physical_lip_synchrony_verified=False, physical_offset_applied=False, trained_visual_parent_bound=False,
        model_calls=0, elapsed_seconds=time.monotonic() - started))
    print(json.dumps(dict(receipt=RECEIPT.name, frame_count=len(frames), bytes=len(raw), sha256=sha(raw))))


if __name__ == '__main__':
    if sys.argv[1:] == ['--child']:
        run()
    elif not sys.argv[1:]:
        completed = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--child'], cwd=ROOT,
                                   timeout=55, check=False)
        raise SystemExit(completed.returncode)
    else:
        raise SystemExit('Run without arguments to create the new F021 media receipt.')
