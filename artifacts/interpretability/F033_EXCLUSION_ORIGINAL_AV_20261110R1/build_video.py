"""Build the bounded original-picture preview for the frozen F033 exclusion."""

from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = HERE.parent
CASE = 'fold0:train:Ses04M_script01_1_F033:neu'
SAMPLE = 'Ses04M_script01_1_F033'
DIALOG = 'Ses04M_script01_1'
MEMBER = f'IEMOCAP_full_release/Session4/dialog/avi/DivX/{DIALOG}.avi'
AVI_SHA = '936f00bd12dace3dc7117e8f95750362a70bdad620a8fee812eb984ba45beff5'
AVI_BYTES = 64818572
ORIGINAL_WAV_SHA = 'f4b0c34b11e7bfd8f26fd85808046b534b8df6a05f1f7b6821d05b18b83c69f5'
TIMELINE_SHA = '53d3656c6cac87ac337a3cb47f16554f4bc11746baae283067374a4e9aa82421'
ENCODER_SHA = 'fc0fbe66d93aa80c91a1b3c58937a7562dd25123888035c8c99f7550c30d4858'
ENCODER = ARTIFACTS / 'FROZEN_VAL_REMAINING_MEDIA_20261109R1/build_video.py'
EXCLUSIONS = ARTIFACTS / 'FROZEN_TRAIN_EXCLUSION_AUDIO_20261110R1'
EXCLUSIONS_MANIFEST_SHA = '689e1eb594ebea5d59390d0fffde47ebe6836bb6d8bf3e0150761ded403a2c7e'
EXCLUSIONS_BINDING_SHA = 'fbbdf9ecbc37ddb3782d4f43578a11d15e3512bbbbcaa580e6b3c1d86060efc8'
ANNOTATION = ROOT / 'control_web/.local/iemocap_text_format_audit_20261104R1/texts/IEMOCAP_full_release/Session4/dialog'
ANNOTATION_SHA = {
    'transcriptions': '85b59d49cb5c04b172aab97c5cc50b0f7c4abc409a358ad985dc36f480dfb165',
    'EmoEvaluation': 'fd7254b3cb75c816609fd0d501b65b83b8a3d7f17d1f951cc76114444e42db94',
}
CROP = [0, 35546]
WINDOW = (Fraction('252.94'), Fraction('255.161625'))
ORDINALS = (7580, 7647)
PREFIX_LIMIT = 7800
SOFT_SECONDS = 45
HARD_SECONDS = 55
VIDEO = HERE / 'original.mp4'
RECEIPT = HERE / 'video_receipt_R1.json'
SOURCE = HERE / 'source_media'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(path, digest=None, size=None):
    raw = path.read_bytes()
    actual = sha(raw)
    require((digest is None or actual == digest) and (size is None or size == len(raw)), f'Pinned source changed: {path.name}')
    return raw, dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=actual)


def case_binding(encoder):
    media = encoder['media']
    raw, queue = pin(media.QUEUE, media.QUEUE_SHA)
    case, = (row for row in json.loads(raw)['cases'] if row['case_id'] == CASE)
    require(case['sample_id'] == SAMPLE and case['partition'] == 'train' and case['fixed_target_class'] == 'neu' and
            case['fixed_target_index'] == 2 and case['sample_rate'] == 16000 and case['speaker'] == 'Ses04F' and
            case['source_audio_sha256'] == ORIGINAL_WAV_SHA and
            [case['source_crop_first_sample'], case['source_crop_end_sample_exclusive']] == CROP, 'Frozen case identity differs')
    manifest_raw, manifest_pin = pin(EXCLUSIONS / 'manifest_R1.json', EXCLUSIONS_MANIFEST_SHA)
    binding_member = json.loads(manifest_raw)['files']['binding_R1.json']
    require(binding_member['sha256'] == EXCLUSIONS_BINDING_SHA, 'Exclusion binding differs')
    raw, binding_pin = pin(EXCLUSIONS / 'binding_R1.json', EXCLUSIONS_BINDING_SHA, binding_member['bytes'])
    exclusion, = (row for row in json.loads(raw)['rows'] if row['case_id'] == CASE)
    require(exclusion['status'] == 'excluded_quality_gate' and exclusion['controls_executed'] is False and
            exclusion['proof']['source_wav']['sha256'] == ORIGINAL_WAV_SHA and
            exclusion['audio']['sample_count'] == CROP[1], 'Frozen numerical exclusion or audio crop differs')
    audio_path = EXCLUSIONS / exclusion['audio']['href']
    _, audio_pin = pin(audio_path, exclusion['audio']['sha256'], exclusion['audio']['bytes'])
    pins = dict(queue=queue, exclusion_manifest=manifest_pin, exclusion_binding=binding_pin, playback_wav=audio_pin)
    annotation_spans = []
    for role, digest in ANNOTATION_SHA.items():
        raw, pins[role] = pin(ANNOTATION / role / (DIALOG + '.txt'), digest)
        lines = raw.decode('utf-8-sig').splitlines()
        line, = (item for item in lines if re.search(rf'(?<![\w]){SAMPLE}(?![\w])', item))
        found = re.search(r'\[\s*(\d+\.\d+)\s*-\s*(\d+\.\d+)\s*\]', line)
        require(found is not None, 'Original annotation span absent')
        annotation_spans.append(tuple(map(Fraction, found.groups())))
    require(annotation_spans[0] == annotation_spans[1] == (Fraction('252.94'), Fraction('255.1616')) and
            tuple(annotation_spans[0][0] + Fraction(sample, 16000) for sample in CROP) == WINDOW,
            'Frozen window does not follow the verified annotation origin and source samples')
    return case, pins


def source_binding(encoder, case, pins):
    media = encoder['media']
    raw, pins['source_extraction'] = pin(SOURCE / 'extraction_receipt_R1.json')
    extraction = json.loads(raw)
    require(extraction['status'] == 'two_original_members_verified' and extraction['case_id'] == CASE and
            len(extraction['members']) == 2, 'Expected the bounded source extraction receipt')
    selected = extraction['members'][MEMBER]
    require((selected['member'], selected['bytes'], selected['sha256']) == (MEMBER, AVI_BYTES, AVI_SHA),
            'Registered archive member differs')
    avi = SOURCE / f'{DIALOG}.avi'
    require(avi.resolve().parent == SOURCE.resolve() and Path(selected['path']).name == avi.name, 'Extracted AVI locator differs')
    identity = media.stat(avi)
    require(identity['bytes'] == AVI_BYTES and media.sha(avi) == AVI_SHA and media.stat(avi) == identity, 'Original AVI differs')
    pins['original_avi'] = dict(path=avi.relative_to(ROOT).as_posix(), bytes=AVI_BYTES, sha256=AVI_SHA)
    raw, pins['packet_accounting'] = pin(encoder['ACCOUNTING'], encoder['ACCOUNTING_SHA'])
    accounting, = (row for row in map(json.loads, raw.splitlines()) if row['member'] == MEMBER)
    require(accounting['passed'] and accounting['source_sha256'] == AVI_SHA and accounting['source_bytes'] == AVI_BYTES and
            accounting['coded_bitstream_images_fully_decoded'] and accounting['decoder_presentation_order_matches_VOP_types'] and
            accounting['relative_AVI_frame_period'] == '100/2997' and accounting['timeline_sha256'] == TIMELINE_SHA,
            'Original VOP and presentation accounting differs')
    timeline_file = encoder['TIMELINES'] / f'{DIALOG}_timeline.json.gz'
    raw, pins['timeline'] = pin(timeline_file, TIMELINE_SHA, accounting['timeline_bytes'])
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        timeline_raw = stream.read(4 * 1024**2 + 1)
    require(len(timeline_raw) <= 4 * 1024**2, 'Original presentation timeline exceeds byte limit')
    timeline = json.loads(timeline_raw)
    require(timeline['source_sha256'] == AVI_SHA and timeline['member'] == MEMBER and
            len(timeline['frames']) == accounting['decoded_images'] == accounting['coded_image_count_from_exact_accounting'],
            'Original frame roster differs')
    raw, pins['camera_identity'] = pin(encoder['CAMERAS'], encoder['CAMERAS_SHA'])
    camera, = (row for row in json.loads(raw)['reviews'] if row['dialog_id'] == DIALOG)
    require(camera['camera_identity_mapping_verified'] is True and camera['speaker_to_camera'][case['speaker']] == 'right' and
            camera['target_speaker_ROI_verified'] is False, 'Target camera identity scope differs')
    return dict(path=avi, identity=identity, native=timeline['frames'], packet_slots=accounting['declared_AVI_packet_slots'],
                historical_tail_control=accounting['packed_tail_control_injected'])


def run():
    started = time.monotonic()
    require(not VIDEO.exists() and not RECEIPT.exists(), 'Expected a new independent proxy and receipt')
    _, encoder_pin = pin(ENCODER, ENCODER_SHA)
    encoder = runpy.run_path(str(ENCODER))
    case, pins = case_binding(encoder)
    pins['encoder'] = encoder_pin
    source = source_binding(encoder, case, pins)
    encode = encoder['encode']
    require(encode.__globals__['MAX_PACKETS_PER_CASE'] == 7600, 'Expected the pinned encoder packet bound')
    # The F033 window is just beyond the prior validation-batch cap.
    encode.__globals__['MAX_PACKETS_PER_CASE'] = PREFIX_LIMIT
    media = encoder['media']
    raw, frames, tick, packets = encode(media.load_av(), source, *WINDOW, started + SOFT_SECONDS)
    require(media.stat(source['path']) == source['identity'] and packets <= PREFIX_LIMIT and
            [row['display_ordinal'] for row in frames] == list(range(ORDINALS[0], ORDINALS[1] + 1)),
            'Original identity or exact display interval differs')
    with VIDEO.open('xb') as stream:
        stream.write(raw)
    require(VIDEO.read_bytes() == raw, 'Proxy readback differs')
    receipt = dict(schema_version=1, case_id=CASE, sample_id=SAMPLE, partition='train', fixed_target_class='neu', fixed_target_index=2,
        numerical_exclusion_status='excluded_quality_gate', controls_executed=False, target_camera_side='right',
        camera_identity_verified=True, target_speaker_ROI_verified=False, reference_time_half_open=list(map(str, WINDOW)),
        approximate_reference_seconds=list(map(float, WINDOW)), crop_half_open_samples=CROP, source_avi_sha256=AVI_SHA,
        source_video_archive_member=MEMBER, source_timeline_sha256=TIMELINE_SHA, original_source_audio_sha256=ORIGINAL_WAV_SHA,
        playback_wav_sha256=pins['playback_wav']['sha256'], source_pins=pins,
        video=dict(path=VIDEO.name, bytes=len(raw), sha256=sha(raw), frame_count=len(frames), duration_s=float(WINDOW[1] - WINDOW[0]),
            track_time_base=str(tick), frames=frames, source_packets=packets, audio_stream_count=0, source_frames_interpolated=False,
            original_picture_proxy=True), physical_lip_synchrony_verified=False, physical_offset_applied=False,
        trained_visual_parent_bound=False, model_calls=0, elapsed_seconds=time.monotonic() - started)
    media.write_json(RECEIPT, receipt)
    print(json.dumps(dict(status='passed', frame_count=len(frames), packets=packets, bytes=len(raw), sha256=sha(raw))))


if __name__ == '__main__':
    if sys.argv[1:] == ['--child']:
        run()
    elif not sys.argv[1:]:
        result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--child'], cwd=ROOT,
                                timeout=HARD_SECONDS, check=False)
        raise SystemExit(result.returncode)
    else:
        raise SystemExit('Run without arguments to produce the new original-picture receipt.')
