"""Extract the registered F033 video-only review frames from a single bounded AVI prefix."""

from fractions import Fraction
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARTIFACTS = HERE.parents[1]
PREVIOUS_NATIVE = ARTIFACTS / 'F021_NATIVE_FACE_READBACK_20261109R1/native/extract_native_R1.py'
PREVIOUS_NATIVE_SHA = '8dde5109e4e191c0aa3c9789532cdbe34536776f1c81e745050be47450ee05a2'
PREVIOUS_MEDIA = ARTIFACTS / 'F033_EXCLUSION_ORIGINAL_AV_20261110R1'
MANIFEST_SHA = '96284590b1a9524ca1378ea3928388dab25a1158924d8ba4b90a0b1d8f9c40ac'
VIDEO_RECEIPT_SHA = 'ae68e0eb454b6b90af1c558417e39facfb1ceac2269271bf058d1f93696a52ae'
AVI_SHA = '936f00bd12dace3dc7117e8f95750362a70bdad620a8fee812eb984ba45beff5'
TIMELINE_SHA = '53d3656c6cac87ac337a3cb47f16554f4bc11746baae283067374a4e9aa82421'
CASE = 'fold0:train:Ses04M_script01_1_F033:neu'
SAMPLE = 'Ses04M_script01_1_F033'
MEMBER = 'IEMOCAP_full_release/Session4/dialog/avi/DivX/Ses04M_script01_1.avi'
WINDOW = ['12647/50', '2041293/8000']
FRAME_PERIOD = Fraction(100, 2997)
TIME_BASE = Fraction(1, 23976000)
FIRST, LAST = 7580, 7647
LIMIT, ORIGINAL_SLOT_COUNT = 7800, 10426
MEMORY = 512 * 1024**2
OUTPUT_LIMIT = 40 * 1024**2
SOFT_SECONDS, HARD_SECONDS = 50, 65
STRIP = [0, 120, 720, 360]
PANES = {'left': [0, 120, 360, 360], 'right': [360, 120, 720, 360]}
HANDSHAKE = 'f033_blinded_native_video_prefix_v1'
RECEIPT = HERE / 'native_video_R1.json'
FAILURE = HERE / 'native_video_failure_R1.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def json_bytes(record):
    return (json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def write_once(path, raw):
    require(path.resolve().is_relative_to(HERE) and not path.is_symlink(), 'Unsafe output file')
    with path.open('xb') as stream:
        stream.write(raw)
    require(path.read_bytes() == raw, 'Local output readback differs: ' + path.name)


def load_previous_native():
    require(digest(PREVIOUS_NATIVE.read_bytes()) == PREVIOUS_NATIVE_SHA, 'Sealed native reader recipe differs')
    return runpy.run_path(str(PREVIOUS_NATIVE))


def bound_sources(previous):
    raw = (PREVIOUS_MEDIA / 'manifest_R1.json').read_bytes()
    require(digest(raw) == MANIFEST_SHA, 'Sealed F033 media manifest differs')
    manifest = json.loads(raw)
    member = manifest['files']['video_receipt_R1.json']
    receipt_pin = dict(path=(PREVIOUS_MEDIA / 'video_receipt_R1.json').relative_to(ROOT).as_posix(), **member)
    require(receipt_pin['sha256'] == VIDEO_RECEIPT_SHA, 'Sealed F033 video receipt pin differs')
    video = json.loads(previous['pinned_bytes'](receipt_pin))
    reference = {row['display_ordinal']: row for row in video['video']['frames']}
    require(video['case_id'] == CASE and video['sample_id'] == SAMPLE and video['partition'] == 'train'
            and video['source_video_archive_member'] == MEMBER and video['camera_identity_verified'] is True
            and video['target_camera_side'] == 'right' and video['target_speaker_ROI_verified'] is False
            and video['reference_time_half_open'] == WINDOW and video['video']['track_time_base'] == str(TIME_BASE)
            and video['video']['frame_count'] == len(reference) == LAST - FIRST + 1
            and list(reference) == list(range(FIRST, LAST + 1)), 'F033 case, frame roster, or reference clock differs')
    avi = video['source_pins']['original_avi']
    require(avi['sha256'] == video['source_avi_sha256'] == AVI_SHA and avi['bytes'] == 64_818_572
            and previous['path_from'](avi) == PREVIOUS_MEDIA / 'source_media/Ses04M_script01_1.avi',
            'Original F033 video source differs')
    timeline_pin = video['source_pins']['timeline']
    require(timeline_pin['sha256'] == video['source_timeline_sha256'] == TIMELINE_SHA, 'Original timeline pin differs')
    with gzip.GzipFile(fileobj=io.BytesIO(previous['pinned_bytes'](timeline_pin))) as stream:
        raw = stream.read(4 * 1024**2 + 1)
    require(len(raw) <= 4 * 1024**2, 'Original timeline exceeds the bounded read')
    timeline = json.loads(raw)
    require(timeline['member'] == MEMBER and timeline['source_sha256'] == AVI_SHA
            and len(timeline['frames']) == ORIGINAL_SLOT_COUNT, 'Original timeline membership differs')
    return avi, timeline['frames'], reference, receipt_pin


def extract():
    started = time.monotonic()

    def deadline():
        require(time.monotonic() - started < SOFT_SECONDS, 'F033 video-only extraction reached its CPU deadline')

    previous = load_previous_native()
    avi_pin, timeline, reference, receipt_pin = bound_sources(previous)
    avi_path = previous['path_from'](avi_pin)
    identity = previous['identity']
    native = previous['source']
    before = identity(avi_path)
    require(before[2] == avi_pin['bytes'] and native.sha(avi_path) == AVI_SHA
            and identity(avi_path) == before, 'Original AVI bytes differ')
    deadline()

    import cv2
    import numpy as np

    av = native.load_av()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require(cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL(), 'Expected single-thread CPU-only pixel conversion')
    frames, strips = [], []
    ordinal = packets = 0
    reference_start, reference_end = map(Fraction, WINDOW)
    with av.open(str(avi_path), mode='r', hwaccel=None) as container:
        require(len(container.streams.video) == 1, 'Expected one original video stream')
        track = container.streams.video[0]
        codec = track.codec_context
        codec.thread_count = 1
        codec.thread_type = 'NONE'
        require(codec.name == 'mpeg4' and codec.codec_tag == 'DX50' and Fraction(track.time_base) == FRAME_PERIOD
                and track.frames == ORIGINAL_SLOT_COUNT and not codec.is_hwaccel, 'Original native codec or clock differs')
        for packet in container.demux(track):
            deadline()
            if not packet.size:
                continue
            packets += 1
            require(packets <= LIMIT and not packet.is_corrupt, 'Original packet bound or integrity failed')
            for frame in packet.decode():
                deadline()
                if ordinal > LAST:
                    break
                require(ordinal < LIMIT, 'Original frame prefix exceeds its registered bound')
                timeline_row = timeline[ordinal]
                native.validate_frame(frame, ordinal, timeline_row)
                source_time = Fraction(timeline_row['relative_AVI_time_numerator'], timeline_row['relative_AVI_time_denominator'])
                require(source_time == ordinal * FRAME_PERIOD and timeline_row['coded_VOP_clock'] == ordinal * 1000,
                        'Original source presentation clock differs')
                if ordinal in reference:
                    ref = reference[ordinal]
                    yuv = native.yuv_digest(frame)
                    pts = ref['preview_pts_ticks'] * TIME_BASE
                    span = ref['preview_duration_ticks'] * TIME_BASE
                    first = max(source_time, reference_start)
                    end = min(source_time + FRAME_PERIOD, reference_end)
                    require(yuv == ref['source_YUV_sha256'] and frame.pts == ref['decoder_original_pts']
                            and source_time == Fraction(ref['source_time_rational_seconds'])
                            and ref['coded_VOP_clock'] == timeline_row['coded_VOP_clock']
                            and pts == first - reference_start and span == end - first and span > 0,
                            'Sealed F033 original YUV, source PTS or clipped span differs')
                    bgr = frame.to_ndarray(format='bgr24')
                    require(bgr.shape == (480, 720, 3) and bgr.dtype == np.uint8, 'Unexpected native BGR geometry')
                    frames.append(dict(display_ordinal=ordinal, native_decoder_pts=frame.pts,
                        coded_vop_clock=ref['coded_VOP_clock'], source_time_rational_seconds=str(source_time),
                        preview_pts_ticks=ref['preview_pts_ticks'], preview_duration_ticks=ref['preview_duration_ticks'],
                        preview_time_rational_seconds=str(pts), time_s=float(pts), native_yuv_sha256=yuv,
                        native_bgr_sha256=digest(bgr.tobytes(order='C')), prior_native_bgr_match=False,
                        clipped_carry_in=source_time < reference_start))
                    strips.append(bgr[STRIP[1]:STRIP[3], STRIP[0]:STRIP[2]].copy())
                ordinal += 1
            if ordinal > LAST:
                break
    require(ordinal == LAST + 1 and [row['display_ordinal'] for row in frames] == list(reference)
            and identity(avi_path) == before, 'Incomplete or changed bounded original native decode')

    bytes_saved = 0

    def save_png(name, image):
        nonlocal bytes_saved
        deadline()
        ok, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        require(ok and 0 < len(encoded) <= 2 * 1024**2, 'Review PNG exceeds the individual bound: ' + name)
        raw = encoded.tobytes()
        require(bytes_saved + len(raw) <= OUTPUT_LIMIT, 'Video-only evidence reaches the total byte bound')
        write_once(HERE / name, raw)
        decoded = cv2.imdecode(np.frombuffer((HERE / name).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        require(decoded is not None and np.array_equal(decoded, image), 'Lossless PNG readback differs: ' + name)
        bytes_saved += len(raw)
        height, width = image.shape[:2]
        return dict(path=f'video_review/{name}', bytes=len(raw), sha256=digest(raw), width=width, height=height,
                    bgr_sha256=digest(image.tobytes(order='C')))

    (HERE / 'frames').mkdir(exist_ok=False)
    for row, image in zip(frames, strips, strict=True):
        row['image'] = save_png(f'frames/display_{row["display_ordinal"]:06d}.png', image) | dict(native_crop_xyxy=STRIP)

    def sheet(camera, number, rows, images):
        columns, tile_w, tile_h = 4, 360, 240
        margin, gap, header, label = 10, 8, 40, 23
        width = 2 * margin + columns * tile_w + (columns - 1) * gap
        height = header + ((len(rows) + columns - 1) // columns) * (tile_h + label + gap) + 3
        canvas = np.full((height, width, 3), 244, dtype=np.uint8)
        ink = (26, 31, 38)
        title = f'F033 | {camera.upper()} camera | video only | display ordinal / clip time / original AVI time'
        cv2.putText(canvas, title, (margin, 25), cv2.FONT_HERSHEY_SIMPLEX, .62, ink, 1, cv2.LINE_AA)
        tiles = []
        offset = PANES[camera][0]
        for i, (row, image) in enumerate(zip(rows, images, strict=True)):
            x = margin + i % columns * (tile_w + gap)
            y = header + i // columns * (tile_h + label + gap)
            pane = image[:, offset:offset + tile_w]
            canvas[y + label:y + label + tile_h, x:x + tile_w] = pane
            native_time = float(Fraction(row['source_time_rational_seconds']))
            text = f'{row["display_ordinal"]:04d}   clip {row["time_s"]:.4f}s   AVI {native_time:.4f}s'
            cv2.putText(canvas, text, (x + 2, y + 16), cv2.FONT_HERSHEY_SIMPLEX, .50, ink, 1, cv2.LINE_AA)
            tiles.append(dict(display_ordinal=row['display_ordinal'],
                tile_xyxy=[x, y + label, x + tile_w, y + label + tile_h],
                pane_bgr_sha256=digest(pane.tobytes(order='C'))))
        pin = save_png(f'{camera}_{number:02d}.png', canvas)
        return pin | dict(camera=camera, native_pane_xyxy=PANES[camera], tiles=tiles,
                          display_ordinals=[row['display_ordinal'] for row in rows],
                          source_pixels_unscaled=True, role='labeled_contact_sheet')

    sheets = [sheet(camera, begin // 16 + 1, frames[begin:begin + 16], strips[begin:begin + 16])
              for camera in PANES for begin in range(0, len(frames), 16)]
    deadline()
    return dict(schema_version=1, status='verified_original_native_frames_ready_for_blinded_video_review',
        sample_id=SAMPLE, case_id=CASE, partition='train', source_avi=avi_pin, source_timeline_sha256=TIMELINE_SHA,
        prior_video_receipt=receipt_pin, prior_F033_manifest_sha256=MANIFEST_SHA, producer_sha256=digest(Path(__file__).read_bytes()),
        reference_time_half_open=WINDOW, track_time_base=str(TIME_BASE), native_dimensions=[720, 480],
        target_camera='right', target_speaker='Ses04F', strip_xyxy=STRIP, panes_xyxy=PANES,
        native_yuv_frames_verified=len(frames), native_bgr_hashes_generated=len(frames), prior_native_bgr_frames_verified=0,
        frames=frames, contact_sheets=sheets, decoder_threads=1, cv2_threads=1, opencv_version=cv2.__version__,
        pyav_version=av.__version__, sequential_decoder_prefix_frames=ordinal, original_packets_checked=packets,
        max_prefix_frames=LIMIT, max_source_packets=LIMIT, output_bytes=bytes_saved, max_output_bytes=OUTPUT_LIMIT,
        asset_pixel_readbacks=len(frames) + len(sheets), original_video_decode_passes=1,
        source_archive_reads=0, acoustic_input_reads=0, model_calls=0, trained_visual_parent_bound=False,
        physical_lip_synchrony_verified=False, production_roi_verified=False, elapsed_seconds=time.monotonic() - started)


def dispatch():
    require(HERE == ROOT / 'artifacts/interpretability/F033_LIP_AUDIO_TIMING_20261110R1/video_review'
            and not any(path.is_symlink() or path.is_junction() for path in (HERE, *HERE.parents)), 'Unexpected output scope')
    require(not RECEIPT.exists() and not FAILURE.exists() and not (HERE / 'frames').exists()
            and not list(HERE.glob('*.png')), 'New bounded video-only output paths required')
    previous = load_previous_native()
    resource = previous['probe'](HERE)
    require(not resource['errors'] and resource['physical_available_bytes'] >= MEMORY
            and resource['system_commit_headroom_bytes'] >= MEMORY and resource['free_output_disk_bytes'] >= OUTPUT_LIMIT,
            'Insufficient current bounded CPU media resources')
    env = dict(os.environ, PYTHONPATH=str(ROOT / '.venv/Lib/site-packages'), PYTHONNOUSERSITE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    process = None
    try:
        with previous['WindowsMemoryJob'](MEMORY) as job:
            priority = subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == 'win32' else 0
            process = subprocess.Popen([str(Path(sys._base_executable)), '-B', str(Path(__file__)), '--worker'],
                cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                encoding='utf-8', creationflags=priority)
            job.assign(process)
            stdout, stderr = process.communicate(HANDSHAKE + '\n', timeout=HARD_SECONDS)
            require(len(stdout) <= 512 * 1024 and len(stderr) <= 64 * 1024 and process.returncode == 0,
                    'Bounded native worker failed: ' + stderr[-4000:])
            result = json.loads(stdout)
        require(result['native_yuv_frames_verified'] == LAST - FIRST + 1 and result['original_video_decode_passes'] == 1,
                'Original worker result differs')
        result['process'] = dict(child_exit_code=0, maximum_process_commit_bytes=MEMORY,
            hard_seconds=HARD_SECONDS, cooperative_seconds=SOFT_SECONDS,
            resource={key: resource[key] for key in ('physical_available_bytes', 'system_commit_headroom_bytes',
                                                    'free_output_disk_bytes', 'observed_at')})
        raw = json_bytes(result)
        write_once(RECEIPT, raw)
        print(json.dumps(dict(status=result['status'], sha256=digest(raw), frames=len(result['frames']),
                              sheets=len(result['contact_sheets']), output_bytes=result['output_bytes'])), flush=True)
    except Exception as error:
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
        write_once(FAILURE, json_bytes(dict(status='failed', reason=str(error), model_calls=0,
            child_returncode=None if process is None else process.returncode)))
        raise


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        require(sys.stdin.readline() == HANDSHAKE + '\n', 'Bounded worker handshake required')
        print(json.dumps(extract(), ensure_ascii=False, allow_nan=False))
    elif not sys.argv[1:]:
        dispatch()
    else:
        raise SystemExit('Run the registered local video-only extraction once.')

