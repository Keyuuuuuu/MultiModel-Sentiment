"""Verify and seal the already written F021 video-only PNGs from one bounded original AVI prefix."""

from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OLD = HERE.parents[1] / 'F021_NATIVE_FACE_READBACK_20261109R1' / 'native'
OLD_SOURCE = OLD / 'extract_native_R1.py'
OLD_SOURCE_SHA = '8dde5109e4e191c0aa3c9789532cdbE34536776f1c81e745050be47450ee05a2'.lower()
OLD_RECEIPT_SHA = '7cfeaf88f4f27b305ce5825c22e9d6c7767c8544f435b1ea303c9e0ac469c654'
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
FIRST, LAST = 4099, 4189
LIMIT = 4250
MEMORY = 512 * 1024**2
OUTPUT_LIMIT = 34 * 1024**2
FIRST_FAILURE_SHA = '28f7bcf2fe066fc499c6fe44940338a4bde7d52f5683ab8fca5d3721d083e5ea'
FIRST_PRODUCER_SHA = 'c01692580806a1544b6d36980956550b019c776abd922e014b21eca85d57af55'
SOFT_SECONDS, HARD_SECONDS = 32, 45
HANDSHAKE = 'f021_blinded_native_video_prefix_v1'
STRIP = [0, 120, 720, 360]
PANES = {'left': [0, 120, 360, 360], 'right': [360, 120, 720, 360]}
RECEIPT = HERE / 'native_video_R1.json'
FAILURE = HERE / 'native_video_failure_R2.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def write_once(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)
    require(path.read_bytes() == raw, f'Saved asset readback differs: {path.name}')


def previous():
    require(digest(OLD_SOURCE.read_bytes()) == OLD_SOURCE_SHA, 'Original sealed F021 extraction recipe differs')
    return runpy.run_path(str(OLD_SOURCE))


def verify_png(name, image, cv2, np):
    path = HERE / name
    require(path.resolve() == path and path.is_file() and not path.is_symlink() and
            0 < path.stat().st_size <= 2 * 1024**2, f'Unsafe existing review asset: {name}')
    raw = path.read_bytes()
    decoded = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8), cv2.IMREAD_COLOR)
    require(decoded is not None and np.array_equal(decoded, image) and path.read_bytes() == raw,
            f'Lossless existing pixel readback differs: {name}')
    height, width = image.shape[:2]
    return dict(path=f'video_review/{name}', bytes=len(raw), sha256=digest(raw), width=width, height=height,
                bgr_sha256=digest(image.tobytes(order='C')))


def review_sheet(camera, number, rows, images, cv2, np):
    columns, tile_w, tile_h = 4, 360, 240
    gap, margin, header, label = 8, 10, 40, 23
    row_count = (len(rows) + columns - 1) // columns
    width = 2*margin + columns*tile_w + (columns-1)*gap
    height = header + row_count*(tile_h+label+gap) + 3
    sheet = np.full((height,width,3), 244, dtype=np.uint8)
    ink = (26,31,38)
    title = f'F021 | {camera.upper()} camera | video only | display ordinal / clip time / original AVI time'
    cv2.putText(sheet,title,(margin,25),cv2.FONT_HERSHEY_SIMPLEX,.62,ink,1,cv2.LINE_AA)
    tiles = []
    offset = 0 if camera == 'left' else 360
    for i, (row, image) in enumerate(zip(rows, images, strict=True)):
        x = margin + i % columns*(tile_w+gap)
        y = header + i // columns*(tile_h+label+gap)
        pane = image[:, offset:offset+tile_w]
        sheet[y+label:y+label+tile_h, x:x+tile_w] = pane
        native = float(Fraction(row['source_time_rational_seconds']))
        text = f'{row["display_ordinal"]:04d}   clip {row["time_s"]:.4f}s   AVI {native:.4f}s'
        cv2.putText(sheet,text,(x+2,y+16),cv2.FONT_HERSHEY_SIMPLEX,.50,ink,1,cv2.LINE_AA)
        tiles.append(dict(display_ordinal=row['display_ordinal'], tile_xyxy=[x,y+label,x+tile_w,y+label+tile_h],
                          pane_bgr_sha256=digest(pane.tobytes(order='C'))))
    pin = verify_png(f'{camera}_{number:02d}.png', sheet, cv2, np)
    return pin | dict(camera=camera, native_pane_xyxy=PANES[camera], tiles=tiles,
                      display_ordinals=[row['display_ordinal'] for row in rows],
                      source_pixels_unscaled=True, role='labeled_contact_sheet')


def worker():
    started = time.monotonic()

    def deadline():
        require(time.monotonic() - started <= SOFT_SECONDS, 'Bounded F021 video-only decode deadline exceeded')

    old = previous()
    plan = old['read_plan']()
    timeline = old['bindings'](plan)
    media = json.loads(old['pinned_bytes'](plan['prior_F021_video_receipt']))
    native_raw = (OLD / 'native_receipt_R1.json').read_bytes()
    require(digest(native_raw) == OLD_RECEIPT_SHA, 'Prior 16-frame F021 native receipt differs')
    prior = {row['display_ordinal']: row for row in json.loads(native_raw)['frames']}
    reference = {row['display_ordinal']: row for row in media['video']['frames']}
    require(media['case_id'] == plan['case_id'] == CASE and
            list(reference) == list(range(FIRST,LAST+1)) and set(prior).issubset(reference) and len(prior) == 16 and
            media['video']['track_time_base'] == plan['track_time_base'] == '1/14985' and
            media['reference_time_half_open'] == ['684/5','699/5'], 'Sealed 91-frame F021 media scope differs')
    path = old['path_from'](plan['source_avi'])
    identity = old['identity']
    native = old['source']
    before = identity(path)
    require(before[2] == plan['source_avi']['bytes'] and native.sha(path) == plan['source_avi']['sha256'] and
            identity(path) == before, 'Original AVI bytes differ')
    deadline()

    import cv2
    import numpy as np

    av = native.load_av()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require(cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL(), 'Expected local single-thread CPU media scope')
    frames, strips = [], []
    ordinal = packets = matched_bgr = 0
    track_base = Fraction(media['video']['track_time_base'])
    with av.open(str(path), mode='r', hwaccel=None) as container:
        require(len(container.streams.video) == 1, 'Expected one original video stream')
        stream = container.streams.video[0]
        codec = stream.codec_context
        codec.thread_count = 1
        codec.thread_type = 'NONE'
        require(codec.name == 'mpeg4' and codec.codec_tag == 'DX50' and Fraction(stream.time_base) == native.FRAME_PERIOD and
                stream.frames == len(timeline) and not codec.is_hwaccel, 'Native decoder source or time base differs')
        for packet in container.demux(stream):
            deadline()
            if not packet.size:
                continue
            packets += 1
            require(packets <= LIMIT and not packet.is_corrupt, 'Original source packet bound or integrity failed')
            for frame in packet.decode():
                deadline()
                if ordinal > LAST:
                    break
                require(ordinal < LIMIT, 'Original native frame prefix exceeds 4250')
                native.validate_frame(frame, ordinal, timeline[ordinal])
                if ordinal in reference:
                    ref = reference[ordinal]
                    source_time = Fraction(ref['source_time_rational_seconds'])
                    yuv = native.yuv_digest(frame)
                    require(yuv == ref['source_YUV_sha256'] and frame.pts == ref['decoder_original_pts'] and
                            source_time == ordinal*native.FRAME_PERIOD and ref['coded_VOP_clock'] == ordinal*1000,
                            'Native source PTS, YUV or displayed ordinal differs from prior 91-frame receipt')
                    bgr = frame.to_ndarray(format='bgr24')
                    require(bgr.shape == (480,720,3) and bgr.dtype == np.uint8, 'Unexpected native BGR geometry')
                    bgr_sha = digest(bgr.tobytes(order='C'))
                    if ordinal in prior:
                        require(bgr_sha == prior[ordinal]['native_bgr_sha256'] and
                                yuv == prior[ordinal]['native_yuv_sha256'], 'Prior native 16-frame BGR evidence differs')
                        matched_bgr += 1
                    clip_time = ref['preview_pts_ticks']*track_base
                    frames.append(dict(display_ordinal=ordinal, native_decoder_pts=frame.pts, coded_vop_clock=ref['coded_VOP_clock'],
                                       source_time_rational_seconds=str(source_time), preview_pts_ticks=ref['preview_pts_ticks'],
                                       preview_duration_ticks=ref['preview_duration_ticks'], preview_time_rational_seconds=str(clip_time),
                                       time_s=float(clip_time), native_yuv_sha256=yuv, native_bgr_sha256=bgr_sha,
                                       prior_native_bgr_match=ordinal in prior, clipped_carry_in=ordinal==FIRST))
                    strips.append(bgr[STRIP[1]:STRIP[3],STRIP[0]:STRIP[2]].copy())
                ordinal += 1
            if ordinal > LAST:
                break
    require(ordinal == LAST+1 and [row['display_ordinal'] for row in frames] == list(reference) and
            matched_bgr == 16 and identity(path) == before, 'Incomplete or changed bounded original native decode')

    for row, image in zip(frames, strips, strict=True):
        deadline()
        name = f'frames/display_{row["display_ordinal"]:06d}.png'
        row['image'] = verify_png(name, image, cv2, np) | dict(native_crop_xyxy=STRIP)
    sheets = []
    for camera in PANES:
        for number, begin in enumerate(range(0, len(frames), 16), 1):
            deadline()
            sheets.append(review_sheet(camera,number,frames[begin:begin+16],strips[begin:begin+16],cv2,np))
    bytes_saved = sum(row['image']['bytes'] for row in frames) + sum(item['bytes'] for item in sheets)
    require(bytes_saved <= OUTPUT_LIMIT, 'New video-only evidence exceeds total asset bound')
    deadline()
    return dict(schema_version=1, status='verified_original_native_frames_ready_for_blinded_video_review',
                sample_id=plan['sample_id'], case_id=CASE, partition='train', source_avi=plan['source_avi'],
                source_timeline_sha256=plan['source_timeline']['sha256'], prior_video_receipt=plan['prior_F021_video_receipt'],
                prior_native_receipt_sha256=OLD_RECEIPT_SHA, producer_sha256=digest(Path(__file__).read_bytes()),
                source_model_window=['684/5','699/5'], track_time_base='1/14985', native_dimensions=[720,480],
                target_camera='left', target_speaker='Ses03F', strip_xyxy=STRIP, panes_xyxy=PANES,
                native_yuv_frames_verified=91, native_bgr_hashes_generated=91, prior_native_bgr_frames_verified=16,
                frames=frames, contact_sheets=sheets, decoder_threads=1, cv2_threads=1, opencv_version=cv2.__version__,
                pyav_version=av.__version__, sequential_decoder_prefix_frames=ordinal, original_packets_checked=packets,
                max_prefix_frames=LIMIT, max_source_packets=LIMIT, output_bytes=bytes_saved, max_output_bytes=OUTPUT_LIMIT,
                assets_reused_without_rewrite=True, asset_pixel_readbacks=103,
                first_failed_attempt_sha256=FIRST_FAILURE_SHA, first_producer_sha256=FIRST_PRODUCER_SHA,
                original_video_decode_passes_this_recovery=1, cumulative_bounded_prefix_decode_attempts=2,
                source_archive_reads=0, acoustic_input_reads=0, model_calls=0, trained_visual_parent_bound=False,
                physical_lip_synchrony_verified=False, production_roi_verified=False,
                elapsed_seconds=time.monotonic()-started)


def dispatch():
    require(HERE == ROOT / 'artifacts/interpretability/F021_LIP_AUDIO_TIMING_20261110R1/video_review', 'Unexpected output scope')
    require(not RECEIPT.exists() and not FAILURE.exists(), 'This bounded recovery has already been attempted')
    require(digest((HERE/'native_video_failure_R1.json').read_bytes()) == FIRST_FAILURE_SHA and
            digest((HERE/'extract_video_R1.py').read_bytes()) == FIRST_PRODUCER_SHA,
            'First bounded attempt evidence differs')
    names = [HERE/f'frames/display_{ordinal:06d}.png' for ordinal in range(FIRST,LAST+1)]
    names += [HERE/f'{camera}_{number:02d}.png' for camera in PANES for number in range(1,7)]
    require(all(path.resolve() == path and path.is_file() for path in names) and
            sum(path.stat().st_size for path in names) <= OUTPUT_LIMIT,
            'Existing recovery assets exceed the 34 MiB readback limit')
    old = previous()
    resource = old['resource_check']()
    require(resource['free_output_disk_bytes'] >= OUTPUT_LIMIT, 'Insufficient bounded image output space')
    env = dict(os.environ, PYTHONPATH=str(ROOT/'.venv/Lib/site-packages'), PYTHONNOUSERSITE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    process = None
    try:
        with old['WindowsMemoryJob'](MEMORY) as job:
            process = subprocess.Popen([str(Path(sys._base_executable)), '-B', str(Path(__file__).resolve()), '--worker'],
                                       cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       encoding='utf-8')
            job.assign(process)
            stdout, stderr = process.communicate(HANDSHAKE+'\n', timeout=HARD_SECONDS)
            require(len(stdout) <= 512*1024 and len(stderr) <= 64*1024 and process.returncode == 0,
                    'Bounded native video worker failed: '+stderr[-4000:])
            result = json.loads(stdout)
        require(process.poll() == 0 and result['native_yuv_frames_verified'] == 91 and
                result['prior_native_bgr_frames_verified'] == 16, 'Native worker result or terminal state differs')
        result['process'] = dict(child_exit_code=0, maximum_process_commit_bytes=MEMORY,
                                 hard_seconds=HARD_SECONDS, cooperative_seconds=SOFT_SECONDS, resource=resource)
        raw = json_bytes(result)
        write_once(RECEIPT,raw)
        print(json.dumps(dict(sha256=digest(raw), frames=len(result['frames']), sheets=len(result['contact_sheets']),
                              output_bytes=result['output_bytes'], status=result['status'])), flush=True)
    except Exception as error:
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
        write_once(FAILURE,json_bytes(dict(status='failed', reason=str(error), model_calls=0,
                                         child_returncode=None if process is None else process.returncode)))
        raise


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        require(sys.stdin.readline() == HANDSHAKE+'\n', 'Bounded worker handshake required')
        print(json.dumps(worker(),ensure_ascii=False,allow_nan=False))
    elif not sys.argv[1:]:
        dispatch()
    else:
        raise SystemExit('Run the registered local video-only extraction once.')
