"""Check local OpenCV seeks against the sealed F033 original display frames."""

from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASE = 'fold0:train:Ses04M_script01_1_F033:neu'
SAMPLE = 'Ses04M_script01_1_F033'
NATIVE = dict(
    path='artifacts/interpretability/F033_LIP_AUDIO_TIMING_20261110R1/video_review/native_video_R1.json',
    bytes=114214, sha256='e12f7216afa93680208b22c1cf4e11436160664a1c90d748290de07c9fb8a3c9',
)
AVI = dict(
    path='artifacts/interpretability/F033_EXCLUSION_ORIGINAL_AV_20261110R1/source_media/Ses04M_script01_1.avi',
    bytes=64818572, sha256='936f00bd12dace3dc7117e8f95750362a70bdad620a8fee812eb984ba45beff5',
)
REQUESTS = range(7580, 7648)
FRAME_COUNT = 10426
PERIOD = Fraction(100, 2997)
TICK = Fraction(1, 23976000)
WINDOW = (Fraction(12647, 50), Fraction(2041293, 8000))
WIDTH, HEIGHT = 720, 480
SOFT_SECONDS, HARD_SECONDS = 35, 45
CLOCK = 'original_AVI_display_ordinal_to_F033_replay_ticks'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def stat_identity(path):
    details = path.stat()
    return details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns, details.st_ctime_ns


def load_native():
    raw = (ROOT / NATIVE['path']).read_bytes()
    require(len(raw) == NATIVE['bytes'] and digest(raw) == NATIVE['sha256'], 'Sealed native receipt differs')
    native = json.loads(raw)
    require(native['case_id'] == CASE and native['sample_id'] == SAMPLE and
            native['source_avi'] == AVI and native['target_camera'] == 'right' and
            Fraction(native['track_time_base']) == TICK and
            tuple(map(Fraction, native['reference_time_half_open'])) == WINDOW and
            native['native_bgr_hashes_generated'] == len(REQUESTS), 'Unexpected F033 native identity')
    frames = native['frames']
    require([row['display_ordinal'] for row in frames] == list(REQUESTS), 'Native display scope differs')
    for row in frames:
        start = row['display_ordinal'] * PERIOD
        clipped_start = max(start, WINDOW[0]) - WINDOW[0]
        clipped_end = min(start + PERIOD, WINDOW[1]) - WINDOW[0]
        require(Fraction(row['source_time_rational_seconds']) == start and
                Fraction(row['preview_time_rational_seconds']) == clipped_start == row['preview_pts_ticks'] * TICK and
                (row['preview_pts_ticks'] + row['preview_duration_ticks']) * TICK == clipped_end,
                'Sealed F033 native timing differs')
    return frames


def hash_avi(deadline):
    path = ROOT / AVI['path']
    identity = stat_identity(path)
    require(path.resolve() == path and identity[2] == AVI['bytes'], 'F033 original AVI path or size differs')
    sha = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        while block := stream.read(256 * 1024):
            deadline()
            size += len(block)
            require(size <= AVI['bytes'], 'F033 original AVI grew while hashing')
            sha.update(block)
    require(size == AVI['bytes'] and sha.hexdigest() == AVI['sha256'] and stat_identity(path) == identity,
            'F033 original AVI changed')
    return path, identity


def read_attempt(capture, cv2, numpy, ordinal):
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, ordinal):
        return dict(requested_ordinal=ordinal, reported_ordinal=None, observed_bgr_sha256=None,
                    attempt='seek_failed')
    ok, bgr = capture.read()
    if not ok or bgr is None:
        return dict(requested_ordinal=ordinal, reported_ordinal=None, observed_bgr_sha256=None,
                    attempt='read_failed')
    position = capture.get(cv2.CAP_PROP_POS_FRAMES)
    reported = round(position) - 1 if math.isfinite(position) and position.is_integer() else None
    require(bgr.shape == (HEIGHT, WIDTH, 3) and bgr.dtype == numpy.uint8, 'Unexpected decoded BGR geometry')
    return dict(requested_ordinal=ordinal, reported_ordinal=reported, observed_bgr_sha256=digest(bgr.tobytes()),
                attempt='decoded')


def bind_attempts(attempts, native_frames):
    by_hash = defaultdict(list)
    for native in native_frames:
        by_hash[native['native_bgr_sha256']].append(native)
    require([a['requested_ordinal'] for a in attempts] == list(REQUESTS), 'Requested seek scope differs')
    rows = []
    for attempt in attempts:
        requested = attempt['requested_ordinal']
        decoded = attempt['attempt'] == 'decoded'
        reported = attempt['reported_ordinal']
        observed = attempt['observed_bgr_sha256']
        require(attempt['attempt'] in ('decoded', 'seek_failed', 'read_failed') and
                (decoded and type(observed) is str and len(observed) == 64 or
                 not decoded and observed is None and reported is None), 'Malformed seek attempt')
        matches = by_hash.get(observed, [])
        matched = matches[0] if len(matches) == 1 else {}
        display = matched.get('display_ordinal')
        status = attempt['attempt']
        if decoded:
            if reported != requested:
                status = 'unexpected_capture_position'
            elif display is not None:
                status = 'verified_requested_native_frame' if display == requested else 'different_native_frame'
            else:
                status = 'ambiguous_native_hash' if matches else 'native_hash_not_in_replay'
        rows.append(dict(**attempt, status=status, candidate_ordinals=[n['display_ordinal'] for n in matches],
                         matched_display_ordinal=display, native_decoder_pts=matched.get('native_decoder_pts'),
                         source_time_rational_seconds=matched.get('source_time_rational_seconds'),
                         preview_pts_ticks=matched.get('preview_pts_ticks'),
                         preview_duration_ticks=matched.get('preview_duration_ticks'),
                         preview_time_rational_seconds=matched.get('preview_time_rational_seconds')))
    return rows


def capture_seeks():
    import cv2
    import numpy

    started = time.monotonic()

    def deadline():
        if time.monotonic() - started > SOFT_SECONDS:
            raise TimeoutError('F033 OpenCV seek bridge exceeded its local deadline')

    frames = load_native()
    avi, identity = hash_avi(deadline)
    cv2.setNumThreads(1)
    cv2.setLogLevel(2)
    capture = cv2.VideoCapture(str(avi), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    try:
        require(capture.isOpened(), 'Could not open F033 original AVI with OpenCV')
        observed = dict(backend=capture.getBackendName(), fps=capture.get(cv2.CAP_PROP_FPS),
                        frame_count=capture.get(cv2.CAP_PROP_FRAME_COUNT), width=capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                        height=capture.get(cv2.CAP_PROP_FRAME_HEIGHT), threads=capture.get(cv2.CAP_PROP_N_THREADS),
                        hardware_acceleration=capture.get(cv2.CAP_PROP_HW_ACCELERATION))
        require(observed == dict(backend='FFMPEG', fps=29.97, frame_count=FRAME_COUNT, width=WIDTH,
                                height=HEIGHT, threads=1, hardware_acceleration=cv2.VIDEO_ACCELERATION_NONE),
                'OpenCV F033 capture metadata or CPU bounds differ')
        attempts = []
        for ordinal in REQUESTS:
            deadline()
            attempts.append(read_attempt(capture, cv2, numpy, ordinal))
    finally:
        capture.release()
    require(stat_identity(avi) == identity, 'F033 original AVI changed during decode')
    deadline()
    libraries = {}
    for line in cv2.getBuildInformation().splitlines():
        label, _, version = line.partition(':')
        if label.strip() in {'avcodec', 'avformat', 'avutil', 'swscale'}:
            libraries[label.strip()] = version.strip()
    return dict(attempts=attempts, rows=bind_attempts(attempts, frames), capture=observed,
                opencv_version=cv2.__version__, opencv_ffmpeg_versions=libraries,
                python_version=sys.version.split()[0], numpy_version=numpy.__version__)


def build_receipt(worker, *, code_sha):
    rows = bind_attempts(worker['attempts'], load_native())
    require(rows == worker['rows'], 'Independent seek row readback differs')
    counts = dict(Counter(row['status'] for row in rows))
    passed = counts.get('verified_requested_native_frame', 0) == len(REQUESTS)
    return dict(schema_version=1, case_id=CASE, sample_id=SAMPLE, source_avi=AVI, native_video=NATIVE,
                status='all_requested_seeks_match_native_frames' if passed else 'one_or_more_seek_rows_unresolved',
                clock_domain=CLOCK, track_time_base=str(TICK), source_window_half_open_s=list(map(str, WINDOW)),
                native_source_frame_period_s=str(PERIOD), row_counts=counts, rows=rows,
                producer_sha256=code_sha, opencv_version=worker['opencv_version'], capture=worker['capture'],
                opencv_ffmpeg_versions=worker['opencv_ffmpeg_versions'],
                python_version=worker['python_version'], numpy_version=worker['numpy_version'],
                soft_worker_timeout_s=SOFT_SECONDS, hard_worker_timeout_s=HARD_SECONDS,
                lookup_scope='unique full BGR SHA256 among 68 pinned original playback frames',
                original_paired_frames_bound=False, production_roi_verified=False, trained_visual_parent_bound=False,
                physical_lip_synchrony_verified=False, numerical_exclusion_status='excluded_quality_gate',
                controls_executed=False, source_archive_reads=0, model_calls=0)


def main():
    args = sys.argv[1:]
    output = HERE / 'seek_R1.json'
    if args == ['--worker']:
        sys.stdout.buffer.write(encode(capture_seeks()))
        return
    code_sha = digest(Path(__file__).read_bytes())
    if args == ['--check']:
        raw = output.read_bytes()
        receipt = json.loads(raw)
        keys = ('requested_ordinal', 'reported_ordinal', 'observed_bgr_sha256', 'attempt')
        attempts = [{key: row[key] for key in keys} for row in receipt['rows']]
        require(encode(build_receipt(dict(receipt, attempts=attempts), code_sha=code_sha)) == raw,
                'Saved F033 seek bridge receipt differs')
    elif not args:
        require(not output.exists(), 'Use --check for sealed seek receipt')
        child = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(Path(__file__).resolve()), '--worker'],
                               cwd=ROOT, stdout=subprocess.PIPE, timeout=HARD_SECONDS, check=True)
        receipt = build_receipt(json.loads(child.stdout), code_sha=code_sha)
        raw = encode(receipt)
        with output.open('xb') as stream:
            stream.write(raw)
        require(output.read_bytes() == raw, 'Seek receipt write readback differs')
    else:
        raise SystemExit('Use no argument to run or --check to read the saved receipt.')
    print(json.dumps(dict(status=receipt['status'], sha256=digest(raw), row_counts=receipt['row_counts'])))


if __name__ == '__main__':
    main()
