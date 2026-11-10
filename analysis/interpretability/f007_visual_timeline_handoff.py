"""Bind future F007 prepared-frame metadata to the existing replay clock.

Run this module to print the pending handoff. The mapper accepts a receipt
from the existing NPZ inspector and an independently authenticated frame
crosswalk. It reads timeline metadata only and grants no model admission.
"""

from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
SAMPLE = 'Ses03F_impro02_F007'
CASE = f'fold0:train:{SAMPLE}:hap'
MEMBER = 'IEMOCAP_full_release/Session3/dialog/avi/DivX/Ses03F_impro02.avi'
AVI_SHA = '4895ebaf79538bef3d70ea4866c8c5bf361fe76e5a4ea37f21936e4fde7302ae'
TIMELINE = 'control_web/.local/iemocap_divx_presentation_all_20261104R1/Ses03F_impro02_timeline.json.gz'
TIMELINE_SHA = 'ee2bc72285b3cf024c7047dc0e3a8efb51d6fbbb41befb50c410a2cb7d0f1633'
PREVIEW = 'artifacts/interpretability/F007_REAL_AV_REPLAY_20261109R1/media_preview/preview_receipt.json'
PREVIEW_SHA = 'd125b99a570069a4b2f3102f36e0a0d949c57f5400423a9989af7bf5bec39412'
REPLAY_START, REPLAY_END = Fraction('46.53125'), Fraction('49.53125')
FRAME_COUNT = 9446
MAX_PREPARED_FRAMES = 16


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _sealed_json(raw, expected_sha):
    _require(hashlib.sha256(raw).hexdigest() == expected_sha, 'Pinned metadata SHA-256 differs')
    return json.loads(raw)


def _source_time(row):
    return Fraction(row['relative_AVI_time_numerator'], row['relative_AVI_time_denominator'])


def _recovered_frames():
    receipt = _sealed_json((ROOT / PREVIEW).read_bytes(), PREVIEW_SHA)
    _require(receipt['case_id'] == CASE and receipt['sample_id'] == SAMPLE
        and receipt['source_timeline_sha256'] == TIMELINE_SHA
        and list(map(Fraction, receipt['source_interval_rational_seconds'])) == [REPLAY_START, REPLAY_END],
        'Replay clock or case differs from the handoff')
    compressed = (ROOT / TIMELINE).read_bytes()
    _require(hashlib.sha256(compressed).hexdigest() == TIMELINE_SHA, 'Recovered timeline SHA-256 differs')
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    _require(len(raw) <= 4 * 1024 * 1024, 'Recovered timeline exceeds metadata limit')
    timeline = json.loads(raw)
    rows = timeline['frames']
    _require(timeline['member'] == MEMBER and timeline['source_sha256'] == AVI_SHA
        and len(rows) == FRAME_COUNT, 'Recovered timeline is not the pinned original F007 AVI')
    preview = receipt['video']['frames']
    _require([row['display_ordinal'] for row in preview] == list(range(1394, 1485))
        and all(_source_time(rows[row['display_ordinal']]) == Fraction(row['source_time_rational_seconds'])
                for row in preview), 'Recovered presentation anchors differ from the replay preview')
    return rows


def pending_plan():
    return dict(schema_version=1, status='pending_trained_visual_parent_and_original_prepared_frames',
        case_id=CASE, sample_id=SAMPLE, fold=0, split='train', target_class='hap',
        source_avi_member=MEMBER, source_avi_sha256=AVI_SHA,
        recovered_timeline={'path': TIMELINE, 'sha256': TIMELINE_SHA},
        replay_receipt={'path': PREVIEW, 'sha256': PREVIEW_SHA},
        replay_source_interval_seconds=[str(REPLAY_START), str(REPLAY_END)],
        clock_rule='recovered AVI presentation time minus replay start, inside the half-open intersection',
        frame_identity_rule='Independently authenticate the original frame crosswalk against the original AVI and prepared NPZ. Prepared frame index and decoder PTS do not identify recovered display ordinal.',
        model_rule='Admit the trained visual parent, original prepared RGB and visual trace under the existing V0 gates. Keep the classifier output clip-wide. A shared display clock establishes no fusion.',
        trained_visual_parent_admitted=False, visual_trace_admitted=False)


def map_prepared_frames(inspection, crosswalk_raw, *, expected_crosswalk_sha256):
    """Check a SHA-pinned crosswalk and map the inspected frame mask onto the replay.

    The caller must independently authenticate how the crosswalk matched frames
    to original source pictures. SHA-256 readback pins the receipt bytes and
    this function checks the declared ordinals against recovered presentation.
    """
    _require(_sha(expected_crosswalk_sha256) and len(crosswalk_raw) <= 32 * 1024,
        'Independent SHA-256 pin and bounded crosswalk required')
    crosswalk = _sealed_json(crosswalk_raw, expected_crosswalk_sha256)
    keys = ('schema_version', 'case_id', 'sample_id', 'fold', 'split', 'target_class',
        'source_avi_sha256', 'recovered_timeline_sha256')
    _require(tuple(crosswalk.get(key) for key in keys) == (1, CASE, SAMPLE, 0, 'train', 'hap', AVI_SHA, TIMELINE_SHA)
        and type(crosswalk['fold']) is int, 'Crosswalk case, fold or original video identity differs')
    prepared_sha = inspection['observed_file_sha256']
    metadata = inspection['metadata']
    _require(inspection.get('header_and_small_provenance_verified') is True and metadata['sample_id'] == SAMPLE
        and _sha(prepared_sha) and crosswalk.get('prepared_npz_sha256') == prepared_sha
        and _sha(crosswalk.get('frame_identity_evidence_sha256')), 'Prepared NPZ or crosswalk evidence pin differs')
    start = Fraction(str(metadata['video_source_start_s']))
    duration = Fraction(str(metadata['crop_duration_s']))
    _require(start >= 0 and 0 < duration <= 30, 'Invalid prepared video interval')
    left, right = max(start, REPLAY_START), min(start + duration, REPLAY_END)

    indices, mask, saved_times = (inspection[key] for key in ('frame_indices', 'frame_mask', 'frame_times_s'))
    frames = crosswalk['frames']
    _require(1 <= len(frames) == len(indices) == len(mask) == len(saved_times) == inspection['frame_count']
        <= MAX_PREPARED_FRAMES and all(type(keep) is bool for keep in mask) and any(mask),
        'Crosswalk does not cover the complete inspected prepared frame mask')
    timeline = _recovered_frames()
    mapped = []
    for slot, (frame, source_index, keep, saved_time) in enumerate(zip(frames, indices, mask, saved_times)):
        ordinal = frame['recovered_display_ordinal']
        _require(frame['prepared_slot'] == slot and frame['prepared_frame_index'] == source_index
            and type(ordinal) is int and 0 <= ordinal < len(timeline), 'Frame slot, index or recovered ordinal differs')
        row = timeline[ordinal]
        source_time = _source_time(row)
        _require(row['decoded_ordinal'] == ordinal and row['coded_VOP_clock'] == frame['coded_VOP_clock']
            and source_time == Fraction(frame['source_time_rational_seconds']),
            'Crosswalk row differs from the recovered source presentation frame')
        if slot:
            previous = mapped[-1]
            _require(source_index >= previous['prepared_frame_index']
                and ((ordinal == previous['recovered_display_ordinal']) if source_index == previous['prepared_frame_index']
                    else (ordinal > previous['recovered_display_ordinal'])), 'Crosswalk must preserve source frame order and repeats')
        mapped.append(dict(prepared_slot=slot, prepared_frame_index=source_index, recovered_display_ordinal=ordinal,
            prepared_crop_relative_seconds=saved_time, valid=keep, source_time_rational_seconds=str(source_time),
            replay_time_rational_seconds=str(source_time - REPLAY_START) if keep and left <= source_time < right else None))

    visible = [frame for frame in mapped if frame['replay_time_rational_seconds'] is not None]
    return dict(status='metadata_only_visual_trace_pending', case_id=CASE, prepared_npz_sha256=prepared_sha,
        crosswalk_sha256=expected_crosswalk_sha256, prepared_source_interval_seconds=[str(start), str(start + duration)],
        shared_source_interval_seconds=[str(left), str(right)] if left < right else None,
        valid_prepared_slots=sum(mask), replay_anchor_slots=len(visible),
        unique_replay_frame_anchors=len({frame['recovered_display_ordinal'] for frame in visible}), frames=mapped,
        trained_visual_parent_admitted=False, visual_trace_admitted=False)


if __name__ == '__main__':
    _recovered_frames()
    print(json.dumps(pending_plan(), indent=2))
