"""Freeze F021 audio–picture comparison rules before reading the new evidence."""

import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = 'F021-FROZEN-ORIGINAL-LIP-AUDIO-CANDIDATE-001'
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
PINS = {
    'video_receipt': ('F021_FROZEN_TRAIN_AV_REPLAY_20261109R1/video_receipt_R1.json',
                      '96aaf614a62516bd38af16faa85eb8ff8aa2cb2acfe51e18358925bd321944a7'),
    'source_audio_clock': ('F021_FROZEN_TRAIN_AV_REPLAY_20261109R1/audio_clock_R1.json',
                           'acea88920c7d55adfc500c2d6ddebb0e319835f43ffbbd8b897fd99b9f02a74d'),
    'base_page': ('A000_POSITION_AV_REPLAY_20261110R1/f021.html',
                  '838fc32cadf5c1e513efc392fba70df96a3f13a7a75eceb4f885a04266b8fcfe'),
    'previous_camera_review': ('F021_NATIVE_FACE_READBACK_20261109R1/review_protocol_R1.json',
                               'ecd789d3bf2d204f834346670484c88c6163b4df2c1866ffe309f21d2528151d'),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build():
    sources = {}
    for key, (name, expected) in PINS.items():
        path = HERE.parent / name
        raw = path.read_bytes()
        require(digest(raw) == expected, f'Frozen source changed: {name}')
        sources[key] = dict(path=path.relative_to(ROOT).as_posix(), sha256=expected, bytes=len(raw))
    return dict(schema_version=1, work_package=WORK, case_id=CASE, fixed_target_class='sad',
                source_window_half_open_s=['684/5', '699/5'], audio_rate=16000, clip_length_samples=48000,
                native_ordinals=[4099, 4189], native_frame_period_s='100/2997', track_tick_s='1/14985',
                target_camera='left', comparison_camera='right', sources=sources,
                reader_B_rule={
                    'scope': 'Scan left and right in original frame order from a video-only sheet, with acoustic and reader A results withheld.',
                    'positive_rule': 'Adjacent unobscured native frames bracket a distinct opening or closing of the same visible mouth, with a readable baseline and continuation in a following native frame.',
                    'unresolved_rule': 'Retain loss of visibility, censoring, isolated apparent motion, pose/lighting confound, or an indistinct boundary without a positive event.',
                },
                cross_modal_rule={
                    'video_agreement': 'Same camera and same opening or closing in exactly the same adjacent native bracket by both readers. Record disagreements separately.',
                    'range': 'Bracket source timestamps of the two frames relative to the crop origin. Clip to the displayed three-second window. Use rational arithmetic and positive-length half-open intersections.',
                    'compare': 'Compare acoustic onsets with every agreed opening interval on both camera sides. Report original and ±2 native-frame shifts of the acoustic intervals. Also compare same-length acoustic quiet controls when provided. Exclude shifted intervals extending outside the crop rather than shortening them.',
                    'bounds': 'Nominal source clocks and descriptive event overlap only. Acoustic rise, visible mouth movement, actual phone boundary, and physical device synchronization are separate.',
                    'unresolved_policy': 'Zero accepted brackets, discordant readers, or absent overlap remain explicit. No claimed offset or verified whole-window lip synchronization.',
                },
                physical_lip_synchrony_verified=False, trained_visual_parent_bound=False, model_calls=0)


def main():
    raw = encode(build())
    file = HERE / 'protocol_R1.json'
    if sys.argv[1:] == ['--check']:
        require(file.read_bytes() == raw, 'Frozen registration differs')
    elif not sys.argv[1:]:
        with file.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(digest(raw))


if __name__ == '__main__':
    main()
