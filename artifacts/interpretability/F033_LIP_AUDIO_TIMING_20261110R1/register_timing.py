"""Freeze the F033 independent visual and audio comparison before reading results."""

import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.parent / 'F033_EXCLUSION_ORIGINAL_AV_20261110R1'
CASE = 'fold0:train:Ses04M_script01_1_F033:neu'
WORK = 'F033-FROZEN-ORIGINAL-LIP-AUDIO-CANDIDATE-001'
PINS = {
    'manifest': ('manifest_R1.json', '96284590b1a9524ca1378ea3928388dab25a1158924d8ba4b90a0b1d8f9c40ac'),
    'video_receipt': ('video_receipt_R1.json', 'ae68e0eb454b6b90af1c558417e39facfb1ceac2269271bf058d1f93696a52ae'),
    'video_readback': ('video_readback_R1.json', 'a4fa2c947d93cf1688186f162e9ab63a04a727f480a7e514f0efc26c1c4818dd'),
    'source_audio_clock': ('audio_clock_R1.json', '1123b78d55f00ce8156465d9246062b0f6a9a9f868f095b0ecfe315c7aff31f3'),
    'base_page': ('index.html', 'd08febf99079bca1fc7a289539780f25f1fc59753f2a3b6f35c45fab4470c937'),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pin(path, expected=None, size=None):
    path = path.resolve(strict=True)
    require(path.is_file() and path.is_relative_to(ROOT), 'Source outside the registered workspace')
    raw = path.read_bytes()
    checksum = digest(raw)
    require((expected is None or checksum == expected) and (size is None or len(raw) == size), f'Source changed: {path.name}')
    return raw, dict(path=path.relative_to(ROOT).as_posix(), sha256=checksum, bytes=len(raw))


def build():
    manifest = json.loads(pin(BASE / PINS['manifest'][0], PINS['manifest'][1])[0])
    sources = {}
    for role, (file, expected) in PINS.items():
        entry = manifest['files'][file] if role != 'manifest' else None
        require(entry is None or entry['sha256'] == expected, 'Original F033 manifest pin differs')
        _, sources[role] = pin(BASE / file, expected, entry['bytes'] if entry else None)
    return dict(schema_version=1, work_package=WORK, case_id=CASE, partition='train', fixed_target_class='neu',
                source_window_half_open_s=['12647/50', '2041293/8000'], audio_rate=16000, clip_length_samples=35546,
                native_ordinals=[7580, 7647], native_frame_period_s='100/2997', track_tick_s='1/23976000',
                target_speaker='Ses04F', target_camera='right', comparison_camera='left', sources=sources,
                visual_rule={
                    'scope': 'Two independent video-only reads of all original frames, both sides, without acoustic evidence or the other reader’s marks.',
                    'boundary': 'Require two adjacent readable baseline frames and two adjacent visible changed frames. Mark the last baseline and first changed frame. Treat narrowing separately from opening.',
                    'uncertain': 'Record poor mouth visibility, head/pose change, clip censoring, uncertain event boundary or single-frame activity. Preserve the reader’s exact bounds and reason.',
                },
                comparison_rule={
                    'confirmed_visual_candidate': 'Same side, opening type and exact adjacent frame bracket in both independent video records.',
                    'overlap': 'Positive-length intersection of half-open original-time candidate intervals using exact fractions, computed separately for right and left.',
                    'controls': 'Use equal-width quiet comparisons when available and ±2 native frame periods. Exclude shifts outside the frozen crop without trimming.',
                    'scope': 'Local candidate correspondence between visible aperture and acoustic energy. Retain all single-reader events and unresolved spans. No offset applied.',
                },
                visual_handoff=dict(status='waiting_for_qualified_trained_visual_parent_and_original_paired_frames', case_id=CASE,
                    fixed_target_class='neu', trained_parent_bound=False, original_paired_frames_bound=False,
                    join_key='prepared_slot_to_verified_original_display_ordinal_to_this_replay_clock',
                    requirements=['qualified trained visual checkpoint and run identity', 'original paired prepared RGB for the fixed sample',
                                  'verified original source display ordinal for each prepared slot', 'named layer traces and declared class evidence'],
                    audio_numerical_eligibility='excluded_quality_gate', audio_controls_executed=False),
                physical_lip_synchrony_verified=False, trained_visual_parent_bound=False,
                numerical_exclusion_status='excluded_quality_gate', controls_executed=False, model_calls=0)


def main():
    raw = encode(build())
    file = HERE / 'protocol_R1.json'
    if sys.argv[1:] == ['--check']:
        require(file.read_bytes() == raw, 'Frozen F033 protocol differs')
    elif not sys.argv[1:]:
        with file.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(digest(raw))


if __name__ == '__main__':
    main()
