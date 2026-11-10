"""Extend the sealed F033 replay with the independent source-frame seek audit."""

import hashlib
import json
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'F033_LIP_AUDIO_TIMING_20261110R1'
BASE_SHA256 = '0a1449a300631e32d1d9f6aa96678a55977bf0795565e9a340d8c655cd5105f7'
NATIVE_SHA256 = 'e12f7216afa93680208b22c1cf4e11436160664a1c90d748290de07c9fb8a3c9'
CASE = 'fold0:train:Ses04M_script01_1_F033:neu'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, f'Frozen source differs: {path.name}')
    return raw


def verify_bridge(data):
    native = json.loads(pinned(BASE / 'video_review/native_video_R1.json', NATIVE_SHA256))
    frames = {row['display_ordinal']: row for row in native['frames']}
    rows = data['rows']
    require(data['case_id'] == native['case_id'] == CASE and
            data['track_time_base'] == native['track_time_base'] == '1/23976000' and
            data['native_video']['sha256'] == NATIVE_SHA256 and data['source_avi'] == native['source_avi'] and
            [row['requested_ordinal'] for row in rows] == list(frames) == list(range(7580, 7648)),
            'F033 case, native frame set or clock differs')
    require(data['original_paired_frames_bound'] is data['trained_visual_parent_bound'] is
            data['production_roi_verified'] is data['physical_lip_synchrony_verified'] is data['controls_executed'] is False and
            data['numerical_exclusion_status'] == 'excluded_quality_gate' and data['model_calls'] == 0,
            'Frame seek diagnostic cannot change F033 eligibility or model status')
    fields = ('native_decoder_pts', 'source_time_rational_seconds', 'preview_pts_ticks',
              'preview_duration_ticks', 'preview_time_rational_seconds')
    for row in rows:
        candidates = [ordinal for ordinal, frame in frames.items() if frame['native_bgr_sha256'] == row['observed_bgr_sha256']]
        matched = candidates[0] if len(candidates) == 1 else None
        require(row['candidate_ordinals'] == candidates and row['matched_display_ordinal'] == matched and
                all(row[key] == (frames[matched][key] if matched is not None else None) for key in fields),
                f'Native frame mapping differs at request {row["requested_ordinal"]}')


def add_at(page, anchor, insert):
    require(page.count(anchor) == 1, f'Missing unique replay anchor: {anchor}')
    return page.replace(anchor, insert + anchor, 1)


def build():
    old = pinned(BASE / 'index.html', BASE_SHA256).decode()
    raw = (HERE / 'seek_R1.json').read_bytes().decode()
    verify_bridge(json.loads(raw))
    page = add_at(old, '<title>', f'<base href="../{BASE.name}/">\n')
    permalink = "get('excluded-case-permalink').href = `?case="
    require(page.count(permalink) == 1, 'Missing original case permalink')
    page = page.replace(permalink, "get('excluded-case-permalink').href = `../" + HERE.name + "/index.html?case=", 1)
    page = add_at(page, '    <p id="excluded-wave-note"', (HERE / 'seek_panel.html').read_bytes().decode() + '\n')
    script = (HERE / 'seek_panel.js').read_bytes().decode()
    require('</script' not in script.lower(), 'Invalid panel script')
    payload = raw.replace('<', r'\u003c')
    page = add_at(page, '</html>', f'<script id="f033-native-data" type="application/json">{payload}</script>\n'
                  f'<script>\n{script}\n</script>\n')
    original_scripts = r'<script id="(?:exclusion-data|f033-embedded-data|f033-timing-data)"[^>]*>.*?</script>'
    frozen = re.findall(original_scripts, old, re.S)
    require(len(frozen) == 3 and frozen == re.findall(original_scripts, page, re.S), 'Original F033 evidence payload changed')
    return page.encode()


def main():
    content = build()
    output = HERE / 'index.html'
    if sys.argv[1:] == ['--check']:
        require(output.read_bytes() == content, 'Replay readback differs')
    elif not sys.argv[1:]:
        with output.open('xb') as stream:
            stream.write(content)
    else:
        raise SystemExit('Use --check or no argument.')
    print(digest(content))


if __name__ == '__main__':
    main()
