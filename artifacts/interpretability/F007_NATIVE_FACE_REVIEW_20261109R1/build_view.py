"""Add the registered native F007 face observations to the sealed replay."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import struct


HERE = Path(__file__).resolve().parent
INTERP = HERE.parent
SOURCE = INTERP / 'F007_ANCHOR_EVIDENCE_REPLAY_20261109R1'
SOURCE_MANIFEST_SHA = '6bac05c386c588d2c674b4f29066abcb97bdf2c5031ddef0313452670c9cac2e'
SOURCE_PAGE_SHA = '7c92038f3bc8c52adc659c229daae6d05d28befe9f6660cf577f8fbb82654811'
REGISTRATION_SHA = '47c35f79c3b75dc3c74b4fb3ac0d6fd03c4b8526217c9d6f61815d1248125ca1'
MODEL_SHA = '74fd14fdeedd7b3d97d7626ab6f1073dafc24bdb15fc95481c2d3f3c74a5fd08'
CASE = 'fold0:train:Ses03F_impro02_F007:hap'
SAMPLE = 'Ses03F_impro02_F007'
DIMENSIONS = [720, 480]
TIME_BASE = Fraction(1, 1198800)
WINDOW = [Fraction(983, 800), Fraction(3383, 800)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, *, expected=None, size=None, limit=4 * 1024 * 1024):
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(INTERP),
            f'Missing or unsafe evidence: {path}')
    stat = path.stat()
    require(stat.st_size <= limit and (size is None or size == stat.st_size), f'Evidence size differs: {path}')
    raw = path.read_bytes()
    require(len(raw) == stat.st_size and (expected is None or sha(raw) == expected), f'Evidence SHA differs: {path}')
    return raw


def script_text(page, name):
    found = re.findall(r'<script[^>]*\bid="' + re.escape(name) + r'"[^>]*>([^<]+)</script>', page)
    require(len(found) == 1, f'Missing pinned replay data: {name}')
    return found[0]


def replace_once(text, old, new):
    require(text.count(old) == 1, f'Sealed replay hook differs: {old[:60]}')
    return text.replace(old, new, 1)


def image_pin(row):
    image = row['image']
    name = image['path']
    require(re.fullmatch(r'native/[A-Za-z0-9_.-]+\.png', name), 'Unexpected native image locator')
    raw = read(HERE / name, expected=image['sha256'], size=image['bytes'])
    require(raw[:16] == b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' and len(raw) > 24 and
            list(struct.unpack('>II', raw[16:24])) == DIMENSIONS, 'Native frame image dimensions differ')


def validate_row(row, registration, clock):
    ordinal = row['display_ordinal']
    index = ordinal - clock['first_ordinal']
    tick = row['preview_pts_ticks']
    require(type(ordinal) is int and 0 <= index < len(clock['ticks']) and type(tick) is int and
            tick == registration['preview_pts_ticks'] == clock['ticks'][index] and
            row['preview_duration_ticks'] == registration['preview_duration_ticks'], 'Native audit frame identity differs')
    time = tick * TIME_BASE
    require(WINDOW[0] <= time < WINDOW[1] and abs(row['time_s'] - float(time)) < 1e-10,
            'Native audit anchor lies outside the fixed A000 window')
    box = row['consensus_box_xyxy']
    require(row['status'] in ('agreed', 'unresolved') and (box is not None) == (row['status'] == 'agreed') and
            row['mouth_visibility'] in ('clear', 'unclear', 'obscured', 'unresolved'), 'Unregistered manual review status')
    if box is not None:
        require(type(box) is list and len(box) == 4 and all(type(x) is int for x in box), 'Native box must be four integers')
        x0, y0, x1, y1 = box
        require(0 <= x0 < x1 <= 360 and 0 <= y0 < y1 <= 480, 'Native box does not fit the reviewed target pane')
    image_pin(row)


def evidence(page):
    reg_path, report_path = HERE / 'review_registration_R1.json', HERE / 'roi_review_R1.json'
    reg_raw = read(reg_path, expected=REGISTRATION_SHA)
    raw = read(report_path)
    registration, report = json.loads(reg_raw), json.loads(raw)
    verify = json.loads(script_text(page, 'fx-verification-data'))
    old_media = json.loads(script_text(page, 'f007-full-evidence'))
    require(registration['case_id'] == report['case_id'] == verify['case_id'] == CASE and
            registration['sample_id'] == report['sample_id'] == old_media['sample_id'] == SAMPLE and
            registration['native_dimensions'] == report['native_dimensions'] == DIMENSIONS and
            registration['original_preview_video_sha256'] == old_media['video_sha256'] and
            Fraction(registration['full_playback_time_base']) == Fraction(report['track_time_base']) == TIME_BASE and
            list(map(Fraction, map(str, old_media['model_crop_s']))) == WINDOW and
            registration['camera_side'] == 'left' and registration['model_calls'] == 0 and all(
                registration[key] is False for key in ('production_roi_verified', 'production_visual_sampling_bound',
                                                        'physical_lip_synchrony_verified', 'trained_visual_parent_bound')),
            'Original source, manual-only review or model crop scope differs')
    rows, recorded = report['rows'], registration['frames']
    require(len(rows) == len(recorded) == 16 and [row['display_ordinal'] for row in rows] ==
            [row['display_ordinal'] for row in recorded], 'Exactly sixteen registered review frames required')
    clock = verify['frame_clock']
    require(clock['denominator'] == TIME_BASE.denominator, 'Saved model replay frame clock differs')
    for row, plan in zip(rows, recorded):
        validate_row(row, plan, clock)
    return dict(case_id=CASE, native_dimensions=DIMENSIONS, clock=clock, window=[float(value) for value in WINDOW],
                rows=rows, report_sha256=sha(raw), registration_sha256=sha(reg_raw),
                source_page_sha256=SOURCE_PAGE_SHA, model_payload_sha256=MODEL_SHA,
                reviewed_count=len(rows), agreed_count=sum(row['status'] == 'agreed' for row in rows),
                clear_count=sum(row['mouth_visibility'] == 'clear' for row in rows),
                production_roi_verified=False, physical_lip_synchrony_verified=False, trained_visual_parent_bound=False)


def build():
    manifest = json.loads(read(SOURCE / 'manifest_R1.json', expected=SOURCE_MANIFEST_SHA))
    index = manifest['files']['index.html']
    require(index['sha256'] == SOURCE_PAGE_SHA, 'Old workbench member differs')
    page = read(SOURCE / 'index.html', expected=SOURCE_PAGE_SHA, size=index['bytes']).decode('utf-8').replace('\r\n', '\n')
    require(sha(script_text(page, 'cc-payload').encode('utf-8')) == MODEL_SHA, 'Saved A000 payload differs')
    data = evidence(page)
    panel = read(HERE / 'review_panel.html').decode('utf-8')
    script = read(HERE / 'review_panel.js').decode('utf-8')
    page = replace_once(page, 'href="anchor_evidence_R1.json"', 'href="../F007_ANCHOR_EVIDENCE_REPLAY_20261109R1/anchor_evidence_R1.json"')
    page = replace_once(page, '<div class="fx-columns">', panel + '\n<div class="fx-columns">')
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    appendix = '<script id="native-review-data" type="application/json">' + raw + '</script>\n<script>\n' + script + '\n</script>'
    page = replace_once(page, '</html>', appendix + '\n</html>')
    require(sha(script_text(page, 'cc-payload').encode('utf-8')) == MODEL_SHA, 'New view modified saved A000 payload')
    return page.encode('utf-8'), data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Read back the same page without writing')
    args = parser.parse_args()
    page, data = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Saved native face review does not reproduce')
    else:
        output.write_bytes(page)
    print(json.dumps(dict(index_html_sha256=sha(page), reviewed_count=data['reviewed_count'],
                          agreed_count=data['agreed_count'], clear_count=data['clear_count'], model_payload_sha256=MODEL_SHA)))


if __name__ == '__main__':
    main()
