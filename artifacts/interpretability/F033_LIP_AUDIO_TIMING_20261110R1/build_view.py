"""Add F033 timing evidence to the original exclusion replay."""

import json
import re
import sys

from register_timing import BASE, CASE, HERE, PINS, digest, pin, require


def replace_once(source, old, new):
    require(source.count(old) == 1, f'Expected exactly one base replay anchor: {old}')
    return source.replace(old, new, 1)


def base_data(page):
    return re.findall(r'<script id="(?:exclusion-data|f033-embedded-data)"[^>]*>.*?</script>', page, re.S)


def build():
    original = pin(BASE / PINS['base_page'][0], PINS['base_page'][1])[0].decode()
    timing = (HERE / 'timing_R1.json').read_bytes().decode()
    data = json.loads(timing)
    require(data['case_id'] == CASE and data['numerical_exclusion_status'] == 'excluded_quality_gate' and
            data['physical_lip_synchrony_verified'] is data['trained_visual_parent_bound'] is data['controls_executed'] is False,
            'Timing evidence must preserve the original F033 exclusion and unresolved states')
    page = replace_once(original, '<title>F033 原音画与数值排除回放</title>', '<title>F033 口型、原声与数值排除回放</title>')
    page = replace_once(page, 'src="original.mp4"', f'src="../{BASE.name}/original.mp4"')
    for name in ('original.mp4', 'video_receipt_R1.json', 'audio_clock_R1.json'):
        page = replace_once(page, f'href="{name}"', f'href="../{BASE.name}/{name}"')
    panel = (HERE / 'timing_panel.html').read_bytes().decode()
    anchor = '    <p id="excluded-wave-note"'
    page = replace_once(page, anchor, f'{panel}\n{anchor}')
    script = (HERE / 'timing_panel.js').read_bytes().decode()
    require('</script' not in script.lower(), 'Unexpected script close')
    embedded = timing.replace('<', r'\u003c')
    page = replace_once(page, '</html>', f'<script id="f033-timing-data" type="application/json">{embedded}</script>\n'
                        f'<script>\n{script}\n</script>\n</html>')
    saved = base_data(original)
    require(len(saved) == 2 and saved == base_data(page), 'Frozen original replay payload changed')
    return page.encode()


def main():
    raw = build()
    path = HERE / 'index.html'
    if sys.argv[1:] == ['--check']:
        require(path.read_bytes() == raw, 'Saved browser replay differs')
    elif not sys.argv[1:]:
        with path.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(digest(raw))


if __name__ == '__main__':
    main()
