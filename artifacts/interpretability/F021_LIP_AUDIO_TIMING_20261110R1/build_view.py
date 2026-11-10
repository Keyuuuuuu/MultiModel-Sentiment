"""Add the registered original-media candidate comparison to the sealed F021 replay."""

import json
import re
import sys

from register_timing import HERE, PINS, CASE, WORK, digest, require


def replace(page, marker, new):
    require(page.count(marker) == 1, f'Expected one replay hook {marker!r}')
    return page.replace(marker, new, 1)


def embedded(page):
    return dict(re.findall(r'<script id="([^"]+)" type="application/json">([^<]+)</script>', page))


def build():
    path, sha = PINS['base_page']
    raw = (HERE.parent / path).read_bytes()
    require(digest(raw) == sha, 'Sealed F021 page changed')
    base = raw.decode()
    old = embedded(base)
    timing_raw = (HERE / 'timing_R1.json').read_bytes()
    timing = json.loads(timing_raw)
    model = json.loads(old['cc-payload'])
    require(timing['case_id'] == model['case_id'] == CASE and timing['work_package'] == WORK and
            model['fixed_target_class'] == timing['fixed_target_class'] == 'sad' and
            timing['physical_lip_synchrony_verified'] is timing['trained_visual_parent_bound'] is False and
            timing['model_calls'] == 0, 'Original F021 and A000 replay scope differs')
    data = json.dumps(timing, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    markup = (HERE / 'timing_panel.html').read_text(encoding='utf-8').rstrip()
    js = (HERE / 'timing_panel.js').read_text(encoding='utf-8').rstrip()
    page = replace(base, '<section id="position-head"', markup + '\n<section id="position-head"')
    page = replace(page, 'href="binding_R1.json"', 'href="../A000_POSITION_AV_REPLAY_20261110R1/binding_R1.json"')
    page = replace(page, ".href=full?'f021.html':'f007.html';", ".href='../A000_POSITION_AV_REPLAY_20261110R1/f007.html';")
    fragment = f'<script id="f021-timing-data" type="application/json">{data}</script>\n<script>\n{js}\n</script>\n'
    page = replace(page, '</html>', fragment + '</html>')
    result = embedded(page)
    require(set(result) == {*old, 'f021-timing-data'} and all(result[key] == value for key, value in old.items()),
            'Underlying replay evidence changed')
    return page.encode(), digest(timing_raw)


def main():
    raw, timing = build()
    file = HERE / 'index.html'
    if sys.argv[1:] == ['--check']:
        require(file.read_bytes() == raw, 'Generated timeline differs')
    elif not sys.argv[1:]:
        with file.open('xb') as stream:
            stream.write(raw)
    else:
        raise SystemExit('Use --check or no argument.')
    print(json.dumps(dict(index_html_sha256=digest(raw), timing_sha256=timing)))


if __name__ == '__main__':
    main()
