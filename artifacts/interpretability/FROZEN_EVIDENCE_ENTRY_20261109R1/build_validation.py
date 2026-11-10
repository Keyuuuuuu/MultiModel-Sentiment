"""Add exact case links to the sealed eight-case original-media preview."""

import argparse
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent
SOURCE = ARTIFACTS / 'F037_AUDIO_TAIL_FOLLOWUP_20261109R1'
MANIFEST_SHA = '7a6d872aa4e5bf383834c50abe0a6924caa3dc06185ce6e5b823a0ae135e2c9f'
PAGE_SHA = '5eefb1d5a1fd3c5495ff7c5e503c16e67444ff49dad81587c709ce48354f60ed'
MEDIA = re.compile(r'(<script id="media-data" type="application/json">)([^<]+)(</script>)')
RESULT = HERE / 'validation.html'
RECEIPT = HERE / 'validation_binding_R1.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def replace_once(page, old, new):
    if page.count(old) != 1:
        raise ValueError(f'Expected exactly one preview insertion point: {old}')
    return page.replace(old, new, 1)


def rebase_asset(asset, verified):
    target = (SOURCE / asset['path']).resolve(strict=True)
    if not target.is_relative_to(ARTIFACTS) or not target.is_file():
        raise ValueError('Validation asset must be an existing local research file')
    new_path = '../' + target.relative_to(ARTIFACTS).as_posix()
    if new_path not in verified:
        raw = target.read_bytes()
        verified[new_path] = dict(sha256=sha(raw), bytes=len(raw))
    identity = verified[new_path]
    if identity['sha256'] != asset['sha256'] or identity['bytes'] != asset.get('bytes', identity['bytes']):
        raise ValueError(f'Validation asset digest or byte count differs: {target.name}')
    return dict(asset, path=new_path)


def build():
    manifest_raw = (SOURCE / 'manifest_R1.json').read_bytes()
    raw = (SOURCE / 'index.html').read_bytes()
    assert sha(manifest_raw) == MANIFEST_SHA and sha(raw) == PAGE_SHA
    assert json.loads(manifest_raw)['files']['index.html'] == dict(sha256=PAGE_SHA, bytes=len(raw))
    page = raw.decode()
    match = MEDIA.search(page)
    assert match
    data = json.loads(match[2])
    rows = data['cases']
    ids = [row['case_id'] for row in rows]
    assert len(ids) == len(set(ids)) == 8 and data['validation_model_calls'] == 0
    assert all(row['partition'] == 'val' and row['model_status'] == 'withheld' for row in rows)
    assert all(not row['physical_lip_synchrony_verified'] and not row['trained_visual_parent_bound'] for row in rows)
    assert sum(row['clock']['verified'] for row in rows) == 7
    followup = data['f037_followup']
    default_id = 'fold0:val:Ses02F_impro07_F037:hap'
    assert followup['case_id'] == default_id and default_id in ids and followup['passed']
    verified = {}
    for row in rows:
        for kind in ('audio', 'video'):
            row[kind] = rebase_asset(row[kind], verified)
        row['sources'] = [rebase_asset(source, verified) for source in row['sources']]
    for kind in ('source', 'original_source'):
        followup[kind] = rebase_asset(followup[kind], verified)

    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = page[:match.start(2)] + encoded + page[match.end(2):]
    page = replace_once(page, '    <p id="overview" class="small"></p>', '''    <p id="overview" class="small"></p>
    <p><a id="evidence-entry-link" class="small" href="index.html">返回队列证据</a></p>
    <p id="case-link-status" class="small" role="status" hidden></p>''')
    page = replace_once(page, '  chooser.value = row.case_id;', '''  chooser.value = row.case_id;
  get('evidence-entry-link').href = `index.html?case=${encodeURIComponent(row.case_id)}`;''')
    page = replace_once(page, 'select(data.cases.find(row => row.case_id === data.f037_followup.case_id));', '''const requestedCase = new URLSearchParams(location.search).get('case');
const linkedCase = data.cases.find(row => row.case_id === requestedCase);
if (requestedCase !== null && !linkedCase) {
  get('case-link-status').textContent = '链接中的案例不在冻结验证队列。当前显示 F037。';
  get('case-link-status').hidden = false;
}
select(linkedCase ?? data.cases.find(row => row.case_id === data.f037_followup.case_id));''')
    page_raw = page.encode()
    receipt = dict(schema_version=1, source_manifest_sha256=MANIFEST_SHA, source_page_sha256=PAGE_SHA,
        page_sha256=sha(page_raw), case_ids=ids, default_case_id=default_id, linked_assets=verified,
        media_cases=8, local_clock_original_passes=7, supplemental_F037_clock_passed=True,
        validation_cases_withheld=8, model_calls=0, video_decodes_in_build=0)
    return page_raw, (json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page, receipt = build()
    for path, raw in ((RESULT, page), (RECEIPT, receipt)):
        if args.check:
            assert path.read_bytes() == raw
        else:
            path.write_bytes(raw)
    print(json.dumps(dict(path=RESULT.name, sha256=sha(page), deep_links=8)))
