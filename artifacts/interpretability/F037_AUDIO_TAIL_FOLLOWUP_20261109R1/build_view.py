"""Extend the sealed validation replay with F037's separately registered clock check."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re


HERE = Path(__file__).resolve().parent
INTERP = HERE.parent
PREVIOUS = INTERP / 'FROZEN_VAL_REMAINING_MEDIA_20261109R1'
MANIFEST_SHA = 'ad22fc05546bc0d8181f883bf8e5b851332e081d9ce7df79a2e866e2e82b8b15'
INDEX_SHA = 'e31370f057eafe523d6751df31b10e02e1aef39fe4635ab52c405cd718ff90f5'
CASE = 'fold0:val:Ses02F_impro07_F037:hap'
SAMPLE = 'Ses02F_impro07_F037'
PASS = 'passed_local_source_audio_clock'
STATUSES = {PASS, 'inconclusive_or_mismatch_under_frozen_thresholds', 'source_clock_measurement_failed'}
MEDIA_DATA = re.compile(r'(<script id="media-data" type="application/json">)([^<]*)(</script>)')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, *, expected=None, size=None, limit=4 * 1024 * 1024):
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(INTERP),
            f'Missing or unsafe artifact {path}')
    before = path.stat()
    require(before.st_size <= limit and (size is None or size == before.st_size), f'Artifact size differs: {path}')
    raw = path.read_bytes()
    require(len(raw) == before.st_size and (expected is None or sha(raw) == expected), f'Artifact pin differs: {path}')
    return raw


def replace_once(text, previous, current):
    require(text.count(previous) == 1, f'Expected one replay anchor: {previous[:65]}')
    return text.replace(previous, current, 1)


def local_from_previous(name):
    require(type(name) is str and '\\' not in name and not PurePosixPath(name).is_absolute(), 'Invalid local replay link')
    resolved = (PREVIOUS / name).resolve()
    require(resolved.is_relative_to(INTERP), 'Replay link leaves the evidence area')
    return resolved


def relative(path):
    return os.path.relpath(path, HERE).replace('\\', '/')


def rebase_record(record, manifest):
    original = local_from_previous(record['path'])
    if original.is_relative_to(PREVIOUS):
        registered = manifest['files'][original.relative_to(PREVIOUS).as_posix()]
        require((record['sha256'], record['bytes']) == (registered['sha256'], registered['bytes']),
                'Playback source pin disagrees with the old manifest')
    read(original, expected=record['sha256'], size=record['bytes'])
    return dict(record, path=relative(original))


def interval(values):
    require(type(values) is list and len(values) == 2 and all(type(value) is str for value in values), 'Expected exact endpoints')
    start, end = map(Fraction, values)
    require(start < end, 'Invalid half-open window')
    return [start, end]


def render_interval(values):
    return [float(value) for value in values]


def pair_values(pairs, selected, passed):
    keys = {f'avi{a}_dialogue{b}' for a in range(2) for b in range(2)}
    keys |= {f'{stream}{index}_utterance' for stream in ('avi', 'dialogue') for index in range(2)}
    require(type(pairs) is dict and (not pairs or set(pairs) == keys), 'Incomplete or unregistered original-channel comparisons')
    if selected is not None:
        require(type(selected) is dict and set(selected) == {'avi', 'dialogue'} and
                all(type(value) is int and value in (0, 1) for value in selected.values()), 'Invalid selected audio channels')
        avi, dialog = selected['avi'], selected['dialogue']
        names = [f'avi{avi}_utterance', f'dialogue{dialog}_utterance', f'avi{avi}_dialogue{dialog}']
    else:
        names = sorted(pairs)
    require(not passed or selected is not None and all(pairs[key]['thresholds_pass'] is True for key in names),
            'Supplemental pass is not supported by all selected pairs')
    rows = []
    for name in names:
        pair = pairs[name]
        lag, corr = pair['best_lag_samples'], pair['signed_peak_correlation']
        require(type(lag) is int and type(corr) in (float, int) and math.isfinite(corr) and -1 <= corr <= 1,
                f'Malformed local clock observation {name}')
        rows.append(dict(pair=name, lag_samples=lag, correlation=corr, thresholds_pass=pair['thresholds_pass'] is True))
    return rows


def followup(row, manifest):
    result_path = HERE / 'result_R1.json'
    raw = read(result_path)
    result = json.loads(raw)
    require(result['schema_version'] == 1 and result['case_id'] == CASE and result['sample_id'] == SAMPLE and
            result['partition'] == 'val' and result['status'] in STATUSES and
            result['crop_half_open_samples'] == row['crop_samples'] and
            result['validation_inference_withheld'] is True and
            result['validation_model_calls'] == result['video_decodes'] == 0 and
            all(result[key] is False for key in ('physical_offset_applied', 'physical_lip_synchrony_verified',
                                               'trained_visual_parent_bound')), 'Supplemental result scope differs')
    reference = interval(result['reference_time_half_open'])
    original_halo = interval(result['original_halo_time_half_open'])
    shortened_halo = interval(result['halo_time_half_open'])
    require(reference == interval(row['reference']['exact']) and original_halo == [202, 205] and
            shortened_halo == [202, Fraction(409, 2)], 'Supplemental check changed the frozen reference or registered endpoint')
    original = result['original_measurement']
    old_clock = manifest['files']['audio_clock_R1.json']
    require(original['sha256'] == old_clock['sha256'] and original['local_source_audio_clock_agreement'] is False and
            original['status'] == row['audio_outcome'] == 'source_clock_measurement_failed', 'Original failure differs')
    passed = result['status'] == PASS
    require(result['local_source_audio_clock_agreement'] is passed, 'Supplemental status and agreement flag differ')
    pairs = pair_values(result['pairs'], result['selected_channels'], passed)
    return dict(case_id=CASE, status=result['status'], passed=passed,
                reference_s=render_interval(reference), original_halo_s=render_interval(original_halo),
                shortened_halo_s=render_interval(shortened_halo), pairs=pairs,
                selected_channels=result['selected_channels'], source={'path': result_path.name, 'sha256': sha(raw)},
                original_source={'path': relative(PREVIOUS / 'audio_clock_R1.json'), 'sha256': old_clock['sha256']})


PANEL = '''  <section id="followup-panel" class="evidence" hidden aria-labelledby="followup-heading">
        <h2 id="followup-heading">F037 · 补充局部音轨核验</h2>
        <p id="followup-status" role="status"></p>
        <dl class="status small">
          <dt>原取证范围</dt><dd id="followup-original"></dd>
          <dt>补充取证范围</dt><dd id="followup-halo"></dd>
          <dt>固定原声窗口</dt><dd id="followup-reference"></dd>
        </dl>
        <ul id="followup-pairs" class="small"></ul>
        <p class="small">滞后以 16 kHz 样本数表示。原冻结统计仍按原取证协议计为 7/8。</p>
        <div class="actions small"><a id="followup-result">补充结果原凭证</a><a id="followup-original-source">原取证记录</a></div>
      </section>'''


SCRIPT = '''function renderFollowup(row) {
  const summary = data.f037_followup;
  const panel = get('followup-panel');
  panel.hidden = row.case_id !== summary.case_id;
  panel.dataset.case = panel.hidden ? '' : row.case_id;
  if (panel.hidden) return;
  const format = values => `[${values.map(value => Number(value.toFixed(7))).join(', ')}) s`;
  const state = get('followup-status');
  state.dataset.status = summary.status;
  state.textContent = summary.passed ? '补充端点局部时基通过' :
    summary.status === 'source_clock_measurement_failed' ? '补充端点核验未完成' : '补充端点未通过原数值门槛';
  get('followup-original').textContent = `${format(summary.original_halo_s)} · 越过原音轨末端`;
  get('followup-halo').textContent = format(summary.shortened_halo_s);
  get('followup-reference').textContent = format(summary.reference_s);
  const list = get('followup-pairs');
  list.replaceChildren();
  for (const pair of summary.pairs) {
    const item = document.createElement('li');
    item.dataset.pair = pair.pair;
    item.dataset.lag = String(pair.lag_samples);
    item.dataset.correlation = String(pair.correlation);
    const label = pair.pair.replace('avi', 'AVI ').replace('dialogue', '对话 WAV ').replace('utterance', '原声').replace('_', ' / ');
    item.textContent = `${label} · 滞后 ${pair.lag_samples} · 相关 ${pair.correlation.toFixed(8)} · ${pair.thresholds_pass ? '通过' : '未通过'}`;
    list.append(item);
  }
  for (const [id, source] of [['followup-result', summary.source], ['followup-original-source', summary.original_source]]) {
    get(id).href = source.path;
    get(id).dataset.sha256 = source.sha256;
  }
}

'''


def build():
    manifest_raw = read(PREVIOUS / 'manifest_R1.json', expected=MANIFEST_SHA)
    manifest = json.loads(manifest_raw)
    entry = manifest['files']['index.html']
    require(entry['sha256'] == INDEX_SHA, 'Sealed index manifest pin differs')
    page = read(PREVIOUS / 'index.html', expected=INDEX_SHA, size=entry['bytes']).decode('utf-8')
    match = MEDIA_DATA.search(page)
    require(match is not None, 'Sealed media JSON absent')
    data = json.loads(match[2])
    rows = data['cases']
    require(len(rows) == 8 and all(row['model_status'] == 'withheld' and row['partition'] == 'val' for row in rows) and
            sum(row['clock']['verified'] is True for row in rows) == 7 and data['validation_model_calls'] == 0,
            'Original validation roster or local clock counts differ')
    f037 = next(row for row in rows if row['case_id'] == CASE)
    require(f037['clock']['verified'] is False and f037['clock']['source_halo_exceeds_tail'] is True,
            'Original F037 source-tail failure is not present')
    data['f037_followup'] = followup(f037, manifest)
    for row in rows:
        for kind in ('audio', 'video'):
            require(row[kind] is not None, 'Original eight-case preview is missing media')
            row[kind] = rebase_record(row[kind], manifest)
        row['sources'] = [rebase_record(source, manifest) for source in row['sources']]
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = page[:match.start(2)] + encoded + page[match.end(2):]
    page = replace_once(page, '<p id="clip-note" class="small"></p>', '<p id="clip-note" class="small"></p>\n      ' + PANEL)
    page = replace_once(page, 'function select(row) {', SCRIPT + 'function select(row) {')
    page = replace_once(page, '  get(\'case-proof\').textContent = JSON.stringify(row, null, 2);',
                        '  renderFollowup(row);\n  get(\'case-proof\').textContent = JSON.stringify(row, null, 2);')
    page = replace_once(page, 'select(data.cases[0]);', 'select(data.cases.find(row => row.case_id === data.f037_followup.case_id));')
    return page.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Rebuild the sealed page in memory')
    args = parser.parse_args()
    output = HERE / 'index.html'
    page = build()
    if args.check:
        require(output.read_bytes() == page, 'Saved supplemental page differs')
    else:
        output.write_bytes(page)
    print(json.dumps(dict(path=output.name, sha256=sha(page))))


if __name__ == '__main__':
    main()
