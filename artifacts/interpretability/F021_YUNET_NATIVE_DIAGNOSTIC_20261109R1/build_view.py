"""Add F021's frozen YuNet observations to its sealed native evidence replay."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'F021_NATIVE_FACE_READBACK_20261109R1'
F007 = HERE.parent / 'F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
BASE_MANIFEST_SHA = 'ae4c764a089eb50788bacd8b2a95438c91ad6d29a18df6d93bccc2756d8fc641'
F007_MANIFEST_SHA = '0b9cfc043181b592ebd34b65730f5b5e82f2b6f40cbac138971b4e840f513523'
MODEL_SHA = '6e0b5e8a8d3b05cb5c7fc657a61c8e158b09fd0c3cd8e57d67b79c0881615b9d'
CASE = 'fold0:train:Ses03F_impro02_F021:sad'
PANE = [0, 120, 360, 360]
STATUSES = ('qualified_overlap', 'no_detection', 'low_overlap', 'multiple_detections', 'detector_error')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, size=None):
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(HERE.parent),
            f'Unsafe or missing input {path}')
    raw = path.read_bytes()
    require(0 < len(raw) <= 2 * 1024 * 1024 and (size is None or len(raw) == size) and
            (pin is None or sha(raw) == pin), f'Input size or SHA differs {path}')
    return raw


def member(folder, manifest, name):
    pin = manifest['files'][name]
    return read(folder / name, pin['sha256'], pin['bytes'])


def script_text(page, name):
    matches = re.findall(fr'<script id="{name}" type="application/json">([^<]+)</script>', page)
    require(len(matches) == 1, f'Expected one embedded script {name}')
    return matches[0]


def replace_once(page, old, new):
    require(page.count(old) == 1, f'Expected one renderer insertion {old[:50]}')
    return page.replace(old, new, 1)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')


def bound_rows(review, registration, detector, audit):
    native, plan, raw_rows, audited = (item['rows'] for item in (review, registration, detector, audit))
    require(len(native) == len(plan) == len(raw_rows) == len(audited) == 16, 'Expected sixteen diagnostic frame joins')
    statuses = {key: 0 for key in STATUSES}
    records = []
    for frame, locked, raw, result in zip(native, plan, raw_rows, audited, strict=True):
        ordinal, tick = frame['display_ordinal'], frame['preview_pts_ticks']
        require(all(row['display_ordinal'] == ordinal and row['preview_pts_ticks'] == tick for row in (locked, raw, result)) and
                frame['image']['sha256'] == raw['source_image_sha256'] and frame['native_bgr_sha256'] == raw['native_bgr_sha256'] and
                frame['consensus_box_xyxy'] == result['manual_box_xyxy'] and raw['pane_xyxy'] == PANE and
                raw['selected_box_xyxy_native'] == result['selected_box_xyxy_native'] and
                raw['detection_count'] == result['detection_count'] == len(raw['detections']),
                f'Frame evidence differs for {ordinal}')
        require(result['classification'] in statuses, f'Unknown diagnostic class at {ordinal}')
        statuses[result['classification']] += 1
        for candidate in raw['detections']:
            box, values = candidate['box_xyxy_native'], candidate['raw_f32']
            require((box is None or (len(box) == 4 and all(math.isfinite(value) for value in box))) and
                    len(values) == 15 and all(math.isfinite(value) for value in values) and
                    math.isfinite(candidate['score']), f'Nonfinite or malformed raw candidate at {ordinal}')
        filename = f"native/native_display_{ordinal:06d}.png"
        image = frame['image']
        require(image['path'] == filename, f'Native image locator differs at {ordinal}')
        read(BASE / filename, image['sha256'], image['bytes'])
        image['path'] = '../' + BASE.name + '/' + filename
        records.append(dict(display_ordinal=ordinal, classification=result['classification'], iou=result['iou'],
                            iou_exact=result['iou_exact'], selected_index=raw['selected_index'], detections=raw['detections']))
    require(statuses == audit['summary']['counts'], 'F021 independent diagnostic counts differ')
    return records, statuses


def comparison_evidence(f021_audit, f007_audit, raw):
    comparison = json.loads(raw)
    cohorts = comparison['cohorts']
    require(comparison['schema_version'] == 1 and len(cohorts) == 2 and
            {cohort['sample'] for cohort in cohorts} == {'F007', 'F021'}, 'Comparison cohort identity differs')
    mapping = dict(zip(('qualified', 'missed', 'low_overlap', 'multiple', 'detector_error'), STATUSES, strict=True))
    for cohort in cohorts:
        audit = f021_audit if cohort['sample'] == 'F021' else f007_audit
        counts = audit['summary']['counts']
        require(cohort['case_id'] == audit['case_id'] and cohort['frames'] == audit['summary']['registered_frames'] and
                all(cohort[key] == counts[status] for key, status in mapping.items()),
                f"Cross-window count differs for {cohort['sample']}")
    return cohorts


PANEL = '''<h3 id="f021-face-title">原片脸部与 YuNet 几何诊断</h3>
  <style>
  #f021-yunet-overlay{position:absolute;inset:0;width:100%;height:100%;overflow:hidden;pointer-events:none}
  #f021-yunet-overlay rect{fill:none;stroke:var(--viz-series-2,#a74832);stroke-width:2;stroke-dasharray:4 3;vector-effect:non-scaling-stroke}
  #f021-yunet-overlay rect[data-qualified="true"]{stroke-width:3;stroke-dasharray:none}
  #f021-yunet-candidates{margin:2px 0;padding-left:1.2em;overflow-wrap:anywhere}
  #f021-yunet-comparison{display:flex;flex-wrap:wrap;gap:2px 14px;margin:2px 0;padding-left:1.2em}
  </style>
  <p id="f021-yunet-summary" class="text-small"></p>
  <p class="text-small">蓝框为两次独立助手读图的一致脸区。橙框为检测器候选，实线标记唯一候选达到 IoU 0.50。几何对照只覆盖固定左侧窗的登记帧。</p>
  <p class="text-small"><a id="f021-yunet-detector" href="detector_R1.json">检测器原始输出</a> ·
    <a id="f021-yunet-audit" href="audit_R1.json">独立几何回读</a> ·
    <a id="f021-yunet-registration" href="registration_R1.json">检测登记</a></p>
  <details id="f021-yunet-cross-case" open>
    <summary class="text-small">F007 与 F021 登记帧对照</summary>
    <ul id="f021-yunet-comparison" class="text-small"></ul>
    <p class="text-small">两个窗口来自同一说话人、同一对话。这里列出各窗口的登记帧结果。</p>
    <p class="text-small"><a id="f021-yunet-f007" href="../F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1/index.html">打开 F007 回放</a> ·
      <a id="f021-yunet-comparison-source" href="comparison_R1.json">跨窗对照凭证</a></p>
  </details>'''


HOOK = '''  const diagnostic=JSON.parse(get('f021-yunet-data').textContent);
  const diagnosticRows=new Map(diagnostic.rows.map(row=>[row.display_ordinal,row]));
  const overlay=get('f021-yunet-overlay'), candidates=get('f021-yunet-candidates');
  const assignment=get('f021-yunet-assignment'), counts=diagnostic.counts;
  const label={qualified_overlap:'唯一候选通过几何对照',no_detection:'该帧未检出候选',
    low_overlap:'唯一候选低于重叠门槛',multiple_detections:'多候选，目标匹配未确认',detector_error:'该帧检测失败'};
  get('f021-yunet-summary').textContent='登记 '+diagnostic.rows.length+' 帧 · '+diagnostic.raw_candidate_count+' 个候选 · 几何达标 '+
    counts.qualified_overlap+' 帧 · 未检出 '+counts.no_detection+' 帧 · 低重叠 '+counts.low_overlap+' 帧 · 多候选 '+
    counts.multiple_detections+' 帧 · 检测失败 '+counts.detector_error+' 帧';
  for(const [id,sha] of Object.entries(diagnostic.source_pins)) get(id).dataset.sha256=sha;
  for(const cohort of diagnostic.cohorts) {
    const row=document.createElement('li');
    row.dataset.sample=cohort.sample;
    row.dataset.qualified=String(cohort.qualified);
    row.dataset.missed=String(cohort.missed);
    row.textContent=cohort.sample+' · 几何达标 '+cohort.qualified+'/'+cohort.frames+' · 未检出 '+cohort.missed+'/'+cohort.frames;
    get('f021-yunet-comparison').append(row);
  }
  let painted=null;
  function showDiagnostic(frame) {
    const row=frame ? diagnosticRows.get(frame.display_ordinal) : null;
    if(painted===row) return;
    painted=row;
    overlay.replaceChildren();
    candidates.replaceChildren();
    assignment.dataset.classification=row?.classification || '';
    assignment.textContent=row ? label[row.classification]+' · '+row.detections.length+' 个候选'+
      (row.iou===null ? '' : ' · IoU '+row.iou.toFixed(4)) : '';
    if(!row) return;
    row.detections.forEach((candidate,index)=>{
      const xyxy=candidate.box_xyxy_native;
      const qualified=row.classification==='qualified_overlap'&&row.selected_index===index;
      const item=document.createElement('li');
      item.dataset.detection=String(index);
      item.dataset.nativeXyxy=xyxy?.join() || '';
      item.dataset.score=String(candidate.score);
      item.dataset.qualified=String(qualified);
      item.textContent='候选 '+(index+1)+' · 分数 '+candidate.score.toFixed(6)+' · 原始窗坐标 '+
        candidate.raw_f32.slice(0,4).map(value=>value.toFixed(2)).join(', ');
      candidates.append(item);
      if(!xyxy) return;
      const [x0,y0,x1,y1]=xyxy;
      if(x1<=x0||y1<=y0) return;
      const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');
      for(const [key,value] of Object.entries({x:x0,y:y0,width:x1-x0,height:y1-y0})) rect.setAttribute(key,String(value));
      rect.dataset.detection=String(index);
      rect.dataset.qualified=String(qualified);
      overlay.append(rect);
    });
  }
'''


def build():
    base_manifest = json.loads(read(BASE / 'manifest_R1.json', BASE_MANIFEST_SHA))
    f007_manifest = json.loads(read(F007 / 'manifest_R1.json', F007_MANIFEST_SHA))
    source_page = member(BASE, base_manifest, 'index.html')
    f007_page = member(F007, f007_manifest, 'index.html')
    f007_audit = json.loads(member(F007, f007_manifest, 'audit_R1.json'))
    page = source_page.decode('utf-8')
    model, media = (script_text(page, name) for name in ('cc-payload', 'f021-media-data'))
    require(sha(model.encode('utf-8')) == MODEL_SHA, 'Saved trained audio response differs')
    review_text = script_text(page, 'f021-face-data')
    review = json.loads(review_text)
    reg_raw, detector_raw, audit_raw, compare_raw = (read(HERE / name) for name in
        ('registration_R1.json', 'detector_R1.json', 'audit_R1.json', 'comparison_R1.json'))
    registration, detector, audit = map(json.loads, (reg_raw, detector_raw, audit_raw))
    require(all(item['case_id'] == CASE for item in (review, registration, detector, audit)) and
            registration['pane_xyxy'] == PANE and registration['native_dimensions'] == review['dimensions'] == [720, 480] and
            detector['registration_sha256'] == audit['registration_sha256'] == sha(reg_raw) and
            audit['detector_sha256'] == sha(detector_raw), 'Fixed F021 detector registration or readback differs')
    records, counts = bound_rows(review, registration, detector, audit)
    cohorts = comparison_evidence(audit, f007_audit, compare_raw)
    data = dict(case_id=CASE, rows=records, counts=counts, cohorts=cohorts,
                raw_candidate_count=sum(len(row['detections']) for row in records),
                source_pins={'f021-yunet-registration': sha(reg_raw), 'f021-yunet-detector': sha(detector_raw),
                             'f021-yunet-audit': sha(audit_raw), 'f021-yunet-comparison-source': sha(compare_raw),
                             'f021-yunet-f007': sha(f007_page)})
    page = replace_once(page, review_text, compact(review))
    for file in ('face_review_R1.json', 'review_protocol_R1.json', 'native/native_receipt_R1.json',
                 'native/native_registration_R1.json'):
        page = replace_once(page, f'href="{file}"', f'href="../{BASE.name}/{file}"')
    page = replace_once(page, '<h3 id="f021-face-title">原片脸部可见性</h3>', PANEL)
    page = replace_once(page, '      <span id="f021-face-box" hidden></span>',
                        '      <svg id="f021-yunet-overlay" viewBox="0 0 720 480" preserveAspectRatio="none" aria-hidden="true"></svg>\n'
                        '      <span id="f021-face-box" hidden></span>')
    page = replace_once(page, '      <p id="f021-face-mouth" class="text-small"></p>',
                        '      <p id="f021-face-mouth" class="text-small"></p>\n'
                        '      <p id="f021-yunet-assignment" class="text-small" data-classification="" role="status"></p>\n'
                        '      <ul id="f021-yunet-candidates" class="text-small" aria-label="当前原片帧的全部检测候选"></ul>')
    page = replace_once(page, '<script id="f021-face-data"', '<script id="f021-yunet-data" type="application/json">'+
                        compact(data)+'</script>\n<script id="f021-face-data"')
    page = replace_once(page, '  const supported=typeof video.requestVideoFrameCallback',
                        HOOK+'  const supported=typeof video.requestVideoFrameCallback')
    page = replace_once(page, "    imageFailed=false;\n    if(!row) return;",
                        "    imageFailed=false;\n    showDiagnostic(null);\n    if(!row) return;")
    page = replace_once(page, "    if(imageFailed) {\n      current.hidden=true;",
                        "    if(imageFailed) {\n      showDiagnostic(null);\n      current.hidden=true;")
    page = replace_once(page, "    current.hidden=!loaded;\n    box.hidden=",
                        "    showDiagnostic(loaded ? row : null);\n    current.hidden=!loaded;\n    box.hidden=")
    require(script_text(page, 'cc-payload') == model and script_text(page, 'f021-media-data') == media,
            'Derived replay changed saved A000 or original media identity')
    return page.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Derived F021 diagnostic replay differs')
    else:
        with output.open('xb') as file:
            file.write(page)
    print(json.dumps(dict(index_html_sha256=sha(page), model_payload_sha256=MODEL_SHA, model_calls=0)))


if __name__ == '__main__':
    main()
