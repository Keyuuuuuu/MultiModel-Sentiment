"""Place the frozen F007 audio layer anchors on the complete original sentence clock."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
import struct


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'F007_YUNET_NATIVE_DIAGNOSTIC_20261109R1'
TEMPLATE = HERE.parent / 'F021_AUDIO_LAYER_TIME_REPLAY_20261110R1' / 'build_view.py'
BASE_MANIFEST_SHA = '0b9cfc043181b592ebd34b65730f5b5e82f2b6f40cbac138971b4e840f513523'
BASE_PAGE_SHA = '1b236ec13a6788f754902ec09b8b629cd59796b48c658bb503af3e18f3e8ea7e'
TEMPLATE_SHA = '9f13c8c47cabd3b3e2c38ac72c8ae2ee2bb89004eacf414afb90fd30f1c5b15c'
MODEL_SHA = '74fd14fdeedd7b3d97d7626ab6f1073dafc24bdb15fc95481c2d3f3c74a5fd08'
CASE = 'fold0:train:Ses03F_impro02_F007:hap'
REPORT = 'layer_time_R1.json'
REPORT_SHA = 'fda37e6da14d6f1c7d4f806a963f9f9185cdeee5e6df99de2c620d0665426d2d'
WINDOW = [1.22875, 4.22875]
DURATION = 5.4575
TEMPORAL = ('backbone.feature_projection.projection', 'backbone.encoder.layers.0')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None, size=None):
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(HERE.parent),
            f'Unsafe or missing source {path}')
    raw = path.read_bytes()
    require(0 < len(raw) <= 2 * 1024 * 1024 and (size is None or len(raw) == size) and
            (pin is None or sha(raw) == pin), f'Source digest or size differs {path}')
    return raw


def script_text(page, name):
    matches = re.findall(fr'<script id="{name}" type="application/json">([^<]+)</script>', page)
    require(len(matches) == 1, f'Expected one embedded source {name}')
    return matches[0]


def replace_once(page, before, after):
    require(page.count(before) == 1, f'Expected one sealed renderer hook {before[:60]}')
    return page.replace(before, after, 1)


def bind_mapping(payload, media, raw):
    report = json.loads(raw)
    require(report['case_id'] == payload['case_id'] == CASE and
            report['sample_id'] == payload['sample_id'] == media['sample_id'] and
            report['model_payload_sha256'] == MODEL_SHA and report['sample_rate'] == payload['audio']['sample_rate'] == 16000 and
            report['clip_duration_s'] == 3 and report['clip_end_sample'] == 48000 and
            report['covered_end_sample_exclusive'] == 47760 and
            report['replay_model_window_s'] == media['model_crop_s'] == WINDOW and
            report['replay_duration_s'] == media['duration_s'] == DURATION and report['model_calls'] == 0 and
            all(report[key] is False for key in ('trained_visual_parent_bound', 'physical_lip_synchrony_verified')),
            'Layer mapping sample, A000 payload, or full playback clock differs')
    origin = payload['original_audio']['first_source_sample']
    require(origin == 19660 and payload['original_audio']['last_source_sample_exclusive'] == 67660 and
            report['utterance_crop_samples'] == [19660, 67660], 'Saved original utterance crop differs')
    tokens = report['tokens']
    require(len(tokens) == 149, 'Expected 149 saved positions')
    for index, token in enumerate(tokens):
        start, end = index * 320, index * 320 + 400
        center = (start + 199.5) / 16000
        replay_center = (origin + start + 199.5) / 16000
        f32 = struct.unpack('<f', struct.pack('<f', center))[0]
        require(token['index'] == index and [token['start_sample'], token['end_sample_exclusive']] == [start, end] and
                [token['utterance_start_sample'], token['utterance_end_sample_exclusive']] == [origin + start, origin + end] and
                token['time_s'] == center and token['saved_anchor_s'] == f32 and
                abs(token['replay_time_s'] - replay_center) < 1e-12, f'Layer input time anchor differs at {index}')
    conditions = report['conditions']
    require([row['path'] for row in conditions] == payload['path_order'], 'Saved condition order differs')
    for condition, saved in zip(conditions, payload['paths'], strict=True):
        window = condition['window']
        overlap = [token['index'] for token in tokens if window is not None and
                   token['start_sample'] < window['end_sample_exclusive'] and
                   window['start_sample'] < token['end_sample_exclusive']]
        require(overlap == condition['nominally_overlapping_token_indices'] and condition['path'] == saved['path'] and
                [module['name'] for module in condition['modules']] ==
                [module['name'] for module in saved['modules']] == [*TEMPORAL, 'classifier'],
                'Saved layer names or condition window differs')
        for module, base in zip(condition['modules'], saved['modules'], strict=True):
            temporal = base['name'] in TEMPORAL
            require(module['temporal'] is temporal and module['raw_tensor_sha256'] == base['sha256'] and
                    module['shape'] == base['shape'] and module['preview_row_index_ranges'] ==
                    (base['row_index_ranges'] if temporal else None), 'Named tensor or preview rows differ')
            if temporal:
                changed = module['changed_token_indices']
                require(base['shape'] == [1, 149, 1024] and len(module['token_rms']) == 149 and
                        all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in module['token_rms']) and
                        all(type(index) is int and 0 <= index < 149 for index in changed) and changed == sorted(set(changed)),
                        'Named tensor RMS or changed positions differ')
            else:
                require(base['shape'] == [1, 4] and not module['token_rms'], 'Classifier must remain clip level')
    keys = ('case_id', 'sample_rate', 'clip_duration_s', 'clip_end_sample', 'covered_end_sample_exclusive',
            'replay_duration_s', 'replay_model_window_s', 'tokens', 'conditions')
    return {key: report[key] for key in keys} | {'report_sha256': sha(raw)}


def build_ui():
    read(TEMPLATE, TEMPLATE_SHA)
    source = runpy.run_path(str(TEMPLATE))
    canvas, panel, script = (source[name].replace('f021-', 'f007-') for name in ('CANVAS', 'PANEL', 'SCRIPT'))
    panel = replace_once(panel, '<style>\n', '<style>\n#f007-layer-time [hidden]{display:none!important}\n')
    panel = replace_once(panel, '#f007-uncovered-tail{position:absolute;top:0;right:0;height:100%;',
                         '#f007-model-window-support{position:absolute;top:0;height:100%;background:color-mix(in srgb,var(--viz-series-2) 32%,transparent)}\n'
                         '#f007-uncovered-tail{position:absolute;top:0;height:100%;')
    panel = replace_once(panel, 'aria-label="三秒输入窗内的卷积覆盖"', 'aria-label="整句时间轴上的模型窗与卷积位置覆盖"')
    panel = replace_once(panel, '<span id="f007-token-support" hidden></span>',
                         '<span id="f007-model-window-support"></span><span id="f007-token-support" hidden></span>')
    script = replace_once(script, "const root=get('endpoint-cohort-controls')", "const root=get('f007-evidence-workbench')")
    script = replace_once(script, "const slider=get('cc-time'), audio=get('cc-player'),", "const slider=get('f007-full-time'),")
    script = replace_once(script, """  get('f007-uncovered-tail').style.width=100*(data.clip_end_sample-data.covered_end_sample_exclusive)/data.clip_end_sample+'%';""",
                          """  const [modelStart,modelEnd]=data.replay_model_window_s;
  const duration=data.replay_duration_s, coveredEnd=modelStart+data.covered_end_sample_exclusive/data.sample_rate;
  const percent=seconds=>100*seconds/duration+'%';
  const windowBox=get('f007-model-window-support'), tail=get('f007-uncovered-tail');
  windowBox.style.left=percent(modelStart);
  windowBox.style.width=percent(modelEnd-modelStart);
  tail.style.left=percent(coveredEnd);
  tail.style.width=percent(modelEnd-coveredEnd);""")
    script = replace_once(script, "option.textContent='#'+token.index+' · '+token.time_s.toFixed(6)+' s';",
                          "option.textContent='#'+token.index+' · 整句 '+token.replay_time_s.toFixed(6)+' s';")
    script = replace_once(script, """    audio.pause();
    slider.value=String(token.time_s);
    slider.dispatchEvent(new Event('input',{bubbles:true}));
    slider.dispatchEvent(new Event('change',{bubbles:true}));""",
                          """    root.dispatchEvent(new CustomEvent('fx:seek-window',{detail:token.replay_time_s}));""")
    script = replace_once(script, 'const sample=time*data.sample_rate;', 'const sample=(time-modelStart)*data.sample_rate;')
    script = replace_once(script, 'if(time<token.start_sample/data.sample_rate||time>=token.end_sample_exclusive/data.sample_rate)',
                          'if(time<modelStart+token.start_sample/data.sample_rate||time>=modelStart+token.end_sample_exclusive/data.sample_rate)')
    script = replace_once(script, 'const token=temporal ? tokenAt(time) : null;',
                          'const inside=time>=modelStart&&time<modelEnd;\n    const token=temporal&&inside ? tokenAt(time) : null;')
    script = replace_once(script, "(token ? 'temporal' : 'uncovered')", "(inside ? (token ? 'temporal' : 'uncovered') : 'outside')")
    script = replace_once(script, """      status.textContent='2.985–3.000 s 的末尾 240 个样本没有卷积位置覆盖。';
      get('cc-layer-selection').textContent='当前时刻没有具名层时间标记。';""",
                          """      status.textContent=inside ?
        '整句 4.21375–4.22875 s 对应模型输入末尾 240 个样本，没有卷积位置覆盖。' :
        '当前时刻在 A000 模型窗外。可点击热图行跳到模型窗内的真实位置。';
      get('cc-layer-selection').textContent=inside ? '当前时刻没有卷积位置覆盖。' : '模型窗外 · 仅显示已保存的三秒张量。';""")
    script = replace_once(script, """    support.style.left=100*token.start_sample/data.clip_end_sample+'%';
    support.style.width=100*(token.end_sample_exclusive-token.start_sample)/data.clip_end_sample+'%';""",
                          """    support.style.left=percent(modelStart+token.start_sample/data.sample_rate);
    support.style.width=percent((token.end_sample_exclusive-token.start_sample)/data.sample_rate);""")
    script = replace_once(script, "' · 中心 '+token.time_s.toFixed(8)+' s · 热图第 '",
                          "' · 整句中心 '+token.replay_time_s.toFixed(8)+' s · 窗内 '+token.time_s.toFixed(8)+' s · 热图第 '")
    script = replace_once(script, "'f021:layer-position'", "'f007:layer-position'")
    return canvas, panel, script


def build():
    manifest = json.loads(read(BASE / 'manifest_R1.json', BASE_MANIFEST_SHA))
    entry = manifest['files']['index.html']
    require(entry['sha256'] == BASE_PAGE_SHA, 'Previous F007 replay membership differs')
    page = read(BASE / 'index.html', BASE_PAGE_SHA, entry['bytes']).decode('utf-8')
    names = ('cc-payload', 'f007-full-evidence', 'anchor-proof-data', 'fx-verification-data', 'native-review-data', 'yunet-data')
    original = {name: script_text(page, name) for name in names}
    require(sha(original['cc-payload'].encode('utf-8')) == MODEL_SHA, 'Prior trained A000 payload differs')
    report = bind_mapping(json.loads(original['cc-payload']), json.loads(original['f007-full-evidence']),
                          read(HERE / REPORT, REPORT_SHA))
    canvas, panel, script = build_ui()
    for file in ('detector_R1.json', 'audit_R1.json', 'registration_R1.json'):
        page = replace_once(page, f'href="{file}"', f'href="../{BASE.name}/{file}"')
    old_canvas = '<canvas id="cc-layer" height="200" role="img" aria-label="所选条件保存的激活矩阵"></canvas>'
    page = replace_once(page, old_canvas, canvas)
    page = replace_once(page, '<span id="cc-layer-selection" class="text-small"></span>',
                        '<span id="cc-layer-selection" class="text-small"></span>\n        '+panel)
    page = replace_once(page, 'if(m.time&&state.inModel){', 'if(m.time&&state.inModel&&fullTime<4.21375){')
    page = replace_once(page, "else if(m.time)text('cc-layer-selection','当前时刻在模型窗外 · 仅显示三秒窗保存的矩阵。');",
                        "else if(m.time)text('cc-layer-selection',state.inModel?"
                        "'当前位于前端卷积未覆盖的末尾 15 ms。':'当前时刻在模型窗外 · 仅显示三秒窗保存的矩阵。');")
    hook = 'canvas.dataset.path=state.path;canvas.dataset.module=state.module;}'
    event = "replay.dispatchEvent(new CustomEvent('f007:layer-position',{detail:{path:state.path,module:state.module,time:fullTime}}));"
    page = replace_once(page, hook, hook[:-1]+event+'}')
    encoded = json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = replace_once(page, '</html>', '<script id="f007-layer-time-data" type="application/json">'+encoded+'</script>\n'+script+'\n</html>')
    require(all(script_text(page, name) == raw for name, raw in original.items()),
            'Derived replay changed the original media, model response, native ROI, YuNet or anchor evidence')
    return page.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    page = build()
    output = HERE / 'index.html'
    if args.check:
        require(output.read_bytes() == page, 'Derived F007 full layer time replay differs')
    else:
        with output.open('xb') as file:
            file.write(page)
    print(json.dumps(dict(index_html_sha256=sha(page), model_payload_sha256=MODEL_SHA, new_model_calls=0)))


if __name__ == '__main__':
    main()
