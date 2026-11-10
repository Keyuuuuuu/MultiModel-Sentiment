# Wrapper-height successor: event.source/case guards and root-rect measurements only.
# Layout-only successor to index1019; scientific catalogue/status helpers unchanged.
"""Freeze a lightweight32-case catalogue from a pinned descriptive snapshot.

Only metadata and previously accepted reader registrations are consumed. A
pending dispatch is never relabelled unstarted; only complete rows may attach
an externally pinned per-case view. No model, media or case array is read.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

MAX_FILE_BYTES=4*1024*1024
CLASSES=['ang','hap','neu','sad']

def _require(value,message):
    if not value:raise ValueError(message)

def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _hex(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _json(path):
    path=Path(path)
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size<=MAX_FILE_BYTES,'Bounded regular browser metadata required')
    return json.loads(path.read_text('utf-8'))

def _closed(directory,expected):
    directory=Path(directory).resolve()
    _require(_hex(expected) and _sha(directory/'manifest.json')==expected,'External summary manifest pin differs')
    files=_json(directory/'manifest.json')['files']
    actual={p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
    _require(actual==set(files)|{'manifest.json'} and 1<=len(files)<=128,'Closed finite summary inventory required')
    total=0
    for name,item in files.items():
        rel=PurePosixPath(name);path=directory/name
        _require(not rel.is_absolute() and '..' not in rel.parts and ':' not in name and '\\' not in name
            and rel.suffix in ['.json','.jsonl','.csv','.md','.txt']
            and not path.is_symlink() and path.resolve().is_relative_to(directory)
            and path.stat().st_size==item['bytes']<=MAX_FILE_BYTES and _sha(path)==item['sha256'],'Summary evidence bytes differ')
        total+=item['bytes']
    _require(total<=16*1024*1024,'Finite metadata-only browser source required')
    return directory,files

def classify_browser_state(status,execution_state):
    if status=='complete':return 'complete'
    if status.startswith('excluded_'):return 'excluded'
    if status!='not_executed':return 'failed'
    if execution_state=='dispatch_or_readback_pending_unknown':return 'pending'
    if execution_state=='pre_spawn_deferred_no_model_start':return 'deferred'
    return 'not_executed'

def _catalogue(summary,view_bindings):
    _require(summary.get('validation_execution_authorized') is False
        and summary.get('outer',{}).get('validation_execution_authorized') is False,'Browser never grants validation execution')
    raw=summary['statistics']['case_rows'];outer=summary['outer']
    _require(len(raw)==32 and len({r['case_id'] for r in raw})==32,'Original32 unique rows required')
    _require(sum(r['partition']=='train' for r in raw)==24 and sum(r['partition']=='val' for r in raw)==8,'Original24/8 split required')
    _require(summary.get('work_package')=='ENDPOINT-COHORT-BATCH-SUMMARY-001'
        and summary.get('status')=='pinned_reader_registration_snapshot_described','Accepted batch-summary schema required')
    bound={r['case_id']:r for r in outer['row_bindings']};views=view_bindings or {}
    _require(len(bound)==len(outer['row_bindings']),'Duplicate source row bindings refused')
    _require(set(views)<={r['case_id'] for r in raw},'View refers to unknown case')
    rows=[]
    for original in raw:
        row=dict(original);parts=row['case_id'].split(':')
        _require(len(parts)==4 and parts[0]=='fold0' and parts[1]==row['partition']
            and parts[3]==row['target_class'] in CLASSES,'Frozen row identity/true class differs')
        state=outer['execution_states'][row['case_id']]
        if row['status']=='complete':
            binding=bound.get(row['case_id'],{})
            _require(state in ['prior_engineering_complete','registered_complete'] and _hex(binding.get('case_manifest_sha256'))
                and _hex(binding.get('reader_verdict_sha256')),'Complete browser row requires accepted source binding')
        row.update(sample_id=parts[2],execution_state=state,browser_state=classify_browser_state(row['status'],state),view=None)
        if row['case_id'] in views:
            view=views[row['case_id']];binding=bound.get(row['case_id'],{})
            _require(row['status']=='complete' and binding.get('binding_level') in
                ['registered_strict_reader_verdict','prior_accepted_engineering_summary'],'Only accepted complete cases may attach a view')
            _require(view.get('case_manifest_sha256')==binding.get('case_manifest_sha256')
                and view.get('reader_verdict_sha256')==binding.get('reader_verdict_sha256')
                and _hex(view.get('sha256')),'View manifest/reader registration differs')
            row['view']=dict(source_path=str(view['path']),source_sha256=view['sha256'],case_manifest_sha256=view['case_manifest_sha256'],
                reader_verdict_sha256=view['reader_verdict_sha256'])
        rows.append(row)
    return rows

def _registered_snapshots(source,inventory,summary):
    outer=summary['outer'];bindings={r['case_id']:r for r in outer['row_bindings']}
    rows={r['case_id']:r for r in summary['statistics']['case_rows']}
    observed=set()
    for record in outer.get('registered_verdict_snapshots',[]):
        name=record['path'];_require(name in inventory and inventory[name]['sha256']==record['sha256'],'Copied reader snapshot pin differs')
        verdict=_json(source/name);case_id=verdict.get('case_id');binding=bindings.get(case_id,{});row=rows.get(case_id,{})
        _require(case_id not in observed and binding.get('binding_level')=='registered_strict_reader_verdict'
            and binding.get('reader_verdict_sha256')==record['sha256'] and verdict.get('status')=='passed'
            and verdict.get('endpoint_status')==row.get('status') and verdict.get('target_class')==row.get('target_class')
            and verdict.get('partition')==row.get('partition') and verdict.get('actual_trained_parent_bound') is True
            and verdict.get('frozen_cohort_source_authenticated') is True and verdict.get('process_reaped_verified') is True
            and verdict.get('manifest_sha256')==binding.get('case_manifest_sha256')
            and verdict.get('producer_source_sha256')=='173c32494a522bc071b140989ff9b11d49fca7eebcf14940e2e6b0c6bf661232'
            and verdict.get('source_sha256',{}).get('analysis/interpretability/endpoint_cohort_case_readback.py')
                =='73d63317d820b748a9118e1530b53c460bee01e5e648ed013cdc8312d236290a','Registered strict-reader snapshot differs')
        observed.add(case_id)
    _require(observed=={r['case_id'] for r in outer['row_bindings'] if r['binding_level']=='registered_strict_reader_verdict'},
        'Every generic source registration requires its copied reader verdict')

def _document(rows,summary_pin):
    payload=json.dumps(dict(rows=rows,summary_manifest_sha256=summary_pin),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>冻结队列浏览</title>
<style>:root{color-scheme:light dark;font:14px system-ui;background:light-dark(#fff,#171717);color:light-dark(#202020,#eee)}body{margin:16px}main{display:grid;gap:12px;min-width:0;max-width:100%}main>*{min-width:0}select{box-sizing:border-box;min-width:0;width:100%}header{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}h1{font-size:20px;margin:0;font-weight:500}label{display:grid;gap:6px}select{font:inherit;max-width:100%;padding:8px}p{margin:0;overflow-wrap:anywhere}iframe{display:block;width:100%;height:1050px;border:0}#empty{padding-block:20px}details{overflow-wrap:anywhere}pre{white-space:pre-wrap} @media(max-width:440px){body{margin:12px}iframe{height:1600px}}</style>
<main id="cohort-browser"><header><h1>冻结队列浏览</h1><span id="counts"></span></header><label>真实样本<select id="case-select" aria-label="选择固定样本"></select></label><p id="status" aria-live="polite"></p><p id="target"></p><p id="empty">当前样本没有已验收回放。</p><iframe id="case-frame" title="所选样本的实际层与干预" sandbox="allow-scripts" allow="autoplay" hidden></iframe><details><summary>来源与范围</summary><pre id="source"></pre></details></main>
<script id="browser-payload" type="application/json">'''+payload+'''</script><script>(()=>{const root=document.getElementById('cohort-browser'),data=JSON.parse(document.getElementById('browser-payload').textContent),select=root.querySelector('#case-select'),frame=root.querySelector('#case-frame'),empty=root.querySelector('#empty'),labels={complete:'已完整回读',excluded:'数值或选窗排除',failed:'执行或绑定失败',pending:'已派发，终态待回读；不能视为未启动',deferred:'启动前延期，未启动模型',not_executed:'尚未派发'};for(const r of data.rows){const o=document.createElement('option');o.value=r.case_id;o.textContent=r.partition+' · '+r.sample_id+' · '+r.target_class+' · '+labels[r.browser_state];select.append(o)}function show(){const r=data.rows.find(x=>x.case_id===select.value);root.querySelector('#status').textContent=labels[r.browser_state]+(r.reason?' · '+r.reason:'');root.querySelector('#target').textContent='固定真类 '+r.target_class+' · '+r.speaker+' · '+r.session;frame.hidden=!r.view;empty.hidden=!!r.view;if(r.view)frame.src=r.view.bundled_page;else frame.removeAttribute('src');root.querySelector('#source').textContent=JSON.stringify({summary_manifest_sha256:data.summary_manifest_sha256,...r,whole_research_complete:false,validation_execution_authorized:false},null,2)}window.addEventListener('message',event=>{const d=event.data;if(event.source!==frame.contentWindow||!d||d.type!=='endpoint-cohort-size-v1'||d.case_id!==select.value||!Number.isFinite(d.height)||d.height<100||d.height>20000)return;const h=Math.ceil(d.height);if(Math.abs(frame.getBoundingClientRect().height-h)>1)frame.style.height=h+'px';frame.dataset.measuredCase=d.case_id;frame.dataset.measuredHeight=String(h)});select.addEventListener('change',show);root.querySelector('#counts').textContent='train '+data.rows.filter(r=>r.partition==='train'&&r.status==='complete').length+'/24 · val '+data.rows.filter(r=>r.partition==='val'&&r.status==='complete').length+'/8';show()})();</script></html>'''

STANDALONE_STYLE='''<style>:root{color-scheme:light dark;--font-size-base:14px;--foreground:light-dark(#202020,#eee);--background:light-dark(#fff,#171717);--muted:light-dark(#eee,#333);--muted-foreground:light-dark(#555,#bbb);--border:light-dark(#ccc,#555);--viz-series-1:light-dark(#215fa8,#8cbfff);--viz-series-2:light-dark(#a54c28,#ffbd94);--primary:light-dark(#222,#ddd);--primary-foreground:light-dark(#fff,#111)}body{font:14px system-ui;margin:8px;color:var(--foreground)}button,select,input{font:inherit}button,select{padding:7px}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:5px}.text-end{text-align:right}.tabular-nums{font-variant-numeric:tabular-nums}.text-small{font-size:12px}.btn[aria-pressed=true]{background:var(--primary);color:var(--primary-foreground)}</style>'''

RESIZE_APPENDIX="<script>(()=>{const root=document.getElementById('endpoint-cohort-controls'),payload=document.getElementById('cc-payload');if(!root||!payload)return;const caseId=JSON.parse(payload.textContent).case_id;let pending=false,last=0;function send(){pending=false;const style=getComputedStyle(document.body),number=v=>Number.parseFloat(v)||0;const height=Math.ceil(root.getBoundingClientRect().height+number(style.marginTop)+number(style.marginBottom)+number(style.paddingTop)+number(style.paddingBottom));if(height>=100&&height<=20000&&Math.abs(height-last)>1){last=height;parent.postMessage({type:'endpoint-cohort-size-v1',case_id:caseId,height},'*')}}function schedule(){if(!pending){pending=true;requestAnimationFrame(send)}}new ResizeObserver(schedule).observe(root);addEventListener('load',schedule);schedule()})();</script>"

def freeze_endpoint_cohort_browser_index(summary_directory,output_directory,*,expected_summary_manifest_sha256,view_bindings=None):
    source,inventory=_closed(summary_directory,expected_summary_manifest_sha256)
    summary=_json(source/'summary.json');_registered_snapshots(source,inventory,summary);rows=_catalogue(summary,view_bindings)
    output=Path(output_directory).resolve()
    _require(not output.exists() and not output.is_relative_to(source),'New disjoint browser directory required')
    # Validate all page inputs before creating output. They are display exports,
    # not a second provenance grant or a second array reader.
    pages=[]
    for i,row in enumerate(rows):
        if row['view'] is None:continue
        p=Path(row['view']['source_path']);content=p.read_bytes()
        _require(p.is_file() and not p.is_symlink() and len(content)<1000000 and _sha(p)==row['view']['source_sha256'],
            'Externally pinned bounded per-case view differs')
        _require(b'endpoint-cohort-controls' in content and b'<html' not in content.lower(),'Expected controls fragment required')
        matches=re.findall(r'<script id="cc-payload" type="application/json">(.*?)</script>',content.decode('utf-8'),re.S)
        _require(len(matches)==1,'One pinned controls display payload required')
        payload=json.loads(matches[0])
        _require(payload.get('case_id')==row['case_id'] and payload.get('sample_id')==row['sample_id']
            and payload.get('partition')==row['partition'] and payload.get('fixed_target_class')==row['target_class']
            and payload.get('phase_b_manifest_sha256')==row['view']['case_manifest_sha256']
            and payload.get('actual_trained_parent_bound') is True and payload.get('controls_executed') is True
            and payload.get('local_quality_assessed') is True and payload.get('paired_AV') is False,
            'View payload differs from its registered case/true target/scope')
        name=f'pages/case-{i+1:02d}.html';row['view']['bundled_page']=name
        pages.append((name,b'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'+STANDALONE_STYLE.encode()+content+RESIZE_APPENDIX.encode()+b'</html>'))
    output.mkdir(parents=True)
    for name,content in pages:
        target=output/name;target.parent.mkdir(exist_ok=True);target.write_bytes(content)
    (output/'index.html').write_text(_document(rows,expected_summary_manifest_sha256),encoding='utf-8')
    catalogue=dict(schema_version=1,rows=rows,summary_manifest_sha256=expected_summary_manifest_sha256,
        source_rows=32,media_array_or_model_reads=0,validation_execution_authorized=False,
        pending_does_not_claim_no_forward=True,source_authentication='consumed_pinned_summary_registrations_not_recomputed',whole_research_complete=False)
    (output/'catalogue.json').write_text(json.dumps(catalogue,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    evidence=output/'summary_evidence';evidence.mkdir()
    for name in list(inventory)+['manifest.json']:
        target=evidence/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((source/name).read_bytes())
    _require(_sha(source/'manifest.json')==expected_summary_manifest_sha256,'Summary changed during browser freeze')
    files={p.relative_to(output).as_posix():dict(bytes=p.stat().st_size,sha256=_sha(p)) for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'manifest.json').write_text(json.dumps(dict(schema_version=1,files=files),indent=2)+'\n',encoding='utf-8')
    return dict(directory=str(output),index=str(output/'index.html'),manifest_sha256=_sha(output/'manifest.json'),rows=32,
        complete_views=len(pages),model_calls=0,case_array_reads=0)
