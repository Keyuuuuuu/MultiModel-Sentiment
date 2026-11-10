"""Independent endpoint template contracts; no actual model, media or data export."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

TEMPLATE=Path(__file__).resolve().parents[1]/'analysis/interpretability/endpoint_control_viewer.html'
NODE=shutil.which('node')


class Elements(HTMLParser):
    def __init__(self):super().__init__();self.ids=[]
    def handle_starttag(self,tag,attrs):
        self.ids.extend(value for key,value in attrs if key=='id')


def script():
    text=TEMPLATE.read_text('utf-8');blocks=re.findall(r'<script>(.*?)</script>',text,re.S)
    assert len(blocks)==1
    return blocks[0]


def function(name):return next(line.strip() for line in script().splitlines() if line.lstrip().startswith('function '+name+'('))


def run_node(source,tmp_path):
    if NODE is None:
        pytest.skip('Node.js is required for the browser script checks')
    path=tmp_path/'CONTRACT_TEST_ONLY.js';path.write_text(source,'utf-8')
    result=subprocess.run([NODE,str(path)],capture_output=True,text=True,timeout=5)
    assert result.returncode==0,result.stderr
    return json.loads(result.stdout)


def test_template_has_one_marker_unique_dom_and_no_network_or_html_injection_code():
    text=TEMPLATE.read_text('utf-8');dom=Elements();dom.feed(text)
    assert text.count('__ENDPOINT_CONTROLS_PAYLOAD__')==1
    assert len(dom.ids)==len(set(dom.ids))
    assert {'ecr-player','ecr-time','ecr-modules','ecr-layer','ecr-audio-sources','ecr-sensitivity','ecr-drop-rows'}<=set(dom.ids)
    assert not re.search(r'<(?:script|iframe)[^>]+src=',text,re.I)
    assert not any(token in script() for token in ['fetch(','XMLHttpRequest','WebSocket','eval(','innerHTML'])
    assert "['original','identity','target_zero','low_zero','random_zero']" in text


@pytest.mark.skipif(NODE is None, reason='Node.js is required for the browser script checks')
def test_entire_template_javascript_parses_without_instantiating_data(tmp_path):
    path=tmp_path/'template_without_media.js';path.write_text(script(),'utf-8')
    result=subprocess.run([NODE,'--check',str(path)],capture_output=True,text=True,timeout=5)
    assert result.returncode==0,result.stderr


def test_current_endpoint_layers_are_selected_and_missing_layers_never_backfill_reference(tmp_path):
    source=function('layerFor')+'''
const first={condition:'original',sequence:{values:[[1],[2]],rms:[1,2],times_s:[.1,.2]},modules:[{name:'layer0',rows:[[3]],shape:[1,1],sha256:'a'}]};
const changed={condition:'target_zero',sequence:{values:[[7],[8]],rms:[7,8],times_s:[.1,.2]},modules:[{name:'layer0',rows:[[9]],shape:[1,1],sha256:'b'}]};
console.log(JSON.stringify({reference:layerFor(first,'sequence').rows,changed:layerFor(changed,'sequence').rows,module:layerFor(changed,'layer0'),missing:layerFor(changed,'reference_only_layer')}));
'''
    values=run_node(source,tmp_path)
    assert values['reference']==[[1],[2]] and values['changed']==[[7],[8]]
    assert values['module']['rows']==[[9]] and values['module']['sha256']=='b'
    assert values['missing']['available'] is False and values['missing']['rows']==[]


def test_original_audio_is_static_and_model_input_audio_routes_to_current_condition(tmp_path):
    source=function('playbackURI')+'''
const ref={audio_data_uri:'data:audio/wav;base64,REFERENCE_INPUT'},changed={audio_data_uri:'data:audio/wav;base64,CHANGED_INPUT'},original={audio_data_uri:'data:audio/wav;base64,UNCHANGED_ORIGINAL'};
let blocked=false;try{playbackURI({audio_data_uri:'https://example.invalid/private.wav'},'model_input',original);}catch(e){blocked=true;}
console.log(JSON.stringify({originalA:playbackURI(ref,'original_recording',original),originalB:playbackURI(changed,'original_recording',original),inputA:playbackURI(ref,'model_input',original),inputB:playbackURI(changed,'model_input',original),blocked}));
'''
    values=run_node(source,tmp_path)
    assert values['originalA']==values['originalB']=='data:audio/wav;base64,UNCHANGED_ORIGINAL'
    assert values['inputA']!=values['inputB'] and values['blocked']


def test_scientific_scope_is_local_candidate_and_audio_matching_is_only_duration():
    text=TEMPLATE.read_text('utf-8')
    assert "sensitivity?.scope==='original_reference_only'&&sensitivity.local_numerical_check_passed===true" in text
    assert '候选局部敏感度' in text and '时段排序仅候选，删改效应见实际比较' in text
    assert '不是贡献比例、积分归因或忠实性证明' in text
    assert '最低分窗是最低有符号分，可为最负分' in text and '不声称能量或内容匹配' in text
    assert "&&data.ui_contract_fixture_only!==true" in text
    assert '原始录音 · 始终为原始参考' in text and '没有给当前修改输入重新计算梯度' in text


def test_source_shape_and_raw_hash_are_distinct_from_reduced_preview_dimensions(tmp_path):
    source=function('layerFor')+'''
const condition={sequence:{values:[[1,2],[3,4]],original_shape:[1,92,1024],sha256:'raw_sequence_sha',row_index_ranges:[[0,46],[46,92]],column_index_ranges:[[0,512],[512,1024]]},modules:[{name:'layer0',shape:[1,92,1024],rows:[[5,6]],sha256:'raw_module_sha',row_index_ranges:[[0,92]],column_index_ranges:[[0,512],[512,1024]]}]};
console.log(JSON.stringify({sequence:layerFor(condition,'sequence'),module:layerFor(condition,'layer0')}));
'''
    values=run_node(source,tmp_path)
    sequence,module=values['sequence'],values['module']
    assert sequence['source_shape']==module['source_shape']==[1,92,1024]
    assert sequence['preview_shape']==[2,2] and module['preview_shape']==[1,2]
    assert sequence['sha256']=='raw_sequence_sha' and module['sha256']=='raw_module_sha'
    assert sequence['row_index_ranges']==[[0,46],[46,92]]
    assert sequence['column_index_ranges']==module['column_index_ranges']==[[0,512],[512,1024]]
    assert module['row_index_ranges']==[[0,92]]
    detail=function('layer')
    assert "'显示维度 '+(m.preview_shape||m.shape).join(' × ')" in detail
    assert 'source_shape:m.source_shape,preview_shape:m.preview_shape' in detail
    assert 'row_index_ranges:m.row_index_ranges,column_index_ranges:m.column_index_ranges' in detail
    assert "type:m.type||'saved output sequence',shape:m.shape" not in detail
