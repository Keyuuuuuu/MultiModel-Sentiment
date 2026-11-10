from pathlib import Path
import sys,copy
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import iemocap_preview_geometry as g
import iemocap_preview_head_envelope as m


def case():
    ids=dict(dataset='IEMOCAP',dialog_id='Ses04F_impro01',speaker='Ses04F',camera='left',source_AVI_sha256='a'*64,clock_file_sha256='b'*64,camera_binding_sha256='c'*64,source_split_sha256='d'*64,preview_spatial_index_sha256='e'*64)
    source=dict(member='IEMOCAP_full_release/Session4/dialog/avi/DivX/Ses04F_impro01.avi',bytes=100,sha256='a'*64,geometry={'width':720,'height':480});anchors=[]
    for n in (50,1250,2500,3750,4950):
        row=dict(path=f'Ses04F_impro01/frame_{n:08}.jpg',bytes=10,sha256='f'*64,zip_file='private_previews_session4.zip',contains_raw_media=True);r=g.build_reference(source,row,camera='left',inventory_sha256='1'*64,camera_binding_sha256='c'*64)
        anchors.append(dict(identity=ids.copy(),reference=r,reference_sha256=g.canonical_sha256(r),camera_tile_RGB_sha256='2'*64,development_partition='fold0_train',manual_target_head_context_reviewed=True,manual_other_visible_heads_reviewed=True,source_target_head_clipped_by_camera=False,manual_preview_tile_head_xyxy=[154,30,212,100],manual_non_target_head_boxes_xyxy=[],coded_ordinal=None,source_AVI_time=None))
    return ids,anchors


def build():
    ids,a=case();return ids,a,m.build_preview_envelope(a,identity=ids,expected_manual_bundle_sha256=g.canonical_sha256(a))


def test_preview_head_envelope_uses_separate_format_and_native_pixels():
    ids,a,p=build();assert len(p['preview_anchor_refs'])==5 and all(x['coded_ordinal'] is None and x['source_AVI_time'] is None for x in p['preview_anchor_refs'])
    rgb=np.arange(240*360*3,dtype=np.uint8).reshape(240,360,3);src=dict(identity=ids,ordinal=100,source_AVI_time='10000/2997',source_camera_RGB_sha256=g.sha256(rgb.tobytes()));crop,r=m.crop_original_candidate(rgb,source=src,plan=p,expected_plan_sha256=g.canonical_sha256(p));x1,y1,x2,y2=p['candidate_native_envelope_xyxy'];assert np.array_equal(crop,rgb[y1:y2,x1:x2]) and not r['training_ready'] and not r['preview_frame_correspondence_claimed'] and not r['this_original_frame_head_extent_manually_verified']


@pytest.mark.parametrize('kind',['operator_overlaps','operator_outside'])
def test_manual_operator_context_is_kept_and_overlap_rejected(kind):
    ids,a=case();a[0]['manual_non_target_head_boxes_xyxy']=[[170,40,200,80]] if kind=='operator_overlaps' else [[10,10,50,50]]
    if kind=='operator_overlaps':
        with pytest.raises(m.PreviewEnvelopeError) as e:m.build_preview_envelope(a,identity=ids,expected_manual_bundle_sha256=g.canonical_sha256(a))
        assert e.value.reason=='other_visible_head_intersects_fixed_envelope' and e.value.details['collisions'][0]['producer_decode_count']==50
    else:assert m.build_preview_envelope(a,identity=ids,expected_manual_bundle_sha256=g.canonical_sha256(a))['source_preview_geometry_reviewed']


@pytest.mark.parametrize('change',['speaker','camera','split','unreviewed_target','unreviewed_other','source_clipped','test_partition','coded_ordinal','coded_time','repeated_preview','preview_pixels','manual_bundle','negative_box','too_wide','edge_margin'])
def test_scope_geometry_manual_evidence_and_time_guards(change):
    ids,a=case();expected=None
    if change=='speaker':a[0]['identity']['speaker']='Ses04M'
    elif change=='camera':a[0]['reference']['camera']='right'
    elif change=='split':a[0]['identity']['source_split_sha256']='f'*64
    elif change=='unreviewed_target':a[0]['manual_target_head_context_reviewed']=False
    elif change=='unreviewed_other':a[0]['manual_other_visible_heads_reviewed']=False
    elif change=='source_clipped':a[0]['source_target_head_clipped_by_camera']=True
    elif change=='test_partition':a[0]['development_partition']='fold0_test'
    elif change=='coded_ordinal':a[0]['coded_ordinal']=50
    elif change=='coded_time':a[0]['source_AVI_time']='5000/2997'
    elif change=='repeated_preview':a[1]=copy.deepcopy(a[0])
    elif change=='preview_pixels':a[0]['camera_tile_RGB_sha256']='bad'
    elif change=='manual_bundle':expected=g.canonical_sha256(a);a[0]['manual_preview_tile_head_xyxy'][0]+=1
    elif change=='negative_box':a[0]['manual_preview_tile_head_xyxy'][0]=-1
    elif change=='too_wide':a[0]['manual_preview_tile_head_xyxy']=[10,30,50,90];a[-1]['manual_preview_tile_head_xyxy']=[270,30,310,90]
    elif change=='edge_margin':a[0]['manual_preview_tile_head_xyxy']=[0,30,50,90]
    with pytest.raises((m.PreviewEnvelopeError,g.PreviewGeometryError)):m.build_preview_envelope(a,identity=ids,expected_manual_bundle_sha256=expected or g.canonical_sha256(a))


@pytest.mark.parametrize('change',['plan','pixels','source','ordinal','time'])
def test_original_candidate_stays_bound_to_external_plan_and_actual_source(change):
    ids,a,p=build();h=g.canonical_sha256(p);rgb=np.zeros((240,360,3),np.uint8);src=dict(identity=ids,ordinal=100,source_AVI_time='10000/2997',source_camera_RGB_sha256=g.sha256(rgb.tobytes()))
    if change=='plan':p['candidate_native_envelope_xyxy'][0]+=1
    elif change=='pixels':rgb[10,10,0]^=1
    elif change=='source':src['identity']=dict(ids,clock_file_sha256='f'*64)
    elif change=='ordinal':src['ordinal']=True
    elif change=='time':src['source_AVI_time']='-1'
    with pytest.raises(m.PreviewEnvelopeError):m.crop_original_candidate(rgb,source=src,plan=p,expected_plan_sha256=h)