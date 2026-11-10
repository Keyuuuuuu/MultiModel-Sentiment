import copy
import io
import sys
import zipfile
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import iemocap_preview_geometry as m


def case(camera='left', geometry=(640,427), fmt='JPEG'):
    rgb = np.zeros((geometry[1],geometry[0],3),np.uint8)
    rgb[:,:,0] = np.arange(geometry[0], dtype=np.uint16).astype(np.uint8)
    rgb[:,:,1] = np.arange(geometry[1], dtype=np.uint16).astype(np.uint8)[:,None]
    data=io.BytesIO();Image.fromarray(rgb).save(data,format=fmt,quality=80);data=data.getvalue()
    source=dict(member='IEMOCAP_full_release/Session4/dialog/avi/DivX/Ses04F_impro01.avi',bytes=100,sha256='a'*64,geometry={'width':720,'height':480})
    row=dict(path='Ses04F_impro01/frame_00001274.jpg',bytes=len(data),sha256=m.sha256(data),zip_file='private_previews_session4.zip',contains_raw_media=True)
    ref=m.build_reference(source,row,camera=camera,inventory_sha256='b'*64,camera_binding_sha256='c'*64)
    return source,row,ref,data


@pytest.mark.parametrize('camera,x',[('left',0),('right',320)])
def test_anisotropic_preview_geometry_and_exact_crop(camera,x):
    _,_,r,data=case(camera);h=m.canonical_sha256(r);rgb=m.decode_preview_bytes(data,reference=r,expected_reference_sha256=h)
    tile,receipt=m.camera_tile(rgb,reference=r,expected_reference_sha256=h,expected_preview_RGB_sha256=m.sha256(rgb.tobytes()))
    assert r['preview_edge_scales']=={'x':'8/9','y':'427/480'}
    assert r['integer_preview_tile_xyxy']==[x,106,x+320,321]
    assert np.array_equal(tile,rgb[106:321,x:x+320]) and tile.shape==(215,320,3)
    assert receipt['coded_ordinal'] is None and receipt['source_AVI_time'] is None
    assert not r['producer_decode_count_is_coded_ordinal'] and not receipt['training_ready']


@pytest.mark.parametrize('camera',['left','right'])
def test_conservative_box_projection_and_preview_is_not_original_pixels(camera):
    _,_,r,_=case(camera);p=m.project_manual_tile_box([160,30,224,100],reference=r,expected_reference_sha256=m.canonical_sha256(r))
    assert p['conservative_native_camera_xyxy']==[180,32,252,112]
    assert not p['actual_manual_review_attested'] and not p['pixelwise_inverse_of_lossy_preview']


@pytest.mark.parametrize('box',[[1,0,10,20],[1,10,10,215],[-1,10,10,20],[20,10,10,20],[True,10,10,20],[1,2,3]])
def test_bad_or_cross_camera_boundary_box_rejected(box):
    _,_,r,_=case()
    with pytest.raises(m.PreviewGeometryError):m.project_manual_tile_box(box,reference=r,expected_reference_sha256=m.canonical_sha256(r))


@pytest.mark.parametrize('change',['source_session','preview_session','member_escape','geometry','geometry_bool','SHA','bytes','classification','camera'])
def test_wrong_source_inventory_geometry_or_classification_rejected(change):
    s,row,r,_=case();camera='left'
    if change=='source_session':s['member']=s['member'].replace('Session4','Session3')
    elif change=='preview_session':row['zip_file']='private_previews_session3.zip'
    elif change=='member_escape':row['path']='../'+row['path']
    elif change=='geometry':s['geometry']['height']=360
    elif change=='geometry_bool':s['geometry']['width']=True
    elif change=='SHA':row['sha256']='not_a_sha'
    elif change=='bytes':row['bytes']=m.MAX_JPEG_BYTES+1
    elif change=='classification':row['contains_raw_media']=False
    elif change=='camera':camera='opposite'
    with pytest.raises(m.PreviewGeometryError):m.build_reference(s,row,camera=camera,inventory_sha256='b'*64,camera_binding_sha256='c'*64)


@pytest.mark.parametrize('field,value',[('coded_ordinal',1274),('source_AVI_time','127400/2997'),('training_ready',True),('legacy_producer_sha256','d'*64),('integer_preview_tile_xyxy',[0,100,320,320])])
def test_no_geometry_time_or_readiness_promotion_even_with_recomputed_fingerprint(field,value):
    _,_,r,data=case();r[field]=value
    with pytest.raises(m.PreviewGeometryError):m.decode_preview_bytes(data,reference=r,expected_reference_sha256=m.canonical_sha256(r))


def test_fixed_external_reference_and_raw_bytes():
    _,_,r,data=case();h=m.canonical_sha256(r);changed=copy.deepcopy(r);changed['camera']='right'
    with pytest.raises(m.PreviewGeometryError):m.decode_preview_bytes(data,reference=changed,expected_reference_sha256=h)
    with pytest.raises(m.PreviewGeometryError):m.decode_preview_bytes(data[:-1]+b'X',reference=r,expected_reference_sha256=h)


@pytest.mark.parametrize('geometry,fmt',[((640,426),'JPEG'),((640,427),'PNG')])
def test_header_geometry_and_format_are_checked(geometry,fmt):
    _,_,r,data=case(geometry=geometry,fmt=fmt)
    with pytest.raises(m.PreviewGeometryError):m.decode_preview_bytes(data,reference=r,expected_reference_sha256=m.canonical_sha256(r))


def test_zip_member_exact_bytes_and_duplicate_directory_rejected(tmp_path):
    _,row,r,data=case();p=tmp_path/row['zip_file'];h=m.canonical_sha256(r)
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:z.writestr(row['path'],data)
    assert m.load_preview_rgb(p,reference=r,expected_reference_sha256=h).shape==(427,640,3)
    with zipfile.ZipFile(p,'a',zipfile.ZIP_DEFLATED) as z:z.writestr(row['path'].upper(),data)
    with pytest.raises(m.PreviewGeometryError):m.load_preview_rgb(p,reference=r,expected_reference_sha256=h)

def test_mutated_decoded_pixels_cannot_reuse_original_rgb_fingerprint():
    _,_,r,data=case();h=m.canonical_sha256(r);rgb=m.decode_preview_bytes(data,reference=r,expected_reference_sha256=h);original=m.sha256(rgb.tobytes());rgb[120,20,0]^=1
    with pytest.raises(m.PreviewGeometryError):m.camera_tile(rgb,reference=r,expected_reference_sha256=h,expected_preview_RGB_sha256=original)


@pytest.mark.parametrize('dialog',['Ses05M_script01_1b','Ses03M_impro05a','Ses03M_impro05b','Ses03M_impro08a','Ses03M_impro08b'])
def test_actual_source_letter_suffixes_preserve_exact_source_name(dialog):
    source,row,_,_=case();session=dialog[4];source['member']='IEMOCAP_full_release/Session'+session+'/dialog/avi/DivX/'+dialog+'.avi';row['path']=dialog+'/frame_00001274.jpg';row['zip_file']='private_previews_session'+session+'.zip'
    r=m.build_reference(source,row,camera='left',inventory_sha256='b'*64,camera_binding_sha256='c'*64);assert r['dialog_id']==dialog and r['coded_ordinal'] is None
