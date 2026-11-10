import io,struct,zlib
import numpy as np
import pytest
from PIL import Image
from avemotion_lossless_frames import *


def sample():
    a=np.zeros((3,224,224,3),np.uint8);a[0,:,:,0]=255;a[1,:,:,1]=255;a[2]=np.random.default_rng(2026).integers(0,256,(224,224,3),dtype=np.uint8)
    return a


def test_all_RGB_pixel_bytes_roundtrip_and_external_PIL_color_order():
    a=sample();b=pack_frames(a);assert np.array_equal(unpack_frames(b),a)
    end=int(b['frame_png_offsets'][1]);png=b['frame_png_bytes'][:end].tobytes()
    with Image.open(io.BytesIO(png)) as image:assert image.getpixel((50,50))==(255,0,0)


def test_npz_without_pickle_roundtrip(tmp_path):
    a=sample();p=tmp_path/'bank.npz';np.savez_compressed(p,**pack_frames(a))
    with np.load(p,allow_pickle=False) as z:assert np.array_equal(unpack_frames(z),a)


@pytest.mark.parametrize('a',[np.zeros((0,224,224,3),np.uint8),np.zeros((2,32,32,3),np.uint8),np.zeros((2,224,224,1),np.uint8),np.zeros((2,224,224,3),np.float32)])
def test_invalid_input_frames_rejected(a):
    with pytest.raises(FrameBankError):pack_frames(a)


@pytest.mark.parametrize('level',[-1,10,True,'9'])
def test_explicit_encoding_level_required(level):
    with pytest.raises(FrameBankError):pack_frames(sample(),compression=level)


@pytest.mark.parametrize('case',['format','shape','count','offset_start','offset_end','offset_overlap','payload_dtype','offset_dtype'])
def test_frame_bank_metadata_failures(case):
    b=pack_frames(sample())
    if case=='format':b['frame_storage_format']=np.asarray('unknown')
    elif case=='shape':b['frame_shape']=np.asarray([3,1000000,1000000,3])
    elif case=='count':b['frame_shape'][0]=257
    elif case=='offset_start':b['frame_png_offsets'][0]=1
    elif case=='offset_end':b['frame_png_offsets'][-1]-=1
    elif case=='offset_overlap':b['frame_png_offsets'][2]=b['frame_png_offsets'][1]
    elif case=='payload_dtype':b['frame_png_bytes']=b['frame_png_bytes'].astype(np.int16)
    else:b['frame_png_offsets']=b['frame_png_offsets'].astype(np.float64)
    with pytest.raises(FrameBankError):unpack_frames(b)


def test_bad_CRC_rejected_before_decoder(monkeypatch):
    import cv2
    b=pack_frames(sample());b['frame_png_bytes'][45]^=1
    monkeypatch.setattr(cv2,'imdecode',lambda *a,**k:pytest.fail('Decoder must not run on bad CRC'))
    with pytest.raises(FrameBankError,match='CRC'):unpack_frames(b)


def test_oversized_PNG_dimensions_rejected_before_decoder(monkeypatch):
    import cv2
    b=pack_frames(sample());raw=b['frame_png_bytes'].copy();raw[16:20]=np.frombuffer(struct.pack('>I',1000000),dtype=np.uint8)
    raw[29:33]=np.frombuffer(struct.pack('>I',zlib.crc32(raw[12:29].tobytes())&0xffffffff),dtype=np.uint8);b['frame_png_bytes']=raw
    monkeypatch.setattr(cv2,'imdecode',lambda *a,**k:pytest.fail('Decoder must not run on unbounded dimensions'))
    with pytest.raises(FrameBankError,match='bounded'):unpack_frames(b)


def test_missing_fields_and_missing_IEND_fail_closed():
    with pytest.raises(FrameBankError):unpack_frames({})
    b=pack_frames(sample());end=int(b['frame_png_offsets'][1])
    with pytest.raises(FrameBankError):validate_png(b['frame_png_bytes'][:end-12].tobytes())
