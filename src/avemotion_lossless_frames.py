"""Lossless RGB frame bank for future prepared-data releases.

Standalone encoding/decoding only. This module does not change old datasets,
training loaders, source seals, media-readiness gates, or dispatch anything.
"""
import struct
import zlib
import numpy as np

FORMAT = 'png_rgb_u8_v1'
MAX_FRAMES = 256
MAX_PNG_BYTES = 224*224*3+65536
SIGNATURE = b'\x89PNG\r\n\x1a\n'


class FrameBankError(ValueError):
    pass


def validate_png(data):
    if not isinstance(data,bytes) or not 33 <= len(data) <= MAX_PNG_BYTES or data[:8] != SIGNATURE:
        raise FrameBankError('Invalid bounded PNG payload')
    pos=8;header=False;image_data=False;ended=False
    while pos < len(data):
        if pos+12 > len(data):
            raise FrameBankError('Truncated PNG chunk')
        size=struct.unpack('>I',data[pos:pos+4])[0]
        end=pos+12+size
        if end > len(data):
            raise FrameBankError('PNG chunk exceeds payload')
        kind=data[pos+4:pos+8];payload=data[pos+8:pos+8+size]
        if zlib.crc32(kind+payload)&0xffffffff != struct.unpack('>I',data[pos+8+size:end])[0]:
            raise FrameBankError('PNG CRC mismatch')
        if kind==b'IHDR':
            if header or pos!=8 or size!=13:
                raise FrameBankError('Invalid PNG IHDR')
            if struct.unpack('>IIBBBBB',payload)!=(224,224,8,2,0,0,0):
                raise FrameBankError('PNG must be bounded 224x224 RGB8')
            header=True
        elif kind==b'IDAT':
            if not header or ended:
                raise FrameBankError('Invalid PNG data order')
            image_data=True
        elif kind==b'IEND':
            if size or not header or not image_data or end!=len(data):
                raise FrameBankError('Invalid PNG termination')
            ended=True
        elif not kind[0]&32:
            raise FrameBankError('Unsupported critical PNG chunk')
        pos=end
    if not ended:
        raise FrameBankError('Missing PNG IEND')


def pack_frames(frames, *, compression=9):
    import cv2
    if (not isinstance(frames,np.ndarray) or frames.dtype!=np.uint8 or frames.ndim!=4
            or frames.shape[1:]!=(224,224,3) or not 1<=len(frames)<=MAX_FRAMES):
        raise FrameBankError('Expected bounded [T,224,224,3] RGB uint8')
    if type(compression) is not int or not 0<=compression<=9:
        raise FrameBankError('Explicit PNG compression level0..9 required')
    payloads=[]
    for frame in frames:
        ok,value=cv2.imencode('.png',cv2.cvtColor(frame,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,compression])
        if not ok:
            raise FrameBankError('PNG encoder failure')
        payload=value.tobytes();validate_png(payload);payloads.append(payload)
    return dict(frame_storage_format=np.asarray(FORMAT),frame_png_bytes=np.frombuffer(b''.join(payloads),dtype=np.uint8).copy(),
                frame_png_offsets=np.asarray([0]+list(np.cumsum([len(p) for p in payloads])),dtype=np.int64),
                frame_shape=np.asarray(frames.shape,dtype=np.int64))


def unpack_frames(bank):
    import cv2
    try:
        name=bank['frame_storage_format'];payload=bank['frame_png_bytes'];offsets=bank['frame_png_offsets'];shape=bank['frame_shape']
    except KeyError as exc:
        raise FrameBankError('Missing lossless frame bank fields') from exc
    if not isinstance(name,np.ndarray) or name.shape!=() or name.dtype.kind not in 'US' or str(name.item())!=FORMAT:
        raise FrameBankError('Unknown frame storage format')
    if not isinstance(shape,np.ndarray) or shape.dtype.kind not in 'iu' or shape.shape!=(4,):
        raise FrameBankError('Invalid frame shape metadata')
    count,h,w,channels=map(int,shape)
    if not 1<=count<=MAX_FRAMES or (h,w,channels)!=(224,224,3):
        raise FrameBankError('Unbounded frame dimensions')
    if (not isinstance(payload,np.ndarray) or payload.dtype!=np.uint8 or payload.ndim!=1
            or not isinstance(offsets,np.ndarray) or offsets.dtype.kind not in 'iu' or offsets.shape!=(count+1,)):
        raise FrameBankError('Invalid byte or offset arrays')
    bounds=[int(x) for x in offsets]
    if bounds[0]!=0 or bounds[-1]!=len(payload) or any(not 0<b-a<=MAX_PNG_BYTES for a,b in zip(bounds,bounds[1:])):
        raise FrameBankError('Overlapping/incomplete/unbounded PNG spans')
    if len(payload)>count*MAX_PNG_BYTES:
        raise FrameBankError('Encoded frame bank exceeds bound')
    pngs=[payload[a:b].tobytes() for a,b in zip(bounds,bounds[1:])]
    for png in pngs:
        validate_png(png)
    frames=[]
    for png in pngs:
        value=cv2.imdecode(np.frombuffer(png,dtype=np.uint8),cv2.IMREAD_COLOR)
        if value is None or value.dtype!=np.uint8 or value.shape!=(224,224,3):
            raise FrameBankError('PNG decode disagrees with bounded metadata')
        frames.append(cv2.cvtColor(value,cv2.COLOR_BGR2RGB))
    return np.stack(frames)
