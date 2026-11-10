"""Standalone lossless-PNG prepared-data loader, separate from frozen training code.

This module does not approve media, AV timing, ROI, cohorts, or any training job.
Diagnostic NPZs keep their original names/keys and are rejected by this reader.
"""
from pathlib import Path
import hashlib,io,json,re,zipfile,math
import numpy as np
import torch
from torch.utils.data import Dataset
from avemotion.datasets import CLIP_MEAN,CLIP_STD
from avemotion_lossless_frames import FORMAT,unpack_frames,FrameBankError

MAX_NPZ_BYTES=64*1024**2
MAX_MEMBER_BYTES=40*1024**2
FIELDS={'audio','sample_rate','frame_mask','frame_times_s','metadata_json',
        'frame_storage_format','frame_png_bytes','frame_png_offsets','frame_shape'}

def _read_prepared(row):
    path=Path(row['prepared_path'])
    if (row.get('prepared_storage_format')!=FORMAT or row.get('diagnostic_only') is True
        or type(row.get('prepared_bytes')) is not int or not 0<row['prepared_bytes']<=MAX_NPZ_BYTES
        or not re.fullmatch('[a-f0-9]{64}',row.get('prepared_sha256',''))
        or not path.is_file() or any(p.is_symlink() for p in (path,*path.parents))):
        raise ValueError('Exact bounded production-format NPZ required; diagnostic candidates are not training data')
    a=path.stat()
    if a.st_size!=row['prepared_bytes']:raise ValueError('Prepared file size differs')
    raw=path.read_bytes();b=path.stat()
    if (a.st_size,a.st_mtime_ns)!=(b.st_size,b.st_mtime_ns) or hashlib.sha256(raw).hexdigest()!=row['prepared_sha256']:
        raise ValueError('Prepared file changed or SHA differs')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names=archive.namelist()
        if (len(names)!=len(set(names)) or set(names)!={name+'.npy' for name in FIELDS}
            or sum(x.file_size for x in archive.infolist())>MAX_NPZ_BYTES
            or any(x.is_dir() or x.file_size>MAX_MEMBER_BYTES or (x.external_attr>>16)&0o170000==0o120000 for x in archive.infolist())):
            raise ValueError('Only bounded exact prepared NPY fields are accepted')
        for info in archive.infolist():
            with archive.open(info) as stream:
                version=np.lib.format.read_magic(stream)
                if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
                elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
                else:raise ValueError('Explicit bounded primitive NPY version1/2 required')
                if (dtype.hasobject or len(shape)>4 or any(type(n) is not int or n<0 for n in shape)
                    or math.prod(shape)*dtype.itemsize!=info.file_size-stream.tell()):
                    raise ValueError('NPY shape/dtype/payload length must match before any array allocation')
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        bank={name:np.array(data[name],copy=True) for name in FIELDS}
    rate=bank['sample_rate'];meta=bank['metadata_json']
    if rate.shape!=() or rate.dtype.kind not in 'iu' or int(rate)!=16000:
        raise ValueError('Prepared sample rate must be integer16000')
    if meta.shape!=() or meta.dtype.kind not in 'US':raise ValueError('Scalar source metadata required')
    metadata=json.loads(str(meta.item()))
    if (metadata!=row.get('preparation') or metadata.get('sample_id')!=row.get('sample_id')
        or metadata.get('diagnostic_only') is not False
        or ('label' in metadata and metadata['label']!=row.get('label'))):
        raise ValueError('Exact source metadata/ID required; diagnostic media remains diagnostic')
    return bank

def transform_arrays(bank,modality,training=False):
    """Array transform only; returning a tensor grants no scientific readiness."""
    if modality not in {'audio','visual'} or type(training) is not bool:
        raise ValueError('Explicit single modality and boolean training mode required')
    if modality=='audio':
        audio=bank['audio']
        if (not isinstance(audio,np.ndarray) or audio.dtype!=np.float32 or audio.ndim!=1
            or not 1600<=audio.size<=48000 or not np.isfinite(audio).all()):
            raise ValueError('Original-amplitude finite float32 mono 0.1..3s audio required')
        audio=audio.copy()
        audio=(audio-audio.mean())/np.sqrt(audio.var()+1e-7)
        return {'audio':torch.from_numpy(audio)}
    frames=unpack_frames(bank)
    mask=bank['frame_mask'];times=bank['frame_times_s']
    if (not isinstance(mask,np.ndarray) or mask.dtype!=np.bool_ or mask.shape!=(len(frames),)
        or not mask.any() or not isinstance(times,np.ndarray) or times.dtype!=np.float32
        or times.shape!=mask.shape or not np.isfinite(times).all()
        or (np.diff(times[mask])<0).any() or (times[mask]<0).any()):
        raise ValueError('Exact finite ordered frame mask/times required')
    pixels=torch.from_numpy(frames).permute(0,3,1,2).float().div_(255)
    if training and torch.rand(())<.5:pixels=pixels.flip(-1)
    mean=pixels.new_tensor(CLIP_MEAN).view(1,3,1,1)
    std=pixels.new_tensor(CLIP_STD).view(1,3,1,1)
    return dict(frames=(pixels-mean)/std,frame_mask=torch.from_numpy(mask.copy()),frame_times_s=torch.from_numpy(times.copy()))

class LosslessEmotionDataset(Dataset):
    """Future explicit release reader; existing EmotionDataset/fit entry is unchanged."""
    def __init__(self,records,modality,training=False,image_size=224):
        if modality not in {'audio','visual'} or type(training) is not bool or image_size!=224:
            raise ValueError('Original single-modality CLIP224/audio interface required')
        self.records,self.modality,self.training=list(records),modality,training
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        row=self.records[index];bank=_read_prepared(row)
        return dict(sample_id=row['sample_id'],label=row['label'],**transform_arrays(bank,self.modality,self.training))
