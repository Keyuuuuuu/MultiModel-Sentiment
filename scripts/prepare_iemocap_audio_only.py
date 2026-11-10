"""Prepare immutable standalone IEMOCAP audio inputs without AV prerequisites.

This independent audio-only cohort is never silently promoted to a matched AV
parent. Local preparation performs no power, transfer, fitting, or test scoring.
"""
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import wave
import numpy as np

PROTOCOL = 'iemocap_full4_audio_only_3train_1val_1test_v1'


def prepare_audio_bytes(raw, record, expected, output, remote_root):
    sid=record['sample_id']
    if not re.fullmatch(r'Ses0[1-5][FM]_[A-Za-z0-9_]+_[FM][0-9]{3}',sid):
        raise ValueError('Exact safe source utterance ID required')
    if (len(raw)!=int(expected['bytes']) or hashlib.sha256(raw).hexdigest()!=expected['sha256']
            or record['audio_member']!=expected['path']
            or PurePosixPath(expected['path']).name!=sid+'.wav'):
        raise ValueError('Original source audio size/SHA/path mismatch')
    with wave.open(io.BytesIO(raw)) as audio:
        if audio.getnchannels()!=1 or audio.getframerate()!=16000 or audio.getsampwidth()!=2 or audio.getcomptype()!='NONE':
            raise ValueError('Exact mono 16k PCM16 source required')
        frames=audio.getnframes();pcm=audio.readframes(frames)
    if len(pcm)!=frames*2:
        raise ValueError('Incomplete original PCM payload')
    annotated=Fraction(str(record['duration_s']));source=Fraction(frames,16000)
    if annotated<=0 or abs(annotated-source)>Fraction(1,4):
        raise ValueError('Original audio/annotation duration conflict')
    common=min(source,annotated);duration=min(common,Fraction(3));start=(common-duration)/2
    first=round(start*16000);last=round((start+duration)*16000)
    if not 0<=first<last<=frames or last-first<1600:
        raise ValueError('Invalid standalone audio center window')
    waveform=np.frombuffer(pcm,dtype='<i2')[first:last].astype(np.float32)/32768.0
    metadata=dict(sample_id=sid,source_audio_member=record['audio_member'],source_audio_sha256=expected['sha256'],
                  source_audio_bytes=len(raw),source_rate=16000,source_channels=1,source_frames=frames,
                  first_source_sample=first,last_source_sample_exclusive=last,crop_duration_s=str(Fraction(last-first,16000)),
                  temporal_policy='center_of_common_audio_annotation_interval_max3seconds',
                  normalization='none; original PCM amplitude preserved as float32',
                  input_modalities=['audio'],standalone_protocol=PROTOCOL,eligible_as_paired_AV_parent=False,
                  AV_alignment_verified=False,target_speaker_ROI_verified=False,contains_raw_media=True)
    target=Path(output)/(sid+'.npz')
    with target.open('xb') as f:
        np.savez_compressed(f,audio=waveform,sample_rate=np.int32(16000),metadata_json=np.asarray(json.dumps(metadata,sort_keys=True)))
    with np.load(target,allow_pickle=False) as data:
        if set(data.files)!={'audio','sample_rate','metadata_json'} or not np.array_equal(data['audio'],waveform) or int(data['sample_rate'])!=16000:
            raise ValueError('Audio output readback mismatch')
        if json.loads(str(data['metadata_json']))!=metadata:
            raise ValueError('Audio provenance readback mismatch')
    remote_path=str(remote_root).rstrip('/')+'/'+target.name
    row=dict(record,prepared_path=remote_path,prepared_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
             prepared_bytes=target.stat().st_size,preparation=metadata,cohort_protocol_id=PROTOCOL,
             input_modalities=['audio'],eligible_as_paired_AV_parent=False)
    return row
