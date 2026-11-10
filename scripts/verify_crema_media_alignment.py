"""Audit representative source-waveform alignment and create face contact sheets."""
import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import soundfile as sf
from scipy.signal import correlate, correlation_lags
from avemotion.inspect_data import review_subset
from avemotion.manifest import read_manifest, sha256_file


def overlap_rms_correlation(a, b, lag, window=160):
    a=a[max(lag,0):];b=b[max(-lag,0):]
    length=min(len(a),len(b))//window*window
    if length<window*3:raise ValueError('Insufficient shared audio for envelope comparison')
    x=np.sqrt(np.mean(a[:length].reshape(-1,window)**2,axis=1))
    y=np.sqrt(np.mean(b[:length].reshape(-1,window)**2,axis=1))
    if min(np.std(x),np.std(y))<=0:raise ValueError('Constant envelope cannot establish correspondence')
    return float(np.corrcoef(x,y)[0,1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if list(out.iterdir()):raise ValueError('Review artifacts must use a new empty directory')
    import imageio_ffmpeg
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    rows=review_subset(read_manifest(args.manifest,require_prepared=True),60,2026)
    checks=[];sheets=[]
    for index,row in enumerate(rows):
        if index%10==0:sheet=np.full((10*160,600,3),245,np.uint8)
        audio,rate=sf.read(row['audio_path'],dtype='float32')
        if rate!=16000 or audio.ndim!=1:raise ValueError('Unexpected source WAV during alignment review')
        result=subprocess.run([ffmpeg,'-nostdin','-v','error','-i',row['video_path'],
            '-map','0:a:0','-ac','1','-ar','16000','-f','f32le','pipe:1'],
            capture_output=True,timeout=15,check=True)
        embedded=np.frombuffer(result.stdout,dtype='<f4')
        if not len(embedded) or not np.isfinite(embedded).all():raise ValueError('Invalid embedded audio')
        a=audio.astype(np.float64);b=embedded.astype(np.float64)
        a-=a.mean();b-=b.mean()
        denominator=np.sqrt(np.dot(a,a)*np.dot(b,b))
        if denominator<=0:raise ValueError('Silence-only source cannot establish alignment')
        correlations=correlate(a,b,mode='full',method='fft')
        peak=int(np.argmax(correlations))
        lag_samples=int(correlation_lags(len(a),len(b),mode='full')[peak])
        lag=float(lag_samples/16000)
        similarity=float(correlations[peak]/denominator)
        envelope=overlap_rms_correlation(a,b,lag_samples)
        # Fixed before formal results: verify source correspondence and small
        # start discrepancy; never modify offsets to make a check pass.
        # Source PCM and the lossy embedded track need not have near-identical
        # samples. Require strong waveform evidence plus matching 10 ms energy
        # envelopes when sample correlation is weaker; retain both raw values.
        if (similarity<.9 and (similarity<.5 or envelope<.95)) or abs(lag)>.1:
            raise ValueError(f"Source alignment needs investigation: {row['sample_id']} corr={similarity} lag={lag}s")
        with np.load(row['prepared_path'],allow_pickle=False) as npz:
            metadata=json.loads(str(npz['metadata_json']))
            times=npz['frame_times_s'];mask=npz['frame_mask']
            if not mask.all() or len(times)!=16 or not np.isfinite(times).all():raise ValueError('Invalid reviewed frames')
            if not (np.diff(times)>=0).all() or times[-1]>metadata['crop_duration_s']:
                raise ValueError('Prepared timestamps exceed shared window')
            for col,frame_index in enumerate((0,8,15)):
                frame=cv2.cvtColor(npz['frames'][frame_index],cv2.COLOR_RGB2BGR)
                frame=cv2.resize(frame,(132,132))
                y=(index%10)*160+26;x=col*200
                sheet[y:y+132,x:x+132]=frame
            cv2.putText(sheet,row['sample_id'],(3,(index%10)*160+19),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        checks.append({'sample_id':row['sample_id'],'source_audio_video_correlation':similarity,
                       'overlap_10ms_rms_envelope_correlation':envelope,
                       'wav_relative_embedded_audio_lag_s':lag,'npz_sha256':sha256_file(row['prepared_path']),
                       'duration_difference_s':metadata['video_original_duration_s']-metadata['audio_original_duration_s']})
        if index%10==9 or index==len(rows)-1:
            path=out/f'faces_{index//10+1:02d}.png'
            if not cv2.imwrite(str(path),sheet):raise ValueError('Cannot write contact sheet')
            sheets.append({'path':path.name,'sha256':sha256_file(path)})
    report={'purpose':'source media correspondence, waveform alignment and representative face review',
            'manifest_sha256':sha256_file(args.manifest),'selection_seed':2026,'reviewed_samples':checks,
            'sample_count':len(checks),'actor_count':len({r['speaker'] for r in rows}),
            'class_counts':dict(Counter(r['label_name'] for r in rows)),
            'criteria':{'source_audio_correlation':'.9, or waveform >=.5 AND overlapping 10ms RMS envelope >=.95',
                        'maximum_absolute_lag_s':.1},
            'method_revision':'First raw-waveform-only threshold flagged 1048_TSI_DIS_XX (.75884). Actual overlap RMS correlations .98765/.98900/.98990 at 10/20/40ms verified correspondence; retain first attempt artifacts. Composite source checks revised before any formal model result.',
            'ffmpeg_sha256':sha256_file(ffmpeg),'imageio_ffmpeg':importlib.metadata.version('imageio-ffmpeg'),
            'contact_sheets':sheets,'visual_review':'pending actual inspection',
            'limits':'60 representative clips; not full manual lip-sync/identity verification'}
    (out/'alignment_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'checked':len(checks),'actors':report['actor_count'],
        'minimum_correlation':min(c['source_audio_video_correlation'] for c in checks),
        'maximum_absolute_lag_s':max(abs(c['wav_relative_embedded_audio_lag_s']) for c in checks)}),flush=True)


if __name__=='__main__':main()
