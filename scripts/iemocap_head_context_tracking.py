"""Diagnostic head-context translation tracking from a reviewed train reference.

This module never grants identity, AV alignment, dataset readiness, or dispatch.
A lost/ambiguous trace stops; no held rectangle, reseeding, or synthetic image fallback.
"""
from fractions import Fraction
import hashlib
import math
import cv2
import numpy as np


class HeadReferenceError(ValueError):
    pass


IDENTITY_KEYS=('sample_id','speaker','camera','source_AVI_sha256','clock_file_sha256','source_split_sha256')
LIMITS=dict(min_points=12,max_corners=80,min_retention=.5,max_FB_error_px=1.,max_motion_dispersion_px=2.,max_step_px=10.,max_total_translation_px=24.)


def rgb_sha(frame):
    return hashlib.sha256(frame.tobytes(order='C')).hexdigest()


def _checked(frames,ordinals,times,reference,identity):
    if not isinstance(frames,np.ndarray) or frames.dtype!=np.uint8 or frames.ndim!=4 or frames.shape[1:]!=(240,360,3):
        raise HeadReferenceError('Expected native uint8 T,240,360,3 camera RGB')
    if not 2<=len(frames)<=300 or frames.nbytes>80*1024**2:
        raise HeadReferenceError('Finite diagnostic clip bound exceeded')
    if not isinstance(ordinals,list) or len(ordinals)!=len(frames) or any(type(x)!=int or x<0 for x in ordinals) or any(b!=a+1 for a,b in zip(ordinals,ordinals[1:])):
        raise HeadReferenceError('Original consecutive presented ordinals required')
    if len(times)!=len(frames):raise HeadReferenceError('Missing original rational presentation times')
    try:t=[Fraction(x) for x in times]
    except (ValueError,ZeroDivisionError,TypeError) as e:raise HeadReferenceError('Invalid original presentation clock') from e
    if any(b-a!=Fraction(100,2997) for a,b in zip(t,t[1:])):
        raise HeadReferenceError('Audited AVI rational grid must remain exact')
    if not isinstance(identity,dict) or set(identity)!=set(IDENTITY_KEYS) or any(not isinstance(identity[k],str) or not identity[k] for k in IDENTITY_KEYS):
        raise HeadReferenceError('Exact source identity fields required')
    for key in IDENTITY_KEYS:
        if reference.get(key)!=identity[key]:raise HeadReferenceError('Reference identity differs: '+key)
        if key.endswith('sha256') and (len(identity[key])!=64 or any(c not in '0123456789abcdef' for c in identity[key])):
            raise HeadReferenceError('SHA256 identity required')
    if identity['camera'] not in ['left','right'] or reference.get('method_development_partition')!='fold0_train':
        raise HeadReferenceError('This diagnostic developer accepts reviewed fold0-train references only')
    if reference.get('reference_frame_ordinal')!=ordinals[0] or reference.get('reference_frame_RGB_sha256')!=rgb_sha(frames[0]):
        raise HeadReferenceError('Reference frame is not the original first input image')
    box=reference.get('manual_head_context_xyxy')
    if not isinstance(box,list) or len(box)!=4 or any(type(x)!=int for x in box):raise HeadReferenceError('Explicit manual integer context rectangle required')
    x1,y1,x2,y2=box
    if not (0<=x1<x2<=360 and 0<=y1<y2<=240 and 48<=x2-x1==y2-y1<=160):
        raise HeadReferenceError('Manual square must be bounded inside the native camera')
    if reference.get('source_contact_sheet_visually_reviewed') is not True:
        raise HeadReferenceError('Manual source review evidence required')
    return box,t


def track_head_context(frames,*,ordinals,times,reference,identity):
    """Return a source-bound candidate trace, with explicit failure and no auto approval."""
    box,times=_checked(frames,ordinals,times,reference,identity)
    gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in frames]
    x1,y1,x2,y2=box;mask=np.zeros((240,360),dtype=np.uint8);mask[y1+5:y2-5,x1+5:x2-5]=255
    points=cv2.goodFeaturesToTrack(gray[0],maxCorners=LIMITS['max_corners'],qualityLevel=.02,minDistance=4,mask=mask,blockSize=5)
    points_count=0 if points is None else len(points);rows=[];failure=None;shift=np.zeros(2,dtype=np.float64)
    def row(i,b,status,**quality):
        return dict(ordinal=ordinals[i],source_AVI_time=str(times[i]),source_camera_RGB_sha256=rgb_sha(frames[i]),candidate_head_context_xyxy=b,status=status,**quality)
    if points_count<LIMITS['min_points']:
        failure=dict(frame_ordinal=ordinals[0],reason='insufficient_initial_head_context_features')
        rows.append(row(0,None,'unverified',points=points_count))
    else:
        rows.append(row(0,box.copy(),'manual_reference',points=points_count))
        for i in range(1,len(frames)):
            prev=points.copy();nxt,ok,_=cv2.calcOpticalFlowPyrLK(gray[i-1],gray[i],prev,None,winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
            quality={};reason=None
            if nxt is None or ok is None:
                reason='forward_flow_missing'
            else:
                back,bok,_=cv2.calcOpticalFlowPyrLK(gray[i],gray[i-1],nxt,None,winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
                if back is None or bok is None:reason='backward_flow_missing'
                else:
                    a=prev.reshape(-1,2);b=nxt.reshape(-1,2);back=back.reshape(-1,2)
                    fb=np.linalg.norm(back-a,axis=1)
                    valid=(ok.reshape(-1)>0)&(bok.reshape(-1)>0)&np.isfinite(b).all(axis=1)&np.isfinite(back).all(axis=1)&(fb<=LIMITS['max_FB_error_px'])
                    valid&=(b[:,0]>=0)&(b[:,0]<360)&(b[:,1]>=0)&(b[:,1]<240)
                    count=int(valid.sum());retention=count/len(prev)
                    quality=dict(points=count,retention=retention,median_FB_error_px=float(np.median(fb[valid])) if count else None)
                    if count<LIMITS['min_points'] or retention<LIMITS['min_retention']:
                        reason='insufficient_forward_backward_consistent_features'
                    else:
                        delta=b[valid]-a[valid];motion=np.median(delta,axis=0)
                        dispersion=float(np.median(np.linalg.norm(delta-motion,axis=1)))
                        quality.update(median_step_xy_px=[float(x) for x in motion],motion_dispersion_px=dispersion)
                        if dispersion>LIMITS['max_motion_dispersion_px']:reason='ambiguous_context_motion'
                        elif float(np.linalg.norm(motion))>LIMITS['max_step_px']:reason='motion_step_requires_reference_review'
                        elif float(np.linalg.norm(shift+motion))>LIMITS['max_total_translation_px']:reason='cumulative_translation_requires_reference_review'
                        else:
                            proposal=shift+motion;dx,dy=[int(round(float(x))) for x in proposal]
                            moved=[x1+dx,y1+dy,x2+dx,y2+dy]
                            if not (0<=moved[0]<moved[2]<=360 and 0<=moved[1]<moved[3]<=240):reason='head_context_leaves_camera'
                            else:
                                shift=proposal;points=b[valid].reshape(-1,1,2).astype(np.float32)
                                quality['cumulative_translation_xy_px']=[float(x) for x in shift]
                                rows.append(row(i,moved,'candidate_motion_only',**quality));continue
            failure=dict(frame_ordinal=ordinals[i],reason=reason)
            rows.append(row(i,None,'unverified',**quality));break
    return dict(status='candidate_motion_trace_completed' if failure is None else 'candidate_motion_trace_incomplete',identity=identity.copy(),reference_frame_ordinal=ordinals[0],reference_frame_RGB_sha256=reference['reference_frame_RGB_sha256'],manual_head_context_xyxy=box.copy(),limits=LIMITS.copy(),input_frames=len(frames),processed_frames=len(rows),unprocessed_frames=len(frames)-len(rows),frames=rows,first_failure=failure,all_input_frame_RGB_sha256=[rgb_sha(x) for x in frames],head_context_translation_candidate_only=True,landmark_face_extent_verified=False,whole_dialog_coverage_verified=False,AV_origin_verified=False,AV_alignment_verified=False,target_ROI_verified=False,training_ready=False,dispatch_allowed=False,synthetic_image_or_held_rectangle_fallback=False)