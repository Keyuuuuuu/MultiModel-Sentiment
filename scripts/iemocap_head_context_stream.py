"""Finite one-frame head-context adapter; block changes never reset predictive state.

Diagnostic only. It preserves the frozen prototype's flow mathematics and limits.
It retains no RGB history, makes no cloud/power calls, and never grants readiness.
"""
from pathlib import Path
from fractions import Fraction
import hashlib,json,math,time
import cv2
import numpy as np
import iemocap_head_context_tracking as base

BASE_SHA256='d4d30f929d1f71314d96394db3c1f4d9ac1a77c6ed29543e4103df55ad1aabd5'
TICK=Fraction(100,2997)
LIMITS=base.LIMITS.copy()

class HeadStreamError(ValueError):pass

class HeadContextStream:
    def __init__(self,*,reference,identity,max_frames,max_seconds):
        if hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()!=BASE_SHA256:raise HeadStreamError('Frozen base source differs')
        if type(max_frames)!=int or not 2<=max_frames<=20000 or isinstance(max_seconds,bool) or not isinstance(max_seconds,(int,float)) or not math.isfinite(max_seconds) or not 0<max_seconds<=600:
            raise HeadStreamError('Explicit finite frame/time budgets required')
        if not isinstance(identity,dict) or set(identity)!=set(base.IDENTITY_KEYS):raise HeadStreamError('Exact source identity fields required')
        for k in base.IDENTITY_KEYS:
            value=identity[k]
            if not isinstance(value,str) or not value or reference.get(k)!=value:raise HeadStreamError('Reference identity differs: '+k)
            if k.endswith('sha256') and (len(value)!=64 or any(x not in '0123456789abcdef' for x in value)):raise HeadStreamError('SHA256 identity required')
        box=reference.get('manual_head_context_xyxy')
        if not isinstance(box,list) or len(box)!=4 or any(type(x)!=int for x in box):raise HeadStreamError('Explicit manual integer square required')
        x1,y1,x2,y2=box
        if not (0<=x1<x2<=360 and 0<=y1<y2<=240 and 48<=x2-x1==y2-y1<=160):raise HeadStreamError('Manual head context outside native camera')
        if identity['camera'] not in ['left','right'] or reference.get('method_development_partition')!='fold0_train' or reference.get('source_contact_sheet_visually_reviewed') is not True:
            raise HeadStreamError('Reviewed fold0-train source reference required')
        if type(reference.get('reference_frame_ordinal'))!=int or reference['reference_frame_ordinal']<0 or not isinstance(reference.get('reference_frame_RGB_sha256'),str) or len(reference['reference_frame_RGB_sha256'])!=64:
            raise HeadStreamError('Exact reference frame identity required')
        self.identity=identity.copy();self.reference=dict(reference);self.box=box.copy();self.max_frames=max_frames;self.max_seconds=float(max_seconds);self.deadline=time.monotonic()+max_seconds
        self.previous_gray=None;self.points=None;self.shift=np.zeros(2,dtype=np.float64);self.last_ordinal=None;self.last_time=None;self.frame_count=0;self.first_failure=None;self.status='active';self.block_index=-1;self.block_frames=0;self.maximum_retained_array_bytes=16

    @property
    def stopped(self):return self.status!='active'
    @property
    def retained_array_bytes(self):return self.shift.nbytes+(0 if self.previous_gray is None else self.previous_gray.nbytes)+(0 if self.points is None else self.points.nbytes)
    def state_sha256(self):
        h=hashlib.sha256(json.dumps(dict(identity=self.identity,box=self.box,last_ordinal=self.last_ordinal,last_time=str(self.last_time),frame_count=self.frame_count),sort_keys=True).encode())
        for a in (self.previous_gray,self.points,self.shift):
            if a is not None:h.update(a.tobytes())
        return h.hexdigest()
    def _reject(self,reason,ordinal=None):
        if self.first_failure is None:self.first_failure=dict(frame_ordinal=ordinal,reason=reason)
        self.status='source_or_budget_rejected';raise HeadStreamError(reason)
    def _guard(self):
        if self.stopped:raise HeadStreamError('Stream stopped; no reseed, replay or fallback allowed')
        if time.monotonic()>self.deadline:self._reject('finite_time_budget_exhausted',self.last_ordinal)
    def begin_block(self,index):
        self._guard()
        if type(index)!=int or index!=self.block_index+1:self._reject('nonconsecutive_or_replayed_block',self.last_ordinal)
        before=self.state_sha256();self.block_index=index;self.block_frames=0;after=self.state_sha256();assert before==after
        return dict(block_index=index,last_ordinal=self.last_ordinal,predictive_state_before_sha256=before,predictive_state_after_sha256=after,predictive_state_reset=False)
    def push(self,frame,*,ordinal,source_time,identity):
        self._guard()
        if self.block_index<0:self._reject('begin_block_required',ordinal)
        if self.frame_count>=self.max_frames:self._reject('finite_frame_budget_exhausted',ordinal)
        if self.block_frames>=128:self._reject('finite_block_frame_budget_exhausted',ordinal)
        if identity!=self.identity:self._reject('source_identity_changed',ordinal)
        if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.shape!=(240,360,3):self._reject('native_uint8_camera_frame_required',ordinal)
        if type(ordinal)!=int or ordinal<0 or (self.last_ordinal is not None and ordinal!=self.last_ordinal+1):self._reject('original_presented_ordinal_discontinuity',ordinal)
        try:t=Fraction(source_time)
        except (ValueError,ZeroDivisionError,TypeError):self._reject('invalid_original_rational_time',ordinal)
        if self.last_time is not None and t-self.last_time!=TICK:self._reject('original_rational_clock_discontinuity',ordinal)
        pixel_sha=base.rgb_sha(frame)
        if self.frame_count==0 and (ordinal!=self.reference['reference_frame_ordinal'] or pixel_sha!=self.reference['reference_frame_RGB_sha256']):self._reject('reference_first_frame_mismatch',ordinal)
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY);quality={};reason=None;moved=None
        x1,y1,x2,y2=self.box
        if self.frame_count==0:
            mask=np.zeros((240,360),dtype=np.uint8);mask[y1+5:y2-5,x1+5:x2-5]=255
            self.points=cv2.goodFeaturesToTrack(gray,maxCorners=LIMITS['max_corners'],qualityLevel=.02,minDistance=4,mask=mask,blockSize=5)
            count=0 if self.points is None else len(self.points);quality=dict(points=count)
            if count<LIMITS['min_points']:reason='insufficient_initial_head_context_features'
            else:moved=self.box.copy()
        else:
            prev=self.points.copy();nxt,ok,_=cv2.calcOpticalFlowPyrLK(self.previous_gray,gray,prev,None,winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
            if nxt is None or ok is None:reason='forward_flow_missing'
            else:
                back,bok,_=cv2.calcOpticalFlowPyrLK(gray,self.previous_gray,nxt,None,winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
                if back is None or bok is None:reason='backward_flow_missing'
                else:
                    a=prev.reshape(-1,2);b=nxt.reshape(-1,2);back=back.reshape(-1,2);fb=np.linalg.norm(back-a,axis=1)
                    valid=(ok.reshape(-1)>0)&(bok.reshape(-1)>0)&np.isfinite(b).all(axis=1)&np.isfinite(back).all(axis=1)&(fb<=LIMITS['max_FB_error_px']);valid&=(b[:,0]>=0)&(b[:,0]<360)&(b[:,1]>=0)&(b[:,1]<240)
                    count=int(valid.sum());retention=count/len(prev);quality=dict(points=count,retention=retention,median_FB_error_px=float(np.median(fb[valid])) if count else None)
                    if count<LIMITS['min_points'] or retention<LIMITS['min_retention']:reason='insufficient_forward_backward_consistent_features'
                    else:
                        delta=b[valid]-a[valid];motion=np.median(delta,axis=0);dispersion=float(np.median(np.linalg.norm(delta-motion,axis=1)));quality.update(median_step_xy_px=[float(x) for x in motion],motion_dispersion_px=dispersion)
                        if dispersion>LIMITS['max_motion_dispersion_px']:reason='ambiguous_context_motion'
                        elif float(np.linalg.norm(motion))>LIMITS['max_step_px']:reason='motion_step_requires_reference_review'
                        elif float(np.linalg.norm(self.shift+motion))>LIMITS['max_total_translation_px']:reason='cumulative_translation_requires_reference_review'
                        else:
                            proposal=self.shift+motion;dx,dy=[int(round(float(x))) for x in proposal];candidate=[x1+dx,y1+dy,x2+dx,y2+dy]
                            if not (0<=candidate[0]<candidate[2]<=360 and 0<=candidate[1]<candidate[3]<=240):reason='head_context_leaves_camera'
                            else:
                                self.shift=proposal;self.points=b[valid].reshape(-1,1,2).astype(np.float32);moved=candidate;quality['cumulative_translation_xy_px']=[float(x) for x in self.shift]
        first=self.frame_count==0;self.frame_count+=1;self.block_frames+=1;self.last_ordinal=ordinal;self.last_time=t
        if reason is not None:self.first_failure=dict(frame_ordinal=ordinal,reason=reason);self.status='quality_rejected'
        else:self.previous_gray=gray
        self.maximum_retained_array_bytes=max(self.maximum_retained_array_bytes,self.retained_array_bytes)
        return dict(ordinal=ordinal,source_AVI_time=str(t),source_camera_RGB_sha256=pixel_sha,candidate_head_context_xyxy=moved,status='unverified' if reason else ('manual_reference' if first else 'candidate_motion_only'),**quality)
    def finish(self,reason='requested_end'):
        if reason not in ['requested_end','source_eof']:raise HeadStreamError('Explicit finite termination reason required')
        if not self.stopped:
            if self.frame_count<2:self._reject('incomplete_source_less_than_two_frames',self.last_ordinal)
            self.status='completed_'+reason
        return self.summary()
    def summary(self):
        return dict(status=self.status,identity=self.identity.copy(),frame_count=self.frame_count,last_ordinal=self.last_ordinal,last_original_time=str(self.last_time),first_failure=self.first_failure,block_count=self.block_index+1,maximum_retained_array_bytes=self.maximum_retained_array_bytes,max_frames=self.max_frames,max_seconds=self.max_seconds,block_frame_cap=128,source_module_sha256=BASE_SHA256,limits=LIMITS.copy(),RGB_history_retained=False,rows_history_retained=False,checkpoint_resume_supported=False,predictive_state_reset_at_block_boundary=False,synthetic_or_held_rectangle_fallback=False,whole_dialog_coverage_verified=False,AV_origin_verified=False,AV_alignment_verified=False,target_ROI_verified=False,training_ready=False,dispatch_allowed=False)