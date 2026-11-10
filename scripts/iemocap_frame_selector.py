"""Select source image ordinals from a bound, audited DivX presentation clock.

No frame-index/fps seek, timestamp sorting, media decoding, or train readiness
approval. Explicit offset hypotheses are diagnostic until AV anchors pass.
"""
from bisect import bisect_left
from fractions import Fraction
import gzip
import hashlib
import json


class SelectionError(ValueError):
    pass


def read_timeline(payload, *, expected_sha256, expected_source_sha256, expected_member):
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise SelectionError('Timeline file SHA mismatch')
    try:
        data = json.loads(gzip.decompress(payload))
    except (ValueError, OSError, EOFError) as exc:
        raise SelectionError('Invalid timeline gzip/JSON') from exc
    if data.get('source_sha256') != expected_source_sha256 or data.get('member') != expected_member:
        raise SelectionError('Timeline source identity mismatch')
    frames = data.get('frames', [])
    if len(frames) < 2:
        raise SelectionError('Empty or incomplete source clock')
    times = []
    for ordinal, row in enumerate(frames):
        if row.get('decoded_ordinal') != ordinal:
            raise SelectionError('Timeline ordinal gap')
        try:
            time = Fraction(row['relative_AVI_time_numerator'], row['relative_AVI_time_denominator'])
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise SelectionError('Invalid rational source time') from exc
        if (ordinal == 0 and time != 0) or (times and time <= times[-1]):
            raise SelectionError('Nonmonotonic source presentation clock')
        times.append(time)
    periods = {b-a for a,b in zip(times,times[1:])}
    if len(periods) != 1:
        raise SelectionError('Unexpected non-CFR audited source clock')
    return dict(frames=frames, times=times, source_duration=times[-1]+next(iter(periods)),
                source_sha256=expected_source_sha256, source_member=expected_member)


def select_center_window(clock, *, annotation_start, annotation_duration, audio_duration,
                         max_seconds=3, count=16, video_offset_hypothesis):
    if type(count) is not int or not 1 <= count <= 256:
        raise SelectionError('Invalid bounded frame count')
    try:
        start,annot,audio,maximum,offset = [Fraction(str(x)) for x in
            (annotation_start,annotation_duration,audio_duration,max_seconds,video_offset_hypothesis)]
    except (ValueError,ZeroDivisionError) as exc:
        raise SelectionError('Nonfinite or invalid window time') from exc
    if start < 0 or min(annot,audio,maximum) <= 0:
        raise SelectionError('Invalid source interval')
    common = min(annot,audio)
    duration = min(common, maximum)
    audio_start = (common-duration)/2
    video_start = start+audio_start+offset
    video_end = video_start+duration
    if video_start < 0 or video_end > clock['source_duration']:
        raise SelectionError('Requested center window exceeds actual source images')
    times = clock['times'];lo=bisect_left(times,video_start);hi=bisect_left(times,video_end)
    if lo >= hi:
        raise SelectionError('No source image inside requested interval')
    selected=[]
    for i in range(count):
        requested=video_start+Fraction(2*i+1,2*count)*duration
        insertion=bisect_left(times,requested,lo,hi)
        candidates=[n for n in (insertion-1,insertion) if lo<=n<hi]
        ordinal=min(candidates,key=lambda n:(abs(times[n]-requested),n))
        selected.append(dict(ordinal=ordinal,source_time=str(times[ordinal]),requested_time=str(requested),
                             source_coded_clock=clock['frames'][ordinal]['coded_VOP_clock']))
    return dict(audio_start_s=str(audio_start),duration_s=str(duration),video_start_s=str(video_start),
                source_images=selected,unique_source_images=len({r['ordinal'] for r in selected}),
                explicit_video_offset_hypothesis_s=str(offset),diagnostic_only=True,
                AV_alignment_verified=False,training_ready=False)
