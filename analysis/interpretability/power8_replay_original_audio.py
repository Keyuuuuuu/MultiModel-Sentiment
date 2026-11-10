"""Exact original-PCM crop attachment for an already verified real audio case.

The pure crop reader authenticates only the selected source bytes and recorded
sample coordinates. The bound entry additionally checks the caller's verified
real-case payload and its exact saved trace. Neither entry loads a model,
normalizes the recording, edits the recording, or grants paired-AV status.
"""
import base64
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import wave

import numpy as np

PROTOCOL_ID = 'iemocap_full4_audio_only_3train_1val_1test_v1'
MODEL_SOURCE_SHA256 = 'f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952'
MAX_SOURCE_BYTES = 32 * 1024 * 1024


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _scope(context, valid_samples):
    ids = context.get('sample_ids')
    if (context.get('partition') not in {'train', 'val'} or type(context.get('fold')) is not int or context['fold'] != 0
            or not isinstance(ids, list) or len(ids) != 1 or not isinstance(ids[0], str)
            or re.fullmatch('[A-Za-z0-9_-]{1,100}', ids[0]) is None
            or context.get('protocol_id') != PROTOCOL_ID or context.get('input_modalities') != ['audio']
            or context.get('eligible_as_paired_AV_parent') is not False
            or type(valid_samples) is not int or not 1600 <= valid_samples <= 48000):
        raise ValueError('One explicit standalone fold0 train/val source crop required before media reads')
    metadata = context.get('prepared_metadata', {})
    if (metadata.get('sample_id') != ids[0] or metadata.get('standalone_protocol') != PROTOCOL_ID
            or metadata.get('input_modalities') != ['audio'] or metadata.get('eligible_as_paired_AV_parent') is not False
            or metadata.get('AV_alignment_verified') is not False or metadata.get('target_speaker_ROI_verified') is not False
            or metadata.get('normalization') != 'none; original PCM amplitude preserved as float32'
            or metadata.get('temporal_policy') != 'center_of_common_audio_annotation_interval_max3seconds'
            or not _hex(context.get('source_audio_sha256'))
            or metadata.get('source_audio_sha256') != context['source_audio_sha256']
            or type(metadata.get('source_audio_bytes')) is not int or not 0 < metadata['source_audio_bytes'] <= MAX_SOURCE_BYTES
            or metadata.get('source_rate') != 16000 or metadata.get('source_channels') != 1
            or type(metadata.get('source_frames')) is not int or metadata['source_frames'] <= 0):
        raise ValueError('Recorded source/crop provenance differs from the standalone audio contract')
    first, last = metadata.get('first_source_sample'), metadata.get('last_source_sample_exclusive')
    if (type(first) is not int or type(last) is not int or not 0 <= first < last <= metadata['source_frames']
            or last - first != valid_samples or Fraction(str(metadata.get('crop_duration_s'))) != Fraction(valid_samples, 16000)):
        raise ValueError('Exact recorded source sample coordinates and valid-model-input length required')
    member = metadata.get('source_audio_member')
    if (not isinstance(member, str) or not member or '\\' in member or PurePosixPath(member).is_absolute()
            or '..' in PurePosixPath(member).parts or PurePosixPath(member).parts[0] != 'IEMOCAP_full_release'
            or PurePosixPath(member).name != ids[0] + '.wav'):
        raise ValueError('Exact safe utterance member required')
    windows = context.get('windows')
    if (not isinstance(windows, list) or len(windows) != 1 or windows[0].get('mode') != 'full_clip'
            or Fraction(str(windows[0].get('start_s'))) != Fraction(first, 16000)
            or Fraction(str(windows[0].get('end_s'))) != Fraction(last, 16000)):
        raise ValueError('Frozen reference window does not match original sample coordinates')
    return ids[0], metadata, first, last


def verify_original_audio_crop(reference_context, *, original_audio_path, valid_samples):
    """Read the exact recorded PCM crop, without claiming a model or AV binding.

    Metadata must come from an independently selected preparation/trace record.
    This pure function does not authenticate that metadata's parent or prove the
    center-crop policy against the original annotation; the registered producer
    already performs that check. It never finds private paths on its own.
    """
    sample_id, metadata, first, last = _scope(reference_context, valid_samples)
    source = Path(original_audio_path)
    if source.is_symlink() or not source.is_file() or source.name != sample_id + '.wav':
        raise ValueError('One explicit matching regular original WAV file required')
    before = source.stat()
    if before.st_size != metadata['source_audio_bytes'] or not 0 < before.st_size <= MAX_SOURCE_BYTES:
        raise ValueError('Original source byte length differs')
    raw = source.read_bytes()
    after = source.stat()
    if ((before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
            or len(raw) != metadata['source_audio_bytes'] or _digest(raw) != metadata['source_audio_sha256']):
        raise ValueError('Original source bytes or stable size/mtime differ')
    with wave.open(io.BytesIO(raw), 'rb') as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth(), stream.getcomptype()) != (1, 16000, 2, 'NONE'):
            raise ValueError('Original mono 16kHz PCM16 source required')
        frames = stream.getnframes()
        pcm = stream.readframes(frames + 1)
    if frames != metadata['source_frames'] or len(pcm) != frames * 2:
        raise ValueError('Source PCM frame count differs or is truncated')
    excerpt = pcm[first * 2:last * 2]
    if len(excerpt) != valid_samples * 2:
        raise ValueError('Original PCM crop is incomplete')
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(excerpt)
    encoded = buffer.getvalue()
    return dict(schema_version=1, status='verified_original_PCM_crop_media_only', scope='original_reference_only',
        sample_id=sample_id, partition=reference_context['partition'], fold=0,
        audio_data_uri='data:audio/wav;base64,' + base64.b64encode(encoded).decode('ascii'),
        source_audio_sha256=metadata['source_audio_sha256'], excerpt_wav_sha256=_digest(encoded), excerpt_pcm_sha256=_digest(excerpt),
        source_frames=frames, source_audio_bytes=len(raw), first_source_sample=first, last_source_sample_exclusive=last,
        source_start_s=first / 16000, source_end_s=last / 16000, sample_rate=16000, valid_samples=valid_samples,
        duration_s=valid_samples / 16000, playback_time_start_s=0., playback_time_end_s=valid_samples / 16000,
        normalization='none_original_PCM16_preserved', playback_scale=1., sample_values_preserved=True,
        label='原始录音片段（仅参考，未经编辑）', edited_audio_available=False,
        original_recording_playback_provided=True,
        model_media_binding_verified=False, model_parent_verification_performed=False, model_analysis_executed_in_this_attachment=False,
        AV_alignment_verified=False, target_speaker_ROI_verified=False, eligible_as_paired_AV_parent=False,
        verification_scope='exact_source_PCM_crop_and_recorded_audio_window_not_parent_or_AV_authentication')


def _bound_scope(payload, trace, mask, expected):
    # All these checks deliberately precede opening the explicit media file.
    if (not _hex(expected) or payload.get('mode') != 'real_pilot' or payload.get('synthetic_only') is not False
            or not isinstance(payload.get('case_id'), str) or not 0 < len(payload['case_id']) <= 256
            or payload.get('actual_trained_parent_bound') is not True or payload.get('real_cohort_member_verified') is not True
            or payload.get('eligible_as_paired_AV_parent') is not False or payload.get('real_pilot_execution_admitted') is not False
            or payload.get('classes') != ['ang', 'hap', 'neu', 'sad'] or payload.get('protocol_id') != PROTOCOL_ID
            or payload.get('input_modalities') != ['audio'] or payload.get('layer_scope') != 'original_reference_only'
            or payload.get('source_model', {}).get('origin') != 'verified_trained_audio_parent'
            or payload['source_model'].get('model_source_sha256') != MODEL_SOURCE_SHA256):
        raise ValueError('Original recording attachment requires an already fully verified real audio case')
    anchor, reference = payload.get('source_anchor', {}), payload.get('reference', {})
    verdict = anchor.get('real_mode_verification', {})
    context = trace.get('context', {})
    parent = context.get('parent_binding', {})
    if (anchor.get('binding_manifest_sha256') != expected or verdict.get('binding_report_status') != 'observed_real_parent_case_complete'
            or verdict.get('registered_controls_parent_verified') is not True or verdict.get('reference_precision') != 'fp32'
            or verdict.get('reference_device') != 'cpu' or trace.get('precision') != 'fp32' or trace.get('device') != 'cpu'
            or trace.get('trace_id') != reference.get('trace_id') or context.get('trace_id') != reference.get('trace_id')
            or context.get('origin') != 'verified_registered_parent' or trace.get('parent_identity_verified') is not True
            or context.get('time_coordinate') != 'original_utterance_wav_seconds_not_AV_timeline'
            or context.get('AV_alignment_verified') is not False or context.get('target_speaker_ROI_verified') is not False
            or parent.get('synthetic') is not False or parent.get('checkpoint_sha256') != verdict.get('checkpoint_sha256')
            or _digest(_canonical(parent)) != verdict.get('parent_binding_sha256')
            or parent.get('manifest_sha256') != context.get('manifest_sha256')
            or parent.get('split_sha256') != context.get('split_sha256')
            or context.get('manifest_sha256') != verdict.get('original_manifest_sha256')
            or context.get('split_sha256') != verdict.get('original_split_sha256')
            or context.get('model_source_sha256') != MODEL_SOURCE_SHA256
            or payload.get('fold') != context.get('fold') or payload.get('partition') != context.get('partition')
            or context.get('sample_ids') != [payload.get('sample_id')]
            or _digest(_canonical(trace) + b'\n') != anchor.get('reference_trace_files_sha256', {}).get('trace.json')):
        raise ValueError('Original recording must retain the exact verified parent/reference/protocol/source identity')
    for key in ['cpu_admission_sha256', 'cohort_manifest_sha256', 'parent_binding_sha256', 'checkpoint_sha256', 'original_manifest_sha256', 'original_split_sha256']:
        if not _hex(verdict.get(key)):
            raise ValueError('Complete real-case content addresses required')
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.ndim != 1 or not 1600 <= mask.size <= 48000:
        raise ValueError('Exact saved one-dimensional CPU bool audio mask required')
    records = {record.get('name'): record for record in trace.get('records', [])}
    audio_record, mask_record = records.get('input/audio', {}), records.get('input/audio_mask', {})
    valid = int(mask.sum())
    if (mask_record.get('dtype') != 'torch.bool' or mask_record.get('shape') != [1, mask.size]
            or mask_record.get('sha256') != _digest(mask.tobytes())
            or audio_record.get('dtype') != 'torch.float32' or audio_record.get('shape') != [1, mask.size]
            or audio_record.get('sha256') != anchor.get('normalized_reference_input_sha256')
            or not mask[:valid].all() or mask[valid:].any() or valid != payload.get('audio', {}).get('valid_samples')
            or payload['audio'].get('sample_rate') != 16000 or payload['audio'].get('duration_s') != valid / 16000):
        raise ValueError('Original source crop must match the saved reference mask and normalized-input identity')
    sample, metadata, first, last = _scope(context, valid)
    if reference.get('window') != {k: context['windows'][0][k] for k in ['start_s', 'end_s']}:
        raise ValueError('Replay reference window differs from the frozen original source window')
    return context, valid


def build_original_audio_attachment(payload, *, reference_trace, saved_audio_mask, original_audio_path, expected_binding_manifest_sha256):
    """Attach exact original PCM after full real-case verification by the caller.

    This checks that the supplied saved trace/mask and media belong to that
    verified payload. It is not a replacement for the complete case reader or
    an authentication mechanism for arbitrary caller-forged payloads/traces.
    """
    context, valid = _bound_scope(payload, reference_trace, saved_audio_mask, expected_binding_manifest_sha256)
    result = verify_original_audio_crop(context, original_audio_path=original_audio_path, valid_samples=valid)
    result.update(status='source_bound_original_reference_excerpt', case_id=payload['case_id'],
        binding_manifest_sha256=expected_binding_manifest_sha256,
        model_media_binding_verified=True,
        verification_scope='same_verified_real_case_reference_PCM_crop_not_new_parent_or_AV_verification')
    return result
