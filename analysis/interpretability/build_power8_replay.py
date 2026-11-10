"""Export one verified saved power8 case as an immutable offline replay.

The binding entry point verifies through the payload producer. The rendering
entry point accepts an already verified payload plus its explicit external
content address; it does not repeat verification or execute a model.
"""
import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import re
import wave

from .trace_recorder import IEMOCAP_AUDIO_ONLY_CONTRACT,canonical,sha

MARKER="__POWER8_REPLAY_PAYLOAD__"
MAX_VIEW_BYTES=1_000_000  # Existing engineering exports keep their old bound.
# The producer already caps payloads at 2MiB. A real 3-second / 48000-sample
# case needs bounded template/JSON-escaping overhead beyond the legacy bound.
REAL_MAX_VIEW_BYTES=2*1024*1024+128*1024
CONDITIONS=["original","identity_clone","target","low","random"]


def _hex(value):return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def _original_audio_scope(payload):
    """Validate an embedded, previously source-bound original excerpt, without reopening files."""
    original=payload.get('original_audio')
    audio=payload.get('audio',{})
    media=payload.get('media_status',{})
    supplied=audio.get('original_recording_playback_provided',False)
    if original is None:
        if supplied is not False:raise ValueError('Original recording flag requires its source-bound excerpt')
        return False
    if payload.get('mode')!='real_pilot' or supplied is not True:
        raise ValueError('Only a verified real case may attach its original recording')
    first,last=original.get('first_source_sample'),original.get('last_source_sample_exclusive')
    valid,rate=audio.get('valid_samples'),audio.get('sample_rate')
    if (original.get('status')!='source_bound_original_reference_excerpt' or original.get('scope')!='original_reference_only'
            or original.get('model_media_binding_verified') is not True or original.get('model_parent_verification_performed') is not False
            or original.get('sample_id')!=payload.get('sample_id') or original.get('case_id')!=payload.get('case_id')
            or original.get('binding_manifest_sha256')!=payload['source_anchor']['binding_manifest_sha256']
            or original.get('edited_audio_available') is not False or original.get('AV_alignment_verified') is not False
            or original.get('normalization')!='none_original_PCM16_preserved'
            or original.get('playback_scale')!=1. or original.get('sample_values_preserved') is not True
            or original.get('original_recording_playback_provided') is not True
            or media.get('original_audio')!='source_bound_original_reference_excerpt' or media.get('video')!='not_provided'
            or media.get('AV_alignment_verified') is not False or media.get('target_speaker_ROI_verified') is not False
            or type(first) is not int or type(last) is not int or not 0<=first<last
            or type(valid) is not int or not 1<=valid<=48000 or last-first!=valid or rate!=16000
            or original.get('valid_samples')!=valid or original.get('sample_rate')!=rate
            or any(not _hex(original.get(k)) for k in ['source_audio_sha256','excerpt_wav_sha256','excerpt_pcm_sha256'])):
        raise ValueError('Original recording must retain its same-case reference identity, exact PCM range and scope')
    for key,value in [('source_start_s',first/rate),('source_end_s',last/rate),('duration_s',valid/rate)]:
        actual=original.get(key)
        if type(actual) not in (float,int) or not math.isfinite(actual) or abs(actual-value)>1e-12:
            raise ValueError('Original recording sample and time coordinates differ')
    anchor={key:original[key] for key in ['source_audio_sha256','excerpt_wav_sha256','excerpt_pcm_sha256',
        'first_source_sample','last_source_sample_exclusive']}
    if payload['source_anchor'].get('original_audio')!=anchor:
        raise ValueError('Original recording anchor differs from its verified cached excerpt')
    uri=original.get('audio_data_uri')
    if not isinstance(uri,str) or not uri.startswith('data:audio/wav;base64,') or len(uri)>150000:
        raise ValueError('One bounded embedded original PCM WAV excerpt required')
    try:
        raw=base64.b64decode(uri.split(',',1)[1],validate=True)
        with wave.open(io.BytesIO(raw),'rb') as wav:
            if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate(),wav.getnframes(),wav.getcomptype())!=(1,2,rate,valid,'NONE'):
                raise ValueError('Original excerpt PCM schema differs')
            pcm=wav.readframes(valid)
    except (ValueError,EOFError,wave.Error) as error:
        raise ValueError('Valid original recording PCM16 WAV required') from error
    if (len(pcm)!=valid*2 or hashlib.sha256(raw).hexdigest()!=original['excerpt_wav_sha256']
            or hashlib.sha256(pcm).hexdigest()!=original['excerpt_pcm_sha256']):
        raise ValueError('Embedded original recording WAV or PCM bytes differ')
    return True


def _render_scope(payload,expected_manifest_sha256,expected_payload_sha256=None):
    if not isinstance(expected_manifest_sha256,str) or re.fullmatch("[0-9a-f]{64}",expected_manifest_sha256) is None:
        raise ValueError("Explicit lowercase external binding manifest SHA256 required")
    mode=payload.get('mode')
    if (mode not in {'synthetic_engineering','real_pilot'} or payload.get("eligible_as_paired_AV_parent") is not False
            or payload.get("classes")!=["ang","hap","neu","sad"]
            or payload.get("layer_scope")!="original_reference_only"
            or payload.get("source_anchor",{}).get("binding_manifest_sha256")!=expected_manifest_sha256
            or not isinstance(payload.get("case_id"),str) or not payload["case_id"]
            or not isinstance(payload.get("reference",{}).get("trace_id"),str)
            or [c.get("condition") for c in payload.get("conditions",[])]!=CONDITIONS):
        raise ValueError("One explicitly anchored four-class saved replay with all five conditions required")
    if mode=='synthetic_engineering':
        if (payload.get('synthetic_only') is not True or payload.get('actual_trained_parent_bound') is not False
                or any(payload.get(key,False) is not False for key in ['real_cohort_member_verified','real_pilot_execution_admitted',
                    'formal_method_proven','explanation_faithfulness_verified','human_emotion_causality_verified'])):
            raise ValueError('Synthetic replay cannot be promoted to a trained parent by relabeling')
    else:
        verified=payload.get('source_anchor',{}).get('real_mode_verification',{})
        model=payload.get('source_model',{});audio=payload.get('audio',{});attr=payload.get('attribution',{})
        if (payload.get('synthetic_only') is not False or payload.get('actual_trained_parent_bound') is not True
                or payload.get('real_cohort_member_verified') is not True or payload.get('partition') not in {'train','val'}
                or payload.get('fold')!=0 or type(payload.get('fold')) is not int or payload.get('dataset')!='iemocap'
                or payload.get('protocol_id')!=IEMOCAP_AUDIO_ONLY_CONTRACT['protocol_id'] or payload.get('input_modalities')!=['audio']
                or payload.get('real_pilot_execution_admitted') is not False or payload.get('formal_method_proven') is not False
                or payload.get('explanation_faithfulness_verified') is not False
                or payload.get('human_emotion_causality_verified') is not False
                or verified.get('binding_report_status')!='observed_real_parent_case_complete'
                or verified.get('registered_controls_parent_verified') is not True
                or not all(_hex(verified.get(key)) for key in ['cpu_admission_sha256','cohort_manifest_sha256',
                    'original_manifest_sha256','original_split_sha256','parent_binding_sha256','checkpoint_sha256'])
                or verified.get('reference_precision')!='fp32' or verified.get('reference_device')!='cpu'
                or model.get('origin')!='verified_trained_audio_parent' or not _hex(model.get('model_source_sha256'))
                or not isinstance(model.get('label'),str) or not model['label']
                or payload.get('reference',{}).get('layer_scope')!='original_reference_only'
                or audio.get('per_condition_renormalization') is not False
                or audio.get('playback_scaling')!='one_original_input_peak_scale_shared_by_all_conditions'
                or attr.get('scope')!='original_input_only' or attr.get('absolute_value_normalization_performed') is not False
                or attr.get('not_contribution_percent') is not True):
            raise ValueError('Real replay requires complete registered parent/cohort/source/CPU/reference scope verdicts')
        if not _hex(expected_payload_sha256):
            raise ValueError('Real cached replay requires an external canonical payload SHA256 from its verified export')
    digest=hashlib.sha256(canonical(payload)).hexdigest()
    if expected_payload_sha256 is not None and (not _hex(expected_payload_sha256) or digest!=expected_payload_sha256):
        raise ValueError('External canonical payload SHA256 differs; a binding label alone cannot authenticate a cache')
    _original_audio_scope(payload)
    for condition in payload["conditions"]:
        if (not isinstance(condition.get("audio_data_uri"),str) or not condition["audio_data_uri"].startswith("data:audio/wav;base64,")
                or condition.get("layers_available") is not (condition["condition"]=="original")
                or mode=='real_pilot' and (condition.get('edited_layers_recorded') is not False
                    or condition.get('edited_attribution_recorded') is not False)):
            raise ValueError("Only embedded saved-condition WAVs and original-reference layers accepted")
    target=payload.get("fixed_target_index")
    if type(target) is not int or not 0<=target<4 or payload.get("fixed_target_class")!=payload["classes"][target]:
        raise ValueError("Fixed target must retain the exact four-class index")
    canonical(payload)


def render_power8_replay(payload,output,*,expected_manifest_sha256,expected_payload_sha256=None):
    """Render an already verified cache. Real caches additionally need an external canonical-byte pin.

    The pin must come from the original verified export receipt. This renderer
    does not authenticate arbitrary self-asserted metadata or reopen a parent.
    """
    output=Path(output)
    if output.exists():raise FileExistsError("Saved replay exports are immutable; choose a new output")
    _render_scope(payload,expected_manifest_sha256,expected_payload_sha256)
    template_path=Path(__file__).with_name("power8_replay_viewer.html")
    template=template_path.read_text("utf-8")
    if template.count(MARKER)!=1:raise ValueError("Exactly one power8 replay payload marker required")
    encoded=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    # application/json is still a raw-text script: prevent HTML end-tag parsing.
    for value,replacement in (("&","\\u0026"),("<","\\u003c"),(">","\\u003e"),("\u2028","\\u2028"),("\u2029","\\u2029")):
        encoded=encoded.replace(value,replacement)
    content=template.replace(MARKER,encoded).encode("utf-8")
    limit=REAL_MAX_VIEW_BYTES if payload['mode']=='real_pilot' else MAX_VIEW_BYTES
    if len(content)>=limit:
        raise ValueError("Real offline replay exceeds its bounded payload-plus-template allowance" if payload['mode']=='real_pilot'
            else "Offline replay must stay below one million bytes")
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("xb") as stream:stream.write(content)
    if output.read_bytes()!=content:raise ValueError("Replay output byte readback differs")
    return dict(output=str(output.resolve()),bytes=len(content),sha256=sha(output),template_sha256=sha(template_path),
        payload_sha256=hashlib.sha256(canonical(payload)).hexdigest(),case_id=payload["case_id"],sample_id=payload["sample_id"],
        trace_id=payload["reference"]["trace_id"],binding_manifest_sha256=expected_manifest_sha256,
        rendering_scope="already_verified_payload_render_only_no_case_reverification",model_execution_performed=False,
        network_access_performed=False,synthetic_only=payload['synthetic_only'],actual_trained_parent_bound=payload['actual_trained_parent_bound'],
        real_cohort_member_verified=payload.get('real_cohort_member_verified',False),mode=payload['mode'],
        canonical_payload_pin_checked=expected_payload_sha256 is not None,
        eligible_as_paired_AV_parent=False,original_audio_playback_provided=payload.get('audio',{}).get('original_recording_playback_provided',False),
        original_audio_source_sha256=payload.get('original_audio',{}).get('source_audio_sha256') if payload.get('original_audio') else None)


def build_power8_replay(binding_directory,output,*,expected_manifest_sha256,manifest=None,splits=None,original_audio_path=None):
    """Strict one-call binding verification/export for new CLI consumers."""
    output_path,binding_path=Path(output).resolve(),Path(binding_directory).resolve()
    if output_path.is_relative_to(binding_path):raise ValueError("A replay cannot be written into its immutable source binding")
    if output_path.exists():raise FileExistsError("Saved replay exports are immutable; choose a new output")
    from .power8_replay_payload import build_power8_replay_payload
    kwargs=dict(expected_manifest_sha256=expected_manifest_sha256)
    if manifest is not None:kwargs['manifest']=manifest
    if splits is not None:kwargs['splits']=splits
    if original_audio_path is not None:kwargs['original_audio_path']=original_audio_path
    payload=build_power8_replay_payload(binding_directory,**kwargs)
    result=render_power8_replay(payload,output_path,expected_manifest_sha256=expected_manifest_sha256,
        expected_payload_sha256=hashlib.sha256(canonical(payload)).hexdigest())
    result["rendering_scope"]="verified_binding_to_embedded_offline_replay"
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding",required=True);parser.add_argument("--expected-manifest-sha256",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument('--manifest');parser.add_argument('--splits');parser.add_argument('--original-audio')
    args=parser.parse_args()
    print(json.dumps(build_power8_replay(args.binding,args.output,expected_manifest_sha256=args.expected_manifest_sha256,
        manifest=args.manifest,splits=args.splits,original_audio_path=args.original_audio),ensure_ascii=False))
