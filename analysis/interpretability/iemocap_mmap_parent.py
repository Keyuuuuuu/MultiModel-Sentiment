"""Explicit CPU-only mmap/meta/assign loader candidate for an exact A000 parent.

This module does not authenticate a parent or admit resources. The strict
capture adapter still verifies every original run/checkpoint metadata field
before calling the materializer. It never fetches pretrained assets.
"""
import hashlib
import json
import os
from pathlib import Path

import torch
from transformers import WavLMConfig,WavLMModel
import avemotion.models as model_source

PROFILE_ID='mmap_meta_assign_cpu_v1'
REVISION='c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c'
BACKBONE_CONFIG_SHA256='a3d8fe831aaf63d725b54a8ac36f3549cd4365c5086774b2c89cabbc6f9e129d'
MODEL_SOURCE_SHA256='f8a30473570a67039c47f4a70978d2ba93106f02e135e8f38935d942d8cd0952'
WINDOWS_TORCH_SERIALIZATION_SHA256='4ad11bac3add4bfd7bb0fcbde3370999a708e40a78f41c2a1a3c79927148bdda'

def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def validate_mmap_loading_profile(binding,cfg,*,device):
    """Validate only explicit profile/config bytes, before checkpoint load."""
    profile=binding.get('analysis_loading_profile')
    required={'profile_id','backbone_config_path','backbone_config_sha256','backbone_revision'}
    if (not isinstance(profile,dict) or set(profile)!=required or profile.get('profile_id')!=PROFILE_ID
            or profile.get('backbone_revision')!=REVISION or profile.get('backbone_config_sha256')!=BACKBONE_CONFIG_SHA256
            or binding.get('synthetic') is not False or str(device)!='cpu'
            or cfg.get('model',{}).get('pretrained_name')!='microsoft/wavlm-large'
            or cfg['model'].get('revision')!=REVISION or cfg['model'].get('variant')!='a0'
            or not isinstance(profile.get('backbone_config_path'),str) or not profile['backbone_config_path']):
        raise ValueError('Exact explicit real A000 CPU mmap loading profile required')
    if torch.get_num_threads()!=1:raise ValueError('CPU mmap parent loading requires one Torch thread')
    if _sha(model_source.__file__)!=MODEL_SOURCE_SHA256:raise ValueError('Original AudioBranch source differs from reviewed mmap profile')
    path=Path(profile['backbone_config_path'])
    if path.is_symlink() or not path.is_file() or path.stat().st_size>65536 or _sha(path)!=BACKBONE_CONFIG_SHA256:
        raise ValueError('Exact independently fixed backbone architecture JSON bytes required')
    before=path.stat();raw=path.read_bytes();after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or hashlib.sha256(raw).hexdigest()!=BACKBONE_CONFIG_SHA256:
        raise ValueError('Backbone architecture JSON changed while reading')
    value=json.loads(raw.decode('utf-8'))
    expected=dict(model_type='wavlm',hidden_size=1024,num_hidden_layers=24,feat_extract_norm='layer',torch_dtype='float32')
    if any(value.get(k)!=v for k,v in expected.items()):raise ValueError('Pinned WavLM-Large architecture differs')
    return value,dict(profile_id=PROFILE_ID,backbone_config_sha256=BACKBONE_CONFIG_SHA256,backbone_revision=REVISION,
        loader_source_sha256=_sha(__file__),model_source_sha256=MODEL_SOURCE_SHA256,
        construction='original_AudioBranch_with_WavLMModel_from_exact_config_on_meta',
        state_loading='strict_assign_from_CPU_mapped_full_trained_checkpoint',
        pretrained_weights_loaded=False,network_or_HF_cache_action=False,
        raw_config_name_or_path=value.get('_name_or_path'),raw_config_transformers_version=value.get('transformers_version'),
        config_IO_metadata_policy='raw_configuration_values_preserved_not_from_pretrained_name_or_path_rewrite',
        historical_BF16_probability_reproduced=False)

def private_mmap_details():
    """Check the reviewed private-map route; Windows has no MAP_PRIVATE flag API."""
    serialization=torch.serialization
    source_sha=_sha(serialization.__file__)
    if os.name=='nt':
        # In the installed 2.10 Windows source torch.load sets shared=False
        # directly; MAP_PRIVATE and MAP_SHARED are both None and comparing
        # those constants would falsely claim an option had been checked.
        if (not torch.__version__.split('+')[0].startswith('2.10.')
                or source_sha!=WINDOWS_TORCH_SERIALIZATION_SHA256 or not serialization.IS_WINDOWS):
            raise ValueError('Reviewed Windows torch.load private mmap implementation required')
        mode='reviewed_torch_2_10_Windows_shared_false_branch'
    else:
        private=getattr(serialization,'MAP_PRIVATE',None)
        if private is None or serialization.get_default_mmap_options()!=private:
            raise ValueError('Explicit MAP_PRIVATE default required for checkpoint mapping')
        mode='verified_MAP_PRIVATE_default'
    return dict(mmap_private_mode=mode,torch_version=torch.__version__,torch_serialization_source_sha256=source_sha)

def load_private_mapped_checkpoint(path):
    """CPU storage mapping only; callers must inspect complete metadata before building a model."""
    details=private_mmap_details()
    payload=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    return payload,details

def materialize_mmap_audio_parent(load_cfg,backbone_cfg,state_dict):
    """Mechanism only, not parent admission. Also exercised with a tiny WavLM unit model."""
    if not isinstance(state_dict,dict) or not state_dict:raise ValueError('One complete named trained state dict required')
    for name,value in state_dict.items():
        if not isinstance(name,str) or not isinstance(value,torch.Tensor) or value.is_meta or value.device.type!='cpu' or value.dtype!=torch.float32:
            raise ValueError('Complete CPU FP32 tensor state required before meta construction')
    with torch.random.fork_rng(devices=[]):
        with torch.device('meta'):
            backbone=WavLMModel(WavLMConfig.from_dict(dict(backbone_cfg)))
            model=model_source.AudioBranch(dict(load_cfg),4,backbone=backbone)
    incompatible=model.load_state_dict(state_dict,strict=True,assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:raise ValueError('Strict trained state did not fully materialize')
    model.requires_grad_(False).eval()
    observed=model.state_dict()
    if set(observed)!=set(state_dict):raise ValueError('Materialized model tensor names differ from trained state')
    for name,value in list(model.named_parameters())+list(model.named_buffers()):
        if value.is_meta or value.device.type!='cpu' or value.dtype!=torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError('All persistent/nonpersistent model tensors must materialize finite CPU FP32')
    if any(observed[name].untyped_storage().data_ptr()!=state_dict[name].untyped_storage().data_ptr() for name in observed):
        raise ValueError('assign=True must retain mapped parameter storage without a duplicate model copy')
    if model.variant!='a0' or any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Original frozen A0 eval class required after mapped loading')
    return model,dict(state_tensor_count=len(observed),state_numel=sum(t.numel() for t in observed.values()),
        all_parameters_and_buffers_materialized=True,all_parameters_and_buffers_finite_CPU_FP32=True,
        mapped_state_storages_retained_without_duplicate_copy=True,optimizer_or_training_state_loaded=False)
