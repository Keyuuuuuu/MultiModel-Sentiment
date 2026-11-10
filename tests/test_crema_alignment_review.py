import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from verify_crema_media_alignment import overlap_rms_correlation


def test_energy_envelope_uses_aligned_overlap_and_is_gain_invariant():
    rng=np.random.default_rng(2026)
    signal=rng.normal(size=160*60)*np.repeat(np.linspace(.1,2,60),160)
    embedded=np.concatenate([np.zeros(800),signal*3,np.zeros(160)])
    assert overlap_rms_correlation(signal,embedded,-800)>.999999


def test_different_energy_timeline_does_not_pass():
    rng=np.random.default_rng(2026)
    carrier=rng.normal(size=160*60)
    a=carrier*np.repeat(np.linspace(.1,2,60),160)
    b=carrier*np.repeat(np.linspace(2,.1,60),160)
    assert overlap_rms_correlation(a,b,0)<0


def test_empty_overlap_cannot_establish_correspondence():
    with pytest.raises(ValueError,match='Insufficient'):
        overlap_rms_correlation(np.ones(100),np.ones(100),0)
