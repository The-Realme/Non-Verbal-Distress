import numpy as np
from silentcare_audio.config import FEATURES
from silentcare_audio.features import logmel_from_waveform

def test_logmel_has_fixed_finite_shape():
    rng=np.random.default_rng(7)
    feat=logmel_from_waveform(rng.normal(0,.01,FEATURES.samples).astype(np.float32))
    assert feat.shape==(1,64,126)
    assert feat.dtype==np.float32
    assert np.isfinite(feat).all()
