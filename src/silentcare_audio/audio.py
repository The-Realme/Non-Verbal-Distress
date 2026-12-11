"""Deterministic waveform load, resampling, padding, and centre cropping."""
from pathlib import Path
import warnings
import librosa
import numpy as np
from .config import FEATURES, FeatureConfig

def load_waveform(path: str | Path, config: FeatureConfig = FEATURES) -> np.ndarray:
    """Load mono float audio at target rate, fixed to duration without peak normalisation."""
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(f"Audio file does not exist: {path}")
    y,_=librosa.load(path,sr=config.sample_rate,mono=True)
    if y.size > config.samples:
        warnings.warn(f"Centre-cropping long recording ({y.size/config.sample_rate:.2f}s): {path.name}",RuntimeWarning)
        start=(y.size-config.samples)//2; y=y[start:start+config.samples]
    elif y.size < config.samples:
        y=np.pad(y,(0,config.samples-y.size),mode="constant")
    return np.asarray(y,dtype=np.float32)
