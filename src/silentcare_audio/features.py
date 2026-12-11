"""Fixed-shape log-Mel extraction and transparent NPY caching."""
from pathlib import Path
import json
import librosa
import numpy as np
from tqdm import tqdm
from .audio import load_waveform
from .config import CACHE_DIR, FEATURES, FeatureConfig

def logmel_from_waveform(y: np.ndarray, config: FeatureConfig = FEATURES) -> np.ndarray:
    """Return [1, mel, time] dB values using a fixed power reference of 1.0."""
    if y.ndim != 1 or y.size != config.samples: raise ValueError(f"Expected waveform ({config.samples},), got {y.shape}")
    mel=librosa.feature.melspectrogram(y=y,sr=config.sample_rate,n_fft=config.n_fft,hop_length=config.hop_length,
        n_mels=config.n_mels,fmin=config.fmin,fmax=config.fmax,power=config.power,center=config.center)
    db=librosa.power_to_db(mel,ref=config.db_reference,top_db=None)
    target=config.time_frames
    if db.shape[1] > target: db=db[:,:target]
    elif db.shape[1] < target: db=np.pad(db,((0,0),(0,target-db.shape[1])))
    return db[np.newaxis].astype(np.float32,copy=False)

def extract_file(path: str | Path, config: FeatureConfig = FEATURES) -> np.ndarray:
    return logmel_from_waveform(load_waveform(path,config),config)

def cache_features(metadata, cache_dir: Path = CACHE_DIR, config: FeatureConfig = FEATURES) -> list[Path]:
    """Write filename-keyed NPY features and config manifest."""
    cache_dir=Path(cache_dir); cache_dir.mkdir(parents=True,exist_ok=True); out=[]
    for row in tqdm(metadata.itertuples(index=False),total=len(metadata),desc="Extracting log-Mel"):
        dest=cache_dir/f"{row.speaker_id}_{row.label}_{row.intensity}_{row.recording_index:02d}.npy"
        np.save(dest,extract_file(row.file_path,config)); out.append(dest)
    manifest={"feature_config":config.to_dict(),"count":len(out),"format":"npy [1, mel, time]"}
    (cache_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return out

def validate_cache(cache_dir: Path = CACHE_DIR, config: FeatureConfig = FEATURES) -> None:
    manifest=Path(cache_dir)/"manifest.json"
    if not manifest.is_file(): raise FileNotFoundError(f"Feature cache manifest missing: {manifest}")
    saved=json.loads(manifest.read_text(encoding="utf-8"))
    if saved.get("feature_config") != config.to_dict(): raise ValueError("Feature cache config is stale; regenerate it.")
