"""PyTorch dataset and training-only feature standardisation."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .config import LABEL_TO_INDEX
from .features import extract_file

class AudioFeatureDataset(Dataset):
    def __init__(self, metadata, mean: float=0.0, std: float=1.0, cache_dir: Path|None=None):
        self.metadata=metadata.reset_index(drop=True); self.mean=float(mean); self.std=max(float(std),1e-8)
        self.cache_dir=Path(cache_dir) if cache_dir else None
    def __len__(self): return len(self.metadata)
    def __getitem__(self,index):
        row=self.metadata.iloc[index]
        path=self.cache_dir/f"{row.speaker_id}_{row.label}_{row.intensity}_{int(row.recording_index):02d}.npy" if self.cache_dir else None
        feat=np.load(path) if path and path.is_file() else extract_file(row.file_path)
        x=torch.from_numpy(np.asarray((feat-self.mean)/self.std,dtype=np.float32))
        return x,torch.tensor(LABEL_TO_INDEX[row.label],dtype=torch.long)

def fit_feature_stats(metadata, cache_dir: Path|None=None) -> tuple[float,float]:
    """Stream mean/std from training metadata only, never from held-out splits."""
    n=0; total=0.0; square=0.0
    for row in metadata.itertuples(index=False):
        path=Path(cache_dir)/f"{row.speaker_id}_{row.label}_{row.intensity}_{row.recording_index:02d}.npy" if cache_dir else None
        a=np.load(path) if path and path.is_file() else extract_file(row.file_path)
        a=a.astype(np.float64,copy=False); n+=a.size; total+=a.sum(); square+=np.square(a).sum()
    if n==0: raise ValueError("Cannot fit normalization on empty training data")
    mean=total/n; std=max((square/n-mean*mean)**0.5,1e-8)
    return float(mean),float(std)
