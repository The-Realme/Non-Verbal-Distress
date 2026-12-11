"""Single-file prediction using checkpointed preprocessing and normalisation."""
from pathlib import Path
import torch
from .audio import load_waveform
from .config import FeatureConfig,LABELS
from .features import logmel_from_waveform
from .model import LogMelCNN

def predict_wav(path: str|Path,checkpoint_path: str|Path,device=None) -> dict:
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    config_fields=FeatureConfig.__dataclass_fields__
    cfg={k:v for k,v in checkpoint["feature_config"].items() if k in config_fields}
    config=FeatureConfig(**cfg); mapping=checkpoint["label_mapping"]; ordered=sorted(mapping,key=mapping.get)
    if ordered!=list(LABELS): raise ValueError(f"Checkpoint class order differs: {ordered}")
    norm=checkpoint.get("normalization") or {}; mean=float(norm.get("mean",0)); std=max(float(norm.get("std",1)),1e-8)
    model=LogMelCNN(num_classes=len(mapping)); model.load_state_dict(checkpoint["model_state"])
    device=device or torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device).eval()
    x=(logmel_from_waveform(load_waveform(path,config),config)-mean)/std
    with torch.no_grad(): probs=torch.softmax(model(torch.from_numpy(x).unsqueeze(0).to(device)),dim=1)[0].cpu().numpy()
    return {"predicted_category":ordered[int(probs.argmax())],"probabilities":{k:float(probs[i]) for i,k in enumerate(ordered)}}
