"""Training loop implementation; importing this module does not start training."""
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, f1_score
from .config import FEATURES,LABEL_TO_INDEX

def seed_everything(seed: int=42) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def choose_device() -> torch.device:
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"Selected device: {device}"); return device

def fit(model,train_loader,validation_loader,*,epochs=40,lr=3e-4,weight_decay=1e-4,patience=8,device=None,
        checkpoint_path=Path("models/best_checkpoint.pt"),history_path=Path("reports/training_history.csv"),
        label_mapping=LABEL_TO_INDEX,feature_config=FEATURES,normalization=None,checkpoint_metadata=None):
    """Run Adam epochs with validation macro-F1 selection and early stopping."""
    device=device or choose_device(); model.to(device); loss_fn=nn.CrossEntropyLoss()
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=weight_decay)
    checkpoint_path=Path(checkpoint_path); history_path=Path(history_path)
    checkpoint_path.parent.mkdir(parents=True,exist_ok=True); history_path.parent.mkdir(parents=True,exist_ok=True)
    best=-1.0; stale=0; history=[]
    for epoch in range(1,epochs+1):
        model.train(); train_losses=[]
        for x,y in tqdm(train_loader,desc=f"Epoch {epoch}/{epochs}",leave=False):
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y); loss.backward(); opt.step(); train_losses.append(loss.item())
        model.eval(); val_losses=[]; truth=[]; pred=[]
        with torch.no_grad():
            for x,y in validation_loader:
                logits=model(x.to(device)); val_losses.append(loss_fn(logits,y.to(device)).item())
                truth.extend(y.tolist()); pred.extend(logits.argmax(1).cpu().tolist())
        if not truth:
            raise ValueError("Validation loader is empty; cannot select a checkpoint")
        macro=f1_score(truth,pred,labels=list(range(len(label_mapping))),average="macro",zero_division=0)
        row={"epoch":epoch,"train_loss":float(np.mean(train_losses)),"validation_loss":float(np.mean(val_losses)),
             "validation_accuracy":float(accuracy_score(truth,pred)),"validation_macro_f1":float(macro)}
        history.append(row); pd.DataFrame(history).to_csv(history_path,index=False); print(row)
        if macro>best:
            best=macro; stale=0
            checkpoint={"model_state":model.state_dict(),"label_mapping":dict(label_mapping),"feature_config":feature_config.to_dict(),
                "normalization":normalization,"epoch":epoch,"validation_macro_f1":macro,
                "validation_accuracy":row["validation_accuracy"]}
            if checkpoint_metadata:
                checkpoint.update(checkpoint_metadata)
            torch.save(checkpoint,checkpoint_path)
        else:
            stale+=1
            if stale>=patience: print("Early stopping."); break
    return pd.DataFrame(history)
