"""Evaluation metric, confusion-matrix, and error table helpers."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix,f1_score,precision_recall_fscore_support
from .config import LABELS

def evaluate_predictions(y_true,y_pred,labels=LABELS) -> dict:
    ids=list(range(len(labels)))
    report=classification_report(y_true,y_pred,labels=ids,target_names=list(labels),output_dict=True,zero_division=0)
    p,r,f,_=precision_recall_fscore_support(y_true,y_pred,labels=ids,zero_division=0)
    return {"accuracy":accuracy_score(y_true,y_pred),"balanced_accuracy":balanced_accuracy_score(y_true,y_pred),
        "macro_precision":float(np.mean(p)),"macro_recall":float(np.mean(r)),"macro_f1":float(np.mean(f)),
        "weighted_f1":f1_score(y_true,y_pred,average="weighted",zero_division=0),"per_class":report,
        "confusion_matrix":confusion_matrix(y_true,y_pred,labels=ids)}

def misclassified_table(metadata,y_true,y_pred,labels=LABELS) -> pd.DataFrame:
    return pd.DataFrame([{"true_label":labels[int(t)],"predicted_label":labels[int(p)],
        "speaker_id":metadata.iloc[i].speaker_id,"filename":metadata.iloc[i].filename}
        for i,(t,p) in enumerate(zip(y_true,y_pred)) if t!=p])

def intensity_breakdown(metadata,y_true,y_pred,labels=LABELS) -> pd.DataFrame:
    """Report accuracy and macro-F1 by the original intensity labels."""
    rows=[]
    for intensity in ("low","moderate","strong","peak"):
        mask=metadata.intensity.to_numpy()==intensity
        yt=np.asarray(y_true)[mask]; yp=np.asarray(y_pred)[mask]
        rows.append({"intensity":intensity,"support":int(mask.sum()),
            "accuracy":accuracy_score(yt,yp) if len(yt) else np.nan,
            "macro_f1":f1_score(yt,yp,labels=list(range(len(labels))),average="macro",zero_division=0) if len(yt) else np.nan})
    return pd.DataFrame(rows)
