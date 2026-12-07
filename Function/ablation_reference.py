from dataclasses import dataclass
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np
import pandas as pd
LABELS = (1,2,5)
CLASS_NAMES = {1:"Lymphoma",2:"Leukemia",5:"RMS"}
NAMES = CLASS_NAMES

@dataclass(frozen=True)
class Config:
    data_path:str='spectra1.pkl'
    outdir:str='reviewer3_issue4_original_anchored'
    seeds:tuple=(42,)
    run_mode:str='reference' # reference | ablation | sensitivity
    n_pc:int=8
    bootstrap:int=3000
    verbose:bool=False
    # These are the main original notebook's reference settings; verify against final MS.
    aug1_n_pseudo:int=16
    aug1_n_mix:int=2
    aug1_weights:tuple=(0.3,0.7)
    aug2_n_pseudo:int=16
    aug2_n_mix:int=2
    aug2_pool:int=16
    aug2_K:int=16
    aug2_alpha:float=0.6
    aug3_n_synth:int=3000
    aug3_scale:float=0.6
    aug3_components:int=8
    # sensitivity varies ONLY the original Aug2 function's named parameters
    pool_grid:tuple=(1,4,8,16,32)
    pseudo_grid:tuple=(8,16,32,64)


def _read_data(file):
    df=pd.read_pickle(file)
    if not {'patient','group'}.issubset(df.columns):
        raise ValueError('Input must have patient and group columns.')
    def is_feature(c):
        try:return 800<=float(c)<=4000
        except (ValueError,TypeError):return False
    feat=[c for c in df.columns if is_feature(c)]
    if len(feat)<8:raise ValueError('No spectral wavenumber columns found.')
    X=df[feat].to_numpy(np.float32)
    y=df.group.to_numpy(int)
    pts=df.patient.astype(str).to_numpy()
    if not np.isfinite(X).all():raise ValueError('NaN/inf input spectra.')
    if set(y)!=set(LABELS):raise ValueError('Labels must be {1,2,5}.')
    if df.groupby('patient').group.nunique().max()!=1:raise ValueError('Inconsistent patient class labels.')
    if any(np.sum(pts==p)!=256 for p in pd.unique(pts)):
        raise ValueError('Manuscript Aug1 requires exactly 256 spectra per patient.')
    return X,y,pts,feat


def _scores(group):
    yt=group.true_group.to_numpy(int)
    yp=group.pred_group.to_numpy(int)
    q=group[['prob_1','prob_2','prob_5']].to_numpy(float)
    out={'BA':balanced_accuracy_score(yt,yp),
         'accuracy':accuracy_score(yt,yp),
         'macro_F1':f1_score(yt,yp,labels=LABELS,average='macro',zero_division=0)}
    try:out['macro_AUC']=roc_auc_score(yt,q,labels=LABELS,average='macro',multi_class='ovr')
    except ValueError:out['macro_AUC']=np.nan
    for c in LABELS:
        d=yt==c;out['sensitivity_'+NAMES[c].lower()]=float(np.mean(yp[d]==c)) if d.any() else np.nan
    return out
