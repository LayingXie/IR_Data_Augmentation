"""Training-only spectral generation, PCA–LDA scoring and EMSC reuse."""
from types import FunctionType
import ast,contextlib,hashlib,io,json,itertools
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist,pdist
from scipy.stats import rankdata,spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import davies_bouldin_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from joblib import Parallel, delayed, parallel_backend
from Function import patient_splits as old
from Function.data_loading import sub, CONFIG
from Function.spectral_enhancement import emsc, preemsc, preemsc_global_training_only
from Function.data_augmentation import augment_data_method1, augment_patient_mean_mixing, augment_data_method2
from Function.source_definitions import fisher_score_multiclass, inter_intra_ratio, c8_adjusted_spearman, generate_aug3_arrays
LABELS=old.LABELS
NAMES=old.CLASS_NAMES
METHODS=('baseline','emsc','pool','aug1','aug2','aug3')
PROBS=[f'prob_{c}' for c in LABELS]
FROZEN=CONFIG/"nested_protocol.json"
def sha(a):
    return hashlib.sha256(a).hexdigest()
def filehash(p):
    with open(p,'rb') as fh:
        return hashlib.file_digest(fh,'sha256').hexdigest()
def ah(a):
    return sha(np.asarray(a).tobytes())
def read(p):
    return json.loads(p.read_text())
def dump(p,o):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(o,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=False))
    t.replace(p)
@lru_cache(None)
def functions():
    return {
        "aug1": augment_data_method1, "aug2": augment_patient_mean_mixing,
        "aug3": augment_data_method2, "emsc": preemsc,
        "Fisher score": fisher_score_multiclass, "Inter/Intra ratio": inter_intra_ratio,
        "Davies-Bouldin index": davies_bouldin_score, "adjusted": c8_adjusted_spearman,
    }


@lru_cache(None)
def dataset():
    X, y, patients, features = old.read_data(sub("data") / "preprocessed_from_pixel.pkl")
    return X, y, patients, features, list(LeaveOneGroupOut().split(X, y, patients))


def score(A,ya,B,ids,npc,rs,c5=False):
    assert 0<npc<=min(A.shape[0]-1,A.shape[1])
    scaler=StandardScaler()
    a=scaler.fit_transform(A); b=scaler.transform(B)
    pca=PCA(n_components=npc,random_state=rs)
    if c5:
        pca.fit(a)
        az=pca.transform(a)
    else:
        az=pca.fit_transform(a)
    model=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(az,ya)
    assert tuple(model.classes_)==LABELS
    votes=model.predict(pca.transform(b))
    prob=model.predict_proba(pca.transform(b))
    out=[]
    for pid in pd.unique(ids):
        mask=ids==pid
        means=prob[mask].mean(axis=0)
        out.append(dict(patient=str(pid),pred_group=int(pd.Series(votes[mask]).value_counts().idxmax()),argmax_group=LABELS[np.argmax(means)],n_test=int(mask.sum()),**dict(zip(PROBS,map(float,means)))))
    return out
def corrected(A,y,p,B,vid,mode):
    if mode=='original':
        return old.apply_fold_emsc(A,y,p,B,vid,functions()['emsc'])
    aa,bb,_=preemsc_global_training_only(A,y,B,pd.DataFrame({'patient':p}),np.arange(len(A)))
    return np.asarray(aa,np.float32),np.asarray(bb,np.float32)
def separability(A,y):
    return {m:float(functions()[m](np.asarray(A,np.float32),y)) for m in ('Fisher score','Inter/Intra ratio','Davies-Bouldin index')}

def fast_aug2(x,y,p,b,q,spec,rs):
    # Original Aug2 draw order: train pools, then class/block/row/source, then test pools.
    K,P,M,N,alpha=(spec[k] for k in ('K','pool_size','n_mix','n_pseudo','alpha'))
    rng=np.random.default_rng(rs)
    def pool(v):
        return np.stack([v[rng.choice(len(v),P,replace=len(v)<P)].mean(0) for _ in range(K)])
    patients=sorted(set(p),key=lambda pid:(y[np.flatnonzero(p==pid)[0]],pid))
    truth=np.array([y[np.flatnonzero(p==pid)[0]] for pid in patients])
    cube=np.stack([pool(x[p==pid]) for pid in patients])
    R=cube.reshape(-1,x.shape[1])
    normalized=np.stack([v/np.linalg.norm(v) for v in R]).reshape(cube.shape)
    mixed=[];source=[];names=[]
    for c in LABELS:
        members=np.flatnonzero(truth==c)
        pairs=[];weights=[];inds=[]
        for i in range(N):
            pairs.append(rng.choice(members,M,replace=False))
            weights.append(rng.dirichlet(np.ones(M)*alpha))
            inds.append([[rng.integers(K) for _ in range(M)] for _ in range(K)])
        pairs=np.array(pairs);weights=np.array(weights);inds=np.array(inds)
        v=normalized[pairs[:,None,:],inds]
        mixed.append(np.sum(v*weights[:,None,:,None],axis=2).reshape(N*K,-1).astype(np.float32))
        names.extend(np.repeat([f'PMix_G{c}_{j}' for j in range(N)],K))
        source.extend(np.asarray(patients)[pairs].tolist())
    B=np.concatenate([pool(b[q==pid]) for pid in sorted(set(q))])
    ids=np.repeat(sorted(set(q)),K)
    return np.concatenate([R,*mixed]),np.concatenate([np.repeat(truth,K),np.repeat(LABELS,N*K)]),np.concatenate([np.repeat(patients,K),names]),B,ids,source

class RNGFactory:
    def __init__(self,trace):
        self.trace=trace
    def default_rng(self,seed):
        return self.trace

class TracedNumpy:
    def __init__(self,trace):
        self.random=RNGFactory(trace)
    def __getattr__(self,key):
        return getattr(np,key)

class ChoiceTrace:
    def __init__(self,rs):
        self.rng=np.random.default_rng(rs)
        self.chosen=[]
    def choice(self,*args,**kw):
        out=self.rng.choice(*args,**kw)
        self.chosen.append(out.tolist())
        return out
    def __getattr__(self,k):
        return getattr(self.rng,k)

def generate(method,params,tr,te,rs,direct=False):
    X,y,p,f,_=dataset()
    x,yt,pt,b,q=X[tr],y[tr],p[tr],X[te],p[te]
    base='aug2' if method=='pool' else 'baseline' if method=='emsc' else method
    source=[]
    if base=='baseline':
        A,ya,pa,B,ids=x,yt,pt,b,q
    elif base=='aug2' and not direct:
        A,ya,pa,B,ids,source=fast_aug2(x,yt,pt,b,q,params,rs)
    elif base=='aug3' and not direct:
        S,source=generate_aug3_arrays(pd.DataFrame(x,columns=f),pd.Series(yt),pd.Series(pt),params['n_synth'],rs,params['noise_scale'],params['n_components'])
        labels=np.repeat(LABELS,params['n_synth'])
        names=[f'M2_G{c}_{i}_base{src}' for (c,i),src in zip(itertools.product(LABELS,range(params['n_synth'])),source)]
        A,ya,pa,B,ids=np.concatenate([x,S]),np.concatenate([yt,labels]),np.concatenate([pt,names]),b,q
    else:
        funcs=functions()
        if base=='aug1':
            from types import FunctionType
            trace=ChoiceTrace(rs)
            original=funcs['aug1']
            audited=FunctionType(original.__code__,{**original.__globals__,'np':TracedNumpy(trace)},original.__name__,original.__defaults__)
            funcs={**funcs,'aug1':audited}
        A,ya,pa,B,ids=old.original_augment_batch(base,params,x,yt,pt,b,q,f,rs,funcs)
        if base=='aug1':
            assert len(trace.chosen)==3*params['n_pseudo']
            for c, picks in zip(np.repeat(LABELS,params['n_pseudo']),trace.chosen):
                source.extend(pd.unique(pt[yt==c])[picks].tolist())
    real=np.isin(pa,np.unique(pt))
    assert set(pt).isdisjoint(q) and set(ids)==set(q)
    assert not set(pa).intersection(q)
    assert set(np.asarray(source).ravel()).issubset(set(pt))
    assert np.isfinite(A).all() and np.isfinite(B).all()
    expect={'baseline':0,'aug1':3*params.get('n_pseudo',0)*256,'aug2':3*params.get('n_pseudo',0)*params.get('K',0),'aug3':3*params.get('n_synth',0)}[base]
    assert sum(~real)==expect
    assert sum(real)==(len(np.unique(pt))*params['K'] if base=='aug2' else len(tr))
    return A,ya,pa,B,ids,real,source


def memoized_emsc(A,y,p,B,vid,mode,whole_fold):
    key=(mode,ah(A),ah(y),tuple(p),ah(B),tuple(vid),filehash(FROZEN))
    if key in whole_fold:
        return whole_fold[key]
    if mode=='global':
        value=corrected(A,y,p,B,vid,mode)
    else:
        fn=functions()['emsc']
        training_cache={}
        def wrapped(x,**kw):
            if kw['reference'] is None:
                return emsc(x,**kw)
            key=(ah(x),ah(kw['reference']),ah(kw['interferent']),kw['degree'])
            if key not in training_cache:
                training_cache[key]=emsc(x,**kw)
            return training_cache[key]
        original=FunctionType(fn.__code__,{**fn.__globals__,'emsc':wrapped},fn.__name__,fn.__defaults__)
        value=old.apply_fold_emsc(A,y,p,B,vid,original)
    whole_fold[key]=value
    return value
