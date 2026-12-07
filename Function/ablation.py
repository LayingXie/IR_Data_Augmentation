"""Rerun the manuscript's A, B and C ablation panels across their own protocols."""
import argparse
import ast
from dataclasses import replace
from pathlib import Path
import contextlib
from functools import lru_cache
import io
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from Function.data_loading import sha, sub, write_json
from Function.validation import input_matrix, frozen_config, classify_rows, to_predictions, aggregate, measures
from Function import training as core
from Function.ablation_reference import Config as Anchor
from Function.ablation_rng import Config as AugConfig, _aug1_rng_replay
from Function.ablation_inputs import _as_common
from Function.ablation_prototypes import augment_patient_mean_mixing_controlled
from Function.ablation_classifier import _fit_predict_original_cv as fit
from sklearn.model_selection import LeaveOneGroupOut

def original(method,seed,fold,b=None,scale=None):
    X,y,p,f,folds=input_matrix();tr,te=folds[fold]
    cf=frozen_config()
    params=cf["specs"][cf["references"][method]]["params"].copy()
    if b is not None:
        if method=="aug3":params["n_synth"]=b
        else:params["n_pseudo"]=b//(256 if method=="aug1" else 16)
    if scale is not None:params["noise_scale"]=scale
    return core.generate(method,params,tr,te,seed+fold)

def one_a(seed,fold):
    X,y,p,f,folds=input_matrix();tr,te=folds[fold]
    x,yt,pt,B=X[tr],y[tr],p[tr],X[te]
    rows=[]
    def run(method,A,ya,test,n):
        vote,pr=fit(A,ya,test,8,seed,fold)
        rows.append(dict(method=method,seed=seed,fold=fold,patient=str(p[te][0]),true_group=int(y[te][0]),
            pred_group=vote,n_real=n,n_generated=len(A)-n,n_test=len(test),
            train_test_disjoint=True,**dict(zip(("prob_1","prob_2","prob_5"),map(float,pr)))))
    run("raw",x,yt,B,len(x))
    a,y1,_,b,_,r,_=original("aug1",seed,fold);run("original_aug1",a,y1,b,int(r.sum()))
    unaligned,spectrum,syn_y,_=_aug1_rng_replay(x,yt,pt,a,f,AugConfig(),seed,fold)
    for method,blocks in (("aug1_patient_unaligned",unaligned),("aug1_spectrum_mixing",spectrum)):
        run(method,np.vstack([x,blocks]),np.r_[yt,syn_y],B,len(x))
    for m,count,off in (("aug1",4096,100123),("aug3",3000,300123)):
        rng=np.random.default_rng(seed+fold+off)
        blocks=[]
        for c in core.LABELS:
            keep=x[yt==c];blocks.append(keep[rng.integers(len(keep),size=count)])
        run(m+"_raw_resampling",np.vstack([x,*blocks]),np.r_[yt,np.repeat(core.LABELS,count)],B,len(x))
    for m,scale in (("original_aug3",.6),("aug3_zero_noise",0.)):
        a,ya,_,b,_,r,_=original("aug3",seed,fold,scale=scale)
        run(m,a,ya,b,int(r.sum()))
    a,ya,_,b,_,r,_=original("aug2",seed,fold)
    n=int(r.sum())
    run("original_aug2",a,ya,b,n)
    run("pool_only",a[r],ya[r],b,n)
    real=a[r]
    labels=ya[r]
    rng=np.random.default_rng(int(seed)*101991+int(fold)*103+411)
    block=[]
    for c in core.LABELS:
        z=real[labels==c].astype("float64")
        z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        block.append(z[rng.integers(len(z),size=256)].astype(np.float32))
    run("c5_v5_resample_l2",np.vstack([real,*block]),np.r_[labels,np.repeat(core.LABELS,256)],b,n)
    common=_as_common(x,yt,pt,B,p[te],f,seed,fold)
    ref=augment_patient_mean_mixing_controlled(**common)
    assert all(np.array_equal(np.asarray(i),j) for i,j in zip(ref[:3],(a,ya,b)))
    A2,Y2,B2,*_=augment_patient_mean_mixing_controlled(**common,sampling="class_random",fixed_test=(ref[2],ref[4],ref[5]))
    assert np.array_equal(B2,b) and np.array_equal(Y2,ya)
    run("c2_v5_class_random",A2,Y2,B2,n)
    return rows

def one_c(seed,fold):
    X,y,p,f,folds=input_matrix();tr,te=folds[fold]
    out=[]
    for m in ("aug1","aug2","aug3"):
        _,ref_y,_,ref_B,_,ref_r,_=original(m,seed,fold,256)
        base,base_y,_,_,_,r,_=original(m,seed,fold,256)
        for n in ([256,1024,4096,8192] if m=="aug3" else [256,1024,4096]):
            a,ya,_,b,_,rr,_=original(m,seed,fold,n)
            assert np.array_equal(ref_r.sum(),rr.sum()) and np.array_equal(a[rr],base[r])
            # The matched-budget study froze Aug2 test prototypes at the 256-spectra anchor.
            for label,train,labels in (
                ("fresh",a,ya),("repeat256",np.vstack([base[r],np.repeat(base[~r],n//256,axis=0)]),
                                               np.r_[base_y[r],np.repeat(base_y[~r],n//256)])):
                if label=="repeat256" and n==8192:
                    continue
                assert len(train)-int(r.sum())==3*n
                v,pr=fit(train,labels,ref_B,8,seed,fold)
                out.append(dict(method=m,budget=n,condition=label,seed=seed,fold=fold,patient=str(p[te][0]),
                            true_group=int(y[te][0]),pred_group=v,n_real=int(r.sum()),n_generated=3*n,n_test=len(ref_B),
                            test_sha256=core.ah(ref_B),**dict(zip(("prob_1","prob_2","prob_5"),map(float,pr)))))
    return out

def safe_job(fold,track,seeds,signature):
    dest=sub("checkpoints/ablation")/f"{track}_{fold:02}.json"
    if dest.exists():
        prior=json.loads(dest.read_text())
        assert prior["signature"]==signature
        return
    res=[]
    f=one_a if track=="a" else one_c
    for seed in seeds:
        with contextlib.redirect_stdout(io.StringIO()):
            res.extend(f(seed,fold))
    write_json(dest,dict(signature=signature,rows=res))
    print(track,fold,"fresh OOF",len(res),flush=True)

def repeated(track,workers=2,smoke=False):
    seeds=[42] if smoke else list(range(42,52))
    sig=core.sha("".join(sha(p) for p in (sub("data")/"preprocessed_from_pixel.pkl",Path(__file__),
        Path(__file__).with_name("ablation_rng.py"),Path(__file__).with_name("ablation_prototypes.py"))).encode()+str(seeds).encode())
    folds=list(range(1 if smoke else 31))
    with parallel_backend("loky",n_jobs=workers,inner_max_num_threads=1):
        Parallel(batch_size=1)(delayed(safe_job)(i,track,seeds,sig) for i in folds)
    d=pd.DataFrame([r for i in folds for r in json.loads((sub("checkpoints/ablation")/f"{track}_{i:02}.json").read_text())["rows"]])
    d.to_csv(sub("predictions")/f"ablation_{track}_oof.csv",index=False)
    keys=["method","seed"] if track=="a" else ["method","seed","budget","condition"]
    out=[]
    for k,g in d.groupby(keys):
        if len(g)==31:
            out.append(dict(zip(keys,k),**measures(g),n_generated_per_class=int(g.n_generated.iloc[0])//3))
    pd.DataFrame(out).to_csv(sub("statistics")/f"ablation_{track}_by_seed.csv",index=False)
    if not smoke:
        assert not d.duplicated(keys+["patient"]).any() and d.groupby(keys).size().eq(31).all()
        if track == "a":
            from Function.study_tables import ablation_table
            ablation_table()
    return d
