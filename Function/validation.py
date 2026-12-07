"""Fold-level fixed, repeated and matched pooling model and prediction replays."""
from pathlib import Path
import argparse
from functools import lru_cache
import contextlib
import io
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (balanced_accuracy_score, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from joblib import Parallel, delayed, parallel_backend
from Function.data_loading import CONFIG, sha, sub, write_json
from Function import training as core
from Function.training import memoized_emsc
from Function.classification import ModelEvaluator

LABELS=tuple(int(x) for x in core.LABELS)
PROB=[f"prob_{c}" for c in LABELS]
MODE={"aug1":"method1","aug2":"method3","aug3":"method2","aug3_aug1":"method2_method1"}
ORDER=["baseline","fft","emsc","fft_emsc","aug1","aug2","aug3","aug3_aug1","aug1_emsc","aug2_emsc","aug3_emsc","aug3_aug1_emsc"]
def classify_rows(X,y,test,pc,rs):
    scaler=StandardScaler()
    train=scaler.fit_transform(X)
    model=PCA(n_components=pc,random_state=rs)
    z=model.fit_transform(train)
    clf=LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto").fit(z,y)
    pr=clf.predict_proba(model.transform(scaler.transform(test)))
    pred=np.asarray(clf.classes_)[np.argmax(pr,axis=1)]
    assert tuple(clf.classes_)==LABELS and np.isfinite(pr).all()
    return pred,pr

@lru_cache(None)
def input_matrix():
    d=sub("data")/"preprocessed_from_pixel.pkl"
    X,y,p,features=core.old.read_data(d)
    return X,y,p,features,list(LeaveOneGroupOut().split(X,y,p))

@lru_cache(None)
def frozen_config():
    return json.loads((CONFIG/"nested_protocol.json").read_text())

def fft_matrix(X,cutoff=.05):
    f=np.fft.fft(X,axis=1)
    selected=np.abs(np.fft.fftfreq(X.shape[1],1))>cutoff
    a=np.abs(f)
    a[:,selected]=0
    return np.real(np.fft.ifft(a*np.exp(1j*np.angle(f)),axis=1))

def to_predictions(fold,patient,true,call,probs):
    full=pd.DataFrame(probs,columns=PROB)
    full.insert(0,"pred_group",call)
    full.insert(0,"true_group",true)
    full.insert(0,"patient",patient)
    full.insert(0,"fold",fold)
    full.insert(0,"test_row",np.arange(len(full)))
    return full

def aggregate(frame,agg):
    out=[]
    for (_,pt),g in frame.groupby(["fold","patient"],sort=False):
        p=g[PROB].mean()
        lab=int(g.pred_group.value_counts().idxmax()) if agg=="majority_vote" else LABELS[np.argmax(p)]
        out.append({"fold":int(g.fold.iloc[0]),"patient":pt,"true_group":int(g.true_group.iloc[0]),
                    "pred_group":int(lab),"n_test":len(g),**p.to_dict()})
    return pd.DataFrame(out)

def measures(frame):
    labels=frame.true_group.to_numpy()
    called=frame.pred_group.to_numpy()
    cm=confusion_matrix(labels,called,labels=LABELS)
    sens=np.divide(cm.diagonal(),cm.sum(axis=1),out=np.zeros(len(cm),float),where=cm.sum(axis=1)>0)
    acc=accuracy_score(labels,called)
    ba=balanced_accuracy_score(labels,called)
    macro=recall_score(labels,called,labels=LABELS,average="macro",zero_division=0)
    assert int(cm.sum())==len(frame) and np.isclose(acc,np.trace(cm)/cm.sum())
    if set(labels)==set(LABELS):
        assert np.isclose(ba,macro) and np.isclose(ba,np.mean(sens))
    probs=frame[PROB].to_numpy()
    auc=roc_auc_score(labels,probs,labels=LABELS,multi_class="ovr",average="macro") if set(labels)==set(LABELS) else None
    return dict(BA=ba,accuracy=acc,macro_F1=f1_score(labels,called,labels=LABELS,average="macro",zero_division=0),
                macro_precision=precision_score(labels,called,labels=LABELS,average="macro",zero_division=0),macro_recall=macro,
                macro_AUROC=auc,n=len(frame),correct=int(np.trace(cm)),**{f"sensitivity_{c}":float(r) for c,r in zip(LABELS,sens)},
                confusion_matrix=json.dumps(cm.tolist()))

def evaluator():
    return ModelEvaluator

@lru_cache(None)
def original_data(fft=False):
    d=pd.read_pickle(sub("data")/"preprocessed_from_pixel.pkl")
    if fft:
        d[d.columns[2:]]=fft_matrix(d.iloc[:,2:].to_numpy(float))
    return d

def legacy_fold(fold,name,include_real):
    use_fft=name in ("fft","fft_emsc")
    base=name.removesuffix("_emsc")
    if name in ("fft","fft_emsc","emsc"):
        base="baseline"
    model=evaluator()(original_data(use_fft),cv_type="logo",augmentation_mode=MODE.get(base),
          use_emsc=(name=="emsc" or name.endswith("_emsc")),size=.6,shift=0,n_components=8,
          num_augmented_patients=16 if base=="aug2" else 3000,num_final_combinations_per_group=16,
          num_patients_per_group=2,weight_range=(.3,.7),pooling_size=16,num_local_prototypes=16,
          dirichlet_alpha=.6,include_real=include_real,
          classifier="lda",label_mapping=core.NAMES,threshold_priority=[2,1,5])
    model.replay_fold=fold
    # Historical PCA omitted random_state and the notebook did not record its global state.
    # For a repeatable legacy replay, initialize that state by the fold seed.
    np.random.seed(42+fold)
    with contextlib.redirect_stdout(io.StringIO()):
        model.evaluate_model()
    result=model.result_spectra_df.copy()
    result["fold"]=result["fold"]-1
    result.insert(0,"test_row",np.arange(len(result)))
    return result

def ref_fold(seed,fold,method,cache,diagnostic_c5=False):
    cfg=frozen_config()
    base="aug2" if method=="matched_pool" else method
    params=cfg["specs"][cfg["references"][base]]["params"]
    X,y,p,f,folds=input_matrix()
    tr,te=folds[fold]
    rs=seed+fold
    A,ya,ids,B,test,measured,source=core.generate(base,params,tr,te,rs)
    real_hash=core.ah(A[measured])
    test_hash=core.ah(B)
    if method=="matched_pool":
        A,ya,ids=A[measured],ya[measured],ids[measured]
        measured=np.ones(len(A),bool)
        source=[]
    elif method=="emsc":
        A,B=memoized_emsc(A,ya,ids,B,test,"original",cache)
    assert len(set(test))==1 and set(test).isdisjoint(p[tr]) and set(np.asarray(source).ravel())<=set(p[tr])
    if diagnostic_c5:
        row,=core.score(A,ya,B,test,8,rs,c5=True)
        full=pd.DataFrame([dict(row,true_group=int(y[te[0]]),fold=fold)])
    else:
        call,pr=classify_rows(A,ya,B,8,rs)
        full=to_predictions(fold,test,int(y[te[0]]),call,pr)
    audit=dict(fold=fold,seed=seed,method=method,n_real=int(measured.sum()),n_generated=int((~measured).sum()),
        n_test=len(B),rank=8,fit_seed=rs,measured_prototypes_sha256=real_hash,test_prototypes_sha256=test_hash,
        train_patients=json.dumps(sorted(set(p[tr]))), source_patients=json.dumps(sorted(set(np.asarray(source).ravel()))),
        held_out=str(test[0]),effective_aug3_rank=json.dumps([min(8,len(set(p[tr][y[tr]==c]))-1,A.shape[1]) for c in LABELS] if method=="aug3" else []))
    return full,audit,(A,ya,B)

def tag(pred,protocol,method,seed):
    return pred.assign(protocol=protocol,method=method,seed=seed)

def cache_signature(protocol):
    data=sub("data")/"preprocessed_from_pixel.pkl"
    frozen=CONFIG/"nested_protocol.json"
    return core.sha("".join(sha(x) for x in (data,frozen,Path(__file__),Path(core.__file__))).encode()+protocol.encode())

def fold_job(fold,protocol,signature,seed_list):
    areas=sub(f"checkpoints/{protocol}")
    ck=areas/f"fold_{fold:02}.json"
    dest=areas/f"fold_{fold:02}.csv.gz"
    if ck.exists() and dest.exists():
        assert json.loads(ck.read_text())["signature"]==signature and json.loads(ck.read_text())["predictions_sha256"]==sha(dest)
        return
    frames, aud, errors=[],[],[]
    def try_append(method,cohort,seed,call):
        try:
            pred=call()
            frames.append(tag(pred,cohort,method,seed))
        except Exception as e:
            import traceback
            errors.append({"method":method,"protocol":cohort,"seed":seed,"fold":fold,"error":traceback.format_exc()})
    if protocol=="fixed_seed42":
        for name in ORDER:
            try_append(name,protocol,42,lambda:legacy_fold(fold,name,True))
            if name.removesuffix("_emsc") in MODE:
                try_append(name,"generated_only_seed42",42,lambda:legacy_fold(fold,name,False))
    else:
        cache={}
        for seed in seed_list:
            for name in ("baseline","emsc","aug1","aug2","aug3","matched_pool"):
                def repeat():
                    p,a,_=ref_fold(seed,fold,name,cache)
                    aud.append(a)
                    return p
                try_append(name,protocol,seed,repeat)
    if frames:
        df=pd.concat(frames,ignore_index=True)
        if protocol!="fixed_seed42":
            summary=[]
            for (scheme,method,seed), g in df.groupby(["protocol","method","seed"]):
                for agg in ("majority_vote","probability_average"):
                    summary.append(tag(aggregate(g,agg).assign(aggregation=agg),scheme,method,seed))
            df=pd.concat(summary,ignore_index=True)
        d=dest.with_name(dest.stem+".tmp.gz")
        df.to_csv(d,index=False,compression="gzip"); d.replace(dest)
        write_json(ck,dict(signature=signature,predictions_sha256=sha(dest),audit=aud,errors=errors))
    if errors:
        write_json(areas/f"failure_{fold:02}.json",errors)
    print(f"{protocol} fold {fold:02}: {len(frames)} fitted, {len(errors)} failed",flush=True)

def complete(protocol="fixed_seed42",workers=2,smoke=False):
    seeds=[42] if protocol=="fixed_seed42" else list(range(42,52))
    signature=cache_signature(protocol)
    folds=[0] if smoke else list(range(31))
    with parallel_backend("loky",n_jobs=workers,inner_max_num_threads=1):
        Parallel(batch_size=1)(delayed(fold_job)(i,protocol,signature,seeds) for i in folds)
    p=sub(f"checkpoints/{protocol}")
    t=sub("predictions")
    records=[json.loads((p/f"fold_{i:02}.json").read_text()) for i in folds if (p/f"fold_{i:02}.json").exists()]
    if not records:
        raise RuntimeError("All model fitting tasks failed")
    s=pd.concat([pd.read_csv(p/f"fold_{i:02}.csv.gz") for i in folds if (p/f"fold_{i:02}.csv.gz").exists()],ignore_index=True)
    if protocol=="fixed_seed42":
        s.to_csv(t/"fixed_spectrum_oof.csv.gz",index=False)
        s=pd.concat([tag(aggregate(g,agg).assign(aggregation=agg),pr,m,seed)
                for (pr,m,seed),g in s.groupby(["protocol","method","seed"]) for agg in ("majority_vote","probability_average")],ignore_index=True)
    s.to_csv(t/f"{protocol}_patient_oof.csv",index=False)
    aud=pd.DataFrame([x for r in records for x in r["audit"]])
    if len(aud):
        aud.to_csv(sub("logs")/f"{protocol}_fold_provenance_private.csv",index=False)
        a=aud.query("method=='aug2'").set_index(["seed","fold"])
        b=aud.query("method=='matched_pool'").set_index(["seed","fold"])
        if len(a)==len(b)>0:
            assert (a.measured_prototypes_sha256.sort_index()==b.measured_prototypes_sha256.sort_index()).all()
            assert (a.test_prototypes_sha256.sort_index()==b.test_prototypes_sha256.sort_index()).all()
            assert b.n_generated.eq(0).all()
    assert not s.duplicated(["protocol","method","seed","aggregation","patient"]).any()
    errors=[e for r in records for e in r["errors"]]
    write_json(sub("logs")/f"{protocol}_summary.json",dict(attempted_folds=len(folds),successful_folds=len(records),
        errors=errors,input="Fresh reprocessed pixel CSV",legacy_pca="Original PCA constructor with global NumPy initialized to 42+fold, as archived global state is not known" if protocol=="fixed_seed42" else "PCA random_state=seed+fold"))
    if not smoke:
        groups=["protocol","method","seed","aggregation"]
        m=[dict(zip(groups,k),**measures(g)) for k,g in s.groupby(groups) if len(g)==31]
        if protocol=="fixed_seed42":
            allrows=pd.read_csv(t/"fixed_spectrum_oof.csv.gz")
            m.extend(dict(protocol=k[0],method=k[1],seed=k[2],aggregation="spectrum_or_prototype",**measures(g))
                     for k,g in allrows.groupby(["protocol","method","seed"]) if g.patient.nunique()==31)
        pd.DataFrame(m).to_csv(sub("tables")/f"{protocol}_metrics.csv",index=False)
    if errors:
        raise RuntimeError(f"{len(errors)} fits failed; verified independent outputs saved")
    return s

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--protocol",default="fixed_seed42",choices=("fixed_seed42","repeated_fixed"))
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    complete(a.protocol,a.workers,a.smoke)
