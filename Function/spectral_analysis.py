"""Reconstruct the paper's descriptive spectra and fold-wise geometry."""
from pathlib import Path
import contextlib
import io
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score
from Function.data_loading import PROJECT, CONFIG, sub, write_json, sha
from Function import training as core
from Function.quality import run_quality
from Function.validation import fft_matrix, input_matrix, ref_fold, LABELS, PROB, measures
from Function.preprocessing import pool
from joblib import Parallel,delayed

GROUPS=dict(zip(LABELS,("Lymphoma","Leukemia","RMS")))
S2_BAND=(1350,1477)

def raw_one(p):
    d=pd.read_csv(p,header=None).to_numpy(dtype=float)
    return d[:,0],pool(d[:,1:].T)

def raw_profile():
    """Raw descriptive arm retains the first raw spectral row as data."""
    reference=pd.read_pickle(PROJECT/"spectra_raw1.pkl")
    pats=reference.patient.drop_duplicates().tolist()
    rows=Parallel(2)(delayed(raw_one)(PROJECT/"data/raw_data"/(p.split("#")[-1]+".csv")) for p in pats)
    grid=rows[0][0]
    assert all(np.array_equal(grid,a[0]) for a in rows)
    assert np.array_equal(grid,reference.columns[2:].to_numpy(float))
    x=np.vstack([a[1] for a in rows])
    assert len(x)==len(reference)
    tab=pd.DataFrame(x,columns=grid)
    tab.insert(0,"patient",reference.patient.to_numpy())
    tab.insert(0,"group",reference.group.to_numpy())
    delta=float(np.max(np.abs(x-reference.iloc[:,2:].to_numpy(float))))
    tab.to_pickle(sub("data")/"raw_descriptive_verified.pkl")
    write_json(sub("logs")/"raw_descriptive.json",{"max_abs_error_vs_archived":delta,"feature_count":len(grid),"first_raw_row_retained":True})
    return tab

def ordered(X, y, pt, columns):
    d=pd.DataFrame(X,columns=columns)
    d.insert(0,"patient",pt);d.insert(0,"group",np.asarray(y,int))
    return d

def descriptive_frames(augment=True, stages=None):
    d=pd.read_pickle(sub("data")/"preprocessed_from_pixel.pkl")
    cols=d.columns[2:].tolist()
    if stages is None:
        stages = {"preprocessed": d}
    else:
        stages = dict(stages)
    w=d.iloc[:,2:].to_numpy(float)
    y=d.group.to_numpy(int);pt=d.patient.to_numpy()
    if "fft" not in stages:
        stages["fft"] = ordered(fft_matrix(w), y, pt, cols)
    fn=core.functions()
    for mode,name in (("preprocessed","emsc"),("fft","fft_emsc")):
        if name in stages:
            continue
        source=stages[mode]
        X=source.iloc[:,2:]
        with contextlib.redirect_stdout(io.StringIO()):
            a,_,_=fn["emsc"](X_train=X,y_train=d.group,X_test=X.iloc[:1],df=d,train_index=np.arange(len(d)))
        stages[name]=ordered(a,y,pt,cols)
    if not augment:
        return stages
    args=dict(X_train=d.iloc[:,2:],y_train=d.group,train_index=np.arange(len(d)),
              X_test=d.iloc[:,2:],df=d,random_seed=42,include_real=True)
    with contextlib.redirect_stdout(io.StringIO()):
        res=fn["aug1"](**args,wavenumber=cols,num_augmented_per_group=100,
            num_patients_per_group=2,weight_range=(.3,.7),num_samples=256)
        stages["aug1"]=ordered(res[0],res[1],res[3],cols)
        res=fn["aug3"](**args,size=.6,shift=0,num_augmented_patients=3000,n_components=12)
        stages["aug3"]=ordered(res[0],res[1],res[3],cols)
        res=fn["aug2"](**{**args,"X_test":d.iloc[:1,2:]},y_test=d.group.iloc[:1],test_patients=np.array([0]),
                      num_augmented_per_group=16,num_patients_per_mix=2,dirichlet_alpha=.6,
                      pooling_size=16,num_local_prototypes=16)
        stages["aug2"]=ordered(res[0],res[1],res[3],cols)
    return stages

def pca_table(df,standardize=True,n=7):
    x=df.iloc[:,2:].to_numpy(float)
    v=StandardScaler().fit_transform(x) if standardize else x
    p=PCA(n_components=n,random_state=42)
    z=p.fit_transform(v)
    scores=pd.DataFrame(z,columns=[f"PC{i+1}" for i in range(n)])
    scores.insert(0,"id",df.patient.to_numpy())
    scores.insert(0,"disease",df.group.map(GROUPS))
    scores.insert(2,"origin",np.where(df.patient.astype(str).str.startswith("Patient#"),"Measured","Generated"))
    load=pd.DataFrame(p.components_.T,columns=[f"PC{i+1}" for i in range(n)])
    load.insert(0,"wavenumber",np.asarray(df.columns[2:],float))
    return scores,load,p.explained_variance_ratio_

def profiles(d):
    x=d.iloc[:,2:].to_numpy(float);cols=np.array(d.columns[2:],float)
    chunks=[]
    for c,k in GROUPS.items():
        for m,name in ((np.ones(len(d),bool),"All represented"),(d.patient.str.startswith("Patient#").to_numpy(),"Measured"),
                       (~d.patient.str.startswith("Patient#").to_numpy(),"Generated")):
            idx=(d.group.to_numpy()==c)&m
            if idx.any():
                chunks.append(pd.DataFrame(dict(disease=k,origin=name,wavenumber=cols,mean=x[idx].mean(axis=0),sd=x[idx].std(axis=0,ddof=1),n_spectra=idx.sum(),
                         n_measured_patients=d.patient[idx & d.patient.str.startswith("Patient#")].nunique())))
    return pd.concat(chunks,ignore_index=True)

def local_fft_pca(d):
    a=d.loc[:,[c for c in d.columns if c in ('group','patient') or S2_BAND[0]<=float(c)<=S2_BAND[1]]]
    x=a.iloc[:,2:].to_numpy(float)
    z=np.abs(np.fft.fft(x,axis=1))
    return (pca_table(ordered(z,d.group,d.patient,a.columns[2:]),n=6)[0],
            pca_table(ordered(fft_matrix(x,.04),d.group,d.patient,a.columns[2:]),n=6)[0])

def fold_examples():
    X,y,p,_,folds=input_matrix()
    frames=[]
    for i in np.random.default_rng(42).choice(len(folds),3,replace=False):
        tr,te=folds[i]
        A,B=core.corrected(X[tr],y[tr],p[tr],X[te],p[te],"original")
        sc=StandardScaler(); xx=sc.fit_transform(A); yy=sc.transform(B)
        pca=PCA(n_components=5,random_state=42)
        a=pca.fit_transform(xx); b=pca.transform(yy)
        frame=pd.DataFrame(np.vstack([a[:,[0,3]],b[:,[0,3]],b[:,[0,3]].mean(axis=0,keepdims=True)]),columns=["PC1","PC4"])
        frame["disease"]=pd.Series(np.r_[y[tr],y[te],y[te][0]]).map(GROUPS)
        frame["origin"]=["Training"]*len(a)+["Held-out"]*len(b)+["Held-out mean"]
        frame["fold"]=int(i)
        frames.append(frame)
    return pd.concat(frames,ignore_index=True)

def save_descriptive(d, tags=None):
    out=sub("data/spectral")
    mapping=[]
    if tags is None:
        tags = ("raw", *d)
    for tag in tags:
        frame = raw_profile() if tag == "raw" else d[tag]
        # Figure 3C/F use generated-only Aug1; the within-class Figure 4A uses both.
        if tag=="aug1":
            generated=frame[~frame.patient.str.startswith("Patient#")].reset_index(drop=True)
            profiles(generated).to_csv(out/"aug1_generated_profiles.csv",index=False)
            sc,lo,ev=pca_table(generated,standardize=True)
            sc.to_csv(out/"aug1_generated_scores.csv.gz",index=False)
            lo.assign(**{f"EV{i+1}":val for i,val in enumerate(ev)}).to_csv(out/"aug1_generated_loadings.csv",index=False)
        profiles(frame).to_csv(out/f"{tag}_profiles.csv",index=False)
        sc,lo,ev=pca_table(frame,standardize=(tag!="fft"))
        sc.to_csv(out/f"{tag}_scores.csv.gz",index=False)
        lo.assign(**{f"EV{i+1}":val for i,val in enumerate(ev)}).to_csv(out/f"{tag}_loadings.csv",index=False)
        mapping.append(dict(method=tag,n_rows=len(frame),measured=int(frame.patient.str.startswith("Patient#").sum()),
                            generated=int((~frame.patient.str.startswith("Patient#")).sum())))
    # S9B fits X_std from the preceding FFT + EMSC cell. The unused X_pca=X
    # assignment in that cell does not control the matrix passed to PCA.
    pd.DataFrame(mapping).to_csv(sub("tables")/"descriptive_representation_counts.csv",index=False)
    if "fft" in tags:
        for a,s in zip(local_fft_pca(d["preprocessed"]),("s2a","s2b")):
            a.to_csv(out/f"{s}_scores.csv.gz",index=False)
        fold_examples().to_csv(out/"s5_fold_scores.csv.gz",index=False)
    write_json(out/"profile_statistics.json",{"sd_ddof":1,"definition":"Sample standard deviation over spectra in each displayed group"})
    return mapping

def quality(stages=None):
    d=descriptive_frames() if stages is None else stages
    env=dict(spectra1=d["preprocessed"],method1_df_true=d["aug1"],method2_df_true=d["aug3"],
             method3_df_true=d["aug2"], display=lambda *_:None)
    env["get_spectral_cols"]=lambda df:sorted(df.columns[2:],key=float)
    out = sub("statistics/quality")
    env = run_quality(env, out)
    from Function.study_tables import spectral_band_table
    spectral_band_table(env["C8_BANDS"])
    write_json(out/"spectral_quality_method.json",{
        "bands":env["C8_BANDS"],"ratios":env["C8_RATIOS"],"peak_windows":env["C8_PEAK_BANDS"],
        "spectral_angle_neighbors":3,"reference_draw_limit":64,"reference_draw_repeats":5,
        "real_query_reference":"Same disease, exclude query patient. Measured Aug2 references are pooled prototypes.",
        "generated_query_reference":"Same disease. Distance can reflect a source patient in the reference set.",
        "positive_band_area":True,"seed":42,"method":"revised notebook cells 105–108"})
    return env

def sep_numbers(d):
    vals=[]
    for tag in ("preprocessed","fft","emsc","aug1","aug2","aug3"):
        f=d[tag]
        if tag.startswith("aug"):
            f=f[~f.patient.str.startswith("Patient#")]
        x=f.iloc[:,2:].to_numpy(float);y=f.group.to_numpy(int)
        z=PCA(n_components=7,random_state=42).fit_transform(StandardScaler().fit_transform(x))
        vals.append(dict(method=tag,protocol="global_descriptive",n_rows=len(f),**core.separability(z,y)))
    pd.DataFrame(vals).to_csv(sub("statistics")/"global_separability.csv",index=False)
    return vals

def fold_separability(smoke=False):
    rows=[]; preds=[]
    for fold in range(1 if smoke else 31):
        cache={}
        for m in ("baseline","emsc","matched_pool","aug2"):
            result,a,(A,y,B)=ref_fold(42,fold,m,cache,diagnostic_c5=True)
            coords=PCA(n_components=7,random_state=42).fit_transform(StandardScaler().fit_transform(A))
            rows.append(dict(method=m,fold=fold,n_rows=len(A),**core.separability(coords,y)))
            preds.append(result.assign(method=m,seed=42))
    pd.DataFrame(rows).to_csv(sub("statistics")/"training_fold_separability.csv",index=False)
    oof=pd.concat(preds,ignore_index=True)
    oof.to_csv(sub("predictions")/"comment5_seed42_oof.csv",index=False)
    labels=[dict(method=m,**core.separability(g[PROB].to_numpy(),g.true_group.to_numpy()))
            for m,g in oof.groupby("method") if len(g)==31]
    pd.DataFrame(labels).to_csv(sub("statistics")/"comment5_oof_separability.csv",index=False)




def stage_augmentation(stages=None):
    d=descriptive_frames() if stages is None else stages
    rows=[]
    for m in ("aug1","aug2","aug3"):
        f=d[m]
        for g,a in f.groupby("group"):
            is_real=a.patient.str.startswith("Patient#")
            rows.append(dict(method=m,disease=GROUPS[g],measured_rows=int(is_real.sum()),
                             generated_rows=int((~is_real).sum()),pseudo_ID_count=a.patient.loc[~is_real].nunique()))
    pd.DataFrame(rows).to_csv(sub("tables")/"augmentation_counts_by_class.csv",index=False)
    path=sub("statistics")/"augmentation_manifest.json"
    value={
       "descriptive":{"Aug1":{"pseudo_patients_per_class":100,"source_patients":2,"weight_bounds":[.3,.7]},
                      "Aug2":{"pool_size":16,"K":16,"alpha":.6,"source_patients":2,"pseudo_patients_per_class":16},
                      "Aug3":{"requested_generation_PCs":12,"generated_per_class":3000,"noise_scale":.6}},
       "fixed_classification":{"Aug1":{"pseudo_patients_per_class":16,"rows_per_pseudo_patient":256},
                               "Aug2":{"pseudo_patients_per_class":16,"rows_per_pseudo_patient":16},
                               "Aug3":{"requested_generation_PCs":8,"generated_rows_per_class":3000}},
       "controls":"Fold-wise generated-only, measured+generated, Aug3 followed by Aug1 and post-augmentation EMSC; see fixed checkpoint metrics",
       "seed":42,"mechanistic_caveat":"Array positions are not anatomical correspondences. Generated pseudo-patients remain dependent on measured training patients."}
    write_json(path,value)
    return value
