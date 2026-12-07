"""Recompute patient metrics, stratified bootstrap, paired tests and descriptive strata."""
import contextlib
import hashlib
import io
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from scipy.spatial.distance import cdist,pdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from joblib import Parallel,delayed,parallel_backend
from Function.data_loading import sub, sha, write_json
from Function.validation import input_matrix, evaluator, original_data, MODE, PROB, LABELS, tag, aggregate, measures
from Function import training as core
from Function.source_definitions import c8_patient_heterogeneity, geometric
from Function import paired_statistics as stats_source

MAP={"baseline":"Baseline","aug1":"Aug1","aug2":"Aug2","aug3":"Aug3","aug3_aug1":"Aug3+Aug1"}
METRIC_MAP={"balanced_accuracy":"BA","macro_recall":"macro_recall","macro_precision":"macro_precision","macro_f1":"macro_F1","accuracy":"accuracy"}

def run_stat_arm(name):
    d=pd.read_pickle(sub("data")/"preprocessed_from_pixel.pkl")
    model=stats_source.ModelEvaluator(d,cv_type="logo",augmentation_mode=MODE.get(name),
                     use_emsc=False,size=.6,shift=0.,num_final_combinations_per_group=16,
                     num_augmented_patients=16 if name=="aug2" else 3000,num_patients_per_group=2,
                     weight_range=(.3,.7),dirichlet_alpha=.6,pooling_size=16,num_local_prototypes=16,n_components=8,
                     classifier="lda",include_real=True,label_mapping=core.NAMES,threshold_priority=[2,1,5],random_seed=42)
    with contextlib.redirect_stdout(io.StringIO()):
        model.evaluate_model()
    frame=model.result_spectra_df
    out=aggregate(frame,"majority_vote").assign(method=name,seed=42)
    print("Reviewer 2 statistical model replay:",name,flush=True)
    return out

def uncertainty(workers=1):
    target=sub("predictions")/"seed42_statistical_patient_oof.csv"
    with parallel_backend("loky",n_jobs=workers,inner_max_num_threads=1):
        data=pd.concat(Parallel(batch_size=1)(delayed(run_stat_arm)(m) for m in MAP),ignore_index=True)
    data.to_csv(target,index=False)
    return summarize_uncertainty(data)

def summarize_uncertainty(data):
    n_boot=int(stats_source.N_BOOTSTRAP)
    n_perm=int(stats_source.N_PERMUTATIONS)
    rs=int(stats_source.RANDOM_STATE_STATISTICS)
    anchor=data.query("method=='baseline'").sort_values("patient")
    y=anchor.true_group.to_numpy(int)
    assert len(y)==31 and anchor.patient.nunique()==31
    indexes=stats_source.stratified_patient_bootstrap(y,LABELS,n_boot,rs)
    pred=anchor.pred_group.to_numpy(int)
    raw_b=stats_source.bootstrap_metric_distributions(y,pred,LABELS,indexes)
    value_rows=[]; patient_rows=[]; sensitivity=[]; pairs=[]
    for name in MAP:
        g=data[data.method.eq(name)].sort_values("patient")
        assert g.patient.tolist()==anchor.patient.tolist() and np.array_equal(y,g.true_group)
        z=g.pred_group.to_numpy(int)
        b=stats_source.bootstrap_metric_distributions(y,z,LABELS,indexes)
        m=measures(g);m.update(method=name,seed=42)
        value_rows.append(m)
        for k,j in METRIC_MAP.items():
            lo,hi=np.quantile(b[k],[.025,.975])
            patient_rows.append(dict(method=name,seed=42,metric=j,estimate=m[j],lo_95=lo,hi_95=hi,patients=len(y),method_ci="disease-stratified patient percentile bootstrap"))
        for lab in LABELS:
            obs=int((y==lab).sum()); hit=int(((y==lab)&(z==lab)).sum())
            l,h=stats_source.exact_binomial_ci(hit,obs)
            sensitivity.append(dict(method=name,seed=42,disease=core.NAMES[lab],n=obs,correct=hit,sensitivity=hit/obs,lo_95=l,hi_95=h))
        if name=="baseline":continue
        recovery=int(np.sum((y!=pred)&(y==z))); loss=int(np.sum((y==pred)&(y!=z)))
        p_seed=int(hashlib.sha256(MAP[name].encode()).hexdigest()[:8],16)+rs
        effect,pval=stats_source.paired_ba_permutation(y,pred,z,LABELS,n_perm,p_seed)
        assert np.isclose(effect,m["BA"]-measures(anchor)["BA"]) and recovery-loss==int((z==y).sum()-(pred==y).sum())
        diff=b["balanced_accuracy"]-raw_b["balanced_accuracy"]
        l,h=np.quantile(diff,[.025,.975])
        pairs.append(dict(method=name,display=MAP[name],Recovered=recovery,Lost=loss,
                  Both_correct=int(((pred==y)&(z==y)).sum()),Both_wrong=int(((pred!=y)&(z!=y)).sum()),
                  delta_BA=effect,lo_95=l,hi_95=h,permutation_p=pval,
                  mcnemar_p=binomtest(min(recovery,loss),recovery+loss,p=.5).pvalue if recovery+loss else 1,
                  patient_count=len(y),bootstrap_draws=n_boot,permutation_draws=n_perm,bootstrap_seed=rs,permutation_seed=p_seed))
    for field in ("permutation_p","mcnemar_p"):
        for x,p in zip(pairs,stats_source.holm_correct([r[field] for r in pairs])):
            x["holm_"+field]=p
    out=sub("statistics")
    pd.DataFrame(value_rows).to_csv(out/"reviewer2_seed42_by_method.csv",index=False)
    pd.DataFrame(patient_rows).to_csv(out/"reviewer2_bootstrap.csv",index=False)
    pd.DataFrame(sensitivity).to_csv(out/"reviewer2_class_sensitivity.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"reviewer2_paired_comparisons.csv",index=False)
    return manuscript_paired_table(data)

def heterogeneity():
    X,y,p,_,folds=input_matrix()
    rows=[]
    for i,(tr,te) in enumerate(folds):
        A=StandardScaler();Z=A.fit_transform(X[tr]);T=A.transform(X[te])
        m=PCA(n_components=7,random_state=42+i)
        a=m.fit_transform(Z);b=m.transform(T)
        r=c8_patient_heterogeneity(a,b,y[tr],p[tr],true_label=y[te[0]])
        rows.append(dict(fold=i,patient=str(p[te][0]),true_group=int(y[te[0]]),disease=core.NAMES[y[te[0]]],
                         pca_explained_variance=float(m.explained_variance_ratio_.sum()),**r))
    d=pd.DataFrame(rows)
    d["Heterogeneity group"]=""
    for _,g in d.sort_values("Normalized mean distance").groupby("true_group"):
        for label,indices in zip(("Low","Medium","High"),np.array_split(g.index.to_numpy(),3)):
            d.loc[indices,"Heterogeneity group"]=label
    assert d["Heterogeneity group"].value_counts().to_dict()=={"Low":11,"Medium":10,"High":10}
    d.to_csv(sub("statistics")/"heterogeneity_group_membership_private.csv",index=False)
    return d

def pair_predictions(main,comp):
    a=main.sort_values(["patient","seed"]).reset_index(drop=True)
    b=comp.sort_values(["patient","seed"]).reset_index(drop=True)
    idcols=["patient","seed","true_group"]
    assert a[idcols].equals(b[idcols]) and not a.duplicated(idcols).any()
    t=a[idcols].copy()
    y=t.true_group.to_numpy(int)
    t["prediction_aug"]=a.pred_group
    t["prediction_pool"]=b.pred_group
    t["correct_aug"]=a.pred_group.eq(y).astype(int)
    t["correct_pool"]=b.pred_group.eq(y).astype(int)
    t["correct_delta"]=t.correct_aug-t.correct_pool
    t["recovered"]=t.correct_delta.eq(1)
    t["lost"]=t.correct_delta.eq(-1)
    j=np.array([LABELS.index(k) for k in y]);i=np.arange(len(y))
    t["probability_delta"]=a[PROB].to_numpy()[i,j]-b[PROB].to_numpy()[i,j]
    return t

def nested_ci(t):
    # The exact V2 estimand and bootstrap strata retain each patient's ten seed predictions.
    q=t.groupby(["true_group","patient"],as_index=False).correct_delta.mean()
    draws=[]
    rng=np.random.default_rng(271829)
    for _,x in q.groupby("true_group"):
        y=x.correct_delta.to_numpy()
        draws.append(y[rng.integers(len(y),size=(10000,len(y)))].mean(axis=1))
    l,h=np.quantile(np.array(draws).mean(axis=0),[.025,.975])
    b=t.groupby(["seed","true_group"]).correct_delta.mean().groupby("seed").mean()
    assert np.isclose(b.mean(),q.groupby("true_group").correct_delta.mean().mean())
    return dict(delta_BA_mean=b.mean(),delta_BA_SD=b.std(ddof=1),lo_95=l,hi_95=h,n_patients=t.patient.nunique(),
                    n_seeds=len(b),seeds_positive=int((b>1e-12).sum()),seeds_negative=int((b<-1e-12).sum()))

def compare_groups(protocol,a,b,h):
    p=pair_predictions(a,b).merge(h[["patient","Heterogeneity group","Normalized mean distance","disease"]],on="patient",validate="many_to_one")
    rows=[]
    for (s,grp),g in p.groupby(["seed","Heterogeneity group"]):
        score=g.groupby("true_group")[["correct_aug","correct_pool"]].mean().mean()
        rows.append(dict(protocol=protocol,seed=s,group=grp,n_patients=len(g),BA_pool=score.correct_pool,BA_aug=score.correct_aug,delta_BA=score.correct_aug-score.correct_pool,
          recovered=int(g.recovered.sum()),lost=int(g.lost.sum()),delta_probability=g.probability_delta.mean()))
    p.to_csv(sub("predictions")/f"heterogeneity_{protocol}_pairs_private.csv",index=False)
    pd.DataFrame(rows).to_csv(sub("statistics")/f"heterogeneity_{protocol}_by_seed.csv",index=False)
    return p,pd.DataFrame(rows)

def nested_report(smoke=False):
    raw=sub("nested_v2")/"14_checkpoints"
    files=sorted(raw.glob("outer_*.json"))
    if len(files)!=(1 if smoke else 310):
        raise ValueError(f"Nested checkpoints incomplete: {len(files)}")
    # Independent verifier produces these tables after recomputing all inner scores and selection.
    t=sub("nested_v2")/"06_oof_predictions"/"nested_oof_patient_predictions.csv"
    if not t.is_file():
        candidates=list((sub("nested_v2")/"06_oof_predictions").glob("*.csv"))
        if len(candidates)!=1:
            raise FileNotFoundError("Nested outer predictions not written by independent collector.")
        t=candidates[0]
    d=pd.read_csv(t)
    d.to_csv(sub("predictions")/"nested_v2_oof_private.csv",index=False)
    data=[]
    geo=[]
    for (p,m,s),g in d.groupby(["branch","method","seed"]):
        if smoke:continue
        assert len(g)==31 and g.patient.nunique()==31
        data.append(dict(protocol=p,method=m,seed=s,aggregation="majority_vote",**measures(g)))
        geo.append(dict(protocol=p,method=m,seed=s,**geometric(g[PROB].to_numpy(float),g.true_group.to_numpy(int))))
    pd.DataFrame(data).to_csv(sub("tables")/"nested_v2_metrics_by_seed.csv",index=False)
    pd.DataFrame(geo).to_csv(sub("statistics")/"nested_oof_probability_separability.csv",index=False)
    if smoke:return
    n=d.query("branch=='augmentation_and_pca'")
    h=heterogeneity()
    pa,by=compare_groups("nested_v2",n.query("method=='aug2'"),n.query("method=='matched_pool'"),h)
    c=nested_ci(pa)
    write_json(sub("statistics")/"nested_matched_pair_interval.json",c)
    paired_by_seed=pa.groupby(["seed","true_group"]).correct_delta.mean().groupby("seed").mean()
    paired_by_seed.rename("delta_BA").to_csv(sub("statistics")/"nested_matched_delta_BA_by_seed.csv")
    repeated=pd.read_csv(sub("predictions")/"repeated_fixed_patient_oof.csv").query("aggregation=='majority_vote'")
    models={"repeated_fixed":repeated,"pca_only":d.query("branch=='pca_only'"),"augmentation_and_pca":n}
    rows=[]
    for other in ("repeated_fixed","pca_only"):
        for method in ("baseline","emsc","aug1","aug2","aug3","matched_pool"):
            gp=pair_predictions(n[n.method.eq(method)],models[other][models[other].method.eq(method)])
            rows.append(dict(branch_a="augmentation_and_pca",branch_b=other,method_a=method,method_b=method,**nested_ci(gp)))
    for branch,values in models.items():
        gp=pair_predictions(values.query("method=='aug2'"),values.query("method=='matched_pool'"))
        rows.append(dict(branch_a=branch,branch_b=branch,method_a="aug2",method_b="matched_pool",**nested_ci(gp)))
    pd.DataFrame(rows).to_csv(sub("statistics")/"nested_paired_model_comparisons.csv",index=False)
    return d

def fixed_heterogeneity():
    t=pd.read_csv(sub("predictions")/"comment5_seed42_oof.csv")
    return compare_groups("fixed_seed42",t.query("method=='aug2'"),t.query("method=='matched_pool'"),heterogeneity())


def manuscript_paired_table(data):
    """Replay the exact reviewed Table S5 notebook cell using fresh OOF calls."""
    case=sub("statistics/reviewer2_table_s5")
    for key,g in data.groupby("method",sort=False):
        slug=MAP[key].replace("+","_plus_").replace(" ","_")
        g.sort_values("fold").to_csv(case/f"patient_preds_{slug}_seed42_majority.csv",index=False)
    from Function.quality import run_table_s5
    ns = run_table_s5(case)
    tab=ns["results_paired"]
    tab.to_csv(sub("tables")/"Table_S5_Paired_Comparisons.csv",index=False)
    return tab
