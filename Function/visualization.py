"""Build self-contained figure packages from newly replayed tables and predictions."""
from collections import OrderedDict
from pathlib import Path
from importlib import import_module
import json
import re
import shutil
import runpy
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from Function.data_loading import OUTPUT, AUDIT, sub, write_json, sha

METHOD={"baseline":"Preprocessed","preprocessed":"Preprocessed","fft":"FFT","emsc":"EMSC","fft_emsc":"FFT + EMSC",
        "standard_emsc":"Standard EMSC","matched_pool":"Matched pooling","pool":"Independent pooling",
        "aug1":"Aug1","aug2":"Aug2","aug3":"Aug3","aug3_aug1":"Aug3 + Aug1","aug1_emsc":"Aug1 + EMSC",
        "aug2_emsc":"Aug2 + EMSC","aug3_emsc":"Aug3 + EMSC","aug3_aug1_emsc":"Aug3 + Aug1 + EMSC"}
ORDER=["baseline","fft","emsc","fft_emsc","aug1","aug2","aug3","aug3_aug1","aug1_emsc","aug2_emsc","aug3_emsc","aug3_aug1_emsc"]
A1=["raw","aug1_raw_resampling","aug1_spectrum_mixing","aug1_patient_unaligned","original_aug1"]
A2=["raw","pool_only","c5_v5_resample_l2","c2_v5_class_random","original_aug2"]
A3=["raw","aug3_raw_resampling","aug3_zero_noise","original_aug3"]
ABL_NAMES=dict(raw="Preprocessed",aug1_raw_resampling="Resampling",aug1_spectrum_mixing="Spectrum mixing",
               aug1_patient_unaligned="Shuffled indices",original_aug1="Aug1",pool_only="Pooling only",
               c5_v5_resample_l2="Prototype resampling",c2_v5_class_random="Prototype mixing",original_aug2="Aug2",
               aug3_raw_resampling="Resampling",aug3_zero_noise="Patient mean resampling",original_aug3="Aug3")
H_ORDER=["Low","Medium","High"]
L=[1,2,5]
D={"Lymphoma":1,"Leukemia":2,"RMS":5,"Rhabdomyosarcoma":5}
DISEASES = ["Lymphoma", "Leukemia", "RMS"]
HEATMAP_LABELS = {
    **{key: label.replace(" + ", "+") for key, label in METHOD.items()},
    "fft": "Preprocessed+FFT", "emsc": "Preprocessed+EMSC",
    "spectrum_or_prototype": "Spectrum level", "majority_vote": "Majority vote",
    "probability_average": "Probability average",
}
PUBLICATION_IDS=[*(f"Figure_{n:02}" for n in range(3,7)),*(f"Figure_S{n}" for n in range(1,28))]
ALL_IDS=PUBLICATION_IDS+["Figure_Nested_Pooling_Comparison"]

CAPTIONS={
"Figure_01":"Data acquisition, pixel-level processing and patient-level validation. Within each patient fold, training-only enhancement references, generation and model fitting precede prediction on the held-out patient. Original EMSC can use its unlabeled measured spectra.",
"Figure_02":"Original EMSC, three augmentation strategies and the PCA–LDA classification model. Mixing and spectral generation use only the fold's training patients. Stage and requested generation dimension are independent of classifier PCA.",
"Figure_03":"Mean and per-spectrum SD, followed by descriptive PCA scores for preprocessed, FFT–EMSC and generated Aug1 spectra. The displayed Aug1 configuration generates 100 pseudo-patients per disease, distinct from the fixed classifier's 16.",
"Figure_04":"A1–A3 show measured and generated leukemia scores after independently fitted PCA using all disease groups in each representation. B1–B3 compare descriptive Fisher score, inter-/intra-class ratio and Davies–Bouldin index. Aug1/Aug2/Aug3 in B are their generator-specific generated-only representations. These are global spectral descriptors.",
"Figure_05":"Fixed-configuration LOPO-CV, augmentation seed 42. Panel A uses measured plus generated data where applicable. Panel B uses generated-only augmentation fits and repeats the four preprocessing and enhancement references. All panels report BA on held-out spectra or Aug2 prototypes, and by patient-level majority vote and probability average. The PCA global RNG policy of the replay is recorded in the run log.",
"Figure_06":"A1–A2 show fixed and two-stage nested LOPO-CV metrics from ten seeds (42–51, 31 patients). Markers and bars show sample SD across seeds. B1–B3 use held-out patient probabilities as the geometry space. C1 shows descriptive within-disease heterogeneity. C2 compares mean group BA for Aug2 and matched pooling. C3 shows mean recoveries and losses per seed.",
"Figure_S2":"Locally selected 1350–1477 cm⁻¹ PCA plots. A describes FFT magnitudes before coefficient filtering. B describes reconstructed spectra after the local 0.04 cycles/index threshold. The classification FFT applied a separate global 0.05 cutoff across concatenated windows.",
"Figure_S12":"By augmentation strategy, panels show median peak displacement, standardized band-area ratios, and angular agreement with eligible measured references. Aug2 uses pooled measured references. Measured reference queries exclude their own patient. Generated queries may correlate with source patients. This is a spectral plausibility comparison.",
"Figure_S22":"Training-fold spectral geometry, separate patient OOF probability geometry and ternary probability distributions for fixed seed-42 LOPO-CV. The training bars summarize fold variation. Crosses denote incorrect patient labels.",
"Figure_S24":"Retrospective stratification of patient distances and seed-42 fixed augmentation compared with representation-matched pooling. Recovery and loss count within-patient changes in majority-vote labels.",
"Figure_S23":"A1–A3 summarize the ablation arms over ten seeds. B1–B3 show seed-42 native pooling, generation-only pooling and alpha sensitivity. C1–C3 compare fresh generation and duplication at counted per-class training budgets. Bars show between-seed SD for repeated experiments.",
"Figure_S25":"Recorded sex and age by disease, full-cohort age-and-sex, spectra-only and combined fits on identical LOPO folds, and patient-level majority-vote confusion counts. Percentile error bars come from patient-cluster bootstrap.",
"Figure_S26":"Training-fold PCA with seven classifier components. BA and patient count confusion matrices for the full cohort and three restricted cohorts. Whiskers show disease-stratified patient bootstrap uncertainty.",
"Figure_S27":"Independent eight-PC restricted cohort evaluation. Same subgroup membership as Figure S26. Each matrix compares processing variants for spectrum/prototype, majority vote and probability average with a shared BA color range.",
"Figure_S28":"Training-only class reference and first interference loading in original EMSC, followed by within-patient, label-independent held-out adaptation. The standard training-derived comparator uses a global training reference and interference loading in both branches.",
"Figure_Nested_Pooling_Comparison":"Nested LOPO-CV on 31 patients at ten seeds. A shows individual seed BA and mean ± sample SD. B reports the patient-paired Aug2 minus matched pooling difference with a descriptive 95% stratified patient-bootstrap interval that retains the seeds for each sampled patient."
}

def loc(key): return sub(key)
def csv(p):
    if not p.exists():raise FileNotFoundError(p)
    return pd.read_csv(p,float_precision="round_trip")
def panel(i,kind,data,source,title="",**config):
    return ({"id":i,"kind":kind,"title":title,"source":str(source.relative_to(OUTPUT)),**config},data)

def private_to_display(df):
    copy=df.copy()
    for c in ("patient","Patient","id"):
        if c in copy:
            import hashlib
            copy[c]=copy[c].astype(str).map(lambda x:"P-"+hashlib.sha256(("csbj-local/"+x).encode()).hexdigest()[:8] if x.startswith("Patient#") else x)
    return copy

def spectral_panel(i,method,kind,title=None,**opts):
    suffix={"profiles":"profiles.csv","scores":"scores.csv.gz","loadings":"loadings.csv"}[kind]
    p=loc("data/spectral")/f"{method}_{suffix}"
    d=csv(p)
    if kind=="scores":
        loading=loc("data/spectral")/f"{method}_loadings.csv"
        if loading.is_file():
            ld=csv(loading)
            for field in ("x","y"):
                comp=opts.get(field,"PC1" if field=="x" else "PC2")
                if "EV"+comp[-1] in ld:
                    opts[field+"label"]=f"{comp} ({ld['EV'+comp[-1]].iloc[0]:.1%})"
            opts["explained_variance_source"]=str(loading.relative_to(OUTPUT))
            opts["explained_variance_source_sha256"]=sha(loading)
    return panel(i,kind,d,p,METHOD.get(method, method) if title is None else title,**opts)

def workload(fig):
    """Return exact panel tables and only presentation parameters."""
    if fig=="Figure_03":
        m=("preprocessed","fft_emsc","aug1_generated")
        ts = ("Preprocessing", "Enhancement (FFT + EMSC)", "Augmentation 1")
        profiles = [spectral_panel(chr(65+i), h, "profiles", ts[i], legend_fontsize=9.5)
                    for i, h in enumerate(m)]
        scores = [spectral_panel(chr(68+i), h, "scores", "", marker_size=(16,16,13)[i])
                  for i, h in enumerate(m)]
        return profiles + scores, 3
    if fig=="Figure_04":
        s=[spectral_panel(f"A-{i+1}",k,"scores",f"Augmentation {i+1}",selected_disease="Leukemia",group="origin")
             for i,k in enumerate(("aug1","aug2","aug3"))]
        d=loc("statistics")/"global_separability.csv"
        a=csv(d)
        for i,m in enumerate(("Fisher score","Inter/Intra ratio","Davies-Bouldin index")):
            s.append(panel(f"B-{i+1}","bars",a,d,m,value=m,
                           labels=dict(METHOD, aug1="Augmentation 1", aug2="Augmentation 2",
                                       aug3="Augmentation 3"), rotation=33, annotate=True,
                           ylabel=m,decimals=2,frame=True,ylim=[0,(.9,2.15,5.05)[i]]))
            s[-1][0]["title"] += " ↓" if i == 2 else " ↑"
        return s,3
    if fig in ("Figure_S1","Figure_S3","Figure_S6","Figure_S7","Figure_S8"):
        tag=dict(Figure_S1="raw",Figure_S3="fft",Figure_S6="emsc",Figure_S7="aug2",Figure_S8="aug3")[fig]
        return [spectral_panel("A", tag, "profiles", "",
                               stack_scale=2.5 if tag=="raw" else 1.05),
                spectral_panel("B", tag, "scores", "", marker_size=13),
                spectral_panel("C", tag, "loadings", "")], 3
    if fig=="Figure_S2":
        return [spectral_panel("A","s2a","scores","FFT magnitude",group="id",label_patients=True),
                spectral_panel("B","s2b","scores","Filtered reconstruction",group="id",label_patients=True)],2
    if fig=="Figure_S4":return [spectral_panel("A","preprocessed","loadings","")],1
    if fig=="Figure_S5":
        p=loc("data/spectral")/"s5_fold_scores.csv.gz"
        d=csv(p)
        return [panel(chr(65+i),"scores",g,p,f"Held-out fold {int(k)+1}",x="PC1",y="PC4",group="origin")
                for i,(k,g) in enumerate(d.groupby("fold",sort=False))],3
    if fig=="Figure_S9":
        return [spectral_panel(chr(65+i),x,"loadings","") for i,x in enumerate(("preprocessed","fft_emsc","aug1_generated"))],3
    if fig in ("Figure_S10","Figure_S11"):
        dis="Lymphoma" if fig=="Figure_S10" else "RMS"
        return [spectral_panel(chr(65+i),k,"scores",f"Augmentation {i+1}",selected_disease=dis,group="origin")
             for i,k in enumerate(("aug1","aug2","aug3"))],3
    if fig=="Figure_S12":
        return quality()
    if fig=="Figure_05" or fig in {f"Figure_S{n}" for n in (13,14,15,18,19,20)}:
        return confusion_and_performance(fig)
    if fig=="Figure_S16":
        return emsc_comparison()
    if fig in ("Figure_S17","Figure_S21"):
        return statistical_figure(fig)
    if fig=="Figure_S22":return separability_figure()
    if fig in ("Figure_S24","Figure_06","Figure_Nested_Pooling_Comparison"):
        return nested_and_heterogeneity(fig)
    if fig=="Figure_S23":return ablation()
    if fig in ("Figure_S25","Figure_S26","Figure_S27"):return demographics(fig)
    raise KeyError(fig)


def cm(data):
    M=confusion_matrix(data.true_group,data.pred_group,labels=L)
    assert M.sum()==len(data)
    return pd.DataFrame([{"true_group":a,"pred_group":b,"count":int(M[i,j])} for i,a in enumerate(L) for j,b in enumerate(L)])

def matrix_specs(i,preds,source,title,normalize):
    return panel(i,"matrix",cm(preds),source,title,normalize=normalize,xorder=L,yorder=L,definition="Rows are true group, columns predicted group")

def confusion_and_performance(fig):
    f=loc("tables")/"fixed_seed42_metrics.csv"
    base="fixed_seed42"
    gen="generated_only_seed42"
    if fig=="Figure_05":
        s=[]
        d=csv(f)
        for letter,branch in (("A",base),("B",gen)):
            a=d[d.protocol.eq(branch)]
            if branch==gen:a=pd.concat([d[d.protocol.eq(base)&d.method.isin(ORDER[:4])],a])
            assert a.method.nunique()==12 and a.groupby("method").size().eq(3).all()
            option=["spectrum_or_prototype","majority_vote","probability_average"]
            s.append(panel(letter,"matrix",a,f,"",
                           x="aggregation",y="method",value="BA",xorder=option,yorder=ORDER,
                           xlabel="",ylabel="",cmap="Reds",rotation=30,labels=HEATMAP_LABELS,bold_labels=True,
                           vmin=.45,vmax=.72,white_threshold=.485,annotation_size=10))
        return s,2
    z=int(fig.removeprefix("Figure_S"))
    level={13:"spectrum_or_prototype",14:"probability_average",15:"majority_vote",
           18:"spectrum_or_prototype",19:"probability_average",20:"majority_vote"}[z]
    p=loc("predictions")/("fixed_spectrum_oof.csv.gz" if level=="spectrum_or_prototype" else "fixed_seed42_patient_oof.csv")
    pred=csv(p)
    seq=[]
    for i,m in enumerate(ORDER):
        protocol=gen if z>=18 and i>=4 else base
        h=pred[pred.method.eq(m)&pred.protocol.eq(protocol)]
        if level!="spectrum_or_prototype":h=h[h.aggregation.eq(level)]
        assert h.patient.nunique()==31,(fig,m)
        entry = matrix_specs(chr(65+i), h, p, HEATMAP_LABELS[m], level=="spectrum_or_prototype")
        entry[0].update(xlabel="Predicted" if i >= 8 else "", ylabel="True" if i%4 == 0 else "",
                        hide_xticks=i < 8, hide_yticks=i%4 != 0, show_panel_id=False, vmax=1. if level=="spectrum_or_prototype" else 10)
        seq.append(entry)
    return seq,4

def quality():
    out=loc("statistics/quality")
    b,f,g=[out/x for x in ("04_Feature_distribution_comparison.csv","02_Spectral_biochemical_features.csv","05_Spectral_angle_distances.csv")]
    peak,feat,angle=map(csv,(b,f,g))
    rr=["Amide I / Amide II","1080 / Amide I","1235 / Amide I","1450 / Amide I","CH2 / CH3"]
    pp=["PO2_1080","PO2_1235","Amide_II","Amide_I","CH2_sym","CH2_asym","CH3_asym"]
    labels=["1080","1235","Amide II","Amide I","2850","2920","2960"]
    peak_labels={f"Peak_{a}":z for a,z in zip(pp,labels)}
    result=[]
    rng=np.random.default_rng(42)
    for i,method in enumerate(["Augmentation 1","Augmentation 2","Augmentation 3"]):
        base=chr(65+i)
        data=peak[peak.Method.eq(method)&peak.Feature.isin(peak_labels)].copy()
        data["feature"]=data.Feature.map(peak_labels)
        result.append(panel(base+"-1","peak_positions",data,b,method+" — Peak positions",
                           order=labels,ylabel="Median peak shift (cm⁻¹)"))
        d=feat[feat.Method.eq(method)]
        r=[]
        for name in rr:
            for dis,q in d.groupby("Disease"):
                real=q.loc[q.Type.eq("Real"),name].dropna().to_numpy()
                gen=q.loc[q.Type.eq("Synthetic"),name].dropna().to_numpy()
                if min(len(real),len(gen))<5:continue
                med=np.median(real); spread=np.subtract(*np.quantile(real,[.75,.25]))
                if spread<=1e-12:continue
                for k,series in (("Measured",real),("Generated",gen)):
                    x=rng.choice(series,min(200,len(real),len(gen)),replace=False)
                    r.extend(dict(feature=name,origin=k,disease=dis,value=(e-med)/spread,ratio=e,measured_median=med,measured_IQR=spread) for e in x)
        result.append(panel(base+"-2","box",pd.DataFrame(r),f,method+" — Band ratios",x="feature",rotation=35,
                            ylabel="Band ratio",zero_line=True,show_legend=False,group_order=["Measured","Generated"]))
        a=angle[angle.Method.eq(method)].rename(columns={"Disease":"disease","Type":"origin","Spectral angle (degree)":"value"})
        a.origin=a.origin.map({"Real-to-Real":"Measured","Synthetic-to-Real":"Generated"}).fillna(a.origin)
        result.append(panel(base+"-3","box",a,g,method+" — Spectral similarity",order=DISEASES,
                            ylabel="Spectral angle (degree)",rotation=20,show_legend=False,group_order=["Measured","Generated"]))
    return result,3

def emsc_comparison():
    root=loc("validation/emsc")
    source=root/"patient_oof.csv"
    metrics=root/"metrics.csv"
    d=csv(metrics)
    use=["baseline","emsc","standard_emsc"]
    labels = dict(METHOD, baseline="Original baseline", emsc="Original EMSC")
    a=[panel("A","bars",d[d.method.isin(use)],metrics,"Comparison of EMSC correction strategies",labels=labels,order=use,
        low="low",high="high",ylim=[0,1.06],annotate=True,
        ylabel="Patient-level balanced accuracy",reference=1/3,annotation_size=9)]
    t=csv(source)
    for i,method in enumerate(use,1):
        ba = d.loc[d.method.eq(method), "estimate"].iloc[0]
        spec = matrix_specs(chr(65+i), t[t.method.eq(method)], source, f"{labels[method]}\nBA = {ba:.3f}", False)
        spec[0].update(vmax=12, annotation_size=13, rotation=35, bold_labels=True)
        a.append(spec)
    return a,2

def statistical_figure(fig):
    out=loc("statistics")
    p=out/"reviewer2_bootstrap.csv";pairs=out/"reviewer2_paired_comparisons.csv"
    if fig=="Figure_S17":
        d=csv(p)
        seq=[]
        for i,names in enumerate([["BA","accuracy","macro_F1"],["macro_precision","macro_recall"]]):
            seq.append(panel(chr(65+i),"bars",d[d.metric.isin(names)],p,("Classification performance", "Macro-averaged precision and recall")[i],group="metric",
                   group_order=names,low="lo_95",high="hi_95",ylim=[0,1.08],
                   rotation=23,ylabel="Patient-level performance",legend="lower center",
                   legend_anchor=[.5,1.02],legend_columns=len(names),title_pad=29,
                   group_labels={"BA":"Balanced accuracy","accuracy":"Accuracy","macro_F1":"Macro-F1",
                                 "macro_precision":"Macro precision","macro_recall":"Macro recall"},
                   labels=dict(METHOD,baseline="Baseline",aug1="Aug 1",aug2="Aug 2",
                               aug3="Aug 3",aug3_aug1="Aug 3 + 1")))
        return seq,2
    o=loc("predictions")/"seed42_statistical_patient_oof.csv"
    d=csv(o)
    a = []
    for letter, method, label in (("A", "baseline", "Baseline"), ("B", "aug2", "Augmentation 2")):
        subset = d[d.method.eq(method)]
        correct = subset.true_group.eq(subset.pred_group).sum()
        a.append(matrix_specs(letter, subset, o,
                              f"{label}\n{correct}/{len(subset)} patients correctly classified", False))
    pp = out/"reviewer2_class_sensitivity.csv"
    values = csv(pp).query("method in ['baseline','aug2']")
    a.append(panel("C", "sensitivity_points", values, pp, "Class-specific sensitivity\n(95% exact CI)",
                   order=DISEASES, ylim=[0, 1.04], title_pad=31))
    paired = d[d.method.isin(["baseline", "aug2"])].copy()
    paired["correct"] = paired.true_group.eq(paired.pred_group)
    paired = paired.pivot(index=["patient", "true_group"], columns="method", values="correct").reset_index()
    mapping = {(True,True):"Both correct", (False,True):"Improved",
               (True,False):"Worsened", (False,False):"Both wrong"}
    paired["category"] = [mapping[(a, b)] for a, b in zip(paired.baseline, paired.aug2)]
    paired["disease"] = paired.true_group.map({1:"Lymphoma",2:"Leukemia",5:"RMS"})
    counts = paired.groupby(["disease","category"]).size().rename("count").reset_index()
    improved = paired.category.eq("Improved").sum()
    worsened = paired.category.eq("Worsened").sum()
    a.append(panel("D", "category_stack", counts, o,
                   f"Paired patient-level changes\nImproved: {improved}   Worsened: {worsened}",
                   order=DISEASES, group_order=list(mapping.values()), title_pad=38))
    return a,2

def separability_figure():
    p=loc("statistics")/"training_fold_separability.csv";q=loc("statistics")/"comment5_oof_separability.csv"
    o=loc("predictions")/"comment5_seed42_oof.csv"
    x=csv(p);y=csv(q);d=csv(o)
    out=[]
    order = ["baseline","emsc","matched_pool","aug2"]
    labels = dict(METHOD, matched_pool="Pooling only", aug2="Augmentation 2")
    for i,key in enumerate(["Fisher score","Inter/Intra ratio","Davies-Bouldin index"]):
        suffix = " ↓" if i == 2 else " ↑"
        a=x.groupby("method")[key].agg(estimate="mean",sd="std").reset_index()
        out.append(panel(f"A{i+1}","bars",a,p,key+suffix,err="sd",labels=labels,order=order,
                         rotation=26,ylabel="",annotate=True,frame=True))
        out.append(panel(f"B{i+1}","bars",y,q,"OOF "+key+suffix,value=key,labels=labels,order=order,
                         rotation=26,ylabel="",annotate=True,frame=True))
    out.sort(key=lambda row: row[0]["id"])
    for i,m in enumerate(["baseline","emsc","aug2"]):
        rows = d[d.method.eq(m)]
        ba = rows.assign(correct=rows.true_group.eq(rows.pred_group)).groupby("true_group").correct.mean().mean()
        out.append(panel(f"C{i+1}","simplex",rows,o,f"{labels[m]}\nBA = {ba:.3f}"))
    return out,3

def performance_panel(i,path,branch,order,title,metrics=("BA","macro_F1","macro_AUROC")):
    d=csv(path)
    if "protocol" in d and branch:d=d[d.protocol.eq(branch)]
    d=d[d.method.isin(order)]
    if "aggregation" in d:d=d[d.aggregation.eq("majority_vote")]
    assert d.groupby("method").seed.nunique().eq(10).all() and d.method.nunique()==len(order)
    m=d.melt(id_vars=["method","seed"]+(["protocol"] if "protocol" in d else []),value_vars=list(metrics),
         var_name="metric",value_name="estimate")
    m.metric=m.metric.replace({"macro_F1":"Macro-F1","macro_AUROC":"Macro-AUROC"})
    s=m.groupby(["method","metric"]).estimate.agg(mean="mean",sd="std").reset_index()
    m=m.merge(s,on=["method","metric"],validate="many_to_one")
    return panel(i,"bars",m,path,title,group="metric" if len(metrics)>1 else None,order=order,labels=METHOD,rotation=12,
                 dots=True,annotate=True,ylabel="Patient-level score",ylim=[.28,.94],reference=1/3 if len(metrics)>1 else None)

def hetero_panels(protocol):
    h=loc("statistics")/"heterogeneity_group_membership_private.csv"
    p=loc("statistics")/f"heterogeneity_{protocol}_by_seed.csv"
    f=loc("predictions")/f"heterogeneity_{protocol}_pairs_private.csv"
    d=csv(p)
    names=["BA_pool","BA_aug","recovered","lost","delta_BA"]
    gaps=csv(h)
    a=panel("C1","heterogeneity",gaps,h,"Baseline spectral heterogeneity")
    z=d.groupby("group")[names].agg(["mean","std"]).reset_index()
    z.columns=["group"]+[f"{k}_{s}" for k,s in z.columns.tolist()[1:]]
    pieces=[]
    for metric, groups in [(("BA_pool","BA_aug"),("Pooling","Aug2")),(("recovered","lost"),("Recovered","Lost"))]:
        j=len(pieces)
        q=pd.concat([z.rename(columns={k+"_mean":"estimate",k+"_std":"sd"}).assign(arm=mark)[["group","estimate","sd","arm","delta_BA_mean"]]
                    for k,mark in zip(metric,groups)],ignore_index=True)
        q=q.merge(d[["group","n_patients"]].drop_duplicates(),on="group")
        labs={grp:f"{grp}\n(n={int(q.loc[q.group.eq(grp),'n_patients'].iloc[0])})" for grp in H_ORDER}
        pieces.append(panel(f"C{j+2}","bars",q,p,"Heterogeneity-stratified BA" if not j else "Patient recovery or loss",
                           x="group",group="arm",err="sd",order=H_ORDER,labels=labs,annotate=True,delta_label="delta_BA_mean" if not j else None,
                           decimals=3 if not j else 2,ylabel="BA" if not j else "Patients per seed",
                           ylim=[0,1.03] if not j else None,definition="Sample SD across seeds. Patient-level pair file: "+str(f.relative_to(OUTPUT))))
    return [a,*pieces]

def nested_and_heterogeneity(fig):
    out=loc("tables")
    n=out/"nested_v2_metrics_by_seed.csv"
    if fig=="Figure_S24":
        a=hetero_panels("fixed_seed42")
        for target,id_ in zip(a,["A","B","C"]):target[0]["id"]=id_
        return a,3
    if fig=="Figure_Nested_Pooling_Comparison":
        a=performance_panel("A",n,"augmentation_and_pca",["baseline","matched_pool","aug2","aug3","pool"],
                 "Independent and matched pooling",("BA",))
        p=loc("statistics")/"nested_matched_pair_interval.json"
        d=json.loads(p.read_text())
        delta=csv(loc("statistics")/"nested_matched_delta_BA_by_seed.csv")
        delta=delta.assign(label="Aug2 − matched pooling",estimate=d["delta_BA_mean"],low=d["lo_95"],high=d["hi_95"])
        b=panel("B","interval",delta,p,"Paired patient-bootstrap interval")
        return [a,b],2
    methods=["baseline","aug1","aug2","aug3"]
    fixed=out/"repeated_fixed_metrics.csv"
    a=performance_panel("A1",fixed,"repeated_fixed",methods,"Fixed-configuration LOPO")
    b=performance_panel("A2",n,"augmentation_and_pca",methods,"Nested LOPO")
    p=loc("statistics")/"nested_oof_probability_separability.csv"
    d=csv(p).query("protocol=='augmentation_and_pca'")
    show=["baseline","emsc","matched_pool","aug2"]
    assert d[d.method.isin(show)].groupby("method").size().eq(10).all()
    c=[]
    for i,key in enumerate(["Fisher score","Inter/Intra ratio","Davies-Bouldin index"],1):
        z=d[d.method.isin(show)][["method","seed",key]].rename(columns={key:"estimate"}).copy()
        z["sd"]=z.groupby("method").estimate.transform("std")
        c.append(panel(f"B{i}","bars",z,p,"",err="sd",order=show,
                       labels=dict(METHOD,matched_pool="Matched\npooling"),rotation=0,
                       annotate=True,ylabel=key,ylim=[0,(.45,1.25,30)[i-1]]))
    # The layout reserves the third slot of row A by spanning it with the two performance panels.
    return [a,b,*c,*hetero_panels("nested_v2")],3

def ablation():
    p=loc("statistics")/"ablation_a_by_seed.csv"
    d=csv(p)
    result=[]
    for i,order in enumerate([A1,A2,A3],1):
        q=d[d.method.isin(order)].melt(id_vars=["method","seed"],value_vars=["BA","macro_AUROC"],var_name="metric",value_name="estimate")
        assert q.groupby(["method","metric"]).size().eq(10).all()
        result.append(panel(f"A{i}","bars",q,p,f"Aug{i} mechanistic controls",group="metric",order=order,labels=ABL_NAMES,rotation=25,dots=True,mark_seed42=False,ylabel="Patient-level score",ylim=[.35,.95]))
    root=loc("statistics/sensitivity")
    preferred=root/"Metrics.csv"
    if preferred.exists():
        f=preferred
    else:
        root=loc("statistics/sensitivity_workspace/reviewer3_outputs/Original_Aug2_Exact_Anchored_Seed42")
        f=root/"Metrics.csv"
    if not f.exists():
        available=[p for p in root.glob("*.csv") if "metric" in p.name.lower()]
        if len(available)!=1:raise FileNotFoundError(f"Unable to locate replayed sensitivity metrics: {available}")
        f=available[0]
    z=csv(f)
    for i,key in enumerate(("native_pooling","generation_only","dirichlet_alpha"),1):
        q=z[z.experiment.eq(key)].copy()
        if len(q)==0:raise ValueError(f"No sensitivity rows for {key}")
        x="value"
        auc="macro_AUROC" if "macro_AUROC" in q else "macro_AUC"
        q=q.melt(id_vars=[x],value_vars=["BA",auc],var_name="metric",value_name="estimate")
        result.append(panel(f"B{i}","lines",q,f,key.replace("_"," ").capitalize(),x=x,value="estimate",
                           xlabel="Dirichlet concentration" if i==3 else "Spectra per pool",ylabel="Patient-level score",log=True,star=.6 if i==3 else 16))
    r=loc("statistics")/"ablation_native_dose_by_seed.csv"
    q=csv(r)
    for i,m in enumerate(("aug1","aug2","aug3"),1):
        d=q[q.method.eq(m)].melt(id_vars=["method","seed","budget","condition"],value_vars=["BA","macro_AUROC"],var_name="metric",value_name="value")
        d["series"]=d.metric+" / "+d.condition
        result.append(panel(f"C{i}","lines",d,r, f"Aug{i} fresh vs duplicated",x="budget",group="series",value="value",log=True,
                           metric_styles=True,xlabel="Generated spectra per class",ylabel="Patient-level score"))
    return result,3

def demographics(fig):
    if fig=="Figure_S25":
        r=loc("demographic/S25")
        p=r/"metadata_for_panels_private.csv"
        d = csv(p).replace({"diagnosis":{"Rhabdomyosarcoma":"RMS"}})
        if set(d.diagnosis) != set(DISEASES):
            raise ValueError("The demographic panels require the three study diagnosis groups.")
        a=d.groupby(["diagnosis","sex"]).size().rename("estimate").reset_index()
        c=[panel("A","category_stack",a.rename(columns={"diagnosis":"disease","sex":"category","estimate":"count"}),
                 p,"Sex distribution",order=DISEASES,group_order=sorted(a.sex.unique()),ylabel="Number of patients",
                 legend_location="upper right",legend_anchor=(.99,.99),ylim=[0,14]),
           panel("B","box",d.rename(columns={"diagnosis":"disease","age":"value"}),p,"Age distribution",group=None,ylabel="Age (years)",order=DISEASES,disease_colors=True,rotation=20)]
        q=r/"classification_performance_all_levels.csv"
        z=csv(q).replace({"level_label":{"Patient level":"Majority vote"}})
        c.append(panel("C","bars",z,q,"Classification performance",x="model_label",group="level_label",value="balanced_accuracy",
                       low="ci_low",high="ci_high",rotation=18,ylabel="Balanced accuracy",ylim=[0,1.05],
                       reference=1/3,group_labels={"Majority vote":"Patient level"}))
        for i,key in enumerate(("demographic","spectral","combined"),3):
            f=r/f"{key}_patient_predictions.csv.gz"
            truth = csv(f)
            matrix = cm(truth)
            vote = matrix.assign(correct=matrix["count"].where(matrix.true_group.eq(matrix.pred_group), 0))
            totals = vote.groupby("true_group")[["count", "correct"]].sum()
            ba = (totals.correct / totals["count"]).mean()
            label = {"demographic":"Sex + age data", "spectral":"Spectral data", "combined":"Combined data"}[key]
            c.append(matrix_specs(chr(65+i), truth, f, f"{label}\nPatient level, BA = {ba:.2f}", False))
        return c,3
    if fig=="Figure_S26":
        root=loc("demographic/S26")
        p=root/"stratified_performance_summary.csv"
        d=csv(p).query("metric=='balanced_accuracy'").copy()
        labels={"patient":"Majority vote","probability":"Probability average","spectrum_descriptive":"Spectrum level"}
        d["aggregation"]=d.aggregation.replace(labels)
        # Resample patients within disease, then evaluate their full spectrum bundles.
        for cohort,key in zip(d.cohort.unique(),("full_cohort","male_only","common_age","male_common_age")):
            x=csv(root/f"{key}_spectrum_oof.csv")
            sel=d.cohort.eq(cohort)&d.aggregation.eq("Spectrum level")
            rng=np.random.default_rng(42)
            z=x.assign(match=x.true_group.eq(x.pred_group)).groupby(["true_group","patient"]).match.mean()
            draws=[]
            for _,c in z.groupby(level=0):
                v=c.to_numpy()
                draws.append(v[rng.integers(len(v),size=(10000,len(v)))].mean(axis=1))
            d.loc[sel,["ci95_low","ci95_high"]]=np.quantile(np.mean(draws,axis=0),[.025,.975])
        value="estimate"
        g="aggregation"
        low="ci95_low"
        high="ci95_high"
        a=[panel("A","bars",d,p,"Age- and sex-stratified sensitivity analyses",x="cohort",group=g,
                 group_order=["Spectrum level","Majority vote","Probability average"],value=value,
                 low=low,high=high,ylim=[0,1.04],ylabel="Balanced accuracy",reference=1/3,
                 labels={name:f"{name}\n(n = {group.n_patients.iloc[0]})" for name,group in d.groupby("cohort")})]
        paths=["full_cohort","male_only","common_age","male_common_age"]
        for i,k in enumerate(paths,1):
            f=root/f"{k}_patient_oof.csv"
            vote = d[d.cohort.eq(d.cohort.unique()[i-1]) & d.aggregation.eq("Majority vote")].iloc[0]
            title = f"{vote.cohort} (n = {vote.n_patients})\nPatient level, BA = {vote.estimate:.2f}"
            a.append(matrix_specs(chr(65+i),csv(f),f,title,False))
        return a,3
    p=loc("demographic/S27")/"fig6_demographic_control_summary.csv"
    d=csv(p)
    options=["spectrum_or_prototype","majority_vote","probability_average"]
    a=[]
    for i,(name,f) in enumerate(d.groupby("cohort",sort=False)):
        assert f.method.nunique()==12,(name,len(f))
        a.append(panel(chr(65+i),"matrix",f,p,name,x="aggregation",y="method",value="BA",xorder=options,yorder=ORDER,cmap="Reds",rotation=27,labels=dict(HEATMAP_LABELS,majority_vote="Patient level"),
                       xlabel="",ylabel="",vmin=0,vmax=.75,white_threshold=.45))
    return a,2

def doc_caption(fig):
    p=AUDIT/"document_blocks_private.json"
    if not p.exists():return ""
    rec=json.loads(p.read_text())
    label="Figure "+(fig[7:] if fig.startswith("Figure_S") else str(int(fig[7:])) if re.fullmatch(r"Figure_\d+",fig) else "")
    doc="SI" if "Figure_S" in fig else "MS"
    for r in rec[doc]:
        if re.match(re.escape(label)+r"[.\s]",r["text"]) and (label+" summarizes") not in r["text"]:
            return r["text"]
    return ""

def settings_for(fig):
    if fig=="Figure_S2":return "Local spectral frequency comparison","03_Spectral_Enhancement.ipynb","Descriptive local FFT, 1350–1477 cm⁻¹",[42]
    if fig in ("Figure_01","Figure_02","Figure_S28"):return "Spectral enhancement and augmentation implementation","03_Spectral_Enhancement.ipynb","Published workflow schematic",[]
    if fig in ("Figure_03","Figure_04",*(f"Figure_S{x}" for x in range(1,12))): return "Global descriptive spectra plus independent PCA diagnostics","06_Spectral_Separability.ipynb","Descriptive; patient holdout only S5",[42]
    if fig=="Figure_S12":return "Spectral plausibility","05_Spectral_Quality.ipynb","Descriptive representation-matched draws",[42]
    if fig in ("Figure_06","Figure_Nested_Pooling_Comparison"):return "Ten-seed model replay","10_Nested_LOPO_CV.ipynb","Repeated fixed and method-specific V2 nested",[42,43,44,45,46,47,48,49,50,51]
    if fig=="Figure_S22":return "Training-fold spectral metrics and patient OOF probabilities","06_Spectral_Separability.ipynb","Fixed seed-42 diagnostic path",[42]
    if fig=="Figure_S24":return "Retrospective normalized spectral variability","11_Patient_Heterogeneity.ipynb","Fixed seed 42",[42]
    if fig=="Figure_S23":return "Ablation, Aug2 sensitivity and quantity","09_Ablation_Study.ipynb","Ten-seed fixed A/C and seed-42 B",list(range(42,52))
    if fig in ("Figure_S25","Figure_S26","Figure_S27"):return "Demographic reconstruction","12_Demographic_Analysis.ipynb","Full cohort or independently retrained restricted LOPO",[42]
    if fig in ("Figure_S17","Figure_S21"):return "Patient-level inference from replayed seed-42 predictions","08_Statistical_Analysis.ipynb","Fixed seed 42",[42]
    return "Fixed manuscript classification replay","07_Fixed_LOPO_CV.ipynb","Fixed LOPO seed 42",[42]

CONFUSION_GRIDS = {"Figure_S13", "Figure_S14", "Figure_S15", "Figure_S18", "Figure_S19", "Figure_S20"}


def configure_figure_style(cfg):
    """Apply panel geometry and graphical encodings from the author figures."""
    name = cfg["figure_id"]
    style = cfg["style"]
    style.update(font_size=10, title_size=11, axis_linewidth=1.15)
    sizes = {
        "Figure_03": (12, 6.65), "Figure_04": (12, 7.0), "Figure_05": (12, 5.8),
        "Figure_06": (13, 9.4), "Figure_S1": (13, 4.1), "Figure_S2": (9, 4.1),
        "Figure_S3": (13, 4.1), "Figure_S4": (6, 5), "Figure_S5": (12, 4.2),
        "Figure_S6": (13, 4.1), "Figure_S7": (13, 4.1), "Figure_S8": (13, 4.1),
        "Figure_S9": (13, 4.1), "Figure_S10": (12, 4.3), "Figure_S11": (12, 4.3),
        "Figure_S12": (13, 9.5), "Figure_S16": (9.2, 6.3), "Figure_S17": (11, 4.0),
        "Figure_S21": (8.5, 8.7), "Figure_S22": (12.5, 10.5), "Figure_S23": (13, 9.4),
        "Figure_S24": (12, 3.7), "Figure_S25": (11, 8.1), "Figure_S26": (13.6, 7.1),
        "Figure_S27": (11.8, 8.1),
    }
    if name in sizes:
        cfg["figsize"] = sizes[name]
    if name in CONFUSION_GRIDS:
        cfg["figsize"] = (11.6, 8.6)
        cfg["row_labels"] = ["Enhancement", "Augmentation", "Combined"]
        style.update(font_size=9, title_size=10)
    if name == "Figure_03":
        style.update(font_size=11, title_size=14, axis_linewidth=1.45, panel_size=16)
    if name in {"Figure_05","Figure_S27"}:
        cfg["shared_colorbar"] = "Balanced accuracy"
    if name == "Figure_05":
        cfg["colorbar_ticks"] = [.45,.50,.55,.60,.65,.70]
    if name == "Figure_06":
        cfg["layout"] = "figure6"
        cfg["row_headers"] = ["", "OOF patient discriminative separability in prediction probability space",
                              "Influence of inter-patient spectral variability"]
        cfg["shared_legend"] = "seed_metrics"
    if name in {"Figure_S16", "Figure_S26"}:
        cfg["layout"] = "spanning"
        cfg["bottom_columns"] = 3 if name == "Figure_S16" else 4
    if name == "Figure_S16":
        style.update(font_size=11, title_size=12, axis_linewidth=1.5, panel_size=15)
    if name in {"Figure_04","Figure_S10","Figure_S11"}:
        cfg["shared_legend"] = "representation"
    if name == "Figure_S12":
        cfg["shared_legend"] = "spectral_quality"
    if name == "Figure_S23":
        cfg["shared_legend"] = "ablation"
    if name == "Figure_S22":
        cfg["shared_legend"] = "simplex"
        cfg["row_headers"] = ["Training spectral separability",
                              "Out-of-fold patient discriminative separability",
                              "Out-of-fold prediction probability distributions"]
    colors = style["colors"]
    colors.update({"Measured":"#9c9c9c", "Lymphoma":"#3979a9", "Leukemia":"#4e9e67", "RMS":"#c94735",
                   "baseline":"#9c9c9c", "emsc":"#3777ac", "matched_pool":"#e5ac47", "aug2":"#4ca66c",
                   "BA":"#3c73a7", "Macro-F1":"#8465a1", "Macro-AUROC":"#c77928", "macro_AUROC":"#c77928",
                   "Pooling":"#e2ad49", "Aug2":"#50a972", "Recovered":"#4aa36b", "Lost":"#cf5447",
                   "Low":"#537dae", "Medium":"#dfaf58", "High":"#ab5555",
                   "Spectrum level":"#71a846", "Majority vote":"#4573b6", "Probability average":"#c95d12"})
    if name == "Figure_04":
        colors.update({key:"#4b78ae" for key in ("preprocessed","fft","emsc","aug1","aug2","aug3")})
    if name == "Figure_S16":
        colors.update(baseline="#4270b7", emsc="#c55a11", standard_emsc="#70ad47")
    if name == "Figure_S17":
        colors.update(BA="#75ab4e", accuracy="#4875b7", macro_F1="#c36116",
                      macro_precision="#438b70", macro_recall="#796c85")
    if name == "Figure_S21":
        colors.update(baseline="#4472b5", aug2="#be631c", **{
            "Both correct":"#4472b5", "Improved":"#70aa47", "Worsened":"#c56522", "Both wrong":"#b9b9b9"})
    if name == "Figure_S25":
        colors.update(F="#b69ac8", M="#7485a4", Female="#b69ac8", Male="#7485a4",
                      female="#b69ac8", male="#7485a4")
    for spec in cfg["panels"]:
        panel_id = spec["id"]
        if name == "Figure_S4":
            spec["show_panel_id"] = False
        if name == "Figure_S12":
            spec["box_frame"] = True
            spec["labels"] = {"Amide I / Amide II":"AI/AII", "1080 / Amide I":"1080/AI",
                              "1235 / Amide I":"1235/AI","1450 / Amide I":"1450/AI","CH2 / CH3":"CH2/CH3"}
            spec["colors"] = {"Generated": {"A":"#4a8fbc","B":"#5ca777","C":"#e1a64a"}[panel_id[0]]}
        if name == "Figure_06" and panel_id.startswith("A"):
            spec.update(show_legend=False, rotation=0, markers=["D","D","D"], marker_edge="#333333",
                        annotation_size=8)
        if name == "Figure_06" and panel_id.startswith("C"):
            spec.update(title="", horizontal_legend=panel_id=="C1", legend="lower center",
                        legend_anchor=[.5,1.01], legend_columns=2, decimals=2,
                        group_labels={"Pooling":"Matched pooling"}, ylabel={
                            "C1":"Normalized inter-patient distance","C2":"Balanced accuracy",
                            "C3":"Mean patient count per seed"}[panel_id])
        if name == "Figure_S23":
            spec["show_legend"] = False
            spec["legend"] = False
            spec["frame"] = True
            spec["ylabel"] = "Patient-level performance"
            spec["markers"] = ["o","D","^"]
            titles = {"A1":"Aug1 mechanisms", "A2":"Aug2 mechanisms", "A3":"Aug3 mechanisms",
                      "B1":"Coupled pooling", "B2":"Generation pooling", "B3":"Dirichlet concentration",
                      "C1":"Aug1: Gen. vs Dup.", "C2":"Aug2: Gen. vs Dup.", "C3":"Aug3: Gen. vs Dup."}
            if panel_id.startswith("B"):
                spec["xlabel"] = {"B1":"Pooling size P","B2":"Generation pooling P","B3":"Dirichlet concentration α"}[panel_id]
            if panel_id.startswith("C"):
                spec.update(ticks=[256,1024,4096],tick_labels=["256","1,024","4,096"],xlabel="Synthetic spectra per class")
            if panel_id in titles:
                spec["title"] = titles[panel_id]
        if name == "Figure_S24":
            spec["title"] = {"A":"Inter-patient spectral variability","B":"Heterogeneity-stratified BA",
                             "C":"Patient recovery and loss"}[panel_id]
            spec.update(frame=True, decimals=2 if panel_id=="B" else 0, delta_decimals=2,
                        group_labels={"Pooling":"Pooling only","Aug2":"Augmentation 2"})
            if panel_id == "B":
                spec.update(ylabel="Balanced accuracy",ylim=[0,1.2],reference=1/3,
                            xlabel="Baseline heterogeneity")
            if panel_id == "C":
                spec.update(ylabel="Number of patients",ylim=[0,3],xlabel="Baseline heterogeneity")
        if name == "Figure_S26" and panel_id not in ("A",):
            spec["rotation"] = 28
        if name == "Figure_S25" and panel_id == "B":
            spec["colors"] = {"RMS":"#4576a4", "Lymphoma":"#c74946", "Leukemia":"#5c916b"}


def prepare(fig):
    root=loc("figures")/("SI" if "Figure_S" in fig or "Comparison" in fig else "MS")/fig
    root.mkdir(parents=True,exist_ok=True)
    data=root/"source_data";data.mkdir(exist_ok=True)
    panels,n_col=workload(fig)
    for spec,df in panels:
        ext=".csv.gz" if len(df)>30000 else ".csv"
        f=data/f"Panel_{spec['id']}{ext}"
        if spec["kind"] == "scores" and "id" in df and not spec.get("selected_disease"):
            df = df.copy()
            df["display_shade"] = np.nan
            for _, group in df.groupby("disease"):
                patients = sorted(group.id.unique())
                shades = dict(zip(patients, np.linspace(.20, .90, len(patients))))
                df.loc[group.index, "display_shade"] = group.id.map(shades)
        private_to_display(df).to_csv(f,index=False)
        spec["file"]=str(f.relative_to(root))
        src=OUTPUT/spec["source"]
        spec["source_sha256"]=sha(src)
    name,nb,protocol,seeds=settings_for(fig)
    nb="data_augmentation_script.ipynb"
    cfg={"figure_id":fig,"source_experiment":name,"notebook":nb,"protocol":protocol,"seeds":seeds,"n_patients":31,
         "rows":int(np.ceil(len(panels)/n_col)),"cols":n_col,
         "figsize":[4.15*n_col,3.05*int(np.ceil(len(panels)/n_col))],
         "panels":[spec for spec,_ in panels],
         "style":{"font_family":"Arial","font_size":9,"title_size":10,"axis_linewidth":.85,
                  "line_width":1.15,"dpi":600,"formats":["png","pdf","svg"],"panel_formats":[],"colors":{}}}
    configure_figure_style(cfg)
    # Extra source tables have complete folds/probabilities. Panel data are self-contained.
    if fig in ("Figure_06","Figure_S24"):
        k="nested_v2" if fig=="Figure_06" else "fixed_seed42"
        q=loc("predictions")/f"heterogeneity_{k}_pairs_private.csv"
        private_to_display(csv(q)).to_csv(data/"Patient_Pairs_Restricted.csv",index=False)
    write_json(root/"figure_config.yaml",cfg)
    caption=CAPTIONS.get(fig) or doc_caption(fig)
    (root/"caption.md").write_text(f"# {fig.replace('_',' ')}\n\n{caption}\n\nCalculation protocol: {protocol}.\n")
    shutil.copyfile(Path(__file__).with_name("figure_rendering.py"),root/"plot_common.py")
    (root/"plot_figure.py").write_text("from pathlib import Path\nfrom plot_common import render\nif __name__ == '__main__':\n    render(Path(__file__).resolve().parent)\n")
    (root/"README.md").write_text(f"# {fig.replace('_',' ')}\n\nRun `python plot_figure.py` beside the figure configuration. Source tables are derived from {name}. Edit style and axes in figure_config.yaml. No modeling is performed here. Some tables contain restricted patient-level observations and must stay in the local project.\n")
    return root

def render_all(ids=None,plot_only=False):
    from Function.figure_rendering import render
    all_fig=ALL_IDS if ids is None else ids
    records=[]
    for i in all_fig:
        name,nb,protocol,seeds=settings_for(i)
        nb="data_augmentation_script.ipynb"
        p=loc("figures")/("SI" if "Figure_S" in i or "Comparison" in i else "MS")/i
        try:
            root=p if plot_only else prepare(i)
            if plot_only:
                prior=json.loads((root/"manifest.json").read_text())
                if not all((root/k).is_file() and sha(root/k)==v for k,v in prior["source_tables"].items()):
                    raise ValueError("Panel sources differ from the verified replay. Rebuild the experiment-linked package first.")
            record=render(root)
            state="REGENERATED"
            issue=""
        except Exception as exc:
            import traceback
            (loc("logs")/f"{i}_error.log").write_text(traceback.format_exc())
            state="MISSING SOURCE OR FAILED"
            issue=f"{type(exc).__name__}: {exc}".replace(str(OUTPUT)+"/","")
            record={"panels":{"":{}}}
        for panel_id,entry in record["panels"].items():
            records.append(dict(figure_id=i,panel_id=panel_id,source_data=entry.get("source",""),source_notebook=nb,
                protocol=protocol,config=str((p/"figure_config.yaml").relative_to(OUTPUT)),caption=str((p/"caption.md").relative_to(OUTPUT)),
                plot_script=str((p/"plot_figure.py").relative_to(OUTPUT)),regenerated_png=str((p/(i+".png")).relative_to(OUTPUT)) if state=="REGENERATED" else "",
                status=state,discrepancy=issue))
        print(i,state,issue,flush=True)
    out=AUDIT/"figure_registry.csv"
    d=pd.DataFrame(records)
    if ids is not None and out.exists():
        old=csv(out);d=pd.concat([old[~old.figure_id.isin(all_fig)],d],ignore_index=True)
    d.to_csv(out,index=False)
    return d
