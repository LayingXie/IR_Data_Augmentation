"""Reconstruct the three demographic analyses while retaining their separate estimands."""
import ast
import contextlib
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from lxml import etree
from Function.data_loading import PROJECT, sub, sha, write_json
from Function import training as core
from Function.demographic_features import run_feature_comparison
from Function.validation import evaluator, original_data, ORDER, MODE, aggregate, measures

def s25():
    out=sub("demographic/S25")
    st=dict(METADATA_FILE=PROJECT/"data.xlsx",SPECTRA_FILE=sub("data")/"preprocessed_from_pixel.pkl",OUTPUT_DIR=out)
    import matplotlib.pyplot as plt
    np.random.seed(42)
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        env=run_feature_comparison(**st)
    plt.close("all")
    env["performance_summary"].to_csv(out/"classification_performance_all_levels.csv",index=False)
    env["metadata"][["patient","group","diagnosis","sex","age"]].to_csv(out/"metadata_for_panels_private.csv",index=False)
    for m,predictions in env["all_model_results"].items():
        for level,t in predictions.items():
            t.to_csv(out/f"{m}_{level}_predictions.csv.gz",index=False)
    return env["performance_summary"]

def s26():
    from Function.demographic_subgroups import main
    return main()


def cohorts():
    meta=pd.read_excel(PROJECT/"data.xlsx",sheet_name="Sheet1").dropna(subset=["Index"])
    pats="Patient#"+meta.Index.astype(int).astype(str)
    age=pd.to_numeric(meta.age,errors="raise")
    male=meta.gender.eq(1)
    range_=age.between(4,8)
    return {"Full cohort":set(pats),"Male only":set(pats[male]),"Age 4–8 years":set(pats[range_]),"Males age 4–8 years":set(pats[male&range_])}

def run_arm(df, name, cohort):
    base=name.removesuffix("_emsc")
    if name in ("fft","fft_emsc","emsc"):
        base="baseline"
    model=evaluator()(df.reset_index(drop=True),cv_type="logo",augmentation_mode=MODE.get(base),
        use_emsc=(name=="emsc" or name.endswith("_emsc")),size=.6,shift=0,n_components=8,
        num_augmented_patients=16 if base=="aug2" else 3000,num_final_combinations_per_group=16,
        num_patients_per_group=2,weight_range=(.3,.7),pooling_size=16,num_local_prototypes=16,
        dirichlet_alpha=.6,include_real=True,classifier="lda",label_mapping=core.NAMES,threshold_priority=[2,1,5])
    np.random.seed(42)
    with contextlib.redirect_stdout(io.StringIO()):
        model.evaluate_model()
    return model.result_spectra_df.assign(method=name,cohort=cohort)

def s27(use_fresh_full=True):
    out=sub("demographic/S27")
    groups=cohorts()
    rows=[]
    checks=[]
    base=sub("predictions")/"fixed_spectrum_oof.csv.gz"
    prep=sub("data")/"preprocessed_from_pixel.pkl"
    signature=sha(prep)+sha(Path(__file__))+sha(Path(__file__).with_name("classification.py"))
    signature_map={"signature":signature}
    fileh=out/"analysis_manifest.json"
    if fileh.exists():
        assert json.loads(fileh.read_text())==signature_map
    write_json(fileh,signature_map)
    if use_fresh_full and base.is_file():
        s=pd.read_csv(base)
        full=s.query("protocol=='fixed_seed42'").assign(cohort="Full cohort")
        assert full.patient.nunique()==31 and full.method.nunique()==len(ORDER)
        rows.append(full)
        group_list=list(groups.items())[1:]
    else:
        group_list=list(groups.items())
    for tag,pts in group_list:
        for name in ORDER:
            fname=out/(re.sub(r"[^a-z0-9]+","_",tag.lower()).strip("_")+"__"+name+".csv.gz")
            try:
                if fname.is_file():
                    d=pd.read_csv(fname)
                else:
                    source=original_data(name in ("fft","fft_emsc"))
                    d=run_arm(source[source.patient.isin(pts)],name,tag)
                    d.to_csv(fname,index=False)
                rows.append(d)
                print(f"S27: {tag}, {name} completed",flush=True)
            except Exception:
                import traceback
                checks.append(dict(cohort=tag,method=name,error=traceback.format_exc()))
    results=pd.concat(rows,ignore_index=True)
    a=[]
    for (tag,name),group in results.groupby(["cohort","method"],sort=False):
        if group.patient.nunique()!=len(groups[tag]):
            continue
        for label in ("spectrum_or_prototype","majority_vote","probability_average"):
            s=group if label=="spectrum_or_prototype" else aggregate(group,label)
            a.append(dict(cohort=tag,method=name,aggregation=label,n_patients=len(groups[tag]),**measures(s)))
    pd.DataFrame(a).to_csv(out/"fig6_demographic_control_summary.csv",index=False)
    write_json(out/"failures.json",checks)
    if checks:
        raise RuntimeError("Some S27 fits failed. See failures.json")
    return pd.DataFrame(a)
