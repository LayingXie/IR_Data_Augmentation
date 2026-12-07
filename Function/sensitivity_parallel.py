"""Partition the original Aug2 sensitivity loop, retaining all six-return checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from Function.data_loading import sha,sub,write_json
from Function import training as core
from Function.validation import measures, PROB

from Function.sensitivity_folds import run_original_aug2_anchored_sensitivity


def fit_partition(fold_ids):
    path=sub("statistics/sensitivity_fresh_parallel")/("partition_"+str(fold_ids[0]))
    data = sub("data") / "preprocessed_from_pixel.pkl"
    return run_original_aug2_anchored_sensitivity(
        core.functions()["aug2"], data_path=data, output_dir=path, formal_folds=set(fold_ids))


def run(workers=3):
    workers = min(workers, 31)
    root = sub("statistics/sensitivity")
    code = Path(__file__).with_name("sensitivity_folds.py")
    data = sub("data") / "preprocessed_from_pixel.pkl"
    prediction_file = root / "Patient_Predictions.csv"
    identity_file = root / "Original_Identity_Audit.csv"
    receipt = root / "current_fit_receipt.json"
    if receipt.exists():
        source = json.loads(receipt.read_text())
        hashes = dict(data_sha256=sha(data), method_sha256=sha(code),
                      predictions_sha256=sha(prediction_file), identity_sha256=sha(identity_file))
        if hashes != source:
            raise ValueError("The current-run sensitivity checkpoint does not match its recorded inputs and fits.")
        table = pd.read_csv(prediction_file, float_precision="round_trip")
        identity = pd.read_csv(identity_file)
    else:
        with parallel_backend("loky",n_jobs=workers,inner_max_num_threads=1):
            folds = Parallel(batch_size=1)(delayed(fit_partition)(list(range(i,31,workers))) for i in range(workers))
        table = pd.DataFrame([item for rows,_ in folds for item in rows]).sort_values(["experiment","value","fold"])
        identity = pd.DataFrame([item for _,rows in folds for item in rows]).sort_values("fold")
    assert len(identity)==31 and identity.six_outputs_equal.all() and identity.real_replay_equal.all() and identity.synthetic_replay_equal.all()
    assert not table.duplicated(["experiment","value","fold"]).any() and table.groupby(["experiment","value"]).size().eq(31).all()
    ref=table.query("experiment=='original_aug2'").sort_values("fold")
    for name,v in [("native_pooling",16),("generation_only",16),("dose",16),("dirichlet_alpha",.6)]:
        target=table[table.experiment.eq(name)&np.isclose(table.value,v)].sort_values("fold")
        assert ref.pred_group.tolist()==target.pred_group.tolist()
        np.testing.assert_array_equal(ref[PROB],target[PROB])
    res=[]
    for (m,v),g in table.groupby(["experiment","value"]):
        res.append(dict(experiment=m,value=v,seed=42,**measures(g)))
    pd.DataFrame(res).to_csv(root/"Metrics.csv",index=False)
    table.to_csv(prediction_file,index=False)
    identity.to_csv(identity_file,index=False)
    write_json(receipt,dict(data_sha256=sha(data),method_sha256=sha(code),
        predictions_sha256=sha(prediction_file),identity_sha256=sha(identity_file)))
    write_json(root/"source_manifest.json",dict(source_code_sha256=sha(Path(__file__).with_name("sensitivity_folds.py")),
              replay_data_sha256=sha(sub("data")/"preprocessed_from_pixel.pkl"),seeds=[42],folds=31,
              source="Original notebook cell 66 with isolated fold dispatch; original six-output equality kept",outer_classifier_ranks=[8]))
    return pd.DataFrame(res)

if __name__=="__main__":
    run()
