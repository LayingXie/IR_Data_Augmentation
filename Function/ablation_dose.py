"""Reproduce the archived native/duplicate budget comparison for Figure S24C."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from Function.ablation import original,fit
from Function.data_loading import sha,sub,write_json
from Function.validation import measures,input_matrix,PROB
from Function import training as core

BUDGETS=(256,1024,4096)
METHODS=("aug1","aug2","aug3")
def one_fold(fold,digest):
    checkpoint=sub("checkpoints/ablation_native_dose")/f"fold_{fold:02}.json"
    if checkpoint.is_file():
        d=json.loads(checkpoint.read_text())
        assert d["signature"]==digest
        return d["rows"]
    _,y,p,_,folds=input_matrix()
    tr,te=folds[fold]
    rows=[]
    for seed in range(42,52):
        for method in METHODS:
            base,lab,_,test,_,is_real,_=original(method,seed,fold,BUDGETS[0])
            for quantity in BUDGETS:
                count=quantity//BUDGETS[0]
                if quantity==BUDGETS[0]:
                    A,a,B,mask=base,lab,test,is_real
                else:
                    A,a,_,B,_,mask,_=original(method,seed,fold,quantity)
                if method=="aug2":
                    B=test  # Published budget comparison freezes N=16 held-out prototypes.
                assert np.array_equal(A[mask],base[is_real])
                assert len(A)-sum(mask)==3*quantity
                call,prob=fit(A,a,B,8,seed,fold)
                common=dict(method=method,budget=quantity,seed=seed,fold=fold,patient=str(p[te][0]),
                            true_group=int(y[te[0]]),n_real=int(mask.sum()),n_generated=3*quantity,n_test=len(B))
                rows.append(dict(common,condition="fresh",pred_group=call,test_sha256=core.ah(B),**dict(zip(PROB,map(float,prob)))))
                if count==1:
                    repeat,p_repeat=call,prob
                else:
                    dup=np.concatenate([base[is_real],np.repeat(base[~is_real],count,axis=0)])
                    y_dup=np.concatenate([lab[is_real],np.repeat(lab[~is_real],count)])
                    repeat,p_repeat=fit(dup,y_dup,test,8,seed,fold)
                rows.append(dict(common,condition="repeat256",pred_group=repeat,test_sha256=core.ah(test),**dict(zip(PROB,map(float,p_repeat)))))
    write_json(checkpoint,dict(signature=digest,rows=rows))
    print("Native dose ablation complete, outer fold",fold,flush=True)
    return rows

def run(workers=2):
    inputs=(sub("data")/"preprocessed_from_pixel.pkl", Path(__file__),Path(__file__).with_name("ablation.py"),
            Path(core.__file__))
    signature=core.sha("".join(sha(x) for x in inputs).encode())
    with parallel_backend("loky",n_jobs=workers,inner_max_num_threads=1):
        results=Parallel(batch_size=1)(delayed(one_fold)(i,signature) for i in range(31))
    d=pd.DataFrame([r for s in results for r in s])
    keys=["method","seed","budget","condition"]
    assert len(d)==5580 and d.groupby(keys).size().eq(31).all() and not d.duplicated(keys+["patient"]).any()
    d.to_csv(sub("predictions")/"ablation_native_dose_oof.csv",index=False)
    score=pd.DataFrame([dict(zip(keys,k),**measures(g),n_generated_per_class=int(g.n_generated.iloc[0])//3)
                for k,g in d.groupby(keys)])
    score.to_csv(sub("statistics")/"ablation_native_dose_by_seed.csv",index=False)
    write_json(sub("statistics")/"ablation_native_dose_manifest.json",{"signature":signature,"budgets":BUDGETS,
           "test_design":"Fresh and repeated Aug2 use the same original N=16 held-out prototypes as the published comparison. The training generation budget is varied independently.",
           "n_patients":31,"seeds":list(range(42,52)),"duplicate_operator":"row-wise np.repeat"})
    return score

if __name__=="__main__":
    run()
