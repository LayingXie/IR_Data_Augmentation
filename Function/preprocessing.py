"""Replay CSV pixel spectra through the archived normalization and spatial block average."""
import json
import argparse
from collections import Counter
from pathlib import Path
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from Function.data_loading import PROJECT, CONFIG, sub, sha, write_json

REGIMEN = CONFIG / "preprocessing_parameters.json"
def settings():
    return json.loads(REGIMEN.read_text())

def snip_vector(rows, iterations, window):
    bg = savgol_filter(rows.copy(), window, 2, axis=1)
    bg[bg < 0] = 0
    bg = np.log(np.log(np.sqrt(np.maximum(bg, 0) + 1) + 1) + 1)
    for p in range(1, iterations + 1):
        bg[:, p:-p] = np.minimum(bg[:, p:-p], (bg[:, p * 2:] + bg[:, :-p * 2]) / 2)
    return rows - ((np.exp(np.exp(bg) - 1) - 1) ** 2 - 1)

def process(values,cfg,min_axis=None):
    grid, pixel = values[:,0], values[:,1:].T
    if pixel.shape[0] != 4096:
        raise ValueError(f"Unexpected raw dimensions {pixel.shape}")
    joined_g, joined_v = [], []
    for region, iters in zip(cfg["join_order"], reversed(cfg["snip_iterations"])):
        lo,hi=cfg[region]
        ix=(grid>=lo)&(grid<=hi)
        block=pixel[:,ix]
        offset=block.min(axis=min_axis)
        block = block - offset
        result=snip_vector(block,iters,cfg["snip_smoothing_window"])
        joined_g.append(grid[ix])
        joined_v.append(savgol_filter(result,cfg["savgol_window"],cfg["savgol_order"],axis=1))
    x=np.column_stack(joined_v)
    norm=np.sqrt((x**2).sum(axis=1))
    if np.any(norm==0):
        raise ValueError("Zero-valued spectrum before vector normalization")
    return np.concatenate(joined_g), x/norm[:,None]

def pool(rows):
    return rows.reshape(16,4,16,4,rows.shape[1]).mean(axis=(1,3)).reshape(256,rows.shape[1])

def one(path, expected, cfg, verify=False):
    values=pd.read_csv(path).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite raw entry in {path.name}")
    g,x=process(values,cfg)
    ex = pd.read_csv(expected,header=None).to_numpy(dtype=float)
    if not np.array_equal(g,ex[:,0]):
        raise ValueError("Processed grid mismatch")
    diff=np.abs(x-ex[:,1:].T)
    raw_grid=values[:,0]
    historical_function_error=None
    if verify:
        from Function.original_preprocessing import process_data
        ref = process_data(pd.read_csv(path),region1=tuple(cfg["fingerprint"]),region2=tuple(cfg["ch"]),
                           iterations1=cfg["snip_iterations"][0],iterations2=cfg["snip_iterations"][1],smoothing_window=cfg["snip_smoothing_window"],
                           window_length=cfg["savgol_window"],polynomial=cfg["savgol_order"],apply_savgol=True,norm_method=cfg["norm"])
        historical_function_error=float(np.max(np.abs(ref[:,1:].T-x)))
        if historical_function_error>1e-12:
            raise ValueError("Vectorized implementation disagrees with archived code")
    raw=values[:,1:].T
    saved=dict(patient_key=path.stem,raw_spectra=len(raw),raw_features=len(raw_grid),retained_features=len(g),
               duplicate_pixels=int(len(raw)-len(np.unique(raw,axis=0))),raw_nonfinite=0,constant_pixels=int(np.sum(np.ptp(raw,axis=1)==0)),
               raw_grid_descending=bool(np.all(np.diff(raw_grid)<0)),patient_block_average_rows=256,
               pixel_archive_max_abs_error=float(diff.max()),pixel_archive_rmse=float(np.sqrt(np.mean(diff**2))),
               original_function_max_abs_error=historical_function_error)
    print(f"Reprocessed pixel export: max archived residual {diff.max():.3g}",flush=True)
    return g,pool(x),pool(raw),raw_grid,saved

def run(smoke=False,workers=3):
    cfg=settings()
    hist=pd.read_pickle(PROJECT/"spectra1.pkl")
    patients=hist.patient.drop_duplicates().tolist()
    meta=pd.read_excel(PROJECT/"data/raw_data/immune_meta_data.xlsx")
    name=cfg["metadata_join_column"];cl=cfg["class_column"]
    meta=meta[meta[name].astype(str).isin([p.split("#")[-1]+".csv" for p in patients])]
    assert not meta[name].duplicated().any() and len(meta)==len(patients)==31
    expected=hist.groupby("patient",sort=False).group.first().to_dict()
    assert {f"Patient#{p.removesuffix('.csv')}":int(c) for p,c in zip(meta[name],meta[cl])} == expected
    raw=PROJECT/"data/raw_data";processed=PROJECT/"data/preprocessed_data"
    keys=[p.split("#")[-1] for p in patients]
    assert set(keys)=={p.stem for p in raw.glob("*.csv") if not p.name.startswith("._")}
    if smoke:
        keys=keys[:1]; patients=patients[:1]
    a=Parallel(n_jobs=workers if not smoke else 1,prefer="processes")(
        delayed(one)(raw/f"{k}.csv",processed/f"{k}.csv",cfg,j==0) for j,k in enumerate(keys))
    g=a[0][0]; all_x=np.concatenate([r[1] for r in a])
    assert all(np.array_equal(r[0],g) for r in a)
    current=pd.DataFrame(all_x,columns=g)
    current.insert(0,"patient",np.repeat(patients,256))
    current.insert(0,"group",[expected[p] for p in current.patient])
    old=hist[hist.patient.isin(patients)]
    old_g=np.array(old.columns[2:],float)
    assert np.array_equal(old_g,g) and old.patient.tolist()==current.patient.tolist()
    v=old.iloc[:,2:].to_numpy(dtype=float)
    absmax=float(np.max(np.abs(all_x-v)))
    current.to_pickle(sub("data")/"preprocessed_from_pixel.pkl")
    raw_old=pd.read_pickle(PROJECT/"spectra_raw1.pkl")
    raw_array=np.concatenate([a0[2] for a0 in a])
    raw_grid=a[0][3]
    assert all(np.array_equal(a0[3],raw_grid) for a0 in a)
    raw_cmp=raw_old[raw_old.patient.isin(patients)]
    raw_replay=pd.DataFrame(raw_array,columns=raw_grid)
    raw_replay.insert(0,"patient",current.patient)
    raw_replay.insert(0,"group",current.group)
    raw_replay.to_pickle(sub("data")/"raw_spatial_pooling_from_pixel.pkl.gz", compression={"method":"gzip","compresslevel":1,"mtime":0})
    exact=np.array_equal(all_x.astype("float32"),v.astype("float32"))
    stats={"clinical_counts":{int(k):int(v0) for k,v0 in Counter(expected.values()).items()},
           "n_files_processed":len(a),"n_pixel_spectra":4096*len(a),"n_pooled_spectra":len(current),
           "grid_features":len(g),"raw_features_after_historical_header":len(raw_grid),"pixel_input_total":len(a)*4096,
           "matched_prep_archived_float32":bool(exact),"pooled_prep_max_abs_error":absmax,
           "raw_descriptive_grids_match":bool(np.array_equal(raw_grid,np.array(raw_cmp.columns[2:],float))),
           "raw_scan_order":"As stored in the 4096 CSV columns, row-major reshape. Microscope spatial order beyond exported columns is not independently documented.",
           "background_segmentation":"No mask, cell segmentation or low-signal rejection in the executed notebook.",
           "data_tier":"pixel CSV (instrument interferograms not available)","configuration_sha256":sha(REGIMEN),
           "class_key_unchanged":True,"metadata_unverified":"Acquisition order, assay denominator, gating and cohort overlap not established."}
    out=sub("data")
    pd.DataFrame([r[4] for r in a]).to_csv(out/"pixel_reprocessing_by_patient_private.csv",index=False)
    write_json(out/"preprocessing_report.json",stats)
    return stats

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    print(run(smoke=args.smoke,workers=args.workers))
