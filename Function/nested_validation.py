"""Frozen two-stage nested LOPO with paired PCA-only controls."""
from pathlib import Path
import argparse
import csv
from functools import lru_cache
from Function.data_loading import sub, CONFIG as PARAMETERS
from importlib.metadata import version
import json
import os
import sys
import traceback

from Function import training as core
from Function.training import LABELS, NAMES, PROBS, ah, dataset, dump, filehash, np, pd, read, memoized_emsc
from joblib import Parallel, delayed, parallel_backend

ROOT = sub("nested_v2")
CONFIG = PARAMETERS / "nested_protocol.json"


def _source_set(source):
    return sorted(set(np.asarray(source).ravel().tolist()))


REFS = dict(baseline='baseline_ref', emsc='emsc_original', pool='pool_ref',
            aug1='aug1_ref', aug2='aug2_ref', aug3='aug3_ref')
BRANCHES = ('pca_only', 'augmentation_and_pca')
PCS = (8, 3, 5, 7)
AUG = ('aug1', 'aug2', 'aug3')
STAGE1 = set(REFS.values()) | {
    'aug1_weight_wide', 'aug1_n8', 'aug1_n32',
    'aug2_pool8', 'aug2_alpha02', 'aug2_pool8_alpha02', 'aug2_n8', 'aug2_n32',
    'aug2_mix3', 'aug2_mix4', 'aug2_P4', 'aug2_P32',
    'aug3_scale03', 'aug3_n1000', 'aug3_scale03_n1000', 'aug3_pc5', 'aug3_scale08',
}


@lru_cache(None)
def config():
    spec = read(CONFIG)
    _, labels, patients, _, folds = dataset()
    assert len(folds) == 31 and len(labels) == 7936 and set(spec["specs"]) == STAGE1
    spec["splits"] = []
    for f, (train,test) in enumerate(folds):
        splits = core.old.group_stratified_cv(labels[train], patients[train], 3, 42+f)
        inner = [dict(train=sorted(set(patients[train[a]])),val=sorted(set(patients[train[b]]))) for a,b in splits]
        spec["splits"].append(dict(train=sorted(set(patients[train])),test=patients[test][0],inner=inner))
    return spec


@lru_cache(None)
def signature():
    dependencies = (CONFIG, Path(__file__), Path(core.__file__), sub("data")/"preprocessed_from_pixel.pkl")
    return core.sha("".join(filehash(path) for path in dependencies).encode())


def audit_inner(z, seed, f, cid, pc):
    cfg = config()
    sp = cfg['specs'][cid]
    split = cfg['splits'][f]
    assert (z['candidate'], z['pca'], z['seed'], z['fold']) == (cid, pc, seed, f)
    assert sorted(row['patient'] for row in z['patient_oof']) == split['train']
    _, labels, patients, _, _ = dataset()
    truth = _truth()
    params = sp['params']
    method = sp['method']
    assert len(z['audit']) == 3
    for j, (audit, ss) in enumerate(zip(z['audit'], split['inner'])):
        assert audit['inner'] == j and audit['seed'] == seed + 1000 + 10009*f + j
        assert audit['real_patients'] == ss['train'] and set(audit['synthetic_source_patients']) <= set(ss['train'])
        assert set(ss['train']).isdisjoint(ss['val']) and split['test'] not in ss['train'] + ss['val']
        assert sorted(r['patient'] for r in z['patient_oof'] if r['inner_fold'] == j) == ss['val']
        per_patient = params['K'] if method in ('pool', 'aug2') else 256
        assert audit['n_real'] == per_patient*len(ss['train'])
        assert audit['n_val'] == per_patient*len(ss['val'])
        expected = {'aug1': 3*params.get('n_pseudo', 0)*256,
                    'aug2': 3*params.get('n_pseudo', 0)*params.get('K', 0),
                    'aug3': 3*params.get('n_synth', 0)}.get(method, 0)
        assert audit['n_synthetic'] == expected and bool(audit['synthetic_source_patients']) == bool(expected)
        if method == 'aug3':
            ranks = [min(params['n_components'], sum(truth[t] == c for t in ss['train']) - 1) for c in LABELS]
            assert audit['effective_aug3_rank'] == ranks
    probs = np.array([[r[k] for k in PROBS] for r in z['patient_oof']])
    assert np.isfinite(probs).all() and (probs >= 0).all() and np.allclose(probs.sum(axis=1), 1, atol=1e-6)
    for r in z['patient_oof']:
        assert r['true_group'] == truth[r['patient']] and r['pred_group'] in LABELS
        assert r['argmax_group'] == LABELS[np.argmax([r[col] for col in PROBS])]
    return z


@lru_cache(None)
def _truth():
    _, y, p, _, _ = dataset()
    return dict(zip(p, y))


def source_path(root, seed, f, cid, pc):
    return root / '14_checkpoints' / f'seed_{seed}' / f'fold_{f:02}' / f'{cid}_pc{pc}.json'


def prepare(cid, tr, te, rs, emsc_cache):
    sp = config()['specs'][cid]
    method = sp['method']
    params = sp['params']
    A, y, patients, B, vid, real, source = core.generate(method, params, tr, te, rs)
    if method == 'pool':
        A, y, patients = A[real], y[real], patients[real]
        real, source = np.ones(len(A), bool), []
    if method == 'emsc':
        A, B = memoized_emsc(A, y, patients, B, vid, params['emsc'], emsc_cache)
    return A, y, patients, B, vid, real, source


def fold_task(f, seeds):
    cfg = config()
    split = cfg['splits'][f]
    _, y, p, _, folds = dataset()
    training, held_out = folds[f]
    inner = [(training[a], training[b]) for a, b in core.old.group_stratified_cv(y[training],p[training],3,42+f)]
    emsc_cache = {}
    for seed in seeds:
        try:
            run_seed_fold(seed, f, training, held_out, inner, emsc_cache)
        except Exception:
            (ROOT / '13_logs' / f'failure_{seed}_{f:02}.log').write_text(traceback.format_exc())
            raise


def run_seed_fold(seed, f, training, held_out, inner, emsc_cache):
    path = ROOT / '14_checkpoints' / f'outer_{seed}_{f:02}.json'
    if path.exists():
        assert read(path)['signature'] == signature()
        return
    cfg = config()
    split = cfg['splits'][f]
    current = {}
    index = {}
    fresh = 0

    def load(cid, pcs):
        nonlocal fresh
        fresh_pcs = []
        for pc in pcs:
            if (cid, pc) in current:
                continue
            new_path = source_path(ROOT, seed, f, cid, pc)
            src = new_path
            if src.exists():
                z = read(src)
                expected = signature()
                assert z['signature'] == expected
                current[cid, pc] = audit_inner(z, seed, f, cid, pc)['scores']['majority']
                index[cid, pc] = dict(path=str(src.relative_to(ROOT.parent)), sha256=filehash(src), origin='Fresh refit')
            else:
                fresh_pcs.append(pc)
        if not fresh_pcs:
            return
        z = dict(signature=signature(), candidate=cid, seed=seed, fold=f, audit=[])
        predictions = {pc: [] for pc in fresh_pcs}
        for j, (tr, te) in enumerate(inner):
            rs = seed + 1000 + 10009*f + j
            A, ya, pat, B, vid, real, source = prepare(cid, tr, te, rs, emsc_cache)
            sp = cfg['specs'][cid]
            ranks = [min(sp['params']['n_components'], len({x for x in pat[real] if _truth()[x] == c})-1) for c in LABELS] if sp['method'] == 'aug3' else []
            z['audit'].append(dict(inner=j, seed=rs, real_patients=sorted(set(pat[real])),
                                   synthetic_source_patients=_source_set(source), n_real=int(real.sum()),
                                   n_synthetic=int((~real).sum()), n_val=len(B), effective_aug3_rank=ranks,
                                   train_matrix_sha256=ah(A), val_matrix_sha256=ah(B),
                                   val_patients=sorted(set(vid))))
            for pc in fresh_pcs:
                predictions[pc].extend(dict(row, inner_fold=j, true_group=_truth()[row['patient']])
                                       for row in core.score(A, ya, B, vid, pc, rs))
        for pc, oof in predictions.items():
            sc = core.old._score_patient_predictions(pd.DataFrame(oof))
            record = dict(z, pca=pc, scores={'majority': sc}, patient_oof=oof)
            audit_inner(record, seed, f, cid, pc)
            dest = source_path(ROOT, seed, f, cid, pc)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dump(dest, record)
            current[cid, pc] = sc
            index[cid, pc] = dict(path=str(dest.relative_to(ROOT.parent)), sha256=filehash(dest), origin='V2 refit')
            fresh += 1

    order = {cid: j for j, cid in enumerate(cfg['specs'])}
    def best(choices):
        def rank(k):
            s = current[k]
            return (-round(s['BA'],14), -round(s['macro_F1'],14), order[k[0]], PCS.index(k[1]))
        return min(choices, key=rank)

    for cid in cfg['specs']:
        load(cid, (8,))
    screens = {m: best([(c, 8) for c, sp in cfg['specs'].items() if sp['method'] == m])[0] for m in REFS}
    selected = {}
    evaluations = []
    rows = []
    fitted = {}
    prepared = {}
    for branch in BRANCHES:
        for m, ref in REFS.items():
            cid = screens[m] if branch == BRANCHES[1] else ref
            if branch == BRANCHES[1] and m in AUG:
                for c, sp in cfg['specs'].items():
                    if sp['method'] == m:
                        evaluations.append(dict(branch=branch, stage=1, method=m, candidate=c, pca=8,
                                                selected=c == cid, **current[c,8], **index[c,8]))
            load(cid, PCS)
            _, pc = best([(cid, k) for k in PCS])
            selected[branch, m] = cid, pc
            for k in PCS:
                evaluations.append(dict(branch=branch, stage=2, method=m, candidate=cid, pca=k,
                                        selected=k == pc, **current[cid,k], **index[cid,k]))
            for out_method in (m, 'matched_pool') if m == 'aug2' else (m,):
                pool = out_method == 'matched_pool'
                key = cid, pc, pool
                if key not in fitted:
                    rs = seed + f
                    if cid not in prepared:
                        prepared[cid] = prepare(cid, training, held_out, rs, emsc_cache)
                    A, ya, pat, B, vid, real, source = prepared[cid]
                    real_hash, test_hash = ah(A[real]), ah(B)
                    if pool:
                        A, ya, pat = A[real], ya[real], pat[real]
                        real, source = np.ones(len(A), bool), []
                    assert set(pat[real]) == set(split['train']) and set(vid) == {split['test']}
                    result, = core.score(A, ya, B, vid, pc, rs)
                    sp = cfg['specs'][cid]
                    truth = int(_truth()[result['patient']])
                    fitted[key] = dict(result, seed=seed, outer_fold=f, true_group=truth, disease=NAMES[truth],
                                       candidate=cid, pca=pc, selected_method=m, aggregation='majority',
                                       preprocessing=sp['params'].get('emsc','preprocessed'),
                                       parameters=json.dumps(sp['params'],sort_keys=True), rng_seed=rs,
                                       inner_BA=current[cid,pc]['BA'], inner_macro_F1=current[cid,pc]['macro_F1'],
                                       source_patients=_source_set(source), train_patients=split['train'],
                                       n_real=int(real.sum()), n_synthetic=int((~real).sum()), fit_rows=len(A),
                                       real_sha256=real_hash, test_sha256=test_hash, fit_matrix_sha256=ah(A),
                                       correct=int(result['pred_group'] == truth), true_probability=result[f'prob_{truth}'],
                                       prediction_margin=result[f'prob_{truth}']-max(result[f'prob_{c}'] for c in LABELS if c != truth))
                rows.append(dict(fitted[key], branch=branch, method=out_method))
    dump(path, dict(signature=signature(), seed=seed, fold=f, evaluations=evaluations, rows=rows))
    print(f'seed {seed} outer fold {f:02} complete ({fresh} fresh inner configurations)', flush=True)


def run(workers=3):
    """Select each model within its training patients and refit on each outer training fold."""
    for name in ("14_checkpoints","13_logs","06_oof_predictions","08_selected_parameters"):
        (ROOT / name).mkdir(exist_ok=True)
    from Function.study_tables import nested_tables
    nested_tables()
    cfg = config()
    workers = int(os.environ.get("CSBJ_NESTED_WORKERS", min(6, os.cpu_count() or workers)))
    with parallel_backend("loky", n_jobs=workers, inner_max_num_threads=1):
        Parallel(batch_size=1)(delayed(fold_task)(fold, cfg["seeds"]) for fold in range(31))
    files = [ROOT/"14_checkpoints"/f"outer_{seed}_{fold:02}.json" for seed in cfg["seeds"] for fold in range(31)]
    result = pd.DataFrame(row for file in files for row in read(file)["rows"])
    keys = ["branch","method","seed","patient"]
    assert len(files) == 310 and result.groupby(keys[:3]).size().eq(31).all() and not result.duplicated(keys).any()
    paired = result[result.method.isin(("aug2","matched_pool"))]
    for field in ("candidate","pca","rng_seed","real_sha256","test_sha256"):
        assert paired.groupby(["branch","seed","patient"])[field].nunique().eq(1).all()
    assert paired.query("method=='matched_pool'").n_synthetic.eq(0).all()
    result.to_csv(ROOT/"06_oof_predictions"/"nested_oof_patient_predictions.csv", index=False)
    selected = result.groupby(["branch","method","candidate","pca"],as_index=False).size()
    selected.to_csv(ROOT/"08_selected_parameters"/"configuration_counts.csv", index=False)
    return {"completed_seed_fold_runs":len(files),"outer_patients":31,"seeds":len(cfg["seeds"])}
