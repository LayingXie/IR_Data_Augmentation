"""Study label mapping, data ordering and patient-stratified inner cross-validation."""
import contextlib
import io
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, roc_auc_score

LABELS = (1, 2, 5)
CLASS_NAMES = {1: "Lymphoma", 2: "Leukemia", 5: "RMS"}

def read_data(path):
    df = pd.read_pickle(path)
    if not isinstance(df, pd.DataFrame) or not {'patient', 'group'}.issubset(df.columns):
        raise ValueError("Input must be DataFrame with 'patient' and 'group' columns.")
    def spectral(c):
        try: return 800 <= float(c) <= 4000
        except (TypeError, ValueError): return False
    feat = [c for c in df.columns if spectral(c)]
    if len(feat) < 8:
        raise ValueError('Spectral columns could not be identified from numeric wavenumbers.')
    X = df[feat].to_numpy(np.float32)
    y = pd.to_numeric(df['group'], errors='raise').to_numpy(int)
    pts = df['patient'].astype(str).to_numpy()
    if len(np.unique(pts)) != 31:
        warnings.warn(f'Detected {len(np.unique(pts))} patients, not 31.')
    if set(np.unique(y)) != set(LABELS):
        raise ValueError(f'Expected classes {LABELS}; got {np.unique(y)}')
    if not np.isfinite(X).all():
        raise ValueError('Nonfinite spectra in input.')
    for p in np.unique(pts):
        ind = pts == p
        if len(np.unique(y[ind])) != 1:
            raise ValueError(f'Patient {p} has multiple disease labels.')
        if ind.sum() != 256:
            raise ValueError(f'Aug1 original implementation requires 256 spectra/patient; patient {p} has {ind.sum()}')
    return X, y, pts, feat


def group_stratified_cv(y, patients, n_splits, random_state):
    """One record per patient for stratification; no spectrum-level leakage."""
    unique_p = np.unique(patients)
    unique_y = np.asarray([int(y[np.flatnonzero(patients == p)[0]]) for p in unique_p])
    count = np.bincount(unique_y, minlength=max(LABELS)+1)
    if min(count[c] for c in LABELS) < n_splits:
        raise ValueError(f'Not enough training patients in a class for {n_splits}-fold inner CV: {count.tolist()}')
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(random_state))
    folds = []
    for pt_train, pt_val in skf.split(unique_p, unique_y):
        p_train = unique_p[pt_train]; p_val = unique_p[pt_val]
        itr = np.flatnonzero(np.isin(patients, p_train))
        iva = np.flatnonzero(np.isin(patients, p_val))
        if set(patients[itr]) & set(patients[iva]):
            raise AssertionError('Inner CV patient overlap')
        folds.append((itr, iva))
    return folds


def original_augment_batch(method, params, Xtr, ytr, ptr, Xval, pval, features,
                           random_state, funcs, quiet=True):
    """Calls EXACT original functions. Validation labels are NEVER given to functions."""
    train_df = pd.DataFrame(Xtr, columns=features).reset_index(drop=True)
    val_df = pd.DataFrame(Xval, columns=features).reset_index(drop=True)
    y_ser = pd.Series(ytr).reset_index(drop=True)
    table = pd.DataFrame({'patient': ptr, 'group': ytr})
    train_idx = np.arange(len(ytr))
    manager = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
    with manager:
        if method == 'baseline':
            A, ya, B, pa = train_df, ytr, val_df, ptr
            val_ids = np.asarray(pval, dtype=str)
        elif method == 'aug1':
            A, ya, B, pa = funcs['aug1'](
                X_train=train_df, y_train=y_ser, train_index=train_idx,
                X_test=val_df, df=table, wavenumber=list(features),
                num_augmented_per_group=int(params['n_pseudo']),
                num_patients_per_group=int(params['n_mix']),
                weight_range=tuple(params['weight_bounds']),
                num_samples=256, random_seed=int(random_state), include_real=True)
            val_ids = np.asarray(pval, dtype=str)
        elif method == 'aug2':
            out = funcs['aug2'](
                X_train=train_df, y_train=y_ser, train_index=train_idx,
                X_test=val_df,
                # ONLY placeholder labels (not the true held-out diagnoses).
                y_test=pd.Series(np.zeros(len(Xval), dtype=int)),
                test_patients=pd.Series(pval), df=table,
                num_augmented_per_group=int(params['n_pseudo']),
                num_patients_per_mix=int(params['n_mix']),
                dirichlet_alpha=float(params['alpha']),
                pooling_size=int(params['pool_size']),
                num_local_prototypes=int(params['K']),
                random_seed=int(random_state), include_real=True)
            if len(out) != 6:
                raise ValueError('Original Aug2 function must return six objects.')
            A, ya, B, pa, _, test_proto_names = out
            # Original build_prototype_df writes '<original_patient>_P<k>'.
            val_ids = np.asarray([
                str(t).rsplit('_P', 1)[0] for t in test_proto_names
            ], dtype=str)
        elif method == 'aug3':
            A, ya, B, pa = funcs['aug3'](
                X_train=train_df, y_train=y_ser, train_index=train_idx,
                X_test=val_df, df=table,
                size=float(params['noise_scale']), shift=0.,
                num_augmented_patients=int(params['n_synth']),
                random_seed=int(random_state), n_components=int(params['n_components']),
                include_real=True)
            val_ids = np.asarray(pval, dtype=str)
        else:
            raise ValueError(f'Unknown augmentation method: {method}')
    A = np.asarray(A, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)
    ya = np.asarray(ya, dtype=int)
    pa = np.asarray(pa).astype(str)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != Xtr.shape[1] or B.shape[1] != Xtr.shape[1]:
        raise AssertionError('Unexpected augmented spectra dimensionality.')
    if len(ya) != len(A) or len(pa) != len(A) or len(B) != len(val_ids):
        raise AssertionError('Augmentation length mismatch.')
    if set(val_ids) != set(map(str, np.unique(pval))):
        raise AssertionError('Aug2 validation prototype IDs do not match held-out patients.')
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise AssertionError('Nonfinite augmented spectra')
    if method == 'aug2':
        for p in np.unique(pval):
            if np.sum(val_ids == p) != int(params['K']):
                raise AssertionError(f'Expected K test prototypes for {p}')
    return A, ya, pa, B, val_ids


def apply_fold_emsc(A, ya, pa, B, val_ids, fn, quiet=True):
    """Original EMSC invoked separately for EACH validation patient (no batch sharing)."""
    if not callable(fn):
        raise ValueError('use_original_emsc=True requires preemsc_fn=preemsc from your notebook')
    table = pd.DataFrame({'patient': pa, 'group': ya})
    corrected_train = None
    corrected_test = np.empty_like(B)
    for pid in pd.unique(val_ids):
        ids = np.flatnonzero(val_ids == pid)
        manager = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
        with manager:
            Atr, Bpt, _ = fn(
                X_train=pd.DataFrame(A), y_train=pd.Series(ya),
                X_test=pd.DataFrame(B[ids]), df=table,
                train_index=np.arange(len(A)), degree_train=3,
                degree_test=0, n_interferent_pc=2)
        Atr = np.asarray(Atr, np.float32)
        if corrected_train is None:
            corrected_train = Atr
        elif not np.allclose(corrected_train, Atr, rtol=2e-4, atol=2e-5):
            raise AssertionError('EMSC training transform changed across held-out patients.')
        corrected_test[ids] = np.asarray(Bpt, np.float32)
    return corrected_train, corrected_test


def _score_patient_predictions(frame):
    yt = frame['true_group'].to_numpy(int)
    yp = frame['pred_group'].to_numpy(int)
    d = {'BA': float(balanced_accuracy_score(yt, yp)),
         'macro_F1': float(f1_score(yt, yp, labels=LABELS, average='macro', zero_division=0)),
         'accuracy': float(accuracy_score(yt, yp))}
    probs = frame[[f'prob_{c}' for c in LABELS]].to_numpy(float)
    if set(yt) == set(LABELS):
        try:
            d['macro_AUC'] = float(roc_auc_score(yt, probs, labels=LABELS,
                                                   multi_class='ovr', average='macro'))
        except ValueError:
            d['macro_AUC'] = float('nan')
    else:
        d['macro_AUC'] = float('nan')
    for c in LABELS:
        sub = frame[frame.true_group == c]
        d[f'sensitivity_{c}'] = float(np.mean(sub.pred_group == c)) if len(sub) else np.nan
    return d
