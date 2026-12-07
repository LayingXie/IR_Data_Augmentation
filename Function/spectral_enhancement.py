import numpy as np
from sklearn.decomposition import PCA

def emsc(x, degree=2, reference=None, interferent=None, constituent=None, wn=None, interf_pca=0, contit_pca=0):
    """
    Extended multiplicative scatter correction (EMSC) model-based preprocessing.

    :param x: ndarray, or list with spectroscopic data
    :param degree: polynomial degree used to fit the baseline
    :param reference: reference spectrum (mean over the data set if None)
    :param interferent: a dict with components to be substracted (None by default)
    :param constituent: a dict with components to preserve (None by default)
    :param wn: wavenumber axis
    :param rep_pca: used number of components for PCA in interference (0 by default); if <1, interference used as is
    :return: SpData object, ndarray, or list (depending on input) with corrected spectra
    """
    if reference is None or not len(reference):
        reference = np.asarray(x).mean(axis=0)
        reference = (reference - reference.min()) / reference.ptp()
    if wn is None or not len(wn):
        wn = np.arange(len(x[0]))
    reference = np.asarray(reference)

    # Step 1 (prepare polynomials): get a matrix with orthogonal polynomials up to a needed degree
    wn_len = wn.ptp()
    wn_mean = wn.mean()
    mat_orth = np.asarray([(2 * (wn_mean - wn) / wn_len) ** d for d in range(degree + 1)])
    mat_orth = np.linalg.qr(mat_orth.T)[0].T[:degree + 1]
    mat_orth[0] = np.abs(mat_orth[0])

    # Step 2 (model): combine reference, matrix with polynomials, interferent, and constituent spectra
    mat_full = [reference, mat_orth]
    if interferent is not None:
        interf_mat = np.asarray(interferent)
        if interf_pca:
            if interf_mat.shape[0] > 1:
                interf_mat = emsc(interf_mat, degree=degree)['corrected']
                interf_mat = PCA(int(min([*interf_mat.shape, interf_pca]))).fit(interf_mat).components_
            else:
                interf_mat = emsc(interf_mat, degree=degree, reference=reference)['corrected'] - reference
        mat_full.append(interf_mat)
        len_interf = interf_mat.shape[0]
    else:
        len_interf = 0

    if constituent is not None:
        contit_mat = np.asarray(constituent)
        if contit_pca:
            if contit_mat.shape[0] > 1:
                contit_mat = emsc(contit_mat, degree=degree)['corrected']
                contit_mat = PCA(int(min([*contit_mat.shape, contit_pca]))).fit(contit_mat).components_
            else:
                contit_mat = emsc(contit_mat, degree=degree, reference=reference)['corrected'] - reference
        mat_full.append(contit_mat)
        
    mat_full = np.vstack(mat_full)

    # Step 3: apply model to each spectrum
    w_rows = range(1, degree + len_interf + 2)  # rows with polynomials and interferent spectra only

    def emsc_single(_x):
        coef = np.linalg.lstsq(mat_full.T, _x, rcond=-1)[0]
        bg = np.dot(coef[w_rows], mat_full[w_rows])
        return (_x-bg)/(coef[0] or 1), bg.mean()  # returns corrected spectrum and background intensity
    res = [emsc_single(xi) for xi in x]

    # format output
    res = {
        "corrected": np.asarray([r[0] for r in res]),
        "bg_area": np.asarray([r[1] for r in res]),
        "reference": reference.tolist(),
        "interferent": interferent,
        "constituent": constituent
    }
    return res



def preemsc(
    X_train,
    y_train,
    X_test,
    df,
    train_index,
    degree_train=3,
    degree_test=0,
    n_interferent_pc=2,
    dtype=np.float32
):
    
    # =====================================================
    # 1. Reset index / dtype
    # =====================================================
    X_train = pd.DataFrame(X_train).reset_index(drop=True).astype(dtype)
    X_test = pd.DataFrame(X_test).reset_index(drop=True).astype(dtype)

    y_train = pd.Series(y_train).reset_index(drop=True)

    patient_series = (
        df["patient"]
        .iloc[train_index]
        .reset_index(drop=True)
    )

    # =====================================================
    # 2. Reference: training mean spectrum
    # =====================================================
    train_reference2 = (
        X_train
        .mean(axis=0)
        .to_numpy(dtype=dtype)
    )
  

    # =====================================================
    # 3. EMSC correction for training data
    #    group-wise correction
    # =====================================================
    X_train_emsc = pd.DataFrame(
        np.zeros(X_train.shape, dtype=dtype),
        columns=X_train.columns
    )

    interferent_dict = {}
    for label in np.unique(y_train):
        mask = y_train.values == label
        X_label = X_train.iloc[mask].copy()
        patient_label = (
            patient_series
            .iloc[mask]
            .reset_index(drop=True)
        )
        X_label_means = (
            X_label
            .assign(patient=patient_label.values)
            .groupby("patient")
            .mean()
        )
        if X_label_means.shape[0] < 2:
            continue
        n_pc = min(
            n_interferent_pc,
            X_label_means.shape[0] - 1,
            X_label_means.shape[1]
        )

        pca_emsc = PCA(n_components=n_pc)

        pca_emsc.fit(
            X_label_means.to_numpy(dtype=dtype)
        )

        interfere_train = (
            pca_emsc.components_[0].reshape(1, -1)
            .astype(dtype)
        )

        interferent_dict[label] = interfere_train
        X_label
        train_reference = X_label.mean(axis=0).to_numpy()
        train_reference = (train_reference - train_reference.min()) / train_reference.ptp()
        corrected = emsc(
            np.asarray(X_label, dtype=dtype),
            degree=degree_train,
            reference=train_reference,
            interferent=interfere_train,
            constituent=None,
            wn=None,
            interf_pca=0,
            contit_pca=0
        )["corrected"].astype(dtype)

        X_train_emsc.iloc[mask, :] = corrected

    # =====================================================
    # 4. Test EMSC
    #    reference = training mean
    #    interferent = test mean - training mean
    # =====================================================
    test_shift = (
        X_test
        .mean(axis=0)
        .to_numpy(dtype=dtype)
        -
        train_reference2
    ).reshape(1, -1).astype(dtype)

    X_test_emsc = emsc(
        np.asarray(X_test, dtype=dtype),
        degree=degree_test,
        reference=None,
        interferent=test_shift,
        constituent=None,
        wn=None,
        interf_pca=0,
        contit_pca=0
    )["corrected"].astype(dtype)

    return (
        X_train_emsc,
        X_test_emsc,
        interferent_dict
    )

from sklearn.decomposition import PCA
import pandas as pd

def _global_label_free_preemsc(X_train, y_train, X_test, df, train_index,
                               degree=3, test_time_adapt=False,
                               dtype=np.float32):
    """Unsupervised, training-derived global-reference EMSC comparator.

    Uses ONE train-derived reference + ONE train-patient PC1 interferent for
    both train/test. The adaptive version adds the held-out patient's mean
    difference as a SECOND test-only interferent. It does not use test labels.
    Original manuscript EMSC is different and is preserved in preemsc_original.
    """
    Xtr = pd.DataFrame(X_train).reset_index(drop=True).to_numpy(dtype=dtype)
    Xte = pd.DataFrame(X_test).reset_index(drop=True).to_numpy(dtype=dtype)
    patient_ids = df['patient'].iloc[train_index].reset_index(drop=True).astype(str)
    if len(patient_ids) != len(Xtr):
        raise ValueError('Training patient-ID length mismatch')
    reference_raw = Xtr.mean(axis=0)
    span = float(np.ptp(reference_raw))
    if span <= 1e-12:
        raise ValueError('Global EMSC reference has zero dynamic range')
    reference = ((reference_raw - reference_raw.min()) / span).astype(dtype)
    pat_mean = pd.DataFrame(Xtr).assign(patient=patient_ids.to_numpy()).groupby('patient').mean()
    if len(pat_mean) < 2:
        raise ValueError('Need >=2 training patients for global PC1 interferent')
    global_pc1 = PCA(n_components=1).fit(pat_mean.to_numpy()).components_[0].astype(dtype)
    interferent_train = global_pc1.reshape(1, -1)
    corrected_train = emsc(Xtr, degree=degree, reference=reference,
                           interferent=interferent_train, constituent=None,
                           wn=None, interf_pca=0, contit_pca=0)['corrected'].astype(dtype)
    interferent_test = interferent_train
    if test_time_adapt:
        test_shift = (Xte.mean(axis=0) - reference_raw).astype(dtype).reshape(1,-1)
        if np.linalg.norm(test_shift) > 1e-12:
            interferent_test = np.vstack([interferent_train, test_shift])
    corrected_test = emsc(Xte, degree=degree, reference=reference,
                          interferent=interferent_test, constituent=None,
                          wn=None, interf_pca=0, contit_pca=0)['corrected'].astype(dtype)
    return pd.DataFrame(corrected_train), pd.DataFrame(corrected_test), {'global_PC1': interferent_train}


def preemsc_global_training_only(X_train,y_train,X_test,df,train_index,**kwargs):
    return _global_label_free_preemsc(X_train,y_train,X_test,df,train_index,degree=3,test_time_adapt=False)


def preemsc_global_test_adapt(X_train,y_train,X_test,df,train_index,**kwargs):
    return _global_label_free_preemsc(X_train,y_train,X_test,df,train_index,degree=3,test_time_adapt=True)
