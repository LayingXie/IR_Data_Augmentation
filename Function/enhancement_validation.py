"""Figure S16 uses the original no-interference Standard EMSC comparator."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend

from Function.data_loading import sub
from Function.spectral_enhancement import emsc, preemsc
from Function.validation import classify_rows, input_matrix, to_predictions, aggregate, measures

CLASSES = (1, 2, 5)
METHODS = ("baseline", "emsc", "standard_emsc", "standard_emsc_adapt")


def evaluate_fold(fold):
    X, y, patients, _, splits = input_matrix()
    train, test = splits[fold]
    assert set(patients[train]).isdisjoint(patients[test])
    # The reviewer's descriptive input selected the 900–3100 cm⁻¹ grid.
    import pandas as pd
    original = pd.read_pickle(sub("data") / "preprocessed_from_pixel.pkl")
    columns = [c for c in original.columns[2:] if 900 <= float(c) <= 3100]
    values = original[columns].to_numpy(float)
    A, B = values[train], values[test]
    ids = pd.DataFrame({"patient": patients[train], "group": y[train]})
    # Retain this cell's independent RNG entry point.
    np.random.seed(42 + fold)
    ca, cb, _ = preemsc(pd.DataFrame(A), pd.Series(y[train]), pd.DataFrame(B), ids, np.arange(len(A)))
    matrices = ((A.astype(np.float32), B.astype(np.float32)), (ca, cb),
                global_standard_emsc(A, B), global_standard_emsc(A, B, adaptive=True))
    return [to_predictions(fold, patients[test], y[test][0], *classify_rows(a,y[train],b,8,42+fold)).assign(method=m)
            for m,(a,b) in zip(METHODS,matrices)]


def run(workers=2):
    with parallel_backend("loky", n_jobs=workers, inner_max_num_threads=1):
        folds = Parallel(batch_size=1)(delayed(evaluate_fold)(fold) for fold in range(31))
    frame = pd.concat([arm for parts in folds for arm in parts], ignore_index=True)
    patient = pd.concat([aggregate(g, "majority_vote").assign(method=m,seed=42) for m,g in frame.groupby("method")])
    assert patient.groupby("method").size().eq(31).all()
    root = sub("validation/emsc")
    patient.to_csv(root/"patient_oof.csv",index=False)
    rows = []
    for method, pred in patient.groupby("method"):
        lo, hi = bootstrap_ba(pred.true_group.to_numpy(), pred.pred_group.to_numpy())
        values = measures(pred)
        rows.append(dict(method=method, estimate=values["BA"], low=lo, high=hi, **values))
    table = pd.DataFrame(rows)
    table.to_csv(root/"metrics.csv",index=False)
    return table


def global_standard_emsc(X_train, X_test, adaptive=False):
    """
    Label-free standard EMSC:
      - Reference learned from training spectra only
      - Same reference and polynomial order for train/test
      - Degree = 3
      - No class-specific interference PC

    adaptive=True:
      Add test mean - training mean as a TEST-STAGE
      interference term. The training transformation
      remains IDENTICAL to adaptive=False.
    """

    Xtr = np.asarray(X_train, dtype=np.float32)
    Xte = np.asarray(X_test, dtype=np.float32)

    # Training-only reference
    train_mean = Xtr.mean(axis=0)

    # Same normalization convention as original
    ref_range = np.ptp(train_mean)

    if ref_range < 1e-12:
        raise ValueError("Constant EMSC reference.")

    reference = (
        (train_mean - train_mean.min()) / ref_range
    ).astype(np.float32)

    # Training correction identical in both methods
    Xtr_corrected = emsc(
        Xtr,
        degree=3,
        reference=reference,
        interferent=None,
        constituent=None,
        wn=None,
        interf_pca=0,
        contit_pca=0
    )["corrected"].astype(np.float32)

    # Optional test-time adaptation
    if adaptive:
        test_shift = (
            Xte.mean(axis=0) - train_mean
        ).reshape(1, -1).astype(np.float32)
    else:
        test_shift = None

    Xte_corrected = emsc(
        Xte,
        degree=3,
        reference=reference,
        interferent=test_shift,
        constituent=None,
        wn=None,
        interf_pca=0,
        contit_pca=0
    )["corrected"].astype(np.float32)

    return Xtr_corrected, Xte_corrected


def bootstrap_ba(y, pred, n_boot=5000):
    rng = np.random.default_rng(2026)

    indices = [
        np.flatnonzero(y == label)
        for label in CLASSES
    ]

    values = np.zeros(n_boot)

    for idx in indices:
        samples = rng.choice(
            idx,
            size=(n_boot, len(idx)),
            replace=True
        )

        values += (
            (pred[samples] == y[samples])
            .mean(axis=1) / len(CLASSES)
        )

    return np.quantile(values, [0.025, 0.975])
