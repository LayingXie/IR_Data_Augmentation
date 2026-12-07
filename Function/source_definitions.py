"""Archived separability and heterogeneity calculations and the array-only Aug3 path."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score

CLASSES = (1, 2, 5)
GEOM = ["Fisher score", "Inter/Intra ratio", "Davies-Bouldin index"]

def fisher_score_multiclass(
    X,
    y
):

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(y)


    overall_mean = X.mean(
        axis=0
    )


    sb = 0.0

    sw = 0.0


    for label in np.unique(y):

        X_c = X[
            y == label
        ]


        if len(X_c) < 2:

            continue


        mean_c = X_c.mean(
            axis=0
        )


        sb += (

            len(X_c)
            *
            np.sum(
                (
                    mean_c
                    -
                    overall_mean
                ) ** 2
            )

        )


        sw += np.sum(

            (
                X_c
                -
                mean_c
            ) ** 2

        )


    return (
        sb /
        (
            sw
            +
            1e-12
        )
    )


def inter_intra_ratio(
    X,
    y
):

    labels = np.unique(y)


    class_means = {

        label:

        X[
            y == label
        ].mean(
            axis=0
        )

        for label in labels

    }


    inter_distances = []


    for i, l1 in enumerate(labels):

        for l2 in labels[i + 1:]:

            inter_distances.append(

                np.linalg.norm(

                    class_means[l1]
                    -
                    class_means[l2]

                )

            )


    mean_inter = np.mean(
        inter_distances
    )


    intra_distances = []


    for label in labels:

        X_c = X[
            y == label
        ]

        center = class_means[
            label
        ]


        intra_distances.extend(

            np.linalg.norm(

                X_c
                -
                center,

                axis=1

            )

        )


    mean_intra = np.mean(
        intra_distances
    )


    return (

        mean_inter
        /
        (
            mean_intra
            +
            1e-12
        )

    )


def c8_patient_heterogeneity(

    Z_train,

    Z_test,

    y_train,

    p_train,

    true_label
):

    # --------------------------------------------------------
    # Patient-level centroids from the true disease class
    # --------------------------------------------------------

    cls_mask = (
        y_train == true_label
    )

    Zc = Z_train[cls_mask]

    pc = p_train[cls_mask]

    unique_patients = np.unique(pc)

    patient_centroids = np.vstack([

        Zc[pc == pid].mean(axis=0)

        for pid in unique_patients
    ])

    test_centroid = Z_test.mean(

        axis=0,

        keepdims=True
    )

    # --------------------------------------------------------
    # Test patient -> individual real training patients
    # --------------------------------------------------------

    distances = cdist(

        test_centroid,

        patient_centroids,

        metric="euclidean"

    ).ravel()

    mean_distance = distances.mean()

    nearest_distance = distances.min()

    # --------------------------------------------------------
    # Within-training inter-patient distance
    # --------------------------------------------------------

    train_D = cdist(

        patient_centroids,

        patient_centroids,

        metric="euclidean"
    )

    n = len(patient_centroids)

    assert n >= 3

    upper = train_D[

        np.triu_indices(n, k=1)
    ]

    train_mean_distance = upper.mean()

    # Within-training nearest-neighbor distances

    np.fill_diagonal(

        train_D,

        np.inf
    )

    train_nearest_distance = np.median(

        train_D.min(axis=1)
    )

    normalized_mean = (

        mean_distance

        / (train_mean_distance + 1e-12)
    )

    normalized_nearest = (

        nearest_distance

        / (train_nearest_distance + 1e-12)
    )

    return {

        "Mean patient distance":
            mean_distance,

        "Nearest patient distance":
            nearest_distance,

        "Training mean pairwise distance":
            train_mean_distance,

        "Training median nearest distance":
            train_nearest_distance,

        "Normalized mean distance":
            normalized_mean,

        "Normalized nearest distance":
            normalized_nearest,

        "N_same_class_training_patients":
            n
    }


def c8_adjusted_spearman(

    x,

    y,

    labels,

    n_perm=5000,

    seed=42
):

    x = np.asarray(x)

    y = np.asarray(y)

    labels = np.asarray(labels)

    valid = (

        np.isfinite(x)

        & np.isfinite(y)
    )

    x = x[valid]

    y = y[valid]

    labels = labels[valid]

    xr = rankdata(x).astype(float)

    yr = rankdata(y).astype(float)

    # Remove disease-specific mean ranks

    groups = []

    for cls in np.unique(labels):

        idx = np.flatnonzero(

            labels == cls
        )

        groups.append(idx)

        xr[idx] -= xr[idx].mean()

        yr[idx] -= yr[idx].mean()

    denominator = (

        np.linalg.norm(xr)

        * np.linalg.norm(yr)
    )

    if denominator < 1e-12:

        return np.nan, np.nan

    rho = (

        np.dot(xr, yr)

        / denominator
    )

    # Permute only within disease classes

    rng = np.random.default_rng(seed)

    extreme = 0

    for _ in range(n_perm):

        yp = yr.copy()

        for idx in groups:

            yp[idx] = rng.permutation(

                yr[idx]
            )

        rp = (

            np.dot(xr, yp)

            / denominator
        )

        extreme += int(

            abs(rp) >= abs(rho) - 1e-12
        )

    p = (

        (extreme + 1)

        / (n_perm + 1)
    )

    return rho, p

def generate_aug3_arrays(X_train, y_train, train_patients, num_augmented_patients, random_seed, size, n_components):
    shift = 0.0
    rng = np.random.default_rng(random_seed)
    spectra = []
    ids = []
    for label in np.unique(y_train):
        mask = y_train == label
        X_label = X_train.loc[mask].reset_index(drop=True)
        patient_label = train_patients.loc[mask].reset_index(drop=True)
        X_label_means = X_label.assign(patient=patient_label.values).groupby('patient').mean()
        if X_label_means.shape[0] < 2:
            continue
        n_comp = min(n_components, X_label_means.shape[0] - 1, X_label_means.shape[1])
        pca = PCA(n_components=n_comp)
        pca.fit(X_label_means.values)
        loadings = pca.components_
        explained_variance = pca.explained_variance_
        explained_variance_ratio = pca.explained_variance_ratio_
        cumulative_variance_ratio = np.cumsum(explained_variance_ratio)
        patient_mean_values = X_label_means.values
        patient_ids = X_label_means.index.to_numpy()
        rows = []
        for i in range(num_augmented_patients):
            base_idx = rng.integers(patient_mean_values.shape[0])
            base_spectrum = patient_mean_values[base_idx]
            base_patient = patient_ids[base_idx]
            weights = rng.normal(loc=shift * np.sqrt(explained_variance), scale=size * np.sqrt(explained_variance), size=n_comp)
            synthetic_spectrum = base_spectrum + weights @ loadings
            rows.append(synthetic_spectrum)
            ids.append(str(base_patient))
        spectra.append(np.asarray(rows, dtype=np.float32))
    return (np.concatenate(spectra), ids)

def geometric(z,y):
    # Float32 as in the published diagnostic, independent centroid implementation.
    x=np.asarray(z,dtype='float32')
    centers=np.stack([x[y==c].mean(axis=0) for c in CLASSES])
    between=sum(np.sum(y==c)*np.sum((centers[j]-x.mean(axis=0))**2) for j,c in enumerate(CLASSES))
    dev=np.concatenate([x[y==c]-centers[j] for j,c in enumerate(CLASSES)])
    ratio=pdist(centers).mean()/(np.linalg.norm(dev,axis=1).mean()+1e-12)
    return dict(zip(GEOM,(between/(np.sum(dev**2)+1e-12),ratio,davies_bouldin_score(x,y))))
