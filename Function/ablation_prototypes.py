import contextlib
import io
import math
import warnings
import numpy as np
import pandas as pd
CLASSES = (1,2,5)
LABELS = (1,2,5)

def augment_patient_mean_mixing_controlled(
    X_train,
    y_train,
    train_index,
    X_test,
    y_test,
    test_patients,
    df,
    num_augmented_per_group=20,
    num_patients_per_mix=2,
    dirichlet_alpha=0.3,
    pooling_size=128,
    num_local_prototypes=2,
    random_seed=42,
    include_real=True,
    sampling="different",          # different | unconstrained_blocks | class_random
    weighting="dirichlet",          # dirichlet | equal
    pooling="mean",                 # mean | single, same RNG source windows
    normalize_sources=True,         # True = original L2 normalization
    fixed_test=None,               # optional original test output tuple
):

    if sampling not in ("different", "unconstrained_blocks", "class_random"):
        raise ValueError("Invalid sampling mode")
    if weighting not in ("dirichlet", "equal") or pooling not in ("mean", "single"):
        raise ValueError("Invalid weighting/pooling mode")
    if num_patients_per_mix != 2:
        raise ValueError("The 2-source factorial requires num_patients_per_mix=2")
    rng = np.random.default_rng(random_seed)
    control_rng = np.random.default_rng(random_seed + 117777)  # independent of original RNG

    X_train = pd.DataFrame(X_train).reset_index(drop=True)
    X_test = pd.DataFrame(X_test).reset_index(drop=True)
    y_train = pd.Series(y_train).reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)

    train_patients = (
        df["patient"]
        .iloc[train_index]
        .reset_index(drop=True)
    )

    test_patients = pd.Series(test_patients).reset_index(drop=True)

    feature_cols = X_train.columns.tolist()

    # =====================================================
    # helper: one patient -> multiple pooled prototypes
    # =====================================================
    def make_patient_prototypes(patient_spectra):
        patient_spectra = np.asarray(patient_spectra, dtype=np.float32)

        n_spectra = patient_spectra.shape[0]
        prototypes = []

        for k in range(num_local_prototypes):
            replace_flag = n_spectra < pooling_size

            idx = rng.choice(
                n_spectra,
                size=pooling_size,
                replace=replace_flag
            )

            # Keep ALL original choice() calls, even in the no-pooling arm.
            proto = (patient_spectra[idx].mean(axis=0)
                     if pooling == "mean" else patient_spectra[idx[0]])
            prototypes.append(proto)

        return np.vstack(prototypes)

    # =====================================================
    # helper: dataframe spectra -> prototype dataframe
    # =====================================================
    def build_prototype_df(X, y, patients, source_prefix="Real"):
        temp_df = X.copy()
        temp_df["group"] = y.values
        temp_df["patient"] = patients.values

        rows = []

        for (group, patient), sub_df in temp_df.groupby(["group", "patient"]):

            prototypes = make_patient_prototypes(
                sub_df[feature_cols].to_numpy(dtype=np.float32)
            )

            for k in range(prototypes.shape[0]):
                row = pd.DataFrame(
                    prototypes[k].reshape(1, -1),
                    columns=feature_cols
                )

                row.insert(
                    0,
                    "patient",
                    f"{patient}_P{k}"
                )

                row.insert(
                    0,
                    "original_patient",
                    patient
                )

                row.insert(0, "group", group)
                rows.append(row)

        return pd.concat(rows, ignore_index=True)

    # =====================================================
    # 1. Build train prototypes
    # =====================================================
    real_train_df = build_prototype_df(
        X_train,
        y_train,
        train_patients,
        source_prefix="Train"
    )

    # =====================================================
    # 2. Mix patient prototypes within each group
    # =====================================================
    augmented_list = []

    for group, group_df in real_train_df.groupby("group"):

        patient_ids = group_df["original_patient"].unique()

        if len(patient_ids) < num_patients_per_mix:
            print(f"Skip group {group}: only {len(patient_ids)} patients.")
            continue

        for i in range(num_augmented_per_group):

            selected_patients = rng.choice(
                patient_ids,
                size=num_patients_per_mix,
                replace=False
            )

            # Original draws are always consumed in the original order.
            weights = rng.dirichlet(
                np.ones(num_patients_per_mix) * dirichlet_alpha
            )
            if weighting == "equal":
                weights = np.full(num_patients_per_mix, 1.0 / num_patients_per_mix)
            if sampling == "unconstrained_blocks":
                # Keep original first patient; replace remaining sources by
                # independent class-matched patient draws WITH replacement.
                selected_patients = np.asarray([
                    selected_patients[0],
                    *control_rng.choice(patient_ids, size=num_patients_per_mix-1,
                                        replace=True),
                ])

            for k in range(num_local_prototypes):

                selected_vectors = []

                for p in selected_patients:
                    sub = group_df[
                        group_df["original_patient"] == p
                    ]

                    row_idx = rng.integers(len(sub))
                    if sampling == "class_random":
                        # Ordinary spectrum-level mixing; no patient-ID constraint.
                        sub = group_df
                        row_idx = control_rng.integers(len(group_df))

                    vec = sub.iloc[row_idx][feature_cols].to_numpy(
                        dtype=np.float32
                    )

                    # CRITICAL: exact source-spectrum L2 normalization in
                    # the author's original P2 notebook (cell 69).
                    if normalize_sources:
                        vec = vec / np.linalg.norm(vec)
                    selected_vectors.append(vec)

                selected_vectors = np.vstack(selected_vectors)

                mixed_proto = np.sum(
                    selected_vectors * weights[:, None],
                    axis=0
                )

                row = pd.DataFrame(
                    mixed_proto.reshape(1, -1),
                    columns=feature_cols
                )

                row.insert(
                    0,
                    "patient",
                    f"PMix_G{group}_{i}_P{k}"
                )

                row.insert(
                    0,
                    "original_patient",
                    f"PMix_G{group}_{i}"
                )

                row.insert(0, "group", group)

                augmented_list.append(row)

    if len(augmented_list) == 0:
        raise ValueError("No augmented patient prototype data generated.")

    augmented_df = pd.concat(
        augmented_list,
        ignore_index=True
    )

    # =====================================================
    # 3. Combine real train prototypes + augmented prototypes
    # =====================================================
    if include_real:
        final_train_df = pd.concat(
            [real_train_df, augmented_df],
            ignore_index=True
        )
    else:
        final_train_df = augmented_df.copy()

    X_train_final = final_train_df[
        feature_cols
    ].to_numpy(dtype=np.float32)

    y_train_final = final_train_df[
        "group"
    ].reset_index(drop=True)

    train_patients_final = final_train_df[
        "original_patient"
    ].values

    # =====================================================
    # 4. Build test prototypes with the same operation
    # =====================================================
    if fixed_test is not None:
        return (
            X_train_final, y_train_final,
            np.asarray(fixed_test[0], dtype=np.float32),
            train_patients_final,
            pd.Series(fixed_test[1]).reset_index(drop=True),
            np.asarray(fixed_test[2]),
        )

    test_proto_df = build_prototype_df(
        X_test,
        y_test,
        test_patients,
        source_prefix="Test"
    )

    X_test_final = test_proto_df[
        feature_cols
    ].to_numpy(dtype=np.float32)

    y_test_final = test_proto_df[
        "group"
    ].reset_index(drop=True)

    test_patients_final = test_proto_df[
        "original_patient"
    ].values

    return (
        X_train_final,
        y_train_final,
        X_test_final,
        train_patients_final,
        y_test_final,
        test_patients_final
    )
