"""Patient-aligned mixing, prototype mixing and patient-mean PCA perturbation."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

def augment_data_method1(
    X_train,
    y_train,
    train_index,
    X_test,
    df,
    wavenumber,

    num_augmented_per_group=100,
    num_patients_per_group=3,

    weight_range=(0.1, 1.0),

    num_samples=256,

    random_seed=42,

    include_real=True
):

    rng = np.random.default_rng(random_seed)

    feature_cols = [
        c for c in wavenumber
        if c in X_train.columns
    ]

    # =====================================================
    # Build training dataframe
    # =====================================================
    train_df = X_train[feature_cols].copy()

    train_df["group"] = np.array(y_train)

    train_df["patient"] = (
        df["patient"]
        .iloc[train_index]
        .values
    )

    train_df["sample_id"] = (
        train_df
        .groupby("patient")
        .cumcount()
    )

    augmented_list = []

    # =====================================================
    # Group-wise augmentation
    # =====================================================
    for group, group_df in train_df.groupby("group"):

        patients = np.array(
            group_df["patient"].unique()
        )

        if len(patients) < num_patients_per_group:

            print(
                f"Skip group {group}: "
                f"only {len(patients)} patients."
            )

            continue

        sample_ids = np.arange(num_samples)

        cube = (
            group_df
            .set_index(["patient", "sample_id"])[feature_cols]
            .reindex(
                pd.MultiIndex.from_product(
                    [patients, sample_ids],
                    names=["patient", "sample_id"]
                )
            )
        )

        if cube.isna().any().any():

            raise ValueError(
                f"group {group} has missing "
                f"patient-sample_id combinations."
            )

        arr = cube.to_numpy(
            dtype=np.float32
        ).reshape(
            len(patients),
            num_samples,
            len(feature_cols)
        )

        # =====================================================
        # Generate pseudo-patients
        # =====================================================
        for i in range(num_augmented_per_group):

            patient_idx = rng.choice(
                len(patients),
                size=num_patients_per_group,
                replace=False
            )

            weights = rng.uniform(
                weight_range[0],
                weight_range[1],
                size=num_patients_per_group
            )

            weights = weights / weights.sum()

            combined = np.tensordot(
                weights,
                arr[patient_idx],
                axes=(0, 0)
            )

            temp = pd.DataFrame(
                combined,
                columns=feature_cols
            )

            temp.insert(
                0,
                "sample_id",
                sample_ids
            )

            temp.insert(
                0,
                "patient",
                f"M1_G{group}_{i}"
            )

            temp.insert(
                0,
                "group",
                group
            )

            augmented_list.append(temp)

    # =====================================================
    # Concatenate augmented spectra
    # =====================================================
    if len(augmented_list) > 0:

        df_generated = pd.concat(
            augmented_list,
            ignore_index=True
        )

    else:

        df_generated = pd.DataFrame(
            columns=[
                "group",
                "patient",
                "sample_id"
            ] + feature_cols
        )

    # =====================================================
    # Real spectra
    # =====================================================
    X_real = (
        X_train[feature_cols]
        .reset_index(drop=True)
    )

    y_real = (
        pd.Series(y_train)
        .reset_index(drop=True)
    )

    patients_real = (
        df["patient"]
        .iloc[train_index]
        .values
    )

    # =====================================================
    # Augmented spectra
    # =====================================================
    X_aug = (
        df_generated[feature_cols]
        .reset_index(drop=True)
    )

    y_aug = (
        df_generated["group"]
        .reset_index(drop=True)
    )

    patients_aug = (
        df_generated["patient"]
        .values
    )

    # =====================================================
    # Combine
    # =====================================================
    if include_real:

        X_train_final = pd.concat(
            [X_real, X_aug],
            ignore_index=True
        )

        y_train_final = pd.concat(
            [y_real, y_aug],
            ignore_index=True
        )

        train_patients_final = np.concatenate([
            patients_real,
            patients_aug
        ])

    else:

        X_train_final = X_aug

        y_train_final = y_aug

        train_patients_final = patients_aug

    # =====================================================
    # Return RAW augmented spectra
    # =====================================================
    return (
        X_train_final,
        y_train_final,
        X_test[feature_cols].reset_index(drop=True),
        train_patients_final
    )


def augment_patient_mean_mixing(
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
    test_random_seed=None
):

    rng = np.random.default_rng(random_seed)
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
    def make_patient_prototypes(patient_spectra, local_rng):
        patient_spectra = np.asarray(patient_spectra, dtype=np.float32)

        n_spectra = patient_spectra.shape[0]
        prototypes = []

        for k in range(num_local_prototypes):
            replace_flag = n_spectra < pooling_size

            idx = local_rng.choice(
                n_spectra,
                size=pooling_size,
                replace=replace_flag
            )

            proto = patient_spectra[idx].mean(axis=0)
            prototypes.append(proto)

        return np.vstack(prototypes)

    # =====================================================
    # helper: dataframe spectra -> prototype dataframe
    # =====================================================
    def build_prototype_df(X, y, patients, source_prefix="Real", local_rng=None):
        temp_df = X.copy()
        temp_df["group"] = y.values
        temp_df["patient"] = patients.values

        rows = []

        for (group, patient), sub_df in temp_df.groupby(["group", "patient"]):

            prototypes = make_patient_prototypes(
                sub_df[feature_cols].to_numpy(dtype=np.float32),
                rng if local_rng is None else local_rng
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

            weights = rng.dirichlet(
                np.ones(num_patients_per_mix) * dirichlet_alpha
            )

            for k in range(num_local_prototypes):

                selected_vectors = []

                for p in selected_patients:
                    sub = group_df[
                        group_df["original_patient"] == p
                    ]

                    row_idx = rng.integers(len(sub))

                    vec = sub.iloc[row_idx][feature_cols].to_numpy(
                        dtype=np.float32
                    )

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
    test_proto_df = build_prototype_df(
        X_test,
        y_test,
        test_patients,
        source_prefix="Test",
        local_rng=(rng if test_random_seed is None else np.random.default_rng(test_random_seed))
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


def augment_data_method2(
    X_train,
    y_train,
    train_index,
    X_test,
    df,
    size=0.3,
    shift=0.0,
    num_augmented_patients=1000,
    random_seed=42,
    n_components=7,
    include_real=True,
    train_patients_override=None
):
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(random_seed)

    X_train = pd.DataFrame(X_train).reset_index(drop=True)
    X_test = pd.DataFrame(X_test).reset_index(drop=True)
    y_train = pd.Series(y_train).reset_index(drop=True)

    if train_patients_override is not None:
        train_patients = pd.Series(train_patients_override).reset_index(drop=True)
    else:
        train_patients = (
            df["patient"]
            .iloc[train_index]
            .reset_index(drop=True)
        )

    augmented_data_list = []

    for label in np.unique(y_train):

        mask = y_train == label

        X_label = X_train.loc[mask].reset_index(drop=True)
        patient_label = train_patients.loc[mask].reset_index(drop=True)

        X_label_means = (
            X_label
            .assign(patient=patient_label.values)
            .groupby("patient")
            .mean()
        )

        if X_label_means.shape[0] < 2:
            continue

        n_comp = min(
            n_components,
            X_label_means.shape[0] - 1,
            X_label_means.shape[1]
        )

        pca = PCA(n_components=n_comp)
        pca.fit(X_label_means.values)

        loadings = pca.components_
        explained_variance = pca.explained_variance_
        
        # Explained variance

        explained_variance_ratio = pca.explained_variance_ratio_

        cumulative_variance_ratio = np.cumsum(explained_variance_ratio)

        print(f"\nGroup {label}:")

        for pc, (var, cum) in enumerate(

            zip(explained_variance_ratio, cumulative_variance_ratio),

            start=1

        ):

            print(

                f"  PC{pc}: "

                f"{var * 100:.2f}% "

                f"(cumulative: {cum * 100:.2f}%)"

            )
    

        patient_mean_values = X_label_means.values
        patient_ids = X_label_means.index.to_numpy()

        rows = []

        for i in range(num_augmented_patients):

            base_idx = rng.integers(patient_mean_values.shape[0])
            base_spectrum = patient_mean_values[base_idx]
            base_patient = patient_ids[base_idx]

            weights = rng.normal(
                loc=shift * np.sqrt(explained_variance),
                scale=size * np.sqrt(explained_variance),
                size=n_comp
            )

            synthetic_spectrum = base_spectrum + weights @ loadings

            row = pd.DataFrame(
                synthetic_spectrum.reshape(1, -1),
                columns=X_label_means.columns
            )

            row.insert(0, "group", label)
            row.insert(
                1,
                "patient",
                f"M2_G{label}_{i}_base{base_patient}"
            )

            rows.append(row)

        augmented_df = pd.concat(rows, ignore_index=True)
        augmented_data_list.append(augmented_df)

    if len(augmented_data_list) == 0:
        raise ValueError("No augmented data generated. Check group sizes.")

    df_generated = pd.concat(
        augmented_data_list,
        ignore_index=True
    )

    X_generated = df_generated.iloc[:, 2:]
    y_generated = df_generated["group"]
    patients_generated = df_generated["patient"].values

    if include_real:

        X_train_final = pd.concat(
            [
                X_train.reset_index(drop=True),
                X_generated.reset_index(drop=True)
            ],
            ignore_index=True
        )

        y_train_final = pd.concat(
            [
                y_train.reset_index(drop=True),
                y_generated.reset_index(drop=True)
            ],
            ignore_index=True
        )

        train_patients_final = np.concatenate([
            train_patients.values,
            patients_generated
        ])

    else:

        X_train_final = X_generated
        y_train_final = y_generated
        train_patients_final = patients_generated

    return (
        X_train_final.to_numpy(dtype=np.float32),
        y_train_final.reset_index(drop=True),
        X_test.to_numpy(dtype=np.float32),
        train_patients_final
    )
