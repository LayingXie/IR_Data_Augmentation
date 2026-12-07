def run_feature_comparison(METADATA_FILE, SPECTRA_FILE, OUTPUT_DIR):
    # =========================================================
    # Demographic confounding analysis and combined figure
    # =========================================================
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    display = lambda *_: None
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import (
        LinearDiscriminantAnalysis as LDA,
    )
    from sklearn.metrics import (
        balanced_accuracy_score,
        confusion_matrix,
    )

    # =========================================================
    # 1. Settings
    # =========================================================




    OUTPUT_DIR.mkdir(exist_ok=True)

    GROUP_MAP = {
        1: "Lymphoma",
        2: "Leukemia",
        5: "Rhabdomyosarcoma",
    }

    GROUP_ORDER = [1, 2, 5]

    GROUP_NAMES = [
        "Lymphoma",
        "Leukemia",
        "Rhabdomyosarcoma",
    ]

    SHORT_GROUP_NAMES = [
        "Lymphoma",
        "Leukemia",
        "RMS",
    ]


    SEX_MAP = {
        0: "Female",
        1: "Male",
    }

    N_PCA = 8


    N_BOOTSTRAP = 2000
    RANDOM_SEED = 42

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 12,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.linewidth": 2,
        "xtick.major.width": 2,
        "ytick.major.width": 2,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "legend.frameon": False,
        "savefig.dpi": 600,
    })

    sns.set_style("white")


    # =========================================================
    # 2. Read metadata
    # =========================================================
    metadata = pd.read_excel(
        METADATA_FILE,
        sheet_name="Sheet1",
    )


    metadata = metadata.dropna(
        subset=["Index"]
    ).copy()

    metadata = metadata.rename(columns={
        "Index": "patient_number",
        "gender": "sex_code",
        "label of cancer subtypes4": "group",
    })

    metadata["patient_number"] = (
        metadata["patient_number"].astype(int)
    )

    metadata["patient"] = (
        "Patient#"
        + metadata["patient_number"].astype(str)
    )

    metadata["age"] = pd.to_numeric(
        metadata["age"],
        errors="raise",
    )

    metadata["sex_code"] = pd.to_numeric(
        metadata["sex_code"],
        errors="raise",
    ).astype(int)

    metadata["group"] = pd.to_numeric(
        metadata["group"],
        errors="raise",
    ).astype(int)

    metadata["sex"] = metadata[
        "sex_code"
    ].map(SEX_MAP)

    metadata["diagnosis"] = metadata[
        "group"
    ].map(GROUP_MAP)

    if metadata["patient"].duplicated().any():
        raise ValueError(
            "Duplicate patient IDs found."
        )

    if metadata[
        ["patient", "age", "sex_code", "group"]
    ].isna().any().any():
        raise ValueError(
            "Missing metadata values found."
        )

    print("Patients:", len(metadata))
    metadata_display = (
        metadata
        .sort_values("patient_number")
        .loc[
            :,
            [
                "patient",
                "age",
                "sex",
                "group",
                "diagnosis",
                "cancer types",
            ],
        ]
    )

    display(metadata_display)


    # =========================================================
    # 3. Check metadata label consistency
    # =========================================================
    expected_cancer_type = {
        1: "lymphoma",
        2: "leukemia",
        5: "malignant solid tumors,",
    }

    metadata["expected_cancer_type"] = (
        metadata["group"].map(
            expected_cancer_type
        )
    )

    metadata["label_match"] = (
        metadata["cancer types"]
        .astype(str)
        .str.strip()
        .str.lower()
        ==
        metadata["expected_cancer_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    label_disagreements = metadata.loc[
        ~metadata["label_match"],
        [
            "patient",
            "cancer",
            "cancer types",
            "group",
            "diagnosis",
        ],
    ]

    print("Records requiring manual confirmation:")
    display(label_disagreements)


    # =========================================================
    # 4. Demographic summary
    # =========================================================
    sex_table = pd.crosstab(
        metadata["diagnosis"],
        metadata["sex"],
    ).reindex(
        index=GROUP_NAMES,
        columns=["Female", "Male"],
        fill_value=0,
    )

    age_summary = (
        metadata
        .groupby("diagnosis")["age"]
        .agg(
            n="count",
            mean="mean",
            sd="std",
            median="median",
            minimum="min",
            maximum="max",
        )
        .reindex(GROUP_NAMES)
        .round(2)
    )

    demographic_summary = age_summary.join(
        sex_table
    )

    demographic_summary["Female (%)"] = (
        100
        * demographic_summary["Female"]
        / demographic_summary["n"]
    ).round(1)

    demographic_summary["Male (%)"] = (
        100
        * demographic_summary["Male"]
        / demographic_summary["n"]
    ).round(1)

    display(demographic_summary)


    # =========================================================
    # 5. Read spectra
    # =========================================================
    spectra = pd.read_pickle(
        SPECTRA_FILE
    ).copy()

    spectra["patient"] = (
        spectra["patient"].astype(str)
    )

    spectra["group"] = pd.to_numeric(
        spectra["group"],
        errors="raise",
    ).astype(int)


    spectral_columns = (
        spectra.columns[2:].tolist()
    )

    spectra[spectral_columns] = (
        spectra[spectral_columns]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
    )

    if spectra[spectral_columns].isna().any().any():
        raise ValueError(
            "Missing spectral values found."
        )

    if set(spectra["patient"]) != set(
        metadata["patient"]
    ):
        raise ValueError(
            "Patient IDs differ between "
            "data.xlsx and spectra1.pkl."
        )


    # =========================================================
    # 6. Add age and sex to every spectrum
    # Preserve original spectrum row order
    # =========================================================
    metadata_by_patient = (
        metadata.set_index("patient")
    )

    spectra["age"] = spectra["patient"].map(
        metadata_by_patient["age"]
    )

    spectra["sex_code"] = spectra[
        "patient"
    ].map(
        metadata_by_patient["sex_code"]
    )

    metadata_group = spectra[
        "patient"
    ].map(
        metadata_by_patient["group"]
    )

    if not np.array_equal(
        spectra["group"].to_numpy(),
        metadata_group.to_numpy(),
    ):
        raise ValueError(
            "Disease labels differ between "
            "metadata and spectra."
        )

    if spectra[
        ["age", "sex_code"]
    ].isna().any().any():
        raise ValueError(
            "Metadata merge produced missing values."
        )

    print("Spectral dataset shape:", spectra.shape)

    print(
        "Spectra per patient:",
        spectra
        .groupby("patient")
        .size()
        .value_counts()
        .sort_index()
        .to_dict(),
    )


    # =========================================================
    # 7. Patient-level aggregation
    # =========================================================
    def aggregate_patient_predictions(
        spectrum_result,
    ):
        majority_records = []
        probability_records = []

        probability_columns = [
            column
            for column in spectrum_result.columns
            if column.startswith("prob_")
        ]

        for patient, patient_df in (
            spectrum_result.groupby(
                "patient",
                sort=True,
            )
        ):
            true_group = patient_df[
                "true_group"
            ].iloc[0]

            # Majority vote:
            # same implementation as original script
            majority_prediction = (
                patient_df["pred_group"]
                .value_counts()
                .idxmax()
            )

            majority_records.append({
                "fold": patient_df[
                    "fold"
                ].iloc[0],

                "patient": patient,

                "true_group": true_group,

                "pred_group":
                    majority_prediction,

                "n_spectra":
                    len(patient_df),
            })

            # Probability average:
            # same implementation as original script
            mean_probability = (
                patient_df[
                    probability_columns
                ].mean(axis=0)
            )

            best_probability_column = (
                mean_probability.idxmax()
            )

            probability_prediction = int(
                float(
                    best_probability_column.replace(
                        "prob_",
                        "",
                    )
                )
            )

            probability_record = {
                "fold": patient_df[
                    "fold"
                ].iloc[0],

                "patient": patient,

                "true_group": true_group,

                "pred_group":
                    probability_prediction,

                "n_spectra":
                    len(patient_df),
            }

            for probability_column in (
                probability_columns
            ):
                probability_record[
                    probability_column
                ] = mean_probability[
                    probability_column
                ]

            probability_records.append(
                probability_record
            )

        majority_result = pd.DataFrame(
            majority_records
        )

        probability_result = pd.DataFrame(
            probability_records
        )

        return (
            majority_result,
            probability_result,
        )


    # =========================================================
    # 8. Run all three models in the same LOPO loop
    #
    # Models:
    # 1. Age + sex data
    # 2. Spectral data
    # 3. Combined data
    #
    # Levels:
    # 1. Spectrum
    # 2. Patient majority
    # 3. Probability average
    # =========================================================
    MODEL_ORDER = [
        "demographic",
        "spectral",
        "combined",
    ]

    MODEL_LABELS = {
        "demographic": "Sex + age data",
        "spectral": "Spectral data",
        "combined": "Combined data",
    }

    spectrum_records = {
        model_name: []
        for model_name in MODEL_ORDER
    }

    logo = LeaveOneGroupOut()

    for fold, (
        train_index,
        test_index,
    ) in enumerate(
        logo.split(
            X=spectra[spectral_columns],
            y=spectra["group"],
            groups=spectra["patient"],
        ),
        start=1,
    ):
        y_train = spectra[
            "group"
        ].iloc[
            train_index
        ].to_numpy()

        y_test = spectra[
            "group"
        ].iloc[
            test_index
        ].to_numpy()

        train_patients = spectra[
            "patient"
        ].iloc[
            train_index
        ].to_numpy()

        test_patients = spectra[
            "patient"
        ].iloc[
            test_index
        ].to_numpy()

        assert set(
            train_patients
        ).isdisjoint(
            set(test_patients)
        )

        # -----------------------------------------------------
        # Spectral features
        # -----------------------------------------------------
        X_spectral_train = np.asarray(
            spectra.iloc[
                train_index
            ][spectral_columns],
            dtype=np.float32,
        )

        X_spectral_test = np.asarray(
            spectra.iloc[
                test_index
            ][spectral_columns],
            dtype=np.float32,
        )

        spectral_scaler = StandardScaler()

        X_spectral_train_scaled = (
            spectral_scaler.fit_transform(
                X_spectral_train
            )
        )

        X_spectral_test_scaled = (
            spectral_scaler.transform(
                X_spectral_test
            )
        )

        n_components_fold = min(
            N_PCA,
            X_spectral_train_scaled.shape[0] - 1,
            X_spectral_train_scaled.shape[1],
        )

        spectral_pca = PCA(
            n_components=n_components_fold
        )

        X_spectral_train_pca = (
            spectral_pca.fit_transform(
                X_spectral_train_scaled
            )
        )

        X_spectral_test_pca = (
            spectral_pca.transform(
                X_spectral_test_scaled
            )
        )

        # -----------------------------------------------------
        # Age and sex features
        # -----------------------------------------------------
        X_demographic_train = np.asarray(
            spectra.iloc[
                train_index
            ][
                ["age", "sex_code"]
            ],
            dtype=np.float32,
        )

        X_demographic_test = np.asarray(
            spectra.iloc[
                test_index
            ][
                ["age", "sex_code"]
            ],
            dtype=np.float32,
        )

        demographic_scaler = StandardScaler()

        X_demographic_train_scaled = (
            demographic_scaler.fit_transform(
                X_demographic_train
            )
        )

        X_demographic_test_scaled = (
            demographic_scaler.transform(
                X_demographic_test
            )
        )

        # -----------------------------------------------------
        # Prepare three model inputs
        # -----------------------------------------------------
        fold_model_data = {
            "demographic": (
                X_demographic_train_scaled,
                X_demographic_test_scaled,
            ),

            "spectral": (
                X_spectral_train_pca,
                X_spectral_test_pca,
            ),

            "combined": (
                np.column_stack([
                    X_spectral_train_pca,
                    X_demographic_train_scaled,
                ]),

                np.column_stack([
                    X_spectral_test_pca,
                    X_demographic_test_scaled,
                ]),
            ),
        }

        # -----------------------------------------------------
        # Fit the same LDA classifier for each model
        # -----------------------------------------------------
        for model_name in MODEL_ORDER:
            (
                X_train_model,
                X_test_model,
            ) = fold_model_data[
                model_name
            ]

            classifier = LDA(
                solver="lsqr",
                shrinkage="auto",
            )

            classifier.fit(
                X_train_model,
                y_train,
            )

            spectrum_prediction = (
                classifier.predict(
                    X_test_model
                )
            )

            spectrum_probability = (
                classifier.predict_proba(
                    X_test_model
                )
            )

            fold_result = pd.DataFrame({
                "fold": fold,
                "patient": test_patients,
                "true_group": y_test,
                "pred_group":
                    spectrum_prediction,
            })

            for (
                class_index,
                class_label,
            ) in enumerate(
                classifier.classes_
            ):
                fold_result[
                    f"prob_{int(class_label)}"
                ] = spectrum_probability[
                    :,
                    class_index,
                ]

            spectrum_records[
                model_name
            ].append(
                fold_result
            )

        print(
            f"Fold {fold:02d}: "
            f"{np.unique(test_patients).tolist()}"
        )


    # =========================================================
    # 9. Combine folds and calculate three levels
    # =========================================================
    all_model_results = {}

    for model_name in MODEL_ORDER:
        spectrum_result = pd.concat(
            spectrum_records[
                model_name
            ],
            ignore_index=True,
        )

        (
            patient_result,
            probability_result,
        ) = aggregate_patient_predictions(
            spectrum_result
        )

        all_model_results[
            model_name
        ] = {
            "spectrum": spectrum_result,
            "patient": patient_result,
            "probability":
                probability_result,
        }

        assert len(
            patient_result
        ) == metadata["patient"].nunique()

        assert len(
            probability_result
        ) == metadata["patient"].nunique()


    # Convenient variables
    demographic_spectrum_oof = (
        all_model_results[
            "demographic"
        ]["spectrum"]
    )

    demographic_patient_oof = (
        all_model_results[
            "demographic"
        ]["patient"]
    )

    demographic_probability_oof = (
        all_model_results[
            "demographic"
        ]["probability"]
    )

    spectral_spectrum_oof = (
        all_model_results[
            "spectral"
        ]["spectrum"]
    )

    spectral_majority_oof = (
        all_model_results[
            "spectral"
        ]["patient"]
    )

    spectral_probability_oof = (
        all_model_results[
            "spectral"
        ]["probability"]
    )

    combined_spectrum_oof = (
        all_model_results[
            "combined"
        ]["spectrum"]
    )

    combined_patient_oof = (
        all_model_results[
            "combined"
        ]["patient"]
    )

    combined_probability_oof = (
        all_model_results[
            "combined"
        ]["probability"]
    )


    # =========================================================
    # 10. Fast vectorized patient-cluster bootstrap
    # =========================================================
    def fast_patient_cluster_bootstrap(
        result_df,
        n_bootstrap=N_BOOTSTRAP,
        seed=RANDOM_SEED,
    ):
        patient_statistics = (
            result_df.assign(
                correct=(
                    result_df["true_group"]
                    ==
                    result_df["pred_group"]
                ).astype(int)
            )
            .groupby(
                "patient",
                as_index=False,
            )
            .agg(
                true_group=(
                    "true_group",
                    "first",
                ),
                correct=(
                    "correct",
                    "sum",
                ),
                total=(
                    "correct",
                    "size",
                ),
            )
        )

        true_group = patient_statistics[
            "true_group"
        ].to_numpy(
            dtype=int
        )

        correct = patient_statistics[
            "correct"
        ].to_numpy(
            dtype=float
        )

        total = patient_statistics[
            "total"
        ].to_numpy(
            dtype=float
        )

        n_patients = len(
            patient_statistics
        )

        rng = np.random.default_rng(
            seed
        )

        bootstrap_values = []

        while len(
            bootstrap_values
        ) < n_bootstrap:
            remaining = (
                n_bootstrap
                - len(bootstrap_values)
            )

            batch_size = max(
                1000,
                remaining * 2,
            )

            sampled_indices = rng.integers(
                0,
                n_patients,
                size=(
                    batch_size,
                    n_patients,
                ),
            )

            sampled_group = true_group[
                sampled_indices
            ]

            sampled_correct = correct[
                sampled_indices
            ]

            sampled_total = total[
                sampled_indices
            ]

            recalls = []
            valid = np.ones(
                batch_size,
                dtype=bool,
            )

            for group in GROUP_ORDER:
                group_mask = (
                    sampled_group
                    == group
                )

                numerator = (
                    sampled_correct
                    * group_mask
                ).sum(axis=1)

                denominator = (
                    sampled_total
                    * group_mask
                ).sum(axis=1)

                valid &= (
                    denominator > 0
                )

                recall = np.divide(
                    numerator,
                    denominator,
                    out=np.zeros_like(
                        numerator,
                        dtype=float,
                    ),
                    where=(
                        denominator > 0
                    ),
                )

                recalls.append(recall)

            bootstrap_ba = np.mean(
                np.column_stack(
                    recalls
                ),
                axis=1,
            )

            bootstrap_values.extend(
                bootstrap_ba[
                    valid
                ].tolist()
            )

        bootstrap_values = np.asarray(
            bootstrap_values[
                :n_bootstrap
            ]
        )

        return np.quantile(
            bootstrap_values,
            [0.025, 0.975],
        )


    # =========================================================
    # 11. Build Figure C result table
    # =========================================================
    LEVEL_ORDER = [
        "spectrum",
        "patient",
        "probability",
    ]

    LEVEL_LABELS = {
        "spectrum": "Spectrum level",
        "patient": "Patient level",
        "probability": "Probability average",
    }

    LEVEL_COLORS = {
        "spectrum": "#70AD47",
        "patient": "#4472C4",
        "probability": "#C55A11",
    }

    performance_rows = []

    for model_name in MODEL_ORDER:
        for level_name in LEVEL_ORDER:
            result_df = all_model_results[
                model_name
            ][level_name]

            ba = balanced_accuracy_score(
                result_df["true_group"],
                result_df["pred_group"],
            )

            ci_low, ci_high = (
                fast_patient_cluster_bootstrap(
                    result_df
                )
            )

            performance_rows.append({
                "model": model_name,
                "model_label":
                    MODEL_LABELS[
                        model_name
                    ],
                "level": level_name,
                "level_label":
                    LEVEL_LABELS[
                        level_name
                    ],
                "balanced_accuracy": ba,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n_predictions":
                    len(result_df),
            })

    performance_summary = pd.DataFrame(
        performance_rows
    )

    display(performance_summary)


    # =========================================================
    return locals()
