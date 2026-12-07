def run_quality(inputs, C8_OUT):
    spectra1 = inputs["spectra1"]
    method1_df_true = inputs["method1_df_true"]
    method2_df_true = inputs["method2_df_true"]
    method3_df_true = inputs["method3_df_true"]
    get_spectral_cols = inputs["get_spectral_cols"]
    # ============================================================
    # Reviewer 3 — Comment 8
    # Cell 19: Configuration
    # ============================================================

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import re

    from pathlib import Path
    from datetime import datetime

    from scipy.spatial.distance import cdist
    from scipy.stats import spearmanr, wasserstein_distance
    from scipy.signal import find_peaks
    from scipy.integrate import trapezoid

    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import balanced_accuracy_score

    from matplotlib.lines import Line2D
    display = lambda *_: None

    # ============================================================
    # Output
    # ============================================================

    C8_OUT.mkdir(parents=True, exist_ok=True)

    C8_SEED = 42

    C8_CLASSES = [1, 2, 5]

    C8_NAMES = {
        1: "Lymphoma",
        2: "Leukemia",
        5: "RMS"
    }

    C8_COLORS = {
        1: "#377EB8",
        2: "#41AB5D",
        5: "#E64B35"
    }


    C8_AUG_DFS = {
        "Augmentation 1": method1_df_true.copy(),
        "Augmentation 2": method3_df_true.copy(),
        "Augmentation 3": method2_df_true.copy()
    }


    C8_AUG_COLORS = {
        "Augmentation 1": "#2878B5",
        "Augmentation 2": "#41AB5D",
        "Augmentation 3": "#E6A23C"
    }

    C8_REAL_COLOR = "#888888"
    C8_SYN_COLOR = "#41AB5D"

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 11,
        "axes.linewidth": 1.6,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none"
    })


    def c8_savefig(fig, name):

        for ext in ["png", "pdf", "svg"]:

            fig.savefig(
                C8_OUT / f"{name}.{ext}",
                dpi=600,
                bbox_inches="tight"
            )


    # ============================================================
    # Spectral columns and patient IDs
    # ============================================================

    c8_original_ids = set(
        spectra1["patient"].astype(str)
    )


    def c8_source_patient(pid):

        pid = str(pid)

        if pid in c8_original_ids:
            return pid

        # Support measured pooled-prototype identifiers with a prototype suffix
        match = re.fullmatch(
            r"(Patient#\d+)_P\d+",
            pid
        )

        if match and match.group(1) in c8_original_ids:
            return match.group(1)

        return pid


    c8_data = {}
    c8_audit = []

    for method, df_tmp in C8_AUG_DFS.items():

        df_tmp = df_tmp.reset_index(drop=True)

        cols = get_spectral_cols(df_tmp)

        wn = np.asarray(
            [float(c) for c in cols]
        )

        X = df_tmp[cols].to_numpy(dtype=float)

        y = pd.to_numeric(
            df_tmp["group"]
        ).to_numpy(dtype=int)

        id_col = (
            "original_patient"
            if "original_patient" in df_tmp.columns
            else "patient"
        )

        patients = (
            df_tmp[id_col]
            .map(c8_source_patient)
            .to_numpy(dtype=str)
        )

        real = np.isin(
            patients,
            list(c8_original_ids)
        )

        assert np.isfinite(X).all()
        assert np.all(np.diff(wn) > 0)

        assert set(np.unique(y)) == set(C8_CLASSES)

        assert real.any(), f"{method}: no real spectra identified"
        assert (~real).any(), f"{method}: no synthetic spectra identified"

        c8_data[method] = {
            "X": X,
            "y": y,
            "patients": patients,
            "real": real,
            "wn": wn
        }

        for cls in C8_CLASSES:

            c8_audit.append({
                "Method": method,
                "Disease": C8_NAMES[cls],
                "Real spectra": int(
                    ((y == cls) & real).sum()
                ),
                "Synthetic spectra": int(
                    ((y == cls) & ~real).sum()
                ),
                "Real patients": len(
                    np.unique(
                        patients[(y == cls) & real]
                    )
                )
            })

    c8_audit = pd.DataFrame(c8_audit)

    display(c8_audit)

    # Check Aug2 provenance

    aug2_ids = c8_data["Augmentation 2"]["patients"]
    aug2_real = c8_data["Augmentation 2"]["real"]

    print(
        "Aug2 synthetic ID examples:",
        np.unique(aug2_ids[~aug2_real])[:5]
    )

    print("Output:", C8_OUT.resolve())

    c8_audit.to_csv(
        C8_OUT / "01_Data_audit.csv",
        index=False
    )

    # ============================================================
    # Cell 20 — Peak positions and biochemical band features
    # ============================================================

    C8_BANDS = {
        "PO2_1080": (1060, 1100),
        "PO2_1235": (1210, 1260),
        "CH_1450": (1430, 1480),
        "Amide_II": (1500, 1580),
        "Amide_I": (1600, 1700),
        "Ester_CO": (1720, 1750),
        "CH2_sym": (2830, 2870),
        "CH2_asym": (2895, 2935),
        "CH3_asym": (2940, 2980)
    }

    C8_PEAK_BANDS = [
        "PO2_1080",
        "PO2_1235",
        "Amide_II",
        "Amide_I",
        "CH2_sym",
        "CH2_asym",
        "CH3_asym"
    ]

    C8_RATIOS = {
        "Amide I / Amide II": (
            "Amide_I", "Amide_II"
        ),

        "1080 / Amide I": (
            "PO2_1080", "Amide_I"
        ),

        "1235 / Amide I": (
            "PO2_1235", "Amide_I"
        ),

        "1450 / Amide I": (
            "CH_1450", "Amide_I"
        ),

        "CH2 / CH3": (
            "CH2_asym", "CH3_asym"
        ),

        "Ester / Amide I": (
            "Ester_CO", "Amide_I"
        )
    }


    # ============================================================
    # L2 normalization for scale-independent shape comparison
    # ============================================================

    def c8_l2(X):

        X = np.asarray(X, dtype=float)

        norms = np.linalg.norm(
            X,
            axis=1,
            keepdims=True
        )

        assert (norms > 1e-12).all()

        return X / norms


    # ============================================================
    # Extract locally baseline-corrected absorption bands
    # ============================================================

    def c8_extract_band(X, wn, low, high):

        mask = (
            (wn >= low)
            & (wn <= high)
        )

        w = wn[mask]

        n = len(X)

        empty = np.full(n, np.nan)

        # Avoid incomplete or discontinuous bands

        if len(w) < 4:
            return empty.copy(), empty.copy()

        step = np.median(np.diff(w))

        if (
            w[0] - low > 2 * step
            or high - w[-1] > 2 * step
            or np.max(np.diff(w)) > 2.5 * step
        ):
            return empty.copy(), empty.copy()

        S = X[:, mask]

        # Linear local baseline connecting band endpoints

        t = (w - w[0]) / (w[-1] - w[0])

        baseline = (

            S[:, [0]] * (1 - t[None, :])

            + S[:, [-1]] * t[None, :]
        )

        corrected = S - baseline

        # Signed integrated absorbance
        area = trapezoid(
            corrected,
            x=w,
            axis=1
        )

        # Peak position determined from internal local maxima
        peak_position = np.full(n, np.nan)

        for i, s in enumerate(corrected):

            amplitude = np.max(s)

            if amplitude <= 1e-6:
                continue

            peaks, props = find_peaks(

                s,

                prominence=max(
                    amplitude * 0.05,
                    1e-6
                )
            )

            if len(peaks) == 0:
                continue

            # Most prominent internal absorption peak

            idx = peaks[
                np.argmax(props["prominences"])
            ]

            peak_position[i] = w[idx]

        return area, peak_position


    # ============================================================
    # Extract spectral features for each augmentation
    # ============================================================

    c8_feature_frames = []

    for method, obj in c8_data.items():

        # Common normalization for real and synthetic spectra

        X = c8_l2(obj["X"])

        wn = obj["wn"]

        y = obj["y"]

        real = obj["real"]

        features = pd.DataFrame({

            "Method": method,

            "Patient": obj["patients"],

            "True label": y,

            "Disease": [
                C8_NAMES[c] for c in y
            ],

            "Type": np.where(
                real,
                "Real",
                "Synthetic"
            )
        })

        for band, (low, high) in C8_BANDS.items():

            area, peak = c8_extract_band(
                X,
                wn,
                low,
                high
            )

            features[f"Area_{band}"] = area

            features[f"Peak_{band}"] = peak

        # --------------------------------------------------------
        # Biochemical band-area ratios
        # --------------------------------------------------------

        for name, (numerator, denominator) in C8_RATIOS.items():

            a = features[
                f"Area_{numerator}"
            ].to_numpy()

            b = features[
                f"Area_{denominator}"
            ].to_numpy()

            ratio = np.full(
                len(features),
                np.nan
            )

            for cls in C8_CLASSES:

                real_denom = b[
                    real
                    & (y == cls)
                    & np.isfinite(b)
                    & (b > 0)
                ]

                if len(real_denom) == 0:
                    continue

                # Exclude unstable near-zero denominators.
                # Threshold derived from real spectra only.

                threshold = max(

                    1e-12,

                    0.05 * np.median(real_denom)
                )

                valid = (

                    (y == cls)

                    & np.isfinite(a)

                    & np.isfinite(b)

                    & (a > 0)

                    & (b > threshold)
                )

                ratio[valid] = (
                    a[valid] / b[valid]
                )

            features[name] = ratio

        c8_feature_frames.append(features)


    c8_features = pd.concat(
        c8_feature_frames,
        ignore_index=True
    )

    c8_features.to_csv(

        C8_OUT / "02_Spectral_biochemical_features.csv",

        index=False
    )

    display(c8_features.head())

    # ============================================================
    # Valid feature fraction
    # ============================================================

    c8_feature_cols = [

        f"Peak_{band}"
        for band in C8_PEAK_BANDS

    ] + list(C8_RATIOS.keys())

    c8_valid_fraction = (

        c8_features

        .groupby(
            ["Method", "Disease", "Type"]
        )[c8_feature_cols]

        .agg(
            lambda x: x.notna().mean()
        )
    )

    display(c8_valid_fraction.round(3))

    c8_valid_fraction.to_csv(

        C8_OUT / "03_Feature_valid_fraction.csv"
    )

    # ============================================================
    # Cell 21 — Quantitative feature-distribution comparison
    # ============================================================

    c8_distribution_rows = []

    for (method, disease), sub in c8_features.groupby(

        ["Method", "Disease"]
    ):

        for feature in c8_feature_cols:

            real_values = (

                sub.loc[
                    sub["Type"] == "Real",
                    feature
                ]

                .dropna()

                .to_numpy()
            )

            syn_values = (

                sub.loc[
                    sub["Type"] == "Synthetic",
                    feature
                ]

                .dropna()

                .to_numpy()
            )

            if min(
                len(real_values),
                len(syn_values)
            ) < 5:

                continue

            q025, q25, q75, q975 = np.percentile(

                real_values,

                [2.5, 25, 75, 97.5]
            )

            real_median = np.median(real_values)

            syn_median = np.median(syn_values)

            real_iqr = q75 - q25

            syn_iqr = (

                np.percentile(syn_values, 75)

                - np.percentile(syn_values, 25)
            )

            wd = wasserstein_distance(

                real_values,

                syn_values
            )

            # Fraction of generated values within
            # empirical central 95% real-spectral range

            inside = np.mean(

                (syn_values >= q025)

                & (syn_values <= q975)
            )

            c8_distribution_rows.append({

                "Method": method,

                "Disease": disease,

                "Feature": feature,

                "N_real": len(real_values),

                "N_synthetic": len(syn_values),

                "Real median": real_median,

                "Synthetic median": syn_median,

                "Median difference":
                    syn_median - real_median,

                "Absolute median difference":
                    abs(syn_median - real_median),

                "Real IQR": real_iqr,

                "Synthetic IQR": syn_iqr,

                "IQR ratio": (
                    syn_iqr / real_iqr
                    if real_iqr > 1e-12
                    else np.nan
                ),

                "Wasserstein distance": wd,

                "Normalized Wasserstein": (
                    wd / real_iqr
                    if real_iqr > 1e-12
                    else np.nan
                ),

                "Within real 95% (%)":
                    100 * inside
            })


    c8_distribution = pd.DataFrame(

        c8_distribution_rows
    )

    c8_distribution.to_csv(

        C8_OUT / "04_Feature_distribution_comparison.csv",

        index=False
    )

    # Peak position comparison

    c8_peak_summary = c8_distribution[

        c8_distribution["Feature"]
        .str.startswith("Peak_")

    ].copy()

    display(

        c8_peak_summary.groupby("Method")[

            [
                "Absolute median difference",
                "Wasserstein distance",
                "Within real 95% (%)"
            ]

        ].mean().round(3)
    )

    # Biochemical ratio comparison

    c8_ratio_summary = c8_distribution[

        c8_distribution["Feature"]
        .isin(C8_RATIOS.keys())

    ].copy()

    display(

        c8_ratio_summary.groupby("Method")[

            [
                "Normalized Wasserstein",
                "IQR ratio",
                "Within real 95% (%)"
            ]

        ].mean().round(3)
    )

    # ============================================================
    # Cell 22 — Spectral angle and biochemical relationships
    # ============================================================

    c8_angle_rows = []

    rng = np.random.default_rng(C8_SEED)

    for method, obj in c8_data.items():

        X = c8_l2(obj["X"])

        y = obj["y"]

        patients = obj["patients"]

        real = obj["real"]

        for cls in C8_CLASSES:

            real_idx = np.flatnonzero(

                (y == cls) & real
            )

            syn_idx = np.flatnonzero(

                (y == cls) & (~real)
            )

            real_patients = np.unique(
                patients[real_idx]
            )

            # Equalize real query contributions approximately
            # by sampling up to 12 spectra per real patient.

            real_queries = []

            for pid in real_patients:

                idx = real_idx[
                    patients[real_idx] == pid
                ]

                chosen = rng.choice(

                    idx,

                    size=min(12, len(idx)),

                    replace=False
                )

                real_queries.extend(chosen)

            real_queries = np.asarray(
                real_queries,
                dtype=int
            )

            n_query = min(

                len(real_queries),

                len(syn_idx)
            )

            real_queries = rng.choice(

                real_queries,

                size=n_query,

                replace=False
            )

            synthetic_queries = rng.choice(

                syn_idx,

                size=n_query,

                replace=False
            )

            # Identical candidate counts for real and synthetic
            # queries within a disease.

            n_reference = min(

                64,

                min(
                    np.sum(
                        patients[real_idx] != pid
                    )
                    for pid in real_patients
                )
            )

            assert n_reference >= 3

            real_dist = np.zeros(n_query)

            syn_dist = np.zeros(n_query)

            repeats = 5

            for repeat in range(repeats):

                for pid in real_patients:

                    qmask = (
                        patients[real_queries] == pid
                    )

                    if not qmask.any():
                        continue

                    # Exclude the query patient's own spectra

                    candidates = real_idx[
                        patients[real_idx] != pid
                    ]

                    # Patient-balanced candidate sampling

                    _, inverse, counts = np.unique(

                        patients[candidates],

                        return_inverse=True,

                        return_counts=True
                    )

                    weights = 1.0 / counts[inverse]

                    weights /= weights.sum()

                    ref_idx = rng.choice(

                        candidates,

                        size=n_reference,

                        replace=False,

                        p=weights
                    )

                    ref = X[ref_idx]

                    # Same reference set for paired real
                    # and synthetic query batches.

                    cos_real = (

                        X[real_queries[qmask]]

                        @ ref.T
                    )

                    cos_syn = (

                        X[synthetic_queries[qmask]]

                        @ ref.T
                    )

                    angle_real = np.degrees(

                        np.arccos(

                            np.clip(
                                cos_real, -1, 1
                            )
                        )
                    )

                    angle_syn = np.degrees(

                        np.arccos(

                            np.clip(
                                cos_syn, -1, 1
                            )
                        )
                    )

                    # Mean angle to three nearest real spectra

                    real_dist[qmask] += np.partition(

                        angle_real,

                        kth=2,

                        axis=1

                    )[:, :3].mean(axis=1) / repeats

                    syn_dist[qmask] += np.partition(

                        angle_syn,

                        kth=2,

                        axis=1

                    )[:, :3].mean(axis=1) / repeats

            for query_type, distances in [

                ("Real-to-Real", real_dist),

                ("Synthetic-to-Real", syn_dist)
            ]:

                for d in distances:

                    c8_angle_rows.append({

                        "Method": method,

                        "Disease": C8_NAMES[cls],

                        "Type": query_type,

                        "Spectral angle (degree)": d,

                        "N_reference": n_reference
                    })


    c8_angles = pd.DataFrame(
        c8_angle_rows
    )

    c8_angles.to_csv(

        C8_OUT / "05_Spectral_angle_distances.csv",

        index=False
    )

    display(

        c8_angles.groupby(

            ["Method", "Disease", "Type"]

        )["Spectral angle (degree)"]

        .agg(["mean", "median", "std"])

        .round(3)
    )


    # ============================================================
    # Biochemical correlation preservation
    # ============================================================

    ratio_cols = list(C8_RATIOS.keys())

    c8_corr_rows = []

    c8_corr_matrices = {}

    for (method, disease), sub in c8_features.groupby(

        ["Method", "Disease"]
    ):

        real_features = sub.loc[

            sub["Type"] == "Real",

            ratio_cols
        ]

        syn_features = sub.loc[

            sub["Type"] == "Synthetic",

            ratio_cols
        ]

        R_real = real_features.corr(

            method="spearman",

            min_periods=10
        )

        R_syn = syn_features.corr(

            method="spearman",

            min_periods=10
        )

        c8_corr_matrices[(method, disease, "Real")] = R_real

        c8_corr_matrices[(method, disease, "Synthetic")] = R_syn

        a = R_real.to_numpy()

        b = R_syn.to_numpy()

        upper = np.triu_indices_from(
            a,
            k=1
        )

        v1 = a[upper]

        v2 = b[upper]

        valid = (
            np.isfinite(v1)
            & np.isfinite(v2)
        )

        if valid.sum() < 3:
            continue

        mae = np.mean(

            np.abs(
                v1[valid] - v2[valid]
            )
        )

        rho = spearmanr(

            v1[valid],

            v2[valid]
        ).statistic

        c8_corr_rows.append({

            "Method": method,

            "Disease": disease,

            "Valid correlation pairs": valid.sum(),

            "Correlation matrix MAE": mae,

            "Correlation structure similarity": rho
        })


    c8_corr_summary = pd.DataFrame(
        c8_corr_rows
    )

    c8_corr_summary.to_csv(

        C8_OUT / "06_Biochemical_correlation_preservation.csv",

        index=False
    )

    display(c8_corr_summary.round(3))
    return locals()


def run_table_s5(OUTPUT_DIR):
    REFERENCE_SEED = 42
    AGGREGATION = "majority"

    import numpy as np
    import pandas as pd
    from pathlib import Path
    from scipy.stats import binomtest

    # ============================================================
    # Reviewer 2 — Paired patient-level statistical comparisons
    # Baseline vs Aug1 / Aug2 / Aug3 / Aug3+Aug1
    # No model retraining
    # ============================================================

    out = Path(OUTPUT_DIR)
    seed = REFERENCE_SEED
    agg = AGGREGATION

    fixed = globals().get("FIXED_TEST_POOLING_SEED", None)
    tag = "" if fixed is None else f"_fixedTest{fixed}"

    METHODS = ["Aug1", "Aug2", "Aug3", "Aug3+Aug1"]
    CLASSES = [1, 2, 5]

    N_BOOTSTRAP = 10000
    N_PERM = 50000

    rng = np.random.default_rng(42)

    def load_predictions(method):
        slug = method.replace("+", "_plus_").replace(" ", "_")
        path = out / f"patient_preds_{slug}_seed{seed}_{agg}{tag}.csv"

        df = pd.read_csv(path, dtype={"patient": str})
        df["true_group"] = df["true_group"].astype(int)
        df["pred_group"] = df["pred_group"].astype(int)

        assert not df["patient"].duplicated().any()
        return df[["patient", "true_group", "pred_group"]]

    def paired_ba_bootstrap(y, base, aug):
        # Class-stratified, paired patient-level bootstrap
        indices = [np.where(y == c)[0] for c in CLASSES]
        assert all(len(idx) > 0 for idx in indices)

        diff = (aug == y).astype(float) - (base == y).astype(float)

        observed = np.mean([diff[idx].mean() for idx in indices])

        samples = np.zeros(N_BOOTSTRAP)

        for idx in indices:
            selected = rng.choice(
                idx, size=(N_BOOTSTRAP, len(idx)), replace=True
            )
            samples += diff[selected].mean(axis=1) / len(CLASSES)

        ci = np.quantile(samples, [0.025, 0.975])
        return observed, ci[0], ci[1]

    def paired_ba_permutation(y, base, aug):
        # Swap baseline/augmentation outcomes within each patient
        indices = [np.where(y == c)[0] for c in CLASSES]
        diff = (aug == y).astype(float) - (base == y).astype(float)

        weights = np.zeros(len(y))
        for idx in indices:
            weights[idx] = diff[idx] / (len(CLASSES) * len(idx))

        observed = abs(weights.sum())

        signs = rng.choice(
            [-1, 1], size=(N_PERM, len(y))
        )
        null_values = np.abs(signs @ weights)

        p_value = (
            np.sum(null_values >= observed - 1e-12) + 1
        ) / (N_PERM + 1)

        return p_value

    def holm_adjust(p):
        p = np.asarray(p, dtype=float)
        order = np.argsort(p)
        adjusted = np.empty(len(p))

        ranked = np.maximum.accumulate(
            (len(p) - np.arange(len(p))) * p[order]
        )

        adjusted[order] = np.minimum(ranked, 1.0)
        return adjusted

    baseline = load_predictions("Baseline")
    records = []

    for method in METHODS:
        aug = load_predictions(method)

        paired = baseline.merge(
            aug, on="patient",
            suffixes=("_base", "_aug"),
            validate="one_to_one"
        )

        assert len(paired) == len(baseline) == len(aug)
        assert (
            paired.true_group_base == paired.true_group_aug
        ).all()

        y = paired.true_group_base.to_numpy()
        pb = paired.pred_group_base.to_numpy()
        pa = paired.pred_group_aug.to_numpy()

        base_correct = pb == y
        aug_correct = pa == y

        improved = int((~base_correct & aug_correct).sum())
        worsened = int((base_correct & ~aug_correct).sum())

        # Exact two-sided McNemar test
        discordant = improved + worsened
        p_mcnemar = (
            binomtest(improved, discordant, 0.5).pvalue
            if discordant > 0 else 1.0
        )

        delta, low, high = paired_ba_bootstrap(y, pb, pa)
        p_perm = paired_ba_permutation(y, pb, pa)

        records.append({
            "Method": method,
            "Improved": improved,
            "Worsened": worsened,
            "Delta_BA": delta,
            "CI95_low": low,
            "CI95_high": high,
            "McNemar_p": p_mcnemar,
            "Permutation_p": p_perm
        })

    results_paired = pd.DataFrame(records)

    results_paired["McNemar_Holm_p"] = holm_adjust(
        results_paired["McNemar_p"]
    )

    results_paired["Permutation_Holm_p"] = holm_adjust(
        results_paired["Permutation_p"]
    )

    print(results_paired.round(4).to_string(index=False))

    save_path = out / "patient_paired_statistical_tests.csv"
    results_paired.to_csv(save_path, index=False)

    print("Saved:", save_path)
    return locals()
