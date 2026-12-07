from pathlib import Path
from collections import defaultdict
import json
import hashlib

import numpy as np
import pandas as pd

from scipy.special import betainc, betaincinv
from sklearn.model_selection import LeaveOneGroupOut


def run_original_aug2_anchored_sensitivity(
    original_aug2,
    data_path,
    output_dir,
    formal_folds,
    seed=42,
    pooling_grid=(1, 4, 8, 16, 32, 64, 256),
    dose_grid=(0, 2, 4, 8, 16, 32, 64),
    alpha_grid=(0.1, 0.3, 0.6, 1.0, 2.0, 5.0),
):
    """
    Exact Original Aug2-anchored parameter sensitivity.

    Three principal experimental factors:
      1. Pooling scale
      2. Synthetic dose
      3. Dirichlet concentration

    Two pooling tracks:
      native          : P_train=P_test=P_gen=P
      generation_only : P_train=P_test=16, P_gen=P

    Strict original reference:
      P=16, K=16, n_pseudo/class=16,
      alpha=0.6, M=2, source L2,
      seed=42+fold.

    Reuses original Aug2 function and verified controlled
    implementation. No historical files are overwritten.
    """

    from Function.sensitivity_prototypes import (
        augment_patient_mean_mixing_controlled as controlled_aug2
    )

    from Function.ablation_reference import (
        _read_data,
        LABELS,
    )

    from Function.ablation_classifier import (
        _fit_predict_original_cv,
    )

    P0 = 16
    K0 = 16
    N0 = 16
    ALPHA0 = 0.6

    pooling_grid = tuple(pooling_grid)
    dose_grid = tuple(dose_grid)
    alpha_grid = tuple(alpha_grid)

    assert P0 in pooling_grid
    assert N0 in dose_grid
    assert ALPHA0 in alpha_grid

    if any(P < 1 or 256 % P for P in pooling_grid):
        raise ValueError("Every P must divide 256")

    if any(n < 0 for n in dose_grid):
        raise ValueError("Dose must be nonnegative")

    if any(a <= 0 for a in alpha_grid):
        raise ValueError("Dirichlet alpha must be positive")

    if not callable(original_aug2):
        raise ValueError("Pass the original augment_patient_mean_mixing")

    # ----------------------------------------------------
    # 1. Original data and independent output directory
    # ----------------------------------------------------

    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)

    out = Path(output_dir)
    checkpoints = out / "Checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_pickle(data_path)

    X, y, patients, feature_cols = _read_data(data_path)

    if len(np.unique(patients)) != 31:
        raise ValueError("Expected 31 real patients")

    manifest = {
        "seed": int(seed),
        "data_path": str(data_path),
        "data_sha256": hashlib.sha256(
            data_path.read_bytes()
        ).hexdigest(),
        "pooling_grid": pooling_grid,
        "dose_grid": dose_grid,
        "alpha_grid": alpha_grid,
        "original_P": P0,
        "original_K": K0,
        "original_N": N0,
        "original_alpha": ALPHA0,
        "original_M": 2,
        "model": "StandardScaler-PCA8-LDA",
        "version": "exact_aug2_anchored_v1",
    }

    manifest_path = out / "manifest.json"

    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old != json.loads(json.dumps(manifest)):
            raise ValueError(
                "Output directory has different settings. "
                "Use a new directory."
            )
    else:
        manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

    folds = list(
        LeaveOneGroupOut().split(X, y, groups=patients)
    )

    # ----------------------------------------------------
    # 2. Original source-plan reconstruction
    #
    # Replays the ORIGINAL random prototype generation,
    # source-patient selection and row indices.
    #
    # Exact equality against original synthetic spectra
    # is REQUIRED before alpha sensitivity is accepted.
    # ----------------------------------------------------

    def replay_original_source_plan(
        Xtr, ytr, ptr, random_seed
    ):

        rng = np.random.default_rng(random_seed)

        n_features = Xtr.shape[1]

        temp = pd.DataFrame(
            np.asarray(Xtr, dtype=np.float32)
        )

        spectral_cols = list(range(n_features))

        temp["group"] = np.asarray(ytr)
        temp["patient"] = np.asarray(ptr)

        grouped = defaultdict(list)
        real_rows = []

        for (group, patient), sub in temp.groupby(
            ["group", "patient"]
        ):

            block = sub[spectral_cols].to_numpy(
                dtype=np.float32
            )

            prototypes = []

            for _ in range(K0):
                idx = rng.choice(
                    len(block),
                    size=P0,
                    replace=len(block) < P0,
                )

                prototypes.append(
                    block[idx].mean(axis=0)
                )

            prototypes = np.vstack(prototypes)

            grouped[int(group)].append(
                (patient, prototypes)
            )

            real_rows.extend(prototypes)

        real_matrix = np.asarray(
            real_rows, dtype=np.float32
        )

        plan = []
        synthetic_ref = []
        synthetic_labels = []

        for group in sorted(grouped):

            patient_data = grouped[group]

            ids = np.array([
                x[0] for x in patient_data
            ])

            prototype_lookup = {
                p: vectors
                for p, vectors in patient_data
            }

            for block_id in range(N0):

                selected_patients = rng.choice(
                    ids,
                    size=2,
                    replace=False,
                )

                weights = rng.dirichlet(
                    np.ones(2) * ALPHA0
                )

                for k in range(K0):

                    sources = []

                    for patient in selected_patients:

                        vectors = prototype_lookup[patient]

                        row_index = rng.integers(
                            len(vectors)
                        )

                        v = vectors[row_index].copy()
                        v = v / np.linalg.norm(v)

                        sources.append(v)

                    sources = np.vstack(sources)

                    mixed = np.sum(
                        sources * weights[:, None],
                        axis=0,
                    ).astype(np.float32)

                    plan.append({
                        "group": int(group),
                        "sources": sources,
                        "weights": weights.copy(),
                        "block_id": block_id,
                        "prototype_id": k,
                    })

                    synthetic_ref.append(mixed)
                    synthetic_labels.append(int(group))

        return (
            real_matrix,
            np.vstack(synthetic_ref),
            np.array(synthetic_labels, dtype=int),
            plan,
        )

    # ----------------------------------------------------
    # 3. Dirichlet weights with fixed source selection
    #
    # For a 2-patient Dirichlet(alpha,alpha),
    # w1 follows Beta(alpha,alpha).
    #
    # Transform the original alpha=0.6 weights through
    # their quantiles so that patient pairs and source
    # prototype indices NEVER change across alpha.
    # ----------------------------------------------------

    def synthesize_from_plan(plan, alpha):

        synthetic = []
        labels = []

        for item in plan:

            original_weights = item["weights"]
            sources = item["sources"]

            if np.isclose(alpha, ALPHA0):
                weights = original_weights

            else:
                u = betainc(
                    ALPHA0, ALPHA0,
                    float(original_weights[0])
                )

                u = np.clip(
                    u, 1e-12, 1 - 1e-12
                )

                w1 = betaincinv(
                    alpha, alpha, u
                )

                weights = np.array(
                    [w1, 1.0 - w1]
                )

            mixed = np.sum(
                sources * weights[:, None],
                axis=0,
            ).astype(np.float32)

            synthetic.append(mixed)
            labels.append(item["group"])

        return (
            np.vstack(synthetic),
            np.array(labels, dtype=int),
        )

    # ----------------------------------------------------
    # 4. LOPO and exact identity audits
    # ----------------------------------------------------

    records = []
    identity_rows = []

    def evaluate(
        experiment, value, fold,
        patient, true_group,
        A, ya, B,
        seed_for_model,
    ):

        key = (
            f"{experiment}_{value}_"
            f"seed{seed}_fold{fold:03d}"
        )

        filename = checkpoints / f"{key}.json"

        if filename.exists():
            record = json.loads(
                filename.read_text()
            )
            records.append(record)
            return record

        pred, probs = _fit_predict_original_cv(
            np.asarray(A, dtype=np.float32),
            np.asarray(ya, dtype=int),
            np.asarray(B, dtype=np.float32),
            8,
            seed_for_model,
            fold,
        )

        record = {
            "experiment": experiment,
            "value": float(value),
            "seed": int(seed),
            "fold": int(fold),
            "patient": str(patient),
            "true_group": int(true_group),
            "pred_group": int(pred),
            "prob_1": float(probs[0]),
            "prob_2": float(probs[1]),
            "prob_5": float(probs[2]),
            "n_real": int(30 * K0)
                if experiment != "native_pooling"
                else int(len(np.unique(patients)) - 1) * K0,
            "n_train": int(len(A)),
            "n_test": int(len(B)),
        }

        tmp = filename.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(record),
            encoding="utf-8",
        )
        tmp.replace(filename)

        records.append(record)
        return record

    def assert_six_equal(original, controlled, fold):

        if len(original) != 6 or len(controlled) != 6:
            raise AssertionError(
                f"Fold {fold}: expected six outputs"
            )

        for i, (a, b) in enumerate(
            zip(original, controlled)
        ):
            a = np.asarray(a)
            b = np.asarray(b)

            if (
                a.shape != b.shape
                or not np.array_equal(a, b)
            ):
                raise AssertionError(
                    f"Fold {fold}: original Aug2 and "
                    f"controlled Aug2 differ at output {i}"
                )

    for fold, (itr, ite) in enumerate(folds):
        if fold not in formal_folds:
            continue

        held_out = str(patients[ite[0]])
        true_label = int(y[ite[0]])

        common = {
            "X_train": X[itr],
            "y_train": y[itr],
            "train_index": itr,
            "X_test": X[ite],
            "y_test": y[ite],
            "test_patients": raw_df["patient"].iloc[ite],
            "df": raw_df,
            "num_augmented_per_group": N0,
            "num_patients_per_mix": 2,
            "dirichlet_alpha": ALPHA0,
            "pooling_size": P0,
            "num_local_prototypes": K0,
            "random_seed": seed + fold,
            "include_real": True,
        }

        # Exact original Aug2.
        original = original_aug2(**common)

        # Verified minimally modified function.
        verified = controlled_aug2(**common)

        assert_six_equal(original, verified, fold)

        real_count = 30 * K0

        original_train = np.asarray(
            original[0], dtype=np.float32
        )

        original_labels = np.asarray(
            original[1], dtype=int
        )

        original_test = np.asarray(
            original[2], dtype=np.float32
        )

        # Original real pooled prototypes.
        real_A = original_train[:real_count]
        real_y = original_labels[:real_count]

        fixed_test = (
            original[2],
            original[4],
            original[5],
        )

        # Replay provenance for alpha-controlled comparison.
        (
            replay_real,
            replay_synthetic,
            replay_labels,
            source_plan,
        ) = replay_original_source_plan(
            X[itr],
            y[itr],
            raw_df["patient"].iloc[itr].to_numpy(),
            seed + fold,
        )

        if not np.array_equal(replay_real, real_A):
            raise AssertionError(
                f"Fold {fold}: original real prototype "
                "replay differs"
            )

        if not np.array_equal(
            replay_synthetic,
            original_train[real_count:],
        ):
            raise AssertionError(
                f"Fold {fold}: original synthetic "
                "source replay differs"
            )

        if not np.array_equal(
            replay_labels,
            original_labels[real_count:],
        ):
            raise AssertionError(
                f"Fold {fold}: synthetic label mismatch"
            )

        identity_rows.append({
            "fold": fold,
            "patient": held_out,
            "six_outputs_equal": True,
            "real_replay_equal": True,
            "synthetic_replay_equal": True,
        })

        # Save one exact original anchor prediction.
        anchor = evaluate(
            "original_aug2", 1.0,
            fold, held_out, true_label,
            original_train,
            original_labels,
            original_test,
            seed,
        )

        # --------------------------------------------
        # A. Native pooling:
        # P_train=P_test=P_gen=P, K=16
        # --------------------------------------------

        for P in pooling_grid:

            if P == P0:
                A = original_train
                ya = original_labels
                B = original_test
            else:
                params = {
                    **common,
                    "pooling_size": P,
                }

                out_native = controlled_aug2(
                    **params
                )

                A = out_native[0]
                ya = out_native[1]
                B = out_native[2]

            evaluate(
                "native_pooling", P,
                fold, held_out, true_label,
                A, ya, B, seed,
            )

        # --------------------------------------------
        # B. Generation-only pooling:
        # Keep original real train and test.
        # Only change synthetic source pooling.
        # --------------------------------------------

        for P in pooling_grid:

            if P == P0:
                A = original_train
                ya = original_labels

            else:
                params = {
                    **common,
                    "pooling_size": P,
                    "include_real": False,
                }

                out_gen = controlled_aug2(
                    **params,
                    fixed_test=fixed_test,
                )

                A = np.vstack([
                    real_A,
                    out_gen[0],
                ])

                ya = np.concatenate([
                    real_y,
                    np.asarray(out_gen[1], dtype=int),
                ])

            evaluate(
                "generation_only", P,
                fold, held_out, true_label,
                A, ya, original_test, seed,
            )

        # --------------------------------------------
        # C. Augmentation dose:
        # N_pseudo/class = 0..64
        # Test and real pooled train FIXED.
        # --------------------------------------------

        for N in dose_grid:

            if N == N0:
                A = original_train
                ya = original_labels

            elif N == 0:
                A = real_A
                ya = real_y

            else:
                params = {
                    **common,
                    "num_augmented_per_group": N,
                    "include_real": False,
                }

                out_dose = controlled_aug2(
                    **params,
                    fixed_test=fixed_test,
                )

                A = np.vstack([
                    real_A,
                    out_dose[0],
                ])

                ya = np.concatenate([
                    real_y,
                    np.asarray(out_dose[1], dtype=int),
                ])

            expected_train = (
                30 * K0
                + len(LABELS) * N * K0
            )

            if len(A) != expected_train:
                raise AssertionError(
                    f"Dose N={N}: unexpected train count"
                )

            evaluate(
                "dose", N,
                fold, held_out, true_label,
                A, ya, original_test, seed,
            )

        # --------------------------------------------
        # D. Dirichlet alpha:
        # Fixed original sources and prototypes.
        # Only mixing weights change.
        # --------------------------------------------

        for alpha in alpha_grid:

            if np.isclose(alpha, ALPHA0):
                A = original_train
                ya = original_labels

            else:
                syn, syn_y = synthesize_from_plan(
                    source_plan, alpha
                )

                A = np.vstack([
                    real_A, syn
                ])

                ya = np.concatenate([
                    real_y, syn_y
                ])

            evaluate(
                "dirichlet_alpha", alpha,
                fold, held_out, true_label,
                A, ya, original_test, seed,
            )

        print(
            f"Fold {fold+1:02d}/31 completed",
            flush=True,
        )

    # ----------------------------------------------------
    # 5. Patient-level metrics
    # ----------------------------------------------------

    return records, identity_rows
