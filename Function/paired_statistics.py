from pathlib import Path
from contextlib import redirect_stdout
import os
import warnings
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import beta, binomtest
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, balanced_accuracy_score)
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# =============== EDIT THESE SETTINGS ===============
from Function.spectral_enhancement import preemsc
from Function.data_augmentation import augment_data_method1, augment_data_method2, augment_patient_mean_mixing
from Function.classification import ModelEvaluator as FixedEvaluator

N_BOOTSTRAP=10000
N_PERMUTATIONS=50000
RANDOM_STATE_STATISTICS=20261119









class ModelEvaluator(FixedEvaluator):
    def __init__(
        self,
        df,
        cv_type='logo',
        use_majority_voting=True,

        # =====================================================
        # New switches
        # =====================================================
        augmentation_mode=None,   # None / method1 / method2 / method3 / method1_method2
        use_emsc=False,           # True / False

        # old parameter, keep for compatibility
        preprocessing_mode=None,

        size=0.3,
        shift=0.0,
        group_colors=None,

        num_augmented_patients=1000,
        num_final_combinations_per_group=10,
        num_patients_per_group=3,
        weight_range=(0.1, 1.0),

        label_mapping=None,
        n_components=7,

        dirichlet_alpha=1.0,
        pooling_size=16,
        num_local_prototypes=16,
        include_real=True,

        classifier='lda',
        svm_C=3,
        svm_gamma='scale',
        knn_k=5,

        threshold_dict=None,
        threshold_priority=None,
        random_seed=42,
        test_random_seed=None
    ):
        self.random_seed = int(random_seed)
        self.test_random_seed = test_random_seed
        self.df = df
        self.cv_type = cv_type
        self.use_majority_voting = use_majority_voting

        self.augmentation_mode = augmentation_mode
        self.use_emsc = use_emsc
        self.preprocessing_mode = preprocessing_mode

        # =====================================================
        # Backward compatibility
        # =====================================================
        if self.augmentation_mode is None and preprocessing_mode is not None:

            if preprocessing_mode == "EMSC correction":
                self.use_emsc = True

            elif preprocessing_mode == "patient_mean_mix":
                self.augmentation_mode = "method3"

            else:
                self.augmentation_mode = preprocessing_mode

        self.size = size
        self.shift = shift
        self.group_colors = group_colors

        self.num_augmented_patients = num_augmented_patients
        self.num_final_combinations_per_group = num_final_combinations_per_group
        self.num_patients_per_group = num_patients_per_group
        self.weight_range = weight_range

        self.label_mapping = label_mapping
        self.n_components = n_components
        self.dirichlet_alpha = dirichlet_alpha
        self.include_real = include_real

        self.pooling_size = pooling_size
        self.num_local_prototypes = num_local_prototypes

        self.classifier = classifier
        self.svm_C = svm_C
        self.svm_gamma = svm_gamma
        self.knn_k = knn_k

        self.threshold_dict = threshold_dict or {
            2: 0.60,
            1: 0.35,
            5: 0.00
        }

        self.threshold_priority = threshold_priority or [2, 1, 5]


    def evaluate_model(self):

        import numpy as np
        import pandas as pd

        from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        from sklearn.metrics import accuracy_score

        labels_all = np.unique(self.df["group"])

        category_accuracies_spectrum = {label: [] for label in labels_all}
        category_accuracies_voting = {label: [] for label in labels_all}
        category_accuracies_probability = {label: [] for label in labels_all}
        category_accuracies_threshold = {label: [] for label in labels_all}
        category_accuracies_mean = {label: [] for label in labels_all}

        spectra_records = []
        voting_records = []
        probability_records = []
        threshold_records = []
        mean_records = []

        wrong_predictions_voting = []

        if self.cv_type == 'logo':
            cv = LeaveOneGroupOut()

        elif self.cv_type == '10fold':
            cv = GroupKFold(n_splits=10)

        else:
            raise ValueError("cv_type must be 'logo' or '10fold'.")

        for fold, (train_index, test_index) in enumerate(
            cv.split(
                self.df.iloc[:, 2:],
                self.df["group"],
                groups=self.df["patient"]
            )
        ):
            print(f"Fold {fold + 1}")

            X_train = self.df.iloc[train_index, 2:].copy()
            X_test = self.df.iloc[test_index, 2:].copy()

            y_train = self.df["group"].iloc[train_index].copy()
            y_test = self.df["group"].iloc[test_index].copy()

            train_patients = self.df["patient"].iloc[train_index].values
            test_patients = self.df["patient"].iloc[test_index].values

            # =====================================================
            # Step 1. Augmentation first
            # augmentation_mode:
            # None / method1 / method2 / method3 / method1_method2
            # =====================================================
            if self.augmentation_mode is None:

                y_train = y_train.reset_index(drop=True)

            elif self.augmentation_mode == "method1":

                X_train, y_train, X_test, train_patients = augment_data_method1(
                    X_train=X_train,
                    y_train=y_train,
                    train_index=train_index,
                    X_test=X_test,
                    df=self.df,
                    wavenumber=list(X_train.columns),

                    num_augmented_per_group=self.num_final_combinations_per_group,
                    num_patients_per_group=self.num_patients_per_group,
                    weight_range=self.weight_range,
                    num_samples=256,

                    random_seed=self.random_seed + fold,
                    include_real=self.include_real
                )

            elif self.augmentation_mode == "method2":

                X_train, y_train, X_test, train_patients = augment_data_method2(
                    X_train=X_train,
                    y_train=y_train,
                    train_index=train_index,
                    X_test=X_test,
                    df=self.df,

                    size=self.size,
                    shift=self.shift,
                    num_augmented_patients=self.num_augmented_patients,
                    random_seed=self.random_seed + fold,
                    n_components=self.n_components,
                    include_real=self.include_real
                )
                
                
            elif self.augmentation_mode == "method2_method1":

                # =====================================================
                # Step 1. Method2 first
                # PCA patient-mean manifold augmentation
                # =====================================================
                X_train, y_train, X_test, train_patients = augment_data_method2(
                    X_train=X_train,
                    y_train=y_train,
                    train_index=train_index,
                    X_test=X_test,
                    df=self.df,

                    size=self.size,
                    shift=self.shift,
                    num_augmented_patients=self.num_augmented_patients,

                    random_seed=self.random_seed + 100 + fold,
                    n_components=self.n_components,

                    include_real=True,
                    train_patients_override=train_patients
                )

                # convert back to DataFrame for method1
                X_train = pd.DataFrame(
                    np.asarray(X_train, dtype=np.float32)
                )

                X_test = pd.DataFrame(
                    np.asarray(X_test, dtype=np.float32)
                )

                # temporary df for new patient IDs after method2
                temp_df_m2 = pd.DataFrame({
                    "patient": train_patients,
                    "group": np.asarray(y_train)
                })

                # =====================================================
                # Step 2. Method1 after Method2
                # weighted patient-wise combination
                # =====================================================
                X_train, y_train, X_test, train_patients = augment_data_method1(
                    X_train=X_train,
                    y_train=pd.Series(y_train).reset_index(drop=True),
                    train_index=np.arange(len(train_patients)),
                    X_test=X_test,
                    df=temp_df_m2,
                    wavenumber=list(X_train.columns),

                    num_augmented_per_group=self.num_final_combinations_per_group,
                    num_patients_per_group=self.num_patients_per_group,
                    weight_range=self.weight_range,
                    num_samples=1,

                    random_seed=self.random_seed + fold,
                    include_real=self.include_real
                )

            elif self.augmentation_mode == "method3":

                (
                    X_train,
                    y_train,
                    X_test,
                    train_patients,
                    y_test,
                    test_patients
                ) = augment_patient_mean_mixing(
                    X_train=X_train,
                    y_train=y_train,
                    train_index=train_index,
                    X_test=X_test,
                    y_test=y_test,
                    test_patients=test_patients,
                    df=self.df,

                    num_augmented_per_group=self.num_augmented_patients,
                    num_patients_per_mix=self.num_patients_per_group,
                    dirichlet_alpha=self.dirichlet_alpha,

                    pooling_size=self.pooling_size,
                    num_local_prototypes=self.num_local_prototypes,

                    random_seed=self.random_seed + fold,
                    include_real=self.include_real,
                    test_random_seed=(None if self.test_random_seed is None else self.test_random_seed + fold)
                )

            else:
                raise ValueError(
                    "augmentation_mode must be None, 'method1', 'method2', "
                    "'method3', or 'method2_method1'."
                )

            # =====================================================
            # Step 2. Optional EMSC after augmentation
            # =====================================================
            if self.use_emsc:

                X_train_df = pd.DataFrame(
                    np.asarray(X_train, dtype=np.float32)
                )

                X_test_df = pd.DataFrame(
                    np.asarray(X_test, dtype=np.float32)
                )

                temp_df = pd.DataFrame({
                    "patient": train_patients,
                    "group": np.asarray(y_train)
                })

                X_train_emsc, X_test_emsc, _ = preemsc(
                    X_train=X_train_df,
                    y_train=pd.Series(y_train).reset_index(drop=True),
                    X_test=X_test_df,
                    df=temp_df,
                    train_index=np.arange(len(train_patients))
                )

                X_train = np.asarray(
                    X_train_emsc,
                    dtype=np.float32
                )

                X_test = np.asarray(
                    X_test_emsc,
                    dtype=np.float32
                )

            else:

                X_train = np.asarray(
                    X_train,
                    dtype=np.float32
                )

                X_test = np.asarray(
                    X_test,
                    dtype=np.float32
                )

            # =====================================================
            # StandardScaler -> PCA -> classifier
            # =====================================================
            y_train = pd.Series(y_train).reset_index(drop=True)
            y_test = pd.Series(y_test).reset_index(drop=True)

            scaler = StandardScaler()

            X_train_std = scaler.fit_transform(
                X_train
            )

            X_test_std = scaler.transform(
                X_test
            )

            n_comp = min(
                self.n_components,
                X_train_std.shape[0] - 1,
                X_train_std.shape[1]
            )

            pca_model = PCA(
                n_components=n_comp, random_state=self.random_seed + fold
            )

            X_train_pca = pca_model.fit_transform(
                X_train_std
            )

            X_test_pca = pca_model.transform(
                X_test_std
            )

            clf = self.build_classifier()

            clf.fit(
                X_train_pca,
                y_train
            )

            y_pred = clf.predict(
                X_test_pca
            )

            if hasattr(clf, "predict_proba"):
                y_prob = clf.predict_proba(
                    X_test_pca
                )
                classes = clf.classes_
            else:
                y_prob = None
                classes = np.unique(y_train)

            # =====================================================
            # 1. Single-spectrum / prototype classification
            # =====================================================
            spectra_fold_df = pd.DataFrame({
                "fold": fold + 1,
                "patient": test_patients,
                "true_group": np.array(y_test),
                "pred_group": y_pred
            })

            def format_prob_label(cls):
                import numpy as np

                if isinstance(cls, (int, np.integer)):
                    return str(int(cls))

                if isinstance(cls, (float, np.floating)):
                    if float(cls).is_integer():
                        return str(int(cls))
                    else:
                        return str(cls)

                return str(cls)

            if y_prob is not None:
                for i, cls in enumerate(classes):
                    cls_name = format_prob_label(cls)
                    spectra_fold_df[f"prob_{cls_name}"] = y_prob[:, i]

            spectra_records.append(spectra_fold_df)

            for label in np.unique(y_test):

                mask = np.array(y_test) == label

                acc = accuracy_score(
                    np.array(y_test)[mask],
                    y_pred[mask]
                )

                category_accuracies_spectrum[label].append(acc)

            # =====================================================
            # 2. Patient-voting classification
            # =====================================================
            voting_fold_df = self.compute_majority_voted_predictions(
                spectra_fold_df
            )

            voting_records.append(
                voting_fold_df
            )

            for label in np.unique(voting_fold_df["true_group"]):

                sub = voting_fold_df[
                    voting_fold_df["true_group"] == label
                ]

                acc = accuracy_score(
                    sub["true_group"],
                    sub["pred_group"]
                )

                category_accuracies_voting[label].append(acc)

            wrong_df = voting_fold_df[
                voting_fold_df["true_group"]
                != voting_fold_df["pred_group"]
            ]

            wrong_predictions_voting.extend(
                wrong_df["patient"].values
            )

            # =====================================================
            # 3. Patient-probability classification
            # =====================================================
            if y_prob is not None:
                probability_fold_df = self.compute_probability_averaged_predictions(
                    spectra_fold_df
                )
            else:
                probability_fold_df = voting_fold_df.copy()

            probability_records.append(
                probability_fold_df
            )

            for label in np.unique(probability_fold_df["true_group"]):

                sub = probability_fold_df[
                    probability_fold_df["true_group"] == label
                ]

                acc = accuracy_score(
                    sub["true_group"],
                    sub["pred_group"]
                )

                category_accuracies_probability[label].append(acc)

#             # =====================================================
#             # 3b. Threshold probability classification
#             # =====================================================
#             if y_prob is not None:

#                 threshold_fold_df = self.compute_threshold_probability_predictions(
#                     spectra_fold_df,
#                     thresholds=self.threshold_dict,
#                     priority_order=self.threshold_priority
#                 )

#             else:

#                 threshold_fold_df = voting_fold_df.copy()

#             threshold_records.append(
#                 threshold_fold_df
#             )

#             for label in np.unique(threshold_fold_df["true_group"]):

#                 sub = threshold_fold_df[
#                     threshold_fold_df["true_group"] == label
#                 ]

#                 acc = accuracy_score(
#                     sub["true_group"],
#                     sub["pred_group"]
#                 )

#                 category_accuracies_threshold[label].append(acc)

#             # =====================================================
#             # 4. Patient-mean classification
#             # =====================================================
#             mean_y_true, mean_y_pred, mean_patients = self.run_mean_spectrum_evaluation(
#                 X_train=X_train,
#                 y_train=y_train,
#                 train_patients=train_patients,
#                 X_test=X_test,
#                 y_test=y_test,
#                 test_patients=test_patients
#             )

#             mean_fold_df = pd.DataFrame({
#                 "fold": fold + 1,
#                 "patient": mean_patients,
#                 "true_group": mean_y_true,
#                 "pred_group": mean_y_pred
#             })

#             mean_records.append(
#                 mean_fold_df
#             )

#             for label in np.unique(mean_y_true):

#                 mask = np.array(mean_y_true) == label

#                 acc = accuracy_score(
#                     np.array(mean_y_true)[mask],
#                     np.array(mean_y_pred)[mask]
#                 )

#                 category_accuracies_mean[label].append(acc)

        # =====================================================
        # Save result dataframes
        # =====================================================
        self.result_spectra_df = pd.concat(
            spectra_records,
            ignore_index=True
        )

        self.result_patient_df = pd.concat(
            voting_records,
            ignore_index=True
        )

        self.result_probability_df = pd.concat(
            probability_records,
            ignore_index=True
        )

#         self.result_threshold_df = pd.concat(
#             threshold_records,
#             ignore_index=True
#         )

#         self.result_mean_df = pd.concat(
#             mean_records,
#             ignore_index=True
#         )

        accuracy_data_spectrum = self.create_accuracy_df(
            category_accuracies_spectrum
        )

        accuracy_data_voting = self.create_accuracy_df(
            category_accuracies_voting
        )

        accuracy_data_probability = self.create_accuracy_df(
            category_accuracies_probability
        )

#         accuracy_data_threshold = self.create_accuracy_df(
#             category_accuracies_threshold
#         )

#         accuracy_data_mean = self.create_accuracy_df(
#             category_accuracies_mean
#         )

        method_name = self.augmentation_mode or "None"

        if self.use_emsc:
            method_name = method_name + " + EMSC"

        accuracy_data_spectrum["Evaluation"] = "Single-spectrum classification"
        accuracy_data_voting["Evaluation"] = "Patient-voting classification"
        accuracy_data_probability["Evaluation"] = "Patient-probability classification"
#         accuracy_data_threshold["Evaluation"] = "Patient-threshold probability classification"
#         accuracy_data_mean["Evaluation"] = "Patient-mean classification"

        accuracy_data_spectrum["Preprocessing"] = method_name
        accuracy_data_voting["Preprocessing"] = method_name
        accuracy_data_probability["Preprocessing"] = method_name
#         accuracy_data_threshold["Preprocessing"] = method_name
#         accuracy_data_mean["Preprocessing"] = method_name

        accuracy_data_spectrum["Classifier"] = self.classifier
        accuracy_data_voting["Classifier"] = self.classifier
        accuracy_data_probability["Classifier"] = self.classifier
#         accuracy_data_threshold["Classifier"] = self.classifier
#         accuracy_data_mean["Classifier"] = self.classifier

        print("Incorrect predictions at patient-voting level:")
        print(wrong_predictions_voting)

        return (
            accuracy_data_spectrum,
            accuracy_data_voting,
            accuracy_data_probability,
#             accuracy_data_threshold,
#             accuracy_data_mean
        )







def stratified_patient_bootstrap(y, labels, n_boot=10000, seed=20261119):
    rng = np.random.default_rng(seed)
    # Each bootstrap sample retains the original number of distinct-label patient slots.
    # Resampling is among PATIENTS, not among the 256 spectra per patient.
    pools = [np.flatnonzero(y==lab) for lab in labels]
    idx = np.concatenate([rng.choice(pool, size=(n_boot,len(pool)),replace=True)
                          for pool in pools], axis=1)
    return idx


def bootstrap_metric_distributions(y, p, labels, indices):
    yt = y[indices]
    yp = p[indices]
    n_boot, n_people = yt.shape
    correct = (yt==yp)
    tps=[]; recs=[]; precs=[]; f1s=[]
    for lab in labels:
        truth = (yt==lab)
        pred = (yp==lab)
        tp = np.sum(truth & pred,axis=1).astype(float)
        actual = np.sum(truth,axis=1).astype(float)
        predicted = np.sum(pred,axis=1).astype(float)
        recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual>0)
        precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted>0)
        f1 = np.divide(2*tp,actual+predicted,out=np.zeros_like(tp),where=(actual+predicted)>0)
        tps.append(tp); recs.append(recall); precs.append(precision); f1s.append(f1)
    return {
        'balanced_accuracy': np.mean(recs,axis=0),
        'macro_recall': np.mean(recs,axis=0),
        'macro_precision': np.mean(precs,axis=0),
        'macro_f1': np.mean(f1s,axis=0),
        'accuracy': np.mean(correct,axis=1),
        **{f'sensitivity_{lab}': recs[k] for k,lab in enumerate(labels)},
    }


def exact_binomial_ci(k, n, alpha=.05):
    # Clopper-Pearson: preferable for very small per-class n, especially 0/n or n/n.
    lo = 0 if k==0 else beta.ppf(alpha/2,k,n-k+1)
    hi = 1 if k==n else beta.ppf(1-alpha/2,k+1,n-k)
    return float(lo),float(hi)


def paired_ba_permutation(y, base_pred, other_pred, labels, n_perm=50000, seed=1234):
    # The stratified BA difference is a sum of per-patient paired contributions.
    # Under prediction exchangeability, swapping within each patient flips the sign.
    k=len(labels)
    class_n={lab: int(np.sum(y==lab)) for lab in labels}
    weight=np.asarray([1/(k*class_n[lab]) for lab in y])
    delta_correct = (other_pred==y).astype(float)-(base_pred==y).astype(float)
    effect = delta_correct*weight
    observed=float(effect.sum())
    rng=np.random.default_rng(seed)
    # Low-memory: batch 2,000 random sign flips at a time.
    count=0
    n_done=0
    while n_done<n_perm:
        n=min(2000,n_perm-n_done)
        signs=rng.choice(np.array([-1.,1.]),size=(n,len(y)))
        null=(signs*effect).sum(axis=1)
        count+=int(np.sum(np.abs(null)>=abs(observed)-1e-12))
        n_done+=n
    return observed, (count+1)/(n_perm+1)


def holm_correct(pvals):
    p=np.asarray(pvals, dtype=float)
    if len(p)==0:return p
    order=np.argsort(p)
    adjusted=np.empty_like(p)
    prev=0
    for rank,i in enumerate(order):
        val=min(1.,(len(p)-rank)*p[i])
        prev=max(prev,val)
        adjusted[i]=prev
    return adjusted
