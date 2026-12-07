"""
Age/sex-stratified sensitivity analysis with publication-ready figures.
Based on user's original script (LOPO -> training-only StandardScaler/PCA -> LDA).

Run beside data.xlsx and spectra1.pkl:
    python Demographic_stratified_publication_v2.py

To redraw figures without retraining after a successful run:
    set RUN_MODE = 'plots_only'

No synthetic research values are substituted for missing input data.
"""

# %% 1 | Configuration and imports
from __future__ import annotations

from pathlib import Path
from Function.data_loading import PROJECT, sub
import json
import re
import warnings

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

METADATA_FILE = PROJECT/"data.xlsx"
SPECTRA_FILE = sub("data")/"preprocessed_from_pixel.pkl"
OUTPUT_DIR = sub("demographic/S26")
RUN_MODE = 'train'     # 'train' or 'plots_only' (uses this script's saved OOF CSVs)
N_PCA = 8
N_BOOTSTRAP = 10000
RANDOM_SEED = 42
SHOW_FIGURES = False
SAVE_DPI = 600

GROUP_ORDER = [1, 2, 5]
GROUP_MAP = {1: 'Lymphoma', 2: 'Leukemia', 5: 'RMS'}
SEX_MAP = {0: 'Female', 1: 'Male'}
CLASS_COLORS = {1: '#527C9F', 2: '#DC9565', 5: '#5B987F'}
AGG_COLORS = {'patient': '#3D7093', 'probability': '#CE8058'}

# Matplotlib only; avoid seaborn style resets and overly heavy bold fonts.
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'axes.linewidth': 0.85, 'xtick.major.width': 0.75, 'ytick.major.width': 0.75,
    'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': SAVE_DPI, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = OUTPUT_DIR / 'publication_figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


def safe_key(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')


def save_figure(fig, filename):
    for ext in ('pdf', 'png'):
        fig.savefig(FIG_DIR / f'{filename}.{ext}', dpi=SAVE_DPI,
                    bbox_inches='tight', facecolor='white')
    if SHOW_FIGURES and matplotlib.get_backend().lower() not in ('agg', 'pdf', 'svg'):
        plt.show()
    else:
        plt.close(fig)


def minimal_axis(ax, grid_axis=None):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if grid_axis is not None:
        ax.grid(axis=grid_axis, color='#E4E9ED', linewidth=0.8)
        ax.set_axisbelow(True)


# %% 2 | Data and cohort definitions

def load_metadata(path=METADATA_FILE):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Metadata not found: {path}')
    m = pd.read_excel(path, sheet_name='Sheet1')
    required = {'Index', 'age', 'gender', 'label of cancer subtypes4'}
    absent = sorted(required - set(m.columns))
    if absent:
        raise ValueError(f'Missing metadata columns: {absent}')
    m = m.dropna(subset=['Index']).rename(columns={
        'Index': 'patient_number', 'gender': 'sex_code',
        'label of cancer subtypes4': 'group',
    }).copy()
    for col in ('patient_number', 'sex_code', 'group'):
        m[col] = pd.to_numeric(m[col], errors='raise').astype(int)
    m['age'] = pd.to_numeric(m['age'], errors='raise')
    m['patient'] = 'Patient#' + m['patient_number'].astype(str)
    m['sex'] = m['sex_code'].map(SEX_MAP)
    m['diagnosis'] = m['group'].map(GROUP_MAP)
    if m['patient'].duplicated().any():
        raise ValueError('Duplicated patient IDs in data.xlsx')
    if m[['age', 'sex', 'diagnosis']].isna().any().any():
        raise ValueError('Missing/unknown age, sex code, or diagnosis')
    if set(m['group']) != set(GROUP_ORDER):
        raise ValueError(f'Expected diagnosis codes {GROUP_ORDER}; found {sorted(m.group.unique())}')
    if (m['age'] < 0).any():
        raise ValueError('Negative ages in metadata')
    return m.sort_values('patient_number').reset_index(drop=True)


def load_spectra(path=SPECTRA_FILE):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Spectra not found: {path}')
    s = pd.read_pickle(path).copy()
    if not {'patient', 'group'}.issubset(s.columns):
        raise ValueError('spectra1.pkl must include patient and group columns')
    s['patient'] = s['patient'].astype(str)
    s['group'] = pd.to_numeric(s['group'], errors='raise').astype(int)
    # Wavenumber-column names are numbers (or numeric strings). Ignore other metadata.
    spectral_cols = []
    extras = []
    for col in s.columns:
        if col in ('patient', 'group'):
            continue
        try:
            wn = float(col)
            if np.isfinite(wn):
                spectral_cols.append(col)
            else:
                extras.append(col)
        except (TypeError, ValueError):
            extras.append(col)
    if len(spectral_cols) < 10:
        raise ValueError('Found fewer than 10 numeric wavenumber columns; inspect spectra1.pkl column names')
    if extras:
        print(f'Info: excluding {len(extras)} non-spectral column(s): {extras[:12]}')
    X = s[spectral_cols].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError('Non-finite spectral measurements found')
    s = pd.concat([s[['patient', 'group']].reset_index(drop=True),
                   X.reset_index(drop=True)], axis=1)
    if not s.groupby('patient')['group'].nunique().eq(1).all():
        raise ValueError('Patient has multiple ground-truth diagnoses in spectra')
    print(f'Spectral shape: {len(s):,} spectra / {s.patient.nunique()} patients / {len(spectral_cols)} wavenumbers')
    return s, spectral_cols


def check_metadata_alignment(metadata, spectra):
    a = set(metadata['patient'])
    b = set(spectra['patient'])
    if a != b:
        raise ValueError(f'Patient mismatch; only metadata: {sorted(a-b)[:6]}; only spectra: {sorted(b-a)[:6]}')
    true_map = spectra[['patient', 'group']].drop_duplicates().set_index('patient')['group']
    labelled = metadata.set_index('patient')['group']
    if not true_map.sort_index().equals(labelled.sort_index()):
        raise ValueError('Diagnosis labels differ between metadata and spectra')


def define_cohorts(metadata):
    age_ranges = metadata.groupby('group')['age'].agg(['min', 'max']).reindex(GROUP_ORDER)
    common_min = float(age_ranges['min'].max())
    common_max = float(age_ranges['max'].min())
    all_p = set(metadata['patient'])
    men = set(metadata.loc[metadata.sex_code.eq(1), 'patient'])
    if common_min > common_max:
        warnings.warn('No common age overlap across the 3 diagnoses; age-restricted cohorts will be empty')
        common = set()
    else:
        common = set(metadata.loc[metadata.age.between(common_min, common_max), 'patient'])
    ages = f'{common_min:g}–{common_max:g} y' if common_min <= common_max else 'no overlap'
    return {
        'Full cohort': all_p,
        'Male only': men,
        'Common age': common,
        'Male + common age': men & common,
    }, ages


def cohort_count_table(metadata, cohorts):
    records = []
    for cohort, ids in cohorts.items():
        m = metadata.loc[metadata.patient.isin(ids)]
        counts = m.group.value_counts().reindex(GROUP_ORDER, fill_value=0)
        records.append({'cohort': cohort, 'n_patients': len(m), 'n_female': int((m.sex_code==0).sum()),
                        'n_male': int((m.sex_code==1).sum()),
                        **{f'n_{GROUP_MAP[g]}': int(counts[g]) for g in GROUP_ORDER},
                        'eligible': bool(counts.min() >= 2)})
    return pd.DataFrame(records)


# %% 3 | Original LOPO PCA-LDA model; only randomness and validation made explicit

def aggregate_patient_predictions(spectrum_result):
    majority_rows, proba_rows = [], []
    prob_cols = [f'prob_{g}' for g in GROUP_ORDER]
    for patient, d in spectrum_result.groupby('patient', sort=True):
        if d.true_group.nunique() != 1:
            raise ValueError(f'Multiple true groups for {patient}')
        true_label = int(d.true_group.iloc[0])
        common = {'fold': int(d.fold.iloc[0]), 'patient': patient, 'true_group': true_label,
                  'n_spectra': len(d)}
        # Keep exactly the original majority-vote tie behavior.
        majority_rows.append({**common, 'pred_group': int(d.pred_group.value_counts().idxmax())})
        probs = d[prob_cols].mean(axis=0)
        best = int(probs.idxmax().replace('prob_', ''))
        proba_rows.append({**common, 'pred_group': best,
                           **{col: float(probs[col]) for col in prob_cols}})
    return {'spectrum': spectrum_result,
            'patient': pd.DataFrame(majority_rows),
            'probability': pd.DataFrame(proba_rows)}


def run_spectral_lopo(cohort_spectra, spectral_cols, cohort):
    cohort_spectra = cohort_spectra.reset_index(drop=True)
    patients = cohort_spectra.groupby('group')['patient'].nunique().reindex(GROUP_ORDER, fill_value=0)
    if patients.min() < 2:
        print(f'Skip {cohort}: insufficient patients in a diagnosis category: {patients.to_dict()}')
        return None
    logo = LeaveOneGroupOut()
    spectrum_rows = []
    Xall = cohort_spectra[spectral_cols].to_numpy(dtype=np.float32)
    yall = cohort_spectra['group'].to_numpy(dtype=int)
    pall = cohort_spectra['patient'].to_numpy(dtype=str)
    for fold, (tr, te) in enumerate(logo.split(Xall, yall, groups=pall), start=1):
        if set(pall[tr]).intersection(pall[te]):
            raise AssertionError('Patient leakage in LOPO split')
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xall[tr])
        Xte = scaler.transform(Xall[te])
        n_components = min(N_PCA, Xtr.shape[0] - 1, Xtr.shape[1])
        # Same sklearn PCA(..., svd_solver='auto') as original, now reproducible.
        pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
        Xtr = pca.fit_transform(Xtr)
        Xte = pca.transform(Xte)
        model = LDA(solver='lsqr', shrinkage='auto')
        model.fit(Xtr, yall[tr])
        pred = model.predict(Xte)
        prob = model.predict_proba(Xte)
        d = pd.DataFrame({'fold': fold, 'patient': pall[te],
                          'true_group': yall[te], 'pred_group': pred})
        for col_idx, lab in enumerate(model.classes_):
            d[f'prob_{int(lab)}'] = prob[:, col_idx]
        spectrum_rows.append(d)
    return aggregate_patient_predictions(pd.concat(spectrum_rows, ignore_index=True))


def oof_path(cohort, level):
    return OUTPUT_DIR / f'{safe_key(cohort)}_{level}_oof.csv'


def save_oof(cohort, result):
    for lev, df in result.items():
        df.to_csv(oof_path(cohort, lev), index=False)


def load_oof(cohort, expected_metadata):
    result = {}
    expected = set(expected_metadata.patient)
    labels = expected_metadata.set_index('patient').group
    for lev in ('spectrum', 'patient', 'probability'):
        path = oof_path(cohort, lev)
        if not path.exists():
            raise FileNotFoundError(f'Missing saved predictions in plots_only mode: {path}')
        d = pd.read_csv(path, dtype={'patient': str})
        for col in ('true_group', 'pred_group'):
            d[col] = pd.to_numeric(d[col], errors='raise').astype(int)
        if set(d.patient) != expected:
            raise ValueError(f'Stale OOF file (patient mismatch): {path}')
        if d.groupby('patient').true_group.nunique().ne(1).any():
            raise ValueError(f'Stale OOF file (multiple labels per patient): {path}')
        found = d[['patient','true_group']].drop_duplicates().set_index('patient').true_group
        if not found.sort_index().equals(labels.sort_index()):
            raise ValueError(f'Stale OOF file (labels mismatch): {path}')
        if lev != 'spectrum' and d.patient.duplicated().any():
            raise ValueError(f'Duplicate patient-level OOF predictions: {path}')
        result[lev] = d
    return result


# %% 4 | Patient-stratified bootstrap and exact class-sensitivity intervals

def cm_metrics(cm):
    cm = np.asarray(cm, dtype=float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    actual = cm.sum(axis=-1)
    predicted = cm.sum(axis=-2)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual>0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted>0)
    f1 = np.divide(2*precision*recall, precision+recall,
                   out=np.zeros_like(tp), where=(precision+recall)>0)
    total = cm.sum(axis=(-1,-2))
    return {
        'balanced_accuracy': recall.mean(axis=-1),
        'accuracy': np.divide(tp.sum(axis=-1), total, out=np.zeros_like(total), where=total>0),
        'macro_precision': precision.mean(axis=-1),
        'macro_recall': recall.mean(axis=-1),
        'macro_f1': f1.mean(axis=-1),
    }


def patient_stratified_bootstrap(d, seed=RANDOM_SEED):
    if d.patient.duplicated().any():
        raise ValueError('Patient-level bootstrap must have exactly one row per patient')
    if not set(GROUP_ORDER).issubset(set(d.true_group)):
        raise ValueError('All 3 diagnoses must occur in the patient-level CI input')
    true = d.true_group.to_numpy(dtype=int)
    pred = d.pred_group.to_numpy(dtype=int)
    enc = {lab: i for i, lab in enumerate(GROUP_ORDER)}
    true = np.asarray([enc[x] for x in true])
    pred = np.asarray([enc[x] for x in pred])
    pools = [np.flatnonzero(true == i) for i in range(3)]
    rng = np.random.default_rng(seed)
    names = ('balanced_accuracy','accuracy','macro_precision','macro_recall','macro_f1')
    samples = {name: [] for name in names}
    batch_size = 1000
    for left in range(0, N_BOOTSTRAP, batch_size):
        b = min(batch_size, N_BOOTSTRAP-left)
        chosen = np.concatenate([rng.choice(pool, (b,len(pool)), replace=True)
                                 for pool in pools], axis=1)
        yt, yp = true[chosen], pred[chosen]
        cm = np.zeros((b,3,3), dtype=int)
        np.add.at(cm, (np.arange(b)[:,None], yt, yp), 1)
        stats = cm_metrics(cm)
        for name in names:
            samples[name].append(stats[name])
    return {name: tuple(np.quantile(np.concatenate(vals),[.025,.975]))
            for name,vals in samples.items()}


def exact_binomial_ci(k, n, alpha=0.05):
    if n <= 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else float(beta.ppf(alpha/2, k, n-k+1))
    hi = 1.0 if k == n else float(beta.ppf(1-alpha/2, k+1, n-k))
    return lo, hi


def make_analysis_tables(cohorts, results, counts):
    rows = []
    class_rows = []
    for cohort in cohorts:
        if cohort not in results:
            continue
        for level in ('patient', 'probability'):
            d = results[cohort][level]
            cm = confusion_matrix(d.true_group, d.pred_group, labels=GROUP_ORDER)
            est = cm_metrics(cm)
            ci = patient_stratified_bootstrap(d, seed=RANDOM_SEED)
            for metric, val in est.items():
                rows.append({'cohort':cohort, 'aggregation':level, 'metric':metric,
                             'estimate':float(val), 'ci95_low':ci[metric][0],
                             'ci95_high':ci[metric][1], 'n_patients':len(d),
                             'ci_method':'patient-level class-stratified bootstrap'})
            for i, lab in enumerate(GROUP_ORDER):
                n = int(cm[i].sum()); k = int(cm[i,i]); lo,hi = exact_binomial_ci(k,n)
                class_rows.append({'cohort':cohort, 'aggregation':level,
                                   'group':lab, 'diagnosis':GROUP_MAP[lab],
                                   'correct':k,'n_patients':n,'sensitivity':k/n,
                                   'ci95_low':lo, 'ci95_high':hi,
                                   'ci_method':'Clopper-Pearson exact binomial'})
        # Spectrum-level outcome is descriptive only, never count spectra as independent patients.
        d = results[cohort]['spectrum']
        cm = confusion_matrix(d.true_group,d.pred_group,labels=GROUP_ORDER)
        rows.append({'cohort':cohort, 'aggregation':'spectrum_descriptive',
                     'metric':'balanced_accuracy','estimate':float(cm_metrics(cm)['balanced_accuracy']),
                     'ci95_low':np.nan, 'ci95_high':np.nan,
                     'n_patients':d.patient.nunique(),
                     'ci_method':'not computed (dependent spectra)'})
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


# %% 5 | Publication figures

def plot_demographics(metadata):
    fig, (ax1,ax2) = plt.subplots(1,2,figsize=(11.2,4.35),gridspec_kw={'width_ratios':[.88,1.12]})
    xs=np.arange(3)
    n_f=np.asarray([((metadata.group==g)&(metadata.sex=='Female')).sum() for g in GROUP_ORDER]);
    n_m=np.asarray([((metadata.group==g)&(metadata.sex=='Male')).sum() for g in GROUP_ORDER]);
    ax1.bar(xs, n_f, .59, label='Female', color='#E4AC82', edgecolor='white')
    ax1.bar(xs, n_m, .59, bottom=n_f, label='Male', color='#507C9F', edgecolor='white')
    for i,(f,m) in enumerate(zip(n_f,n_m)):
        if f: ax1.text(i,f/2,str(f),ha='center',va='center',fontsize=10, color='#2A2A2A')
        if m: ax1.text(i,f+m/2,str(m),ha='center',va='center',fontsize=10, color='white')
        ax1.text(i,f+m+.3,f'n={f+m}',ha='center',va='bottom',fontsize=9)
    ax1.set_xticks(xs,[GROUP_MAP[g] for g in GROUP_ORDER]); ax1.set_ylim(0,max((n_f+n_m).max()+2,4));
    ax1.set_ylabel('Number of patients'); ax1.set_title('A  Sex composition',loc='left',fontweight='semibold')
    ax1.legend(frameon=False,ncol=2,loc='upper right'); minimal_axis(ax1,grid_axis='y')

    rng=np.random.default_rng(RANDOM_SEED)
    for i,g in enumerate(GROUP_ORDER):
        d=metadata.loc[metadata.group==g]
        for sex, marker,color in [('Female','D','#D78E64'),('Male','o','#507C9F')]:
            age=d.loc[d.sex==sex,'age'].to_numpy()
            jitter=rng.uniform(-.13,.13,size=len(age))
            ax2.scatter(i+jitter,age,c=color,s=42,marker=marker,alpha=.85,
                        lw=.65,edgecolors='white',label=sex if i==0 else None,zorder=3)
        ages=d.age.to_numpy()
        if len(ages):
            ax2.plot([i-.24,i+.24],[np.median(ages)]*2, c='#262E35',lw=2.1,zorder=4)
    ax2.set_xticks(xs,[GROUP_MAP[g] for g in GROUP_ORDER]); ax2.set_ylabel('Age (years)');
    ax2.set_xlim(-.5,2.5); ax2.set_title('B  Individual ages (line: median)',loc='left',fontweight='semibold')
    minimal_axis(ax2,grid_axis='y')
    fig.tight_layout(w_pad=2.2); save_figure(fig,'Fig01_demographic_imbalance')


def plot_cohort_counts(counts, age_label):
    arr=counts[[f'n_{GROUP_MAP[g]}' for g in GROUP_ORDER]].to_numpy(dtype=int)
    fig,ax=plt.subplots(figsize=(8.6,3.6))
    im=ax.imshow(arr,cmap='Blues',vmin=0,vmax=max(arr.max(),1),aspect='auto')
    ax.set_yticks(np.arange(len(counts)),[f"{r.cohort}  (N={r.n_patients})" for r in counts.itertuples()]);
    ax.set_xticks(range(3),[GROUP_MAP[g] for g in GROUP_ORDER]); ax.xaxis.set_ticks_position('top')
    for i in range(arr.shape[0]):
        for j in range(3):
            ax.text(j,i,f'{arr[i,j]}',ha='center',va='center',fontsize=12,
                    color='white' if arr[i,j]>.55*arr.max() else '#263746',fontweight='semibold')
        if not bool(counts.iloc[i].eligible):
            ax.text(2.55,i,'Not estimated',color='#A04435',va='center',fontsize=8.5)
    ax.set_xlim(-.5,3.8); ax.set_ylim(len(counts)-.5,-.5)
    ax.set_title(f'Subgroup composition | Shared age range: {age_label}',loc='left',pad=32,fontweight='semibold')
    for edge in ('top','bottom','left','right'): ax.spines[edge].set_visible(False)
    ax.tick_params(length=0); fig.tight_layout(); save_figure(fig,'Fig02_subgroup_sample_sizes')


def plot_ba_forest(metric_df, counts, age_label):
    names=list(counts.loc[counts.eligible,'cohort'])
    d=metric_df.loc[(metric_df.metric=='balanced_accuracy')&metric_df.aggregation.isin(['patient','probability'])]
    fig,ax=plt.subplots(figsize=(9.2,max(4.25,1.03*len(names)+1.3)))
    ys=np.arange(len(names))[::-1]
    for level,offset,label in [('patient',.13,'Majority vote'),('probability',-.13,'Mean probability')]:
        sub=d[d.aggregation==level].set_index('cohort').reindex(names)
        if sub.estimate.isna().any(): raise ValueError(f'Missing BA {level} in metrics table')
        values=sub.estimate.to_numpy(float)
        lo=sub.ci95_low.to_numpy(float);hi=sub.ci95_high.to_numpy(float)
        ax.errorbar(values,ys+offset,xerr=np.vstack([values-lo,hi-values]),fmt='o',
                    ms=6.5,capsize=3.5,lw=1.6,elinewidth=1.4,color=AGG_COLORS[level],
                    label=label,zorder=3)
    ax.axvline(1/3,color='#A3ABB1',ls='--',lw=1.15)
    nmap=counts.set_index('cohort').n_patients
    ax.set_yticks(ys,[f'{name}  (n={int(nmap[name])})' for name in names]);
    ax.set_xlim(0,1.04);ax.set_ylim(-.65,max(ys)+.65);ax.set_xlabel('Patient-level balanced accuracy (95% CI)')
    ax.set_title('A  Age/sex-restricted LOPO sensitivity analysis',loc='left',fontweight='semibold')
    ax.legend(loc='lower right',frameon=False);minimal_axis(ax,grid_axis='x')
    fig.text(.13,.035,f'Shared age range: {age_label}. CIs: class-stratified patient bootstrap (B={N_BOOTSTRAP:,}).',
             fontsize=8.5,color='#5D6972')
    fig.tight_layout(rect=(0,.07,1,1));save_figure(fig,'Fig03_patient_BA_forest')


def plot_class_sensitivity(class_df, counts):
    names=list(counts.loc[counts.eligible,'cohort']);n=len(names)
    d=class_df[class_df.aggregation=='patient']
    fig,axes=plt.subplots(1,3,figsize=(13.5,max(4, n*.84+1.45)),sharey=True)
    ys=np.arange(n)[::-1]
    for ax, lab in zip(axes, GROUP_ORDER):
        sub=d[d.group==lab].set_index('cohort').reindex(names)
        if sub.sensitivity.isna().any(): raise ValueError(f'Missing sensitivities for {lab}')
        est=sub.sensitivity.to_numpy(float); lo=sub.ci95_low.to_numpy(float);hi=sub.ci95_high.to_numpy(float)
        ax.errorbar(est,ys,xerr=np.vstack([est-lo,hi-est]),fmt='o',color=CLASS_COLORS[lab],
                    capsize=3.5,elinewidth=1.5,lw=1.5,ms=6.5)
        ax.set_title(GROUP_MAP[lab],fontweight='semibold',pad=12)
        ax.set_xlim(-.02,1.28);ax.set_xticks([0,.25,.5,.75,1]);ax.set_xlabel('Sensitivity (95% exact CI)')
        ax.set_yticks(ys,names);ax.tick_params(axis='y',labelleft=True,length=0)
        for j,row in enumerate(sub.itertuples()):
            ax.text(1.035,ys[j],f'{int(row.correct)}/{int(row.n_patients)}',
                    va='center',ha='left',fontsize=8.5,color='#39454D')
        minimal_axis(ax,grid_axis='x')
    fig.suptitle('B  Class-specific sensitivity | patient majority vote',y=1.01,fontsize=12, fontweight='semibold')
    fig.tight_layout(w_pad=1.5);save_figure(fig,'Fig04_class_sensitivity_exactCI')


def plot_confusion_matrices(results, counts):
    names=list(counts.loc[counts.eligible,'cohort']); n=len(names)
    ncols=2; nrows=int(np.ceil(n/ncols))
    fig,axes=plt.subplots(nrows,ncols,figsize=(10.6,4.6*nrows),squeeze=False)
    im=None
    for pos, name in enumerate(names):
        ax=axes.flat[pos];d=results[name]['patient']
        cm=confusion_matrix(d.true_group,d.pred_group,labels=GROUP_ORDER)
        sums=cm.sum(axis=1,keepdims=True)
        normalized=np.divide(cm,sums,out=np.zeros_like(cm,dtype=float),where=sums>0)
        im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        for i in range(3):
            for j in range(3):
                pct=normalized[i,j]
                ax.text(j,i,f'{cm[i,j]}\n({pct:.0%})',ha='center',va='center',
                        color='white' if pct>.58 else '#263746',fontsize=10.5)
        ba=balanced_accuracy_score(d.true_group,d.pred_group)
        ax.set_xticks(range(3),[GROUP_MAP[g] for g in GROUP_ORDER],rotation=20)
        ax.set_yticks(range(3),[GROUP_MAP[g] for g in GROUP_ORDER]);
        ax.set_title(f'{chr(65+pos)}  {name}   |   n={len(d)}, BA={ba:.2f}',loc='left',fontsize=11,pad=10)
        ax.set_xlabel('Predicted diagnosis');ax.set_ylabel('True diagnosis')
        for edge in ('top','bottom','left','right'): ax.spines[edge].set_visible(False)
        ax.tick_params(length=0)
    for ax in axes.flat[n:]: ax.axis('off')
    if im is not None:
        cb=fig.colorbar(im, ax=axes.ravel().tolist(),fraction=.016,pad=.012)
        cb.set_label('Within-diagnosis proportion')
    fig.suptitle('C  Patient-level confusion matrices (count and row %)',fontsize=12,fontweight='semibold',y=.995)
    fig.subplots_adjust(left=.08,right=.90,top=.91,bottom=.08,wspace=.32,hspace=.47)
    save_figure(fig,'Fig05_patient_confusions_counts_percent')


def plot_correctness_map(metadata, counts, results):
    names=list(counts.cohort)
    # Stable pseudonymous row labels; original patient IDs are not shown in the figure.
    m=metadata.sort_values(['group','age','patient_number']).reset_index(drop=True)
    keys=list(m.patient)
    mat=np.full((len(m),len(names)),np.nan)
    for j,cohort in enumerate(names):
        if cohort not in results: continue
        d=results[cohort]['patient'].set_index('patient')
        for i,p in enumerate(keys):
            if p in d.index:
                mat[i,j]=float(int(d.at[p,'true_group']==d.at[p,'pred_group']))
    coded=np.where(np.isnan(mat),0,np.where(mat==0,1,2))
    cmap=ListedColormap(['#E7EBEE','#D27E76','#65A48A'])
    norm=BoundaryNorm([-.5,.5,1.5,2.5],3)
    fig,ax=plt.subplots(figsize=(8.3,max(6.9,.225*len(m)+2.0)))
    ax.imshow(coded,aspect='auto',cmap=cmap,norm=norm,interpolation='nearest')
    ax.set_xticks(range(len(names)),[x.replace(' + ',' +\n') for x in names],rotation=0)
    ax.xaxis.set_ticks_position('top');ax.tick_params(axis='x',length=0,pad=10)
    ax.set_yticks(range(len(m)),[f'P{i+1:02d}' for i in range(len(m))]);
    ax.tick_params(axis='y',length=0,labelsize=8)
    for i in range(len(m)+1):ax.axhline(i-.5,color='white',lw=.9)
    for j in range(len(names)+1):ax.axvline(j-.5,color='white',lw=.9)
    for k in (1,2):
        boundary=int(np.sum(m.group.isin(GROUP_ORDER[:k])))
        ax.axhline(boundary-.5,lw=1.8,color='#374653')
    groups=m.group.to_numpy()
    for lab in GROUP_ORDER:
        loc=np.where(groups==lab)[0]
        if len(loc):
            ax.text(-.76,float(loc.mean()),GROUP_MAP[lab],ha='right',va='center',fontsize=9.3,
                    rotation=90 if len(loc)>8 else 0,color=CLASS_COLORS[lab],fontweight='semibold')
    for edge in ('top','bottom','left','right'):ax.spines[edge].set_visible(False)
    ax.set_xlim(-.55,len(names)-.45)
    ax.set_title('D  Individual-patient LOPO prediction consistency',loc='left',pad=28,fontweight='semibold')
    ax.legend(handles=[Patch(facecolor='#65A48A',label='Correct'),Patch(facecolor='#D27E76',label='Incorrect'),
                       Patch(facecolor='#E7EBEE',label='Not in subgroup / not estimated')],
              loc='lower center',bbox_to_anchor=(.5,-.09),ncol=3,frameon=False,fontsize=8)
    fig.tight_layout(rect=(.11,.05,1,1));save_figure(fig,'Fig06_patient_correctness_map')
    # A source-to-pseudonym mapping is intentionally not exported.


def plot_metric_overview(metric_df, counts):
    names=list(counts.loc[counts.eligible,'cohort'])
    metrics=[('balanced_accuracy','Balanced accuracy'),('accuracy','Accuracy'),('macro_f1','Macro F1')]
    fig,axes=plt.subplots(1,3,figsize=(13.4,max(3.9,len(names)*.82+1.4)),sharey=True)
    y=np.arange(len(names))[::-1]
    for ax,(metric,label) in zip(axes,metrics):
        sub=metric_df[(metric_df.metric==metric)&(metric_df.aggregation=='patient')].set_index('cohort').reindex(names)
        val=sub.estimate.to_numpy(float);lo=sub.ci95_low.to_numpy(float);hi=sub.ci95_high.to_numpy(float)
        ax.errorbar(val,y,xerr=np.vstack([val-lo,hi-val]),fmt='o',ms=6,capsize=3.5,
                    color='#447A94',elinewidth=1.5)
        ax.set_xlim(-.01,1.05);ax.set_xticks([0,.25,.5,.75,1]);
        ax.set_xlabel(f'{label} (95% CI)');ax.set_yticks(y,names);ax.tick_params(axis='y',labelleft=True,length=0)
        if metric=='balanced_accuracy':ax.axvline(1/3,ls='--',color='#A3ABB1',lw=1)
        minimal_axis(ax,'x')
    fig.suptitle('E  Patient-level metrics | majority vote',fontweight='semibold',y=1.01)
    fig.tight_layout(w_pad=1.2);save_figure(fig,'Fig07_patient_metrics_95CI')


# %% 6 | Orchestration and exports

def main():
    metadata = load_metadata()
    cohorts, age_label = define_cohorts(metadata)
    counts = cohort_count_table(metadata,cohorts)
    print('\nCohort composition:\n',counts.to_string(index=False))
    print(f'Common age range: {age_label}')
    if metadata.shape[0]!=31:
        warnings.warn(f'Found {len(metadata)} subjects, rather than the expected 31; verify data.xlsx')

    if RUN_MODE not in ('train','plots_only'):
        raise ValueError('RUN_MODE must be train or plots_only')
    if RUN_MODE=='train':
        spectra, spectral_cols = load_spectra()
        check_metadata_alignment(metadata,spectra)
    else:
        with (OUTPUT_DIR / "analysis_notes.json").open(encoding="utf-8") as handle:
            saved_protocol = json.load(handle)
        if saved_protocol.get("n_pca") != N_PCA:
            raise ValueError("Stored predictions use a different or unspecified PCA rank. Run training before plotting.")
        spectra = spectral_cols = None

    results={}
    for row in counts.itertuples():
        cohort=row.cohort
        if not row.eligible:
            print(f'SKIPPED: {cohort} (one or more diagnoses have fewer than 2 independent patients)')
            continue
        print(f'{"Fitting" if RUN_MODE=="train" else "Loading"}: {cohort}; {row.n_patients} patients')
        if RUN_MODE=='train':
            ds=spectra[spectra.patient.isin(cohorts[cohort])]
            output=run_spectral_lopo(ds,spectral_cols,cohort)
            if output is None:continue
            save_oof(cohort,output)
        else:
            output=load_oof(cohort,metadata.loc[metadata.patient.isin(cohorts[cohort])])
        results[cohort]=output
    if not results:
        raise ValueError('No eligible subgroups. See cohort_counts table for diagnosis-specific N.')

    metric_df,class_df=make_analysis_tables(cohorts,results,counts)
    counts.to_csv(OUTPUT_DIR/'stratified_cohort_counts.csv',index=False)
    metric_df.to_csv(OUTPUT_DIR/'stratified_performance_summary.csv',index=False)
    class_df.to_csv(OUTPUT_DIR/'class_specific_sensitivity_exact95.csv',index=False)
    with open(OUTPUT_DIR/'analysis_notes.json','w',encoding='utf-8') as handle:
        json.dump({'source':'Original age- and sex-stratified sensitivity script',
                   'model':f'LOPO / training-only StandardScaler / PCA({N_PCA}, auto, seed {RANDOM_SEED}) / LDA(lsqr, shrinkage auto)',
                   'n_pca':N_PCA,
                   'cohorts':list(cohorts),'common_age_range':age_label,
                   'bootstrap':f'{N_BOOTSTRAP:,} class-stratified bootstrap draws of independent patients',
                   'class_sensitivity_ci':'Clopper-Pearson two-sided exact 95%',
                   'scope':'Subgroup-retrained LOPO; cannot remove demographic confounding; not a paired causal comparison',
                   'run_mode':RUN_MODE},handle,indent=2)

    plot_demographics(metadata)
    plot_cohort_counts(counts,age_label)
    plot_ba_forest(metric_df,counts,age_label)
    plot_class_sensitivity(class_df,counts)
    plot_confusion_matrices(results,counts)
    plot_correctness_map(metadata,counts,results)
    plot_metric_overview(metric_df,counts)
    print('\nSaved patient-level metrics: ',(OUTPUT_DIR/'stratified_performance_summary.csv').resolve())
    print('Saved seven publication figures (PDF + 600-dpi PNG) to:',FIG_DIR.resolve())
    print('\nInterpretation: restricted cohorts contain fewer patients and are retrained independently.')
    print('Their BA differences cannot by themselves establish removal of sex/age confounding.')
    return counts,metric_df,class_df,results


if __name__=='__main__':
    main()
