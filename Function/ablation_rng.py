import json
from dataclasses import dataclass
import numpy as np
import pandas as pd
LABELS = (1,2,5)

@dataclass(frozen=True)
class Config:
    data_path: str = 'spectra1.pkl'
    outdir: str = 'reviewer3_issue4_aug123_combined_10seed'
    aug2_results_dir: str = 'reviewer3_issue4_aug2_10seeds'
    seeds: tuple = tuple(range(42,52))
    n_pc: int = 8
    aug1_n_pseudo: int = 16
    aug1_n_mix: int = 2
    aug1_weights: tuple = (0.3,0.7)
    aug3_n_synth: int = 3000
    aug3_scale: float = 0.6
    aug3_components: int = 8
    n_bootstrap: int = 4000
    n_permutations: int = 20000
    diversity_max_real: int = 96
    diversity_max_synthetic: int = 96
    resume: bool = True
    verbose: bool = False
    strict_aug1_replay: bool = True


def _aug1_rng_replay(Xtr,ytr,ptr,A_aug,feat,cfg,seed,fold):
    """Replay original augment_data_method1: exact selected patients and weights.

    Builds unaligned patient mixes and conventional class-level spectral mixes
    from SAME original Uniform weights, with MATCHED generated spectra/class.
    Confirms its replay against the actual ORIGINAL Aug1 generated spectra.
    """
    rng=np.random.default_rng(int(seed+fold))
    independent_rng=np.random.default_rng(int(seed+fold+991171))
    counts=cfg.aug1_n_pseudo*256
    original_synthetic=np.asarray(A_aug[len(Xtr):],np.float32)
    expected=[];unaligned=[];spectral=[];weight_rows=[]
    for c in sorted(LABELS):
        class_idx=np.flatnonzero(ytr==c)
        patients = pd.unique(ptr[class_idx])  # original groupby patient.unique()
        pat_arrays=[]
        for p in patients:
            xx=Xtr[(ytr==c)&(ptr==p)]
            if xx.shape[0]!=256:raise ValueError('Aug1 requires exactly 256 spectra per patient.')
            pat_arrays.append(xx)
        cube=np.asarray(pat_arrays,np.float32)
        whole=Xtr[class_idx]
        for j in range(cfg.aug1_n_pseudo):
            which=rng.choice(len(patients),size=cfg.aug1_n_mix,replace=False)
            weights=rng.uniform(*cfg.aug1_weights,size=cfg.aug1_n_mix)
            weights=weights/weights.sum()
            replay=np.tensordot(weights,cube[which],axes=(0,0)).astype(np.float32)
            expected.append(replay)
            shuffled=[]
            for ix in which:
                shuffle=independent_rng.permutation(256)
                shuffled.append(cube[ix,shuffle])
            unaligned.append(np.tensordot(weights,np.asarray(shuffled),axes=(0,0)).astype(np.float32))
            sampled=independent_rng.choice(len(whole),size=(256,cfg.aug1_n_mix),replace=True)
            spectral.append(np.sum(whole[sampled]*weights[None,:,None],axis=1).astype(np.float32))
            weight_rows.append({'seed':seed,'fold':fold,'class':int(c),
                'pseudo_patient':j,'selected_patients':json.dumps(patients[which].tolist()),
                'weights':json.dumps(weights.tolist()),
                'n_eff_patient':float(1/np.sum(weights**2))})
    expected=np.concatenate(expected,axis=0)
    unaligned=np.concatenate(unaligned,axis=0)
    spectral=np.concatenate(spectral,axis=0)
    if expected.shape!=original_synthetic.shape or not np.allclose(expected,original_synthetic,atol=2e-5,rtol=2e-5):
        dmax=np.nan if expected.shape!=original_synthetic.shape else float(np.max(np.abs(expected-original_synthetic)))
        raise AssertionError(f'Aug1 original RNG replay mismatch! max_diff={dmax}; refusing mechanism inference.')
    # class labels follow same order as original groupby(sort=True)
    yl=np.repeat(sorted(LABELS),counts).astype(int)
    return unaligned,spectral,yl,weight_rows
