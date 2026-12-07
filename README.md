# Patient-aware augmentation for micro-FTIR classification

This repository reconstructs the computational analysis for *Addressing patient-to-patient spectral variability in micro-FTIR-based cancer classification through data augmentation*. It evaluates Fourier denoising, study-specific extended multiplicative signal correction (EMSC), spectral pooling and three patient-aware augmentation strategies for leukemia, lymphoma and rhabdomyosarcoma classification from white blood cell micro-FTIR spectra.

The study uses 31 patients and one 64 × 64 exported pixel grid per patient. Baseline correction, Savitzky–Golay smoothing, vector normalization and spatial 4 × 4 averaging yield 256 spectra per patient. The study evaluates PCA–LDA in patient-level leave-one-patient-out folds. Descriptive spectral analyses and held-out classification use their respective augmentation settings.

## Run the notebook

Use Python 3.11.7 with the package versions in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open `data_augmentation_script.ipynb` from the repository root and select **Restart Kernel and Run All Cells**. Put the authorized assets in `Data/`, or set `CSBJ_DATA_DIR` before starting Jupyter. See [Data/README.md](Data/README.md) for the dataset layout. The notebook uses three fit workers by default. Set `CSBJ_WORKERS` to select another positive worker count. The full nested run fits 310 outer seed-fold combinations and uses up to six workers by default. Set `CSBJ_NESTED_WORKERS` to adjust nested fits separately.

`Function/` contains scientific methods and figure code. Each new notebook session writes detailed outputs to a private run directory under `.private_runs/`. The attached public outputs in `Results/` and `Pictures/` contain aggregate results and selected figure exports. The numbered figure export folders in the private run also include source tables and rendering details.

| Notebook section | Manuscript correspondence |
| --- | --- |
| 02–04 | Figures S1–S6. Raw spectral variability, preprocessing, FFT and study-specific EMSC |
| 05–07 | Figures 3–4 and S7–S11. Spatial pooling, augmentation, PCA and descriptive separability |
| 08 | Figure 5 and Figures S13–S16, S18–S20. Fixed seed-42 classification |
| 09–10 | Figure 6 and Tables S3–S4. Ten-seed fixed and nested LOPO-CV, including matched pooling |
| 11 | Figure S23 and Table S6. Mechanistic ablation, pool and concentration sensitivity, and generation quantity |
| 12–14 | Figures S12, S17, S21–S22 and S24, plus Table S5. Plausibility, geometry, patient uncertainty and paired inference |
| 15 | Figures S25–S27 and Table S7. Demographic checks and restricted subsets |

Figures 1, 2 and S28 are conceptual illustrations. Table S1 is the source cohort description and contains restricted clinical records. Table S2 documents tentative spectral band assignments and evaluation intervals.

Our EMSC uses the complete unlabeled spectrum set of one held-out patient for that patient's correction. Standard EMSC in Figure S16 uses only the training-derived global reference and cubic baseline, with the interference term set to `None`. The fixed replay uses a documented fold-level NumPy initialization for the original PCA constructor because its preceding notebook RNG state was unspecified.

For citation, use the manuscript title and the bibliographic details of the version you consulted. Data access follows the manuscript's reasonable noncommercial request process through the corresponding author.

## Figure styling

The figures in `Pictures/` were rerendered from the verified experimental outputs using the author notebooks and the V4 manuscript and supplement artwork as visual references. Figure panels and notebook previews use the same plotting code. Color scales, diagnostic labels and figure legends follow the corresponding author figure. The renderers use the available local fonts and draw each figure directly from its computed data.

## Verification notes

The declared seven-PC analysis in Figure S26 yields a full-cohort majority-vote BA of 0.433. The archived full-cohort calls giving BA 0.506 agree with all 31 calls from the separate eight-PC baseline. The notebook follows the seven-PC specification in the supplementary methods. The separate verification report also lists historical Figure S27 differences for two full-cohort augmentation arms.
