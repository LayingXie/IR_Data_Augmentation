# Authorized inputs

The analysis uses restricted pediatric clinical spectra and metadata. Contact the corresponding author for reasonable noncommercial access. Use only trusted copies of the study pickle files.

The default input location is this directory. Set `CSBJ_DATA_DIR` to use another location. The expected names follow the original study export.

```text
Data/
  spectra_raw1.pkl
  spectra1.pkl
  data.xlsx
  data/
    raw_data/
      immune_meta_data.xlsx
      <31 original pixel CSV exports>
    preprocessed_data/
      <31 matching pixel preprocessing references>
```

The raw CSV files hold an ordered wavenumber column followed by 4,096 pixel spectra in the original scan export order. The pooled pickle tables contain the class code, patient key and one column per wavenumber. The previously pooled spectra are used to verify cohort order, wavenumber grids and numerical agreement. Model fitting uses matrices generated from the original pixel exports during the current notebook run. The demographic workbook supplies age and sex for the private supplementary analyses. Per-patient outputs stay with the private run.
