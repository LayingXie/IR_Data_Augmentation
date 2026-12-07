"""Export fresh aggregate tables and manuscript figures without patient-level rows."""
from pathlib import Path
from shutil import copy2

import pandas as pd

# Release the study plots with class aggregates and unlabeled distributions.
# Patient-coded PCA views, held-out individual spectra and OOF probability
# geometry remain in the private run.
PUBLIC_FIGURES = {
    "Figure_03", "Figure_04", "Figure_05", "Figure_06", "Figure_Nested_Pooling_Comparison",
    "Figure_S1", "Figure_S3", "Figure_S4", "Figure_S6", "Figure_S7", "Figure_S8",
    "Figure_S9", "Figure_S10", "Figure_S11", "Figure_S12", "Figure_S13", "Figure_S14",
    "Figure_S15", "Figure_S16", "Figure_S17", "Figure_S18", "Figure_S19", "Figure_S20",
    "Figure_S21", "Figure_S23", "Figure_S24", "Figure_S25", "Figure_S26", "Figure_S27",
}
PUBLIC_TABLES = {
    "tables/fixed_seed42_metrics.csv": "Figure_05_fixed_metrics.csv",
    "tables/repeated_fixed_metrics.csv": "Figure_06_repeated_metrics.csv",
    "tables/nested_v2_metrics_by_seed.csv": "Figure_06_nested_metrics.csv",
    "validation/emsc/metrics.csv": "Figure_S16_standard_emsc.csv",
    "tables/Table_S5_Paired_Comparisons.csv": "Table_S5_paired_comparisons.csv",
    "tables/Table_S2_spectral_bands.csv": "Table_S2_spectral_bands.csv",
    "tables/Table_S3_nested_search_space.csv": "Table_S3_nested_search_space.csv",
    "tables/Table_S4_augmentation_configurations.csv": "Table_S4_augmentation_configurations.csv",
    "tables/Table_S6_mechanistic_ablation.csv": "Table_S6_mechanistic_ablation.csv",
    "statistics/ablation_a_by_seed.csv": "Figure_S23_ablation_metrics_by_seed.csv",
    "statistics/ablation_native_dose_by_seed.csv": "Figure_S23_quantity_metrics.csv",
    "statistics/sensitivity/Metrics.csv": "Figure_S23_sensitivity_metrics.csv",
    "statistics/global_separability.csv": "Figure_04_global_separability.csv",
    "figures/SI/Figure_S26/source_data/Panel_A.csv": "Figure_S26_stratified_performance.csv",
    "demographic/S27/fig6_demographic_control_summary.csv": "Figure_S27_restricted_cohort_metrics.csv",
    "demographic/S25/classification_performance_all_levels.csv": "Figure_S25_feature_comparison.csv",
    "tables/Table_S7_demographic_only.csv": "Table_S7_demographic_only.csv",
}
RESTRICTED_COLUMNS = {
    "patient", "patient_id", "patient_key", "source_patients", "held_out",
    "train_patients", "n_test", "true_group", "pred_group", "age", "sex", "gender",
}


def export_aggregates(run, repository):
    """Copy approved figure types and cohort-level tables from the provided run."""
    run, repository = Path(run), Path(repository)
    figures, tables = repository / "Pictures", repository / "Results"
    figures.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    exported = []
    for result, name in PUBLIC_TABLES.items():
        original = run / result
        if not original.is_file():
            continue
        table = pd.read_csv(original)
        restricted = set(table.columns.str.lower()).intersection(RESTRICTED_COLUMNS)
        if restricted or any(col.startswith("prob_") for col in table):
            raise ValueError(f"Unexpected patient-level columns in {result}")
        if name == "Figure_05_fixed_metrics.csv":
            table = table[table.protocol.isin(("fixed_seed42","generated_only_seed42"))]
        table.to_csv(tables / name, index=False)
        exported.append(f"Results/{name}")
    for name in sorted(PUBLIC_FIGURES):
        family = "SI" if name.startswith("Figure_S") or "Comparison" in name else "MS"
        source = run / "figures" / family / name
        if not (source / "manifest.json").is_file():
            continue
        for suffix in ("pdf", "png", "svg"):
            filename = f"{name}.{suffix}"
            copy2(source / filename, figures / filename)
            exported.append(f"Pictures/{filename}")
    return exported
