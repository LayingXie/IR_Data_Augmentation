"""Export nested hyperparameter settings and mechanistic ablation summaries."""
import json

import pandas as pd

from Function.data_loading import CONFIG, sub


def nested_tables():
    """Export the two-stage search space and actual Stage 1 configurations."""
    protocol = json.loads((CONFIG / "nested_protocol.json").read_text())
    results = sub("tables")
    rows = []
    for name, model in protocol["specs"].items():
        family = model["method"]
        if family not in ("aug1","aug2","aug3"):
            continue
        p = model["params"]
        rows.append({
            "method":family,
            "configuration":name,
            "pseudo_patients_per_class":p.get("n_pseudo"),
            "generated_per_class":p.get("n_synth", p.get("n_pseudo",0) *
                (256 if family=="aug1" else p.get("K",16))),
            "source_patients_per_mix":p.get("n_sources",p.get("n_mix")),
            "weight_bounds":json.dumps(p["weight_bounds"]) if "weight_bounds" in p else None,
            "pool_size":p.get("pool_size"),
            "prototypes_per_patient":p.get("K"),
            "dirichlet_alpha":p.get("alpha"),
            "noise_scale":p.get("noise_scale"),
            "generation_PCs":p.get("n_components"),
            "classifier_PCs":8,
            "reference":name==protocol["references"][family],
        })
    candidates = pd.DataFrame(rows)
    assert candidates.groupby("method").size().to_dict() == {"aug1":4,"aug2":10,"aug3":6}
    candidates.to_csv(results/"Table_S4_augmentation_configurations.csv",index=False)
    space = pd.DataFrame([
        dict(method=method, parameter=key, options=json.dumps(list(dict.fromkeys(str(x) for x in group[key].dropna()))))
        for method,group in candidates.groupby("method")
        for key in candidates.columns[2:-2] if group[key].notna().any()
    ] + [dict(method="all",parameter="Stage 2 classification PCs",options=json.dumps(protocol["classifiers"])),
         dict(method="all",parameter="LDA solver and shrinkage",options="LSQR; automatic"),
         dict(method="pooling",parameter="Independent pool size and prototypes per patient",options="[16, 16]"),
         dict(method="pooling",parameter="Aug2-matched settings",options="Inherited measured prototypes and rank")])
    space.to_csv(results/"Table_S3_nested_search_space.csv",index=False)
    return candidates


def ablation_table():
    """Summarize the 10-seed mechanistic comparison in Supplementary Table S6."""
    source = sub("statistics") / "ablation_a_by_seed.csv"
    data = pd.read_csv(source)
    assert data.groupby("method").size().eq(10).all()
    block = data.groupby(["method","n_generated_per_class"],as_index=False).agg(
        BA_mean=("BA","mean"), BA_SD=("BA","std"),
        Macro_AUROC_mean=("macro_AUROC","mean"), Macro_AUROC_SD=("macro_AUROC","std"))
    block.to_csv(sub("tables")/"Table_S6_mechanistic_ablation.csv",index=False)
    return block


def spectral_band_table(bands):
    """Combine the implemented intervals with the tentative Table S2 assignments."""
    references = (
        ("PO2_1080",1080,"Symmetric phosphate stretching with overlapping C–O vibrations"),
        ("PO2_1235",1235,"Antisymmetric phosphate stretching"),
        ("CH_1450",1450,"CH₂ and CH₃ deformation"),
        ("Amide_II",1545,"Amide II (N–H bending and C–N stretching)"),
        ("Amide_I",1650,"Amide I (mainly C=O stretching)"),
        ("CH2_sym",2850,"Symmetric CH₂ stretching"),
        ("CH2_asym",2920,"Antisymmetric CH₂ stretching"),
        ("CH3_asym",2960,"Antisymmetric CH₃ stretching"),
    )
    table = pd.DataFrame([
        dict(band=key, nominal_cm1=nominal, lower_cm1=bands[key][0],
             upper_cm1=bands[key][1], tentative_assignment=description)
        for key,nominal,description in references
    ])
    table.to_csv(sub("tables")/"Table_S2_spectral_bands.csv",index=False)
    return table
