#!/usr/bin/env python3
"""List what AlphaGenome 2 offers per tissue and check the terms recommended for the ABraOM work.

AlphaGenome 2 (``alphagenome`` SDK >= 2; client created through
``genomics.core.alphagenome_connection.create_dna_client(api_version="2")``) replaced ``output_metadata``
with two calls:

* ``observed_metadata()``: the tracks that were observed in training (one row per track);
* ``supported_conditions()``: every reference condition (tissue / cell type) with the imputation
  mode of each output type, i.e. what the model can predict for a condition even without an
  observed track.

Both are written to --out-dir as CSV, plus ``recommended_terms_check.tsv``: for each ontology term
recommended for the NOTCH1 / SABE analyses, how many observed tracks exist per output type and
whether it appears among the supported conditions.

Needs ALPHAGENOME_API_KEY in the repository's .env (git-ignored), the environment or ~/.env. Only public model metadata is fetched;
no participant data is sent.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pandas as pd

# AlphaGenome 2 conditions are a tissue (UBERON / EFO / NTR) or tissue_celltype ("UBERON:..._CL:...")
RECOMMENDED = {  # condition -> (traits it serves, group)
    "UBERON:0002331_CL:0002618": ("HUVEC: endothelium, NOTCH1 arterial biology; BP, hypertension, stroke, CV events", "core"),
    "UBERON:0000947_CL:0002545": ("thoracic aorta endothelial cell; BP, CV events", "core"),
    "UBERON:0001496": ("ascending aorta; BP, CV events", "core"),
    "UBERON:0001621": ("coronary artery; CV events", "core"),
    "UBERON:0002084": ("heart left ventricle; CV events, arrhythmia, enlarged heart", "core"),
    "UBERON:0002113": ("kidney; urea, creatinine, uric acid, Ca, P", "core"),
    "UBERON:0002113_CL:0002306": ("kidney proximal tubule epithelial cell; same renal traits", "core"),
    "UBERON:0002107": ("liver; lipids, albumin, CRP, fibrinogen, ferritin, glucose", "core"),
    "EFO:0001187": ("HepG2; same hepatic traits", "core"),
    "UBERON:0000178_CL:0000084": ("blood T cell; leukocytes (NOTCH1 in T-cell development)", "core"),
    "UBERON:0000178_CL:0000236": ("blood B cell; leukocytes", "core"),
    "UBERON:0000178_CL:0001054": ("blood CD14+ monocyte; leukocytes, CRP", "core"),
    "EFO:0002067": ("K562 (erythroid); red cells, Hb, RDW, platelets", "core"),
    "UBERON:0002190": ("subcutaneous adipose; BMI, triglycerides, diabetes", "core"),
    "UBERON:0010414": ("omental fat pad (visceral); BMI, triglycerides, diabetes", "core"),
    "UBERON:0011907": ("gastrocnemius medialis; grip, gait, frailty", "core"),
    "UBERON:0000955": ("brain; MMSE, cognition, stroke", "core"),
    "UBERON:0009834": ("dorsolateral prefrontal cortex; MMSE, cognition", "core"),
    "UBERON:0001264": ("pancreas; diabetes, HbA1c", "secondary"),
    "UBERON:0002046": ("thyroid gland; TSH, free T4", "secondary"),
    "UBERON:0002048": ("lung; lung disease, smoking", "secondary"),
    "UBERON:0000007": ("pituitary gland; FSH, LH", "secondary"),
    "UBERON:0000473": ("testis; testosterone", "secondary"),
    "UBERON:0000178": ("whole blood (tissue); replaced by blood cell types above", "checked, not recommended"),
    "UBERON:0001225": ("cortex of kidney; replaced by kidney", "checked, not recommended"),
    "UBERON:0006566": ("left ventricle myocardium; replaced by heart left ventricle", "checked, not recommended"),
    "UBERON:0002097_CL:1000458": ("melanocyte of skin; negative control", "negative control"),
}
KEY_OUTPUTS = ["rna_seq", "dnase", "atac", "chip_histone", "cage", "splice_sites"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=Path("results/alphagenome_metadata"))
    args = ap.parse_args()

    from genomics.core.alphagenome_connection import create_dna_client
    from genomics.workflows.alphagenome.api import CURIE_COLUMNS, load_client_module

    dna_client = load_client_module("2")
    # key: environment, ~/.env or the repository's git-ignored .env (resolve_api_key)
    client = create_dna_client(api_version="2")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    observed = client.observed_metadata(dna_client.Organism.HOMO_SAPIENS)
    frames = []
    for field in dataclasses.fields(observed):
        df = getattr(observed, field.name)
        if df is None:
            continue
        df = pd.DataFrame(df).copy()
        df["output_type"] = field.name.upper()
        frames.append(df)
    tracks = pd.concat(frames, ignore_index=True)
    tracks.to_csv(args.out_dir / "alphagenome2_observed_tracks.csv", index=False)

    conditions = client.supported_conditions(dna_client.Organism.HOMO_SAPIENS)
    conditions.to_csv(args.out_dir / "alphagenome2_supported_conditions.csv", index=False)
    print(f"{len(tracks)} observed tracks, {len(conditions)} supported conditions -> {args.out_dir}")

    cond = conditions.set_index("condition")
    rows = []
    for c, (label, group) in RECOMMENDED.items():
        row = {"condition": c, "group": group, "label": label}
        if c in cond.index:
            row["biosample_name"] = cond.at[c, "biosample_name"]
            row.update({o: cond.at[c, o] for o in KEY_OUTPUTS if o in cond})
        else:
            row["biosample_name"] = "NOT SUPPORTED"
        hit = tracks[tracks[CURIE_COLUMNS["2"]].astype(str) == c]
        row["observed_tracks"] = len(hit)
        row["observed_by_type"] = ", ".join(f"{k.lower()} {v}" for k, v in hit.groupby("output_type").size().items())
        rows.append(row)
    check = pd.DataFrame(rows)
    check.to_csv(args.out_dir / "recommended_terms_check.tsv", sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 40):
        print(check.drop(columns=["label", "observed_by_type"]).to_string(index=False))


if __name__ == "__main__":
    main()
