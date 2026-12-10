#!/usr/bin/env python3
"""Write the genotype-predictor configs of the ABraOM/SABE NOTCH1 covariate-control experiments.

One CNN2 on the AlphaGenome 2 tracks of the 524 kb NOTCH1 window (``build_notch1_dataset.py`` +
``predict-dataset --api-version 2``), per target and per control:

=========  ================================================================================
variant    what changes
=========  ================================================================================
plain      nothing: the reference run (options 1 and 4 are analyses of its predictions)
covin      model.covariate_controls.input_covariates = age, sex, cohort, ancestry (option 3)
adv        model.covariate_controls.adversarial_covariates = ancestry fractions (option 5)
strat      data_split.stratify_fields = cohort, anc_afr (option 4, stratified split)
negctl     plain, but only the melanocyte condition: a tissue with no expected link to the
           target, so what it predicts is ancestry/structure, not biology
=========  ================================================================================

Every target x variant is written for three input arms of the same CNN2, same split:

==============  ==================================================================  =========
arm             input per haplotype                                                  file
==============  ==================================================================  =========
signals         AlphaGenome 2 tracks only (``feature_mode: signals_only``)          <output>_*
masks           variant masks only: indel, valid and SNP masks, i.e. which allele   genotype_*
                each haplotype carries -- no AlphaGenome value (``masks_only``)
signals+masks   both (``signals_and_masks``)                                         <output>+masks_*
==============  ==================================================================  =========

onehot+masks    the haplotype's own sequence, one-hot A/C/G/T (zero where it has no      onehot+masks_*
                base), + the variant masks (``signal_source: onehot_sequence``)

``masks`` is the genotype-only neural baseline and ``onehot+masks`` the sequence-only one: the
network sees the genotype and the sequence around it and may learn motifs itself.
AlphaGenome adds something when ``signals+masks`` beats ``genotype`` and, more strictly,
``onehot+masks`` -- then the gain is AlphaGenome's own knowledge, not mere access to the
sequence (``compare_models.py``).

Targets: ``hipertensao_c_4`` (self-reported hypertension, binary) and ``ureia_resid`` (urea,
log, residualized on age/sex/cohort/ancestry with a training-only fit -- option 2).

The number of tracks per haplotype is read from one sample's stored metadata (track filter =
the configured conditions x strand '-' for stranded outputs, NOTCH1 being on the minus strand),
and the CNN2 first-stage kernel spans exactly those rows, as the 6-row kernel does for the
pigmentation configs. Paths in the configs are relative to the repository root.

    python scripts/experiments/abraom_dataset_stats/make_training_configs.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

CONDITIONS = {
    "UBERON:0002113": "kidney",
    "UBERON:0002331_CL:0002618": "HUVEC",
    "UBERON:0002107": "liver",
    "UBERON:0000178_CL:0000084": "blood T cell",
    "UBERON:0002097_CL:1000458": "skin melanocyte (negative control)",
}
NEGATIVE_CONTROL = ["UBERON:0002097_CL:1000458"]
COVARIATES = ["age", "sex", "cohort", "anc_afr", "anc_nam", "anc_eas"]
ANCESTRY = ["anc_afr", "anc_nam", "anc_eas"]
TARGETS = {
    "hipertensao": {"prediction_target": "hipertensao_c_4", "known_classes": ["0.0", "1.0"]},
    "ureia_resid": {
        "prediction_target": "ureia_resid",
        "residualized_targets": {"ureia_resid": {"source_field": "ureia", "covariates": COVARIATES, "transform": "log"}},
    },
}
STRANDED = {"rna_seq": ["-"], "dnase": None, "chip_histone": None}
#: indel (ins, del) + valid + SNP masks per haplotype; without the SNP mask the masks would
#: only mark indels and carry no SNP allele
MASK_ROWS = 4
ARMS = {
    "signals": {"feature_mode": "signals_only"},
    "masks": {"feature_mode": "masks_only", "indel_include_valid_mask": True, "indel_include_snp_mask": True},
    "signals+masks": {"feature_mode": "signals_and_masks", "indel_include_valid_mask": True, "indel_include_snp_mask": True},
    # the haplotype's own sequence (one-hot A/C/G/T, zero where it has no base) + variant masks:
    # same network and alignment, sequence context but no AlphaGenome knowledge
    "onehot+masks": {"feature_mode": "signals_and_masks", "signal_source": "onehot_sequence",
                     "indel_include_valid_mask": True, "indel_include_snp_mask": True},
}
ONEHOT_ROWS = 4


def rows_per_haplotype(dataset_dir: Path, output: str, conditions, strands) -> int:
    sample = sorted((dataset_dir / "individuals").iterdir())[0]
    meta_path = sample / "windows" / "NOTCH1" / "predictions_H1_v2" / f"{output}_metadata.json"
    tracks = json.loads(meta_path.read_text(encoding="utf-8"))["metadata"]
    curie = lambda m: m.get("ontology_curie") or m.get("biosample_curie")  # noqa: E731
    keep = [m for m in tracks if curie(m) in set(conditions) and (strands is None or m.get("strand") in strands)]
    return len(keep)


def base_config(dataset_dir: str, output: str, conditions, rows: int, strands) -> dict:
    di = {
        "dataset_dir": dataset_dir,
        "consensus_dataset_dir": dataset_dir,
        "processed_cache_dir": "results/cache/genotype_based_predictor/abraom_notch1",
        "results_dir": "results/genotype_based_predictor/runs/abraom_notch1",
        "cache_processed_tensors": True,
        "alphagenome_outputs": [output],
        "alphagenome_api_version": "2",
        "predictions_dir_suffix": "_v2",
        "haplotype_mode": "H1+H2",
        "window_center_size": 32768,
        "downsample_factor": 1,
        "genes_to_use": ["NOTCH1"],
        "ontology_terms": list(conditions),
        "tensor_layout": "haplotype_channels",
        "feature_mode": "signals_only",
        "indel_include_valid_mask": False,
        "indel_include_snp_mask": False,
        "alignment_mapping": "bcftools_chain",
        "alignment_axis_splits": ["train"],
        "normalization_method": "log",
        "normalization_value": 0.0,
        "normalization_fit_splits": ["train"],
        "normalization_fit_stratify": False,
    }
    if strands:
        di["gene_track_strands"] = {"NOTCH1": strands[0]}
    return {
        "dataset_input": di,
        "model": {
            "type": "CNN2",
            "hidden_layers": [100, 40],
            "activation": "relu",
            "dropout_rate": 0.5,
            "cnn2": {
                "num_filters_stage1": 16, "kernel_stage1": [rows, 32], "stride_stage1": [rows, 32],
                "num_filters_stage2": 32, "num_filters_stage3": 64, "kernel_stages23": [1, 5],
                "stride_stages23": [1, 2], "padding_stages23": [0, 2], "fc_hidden_size": 256,
                "global_pool_type": "avg",
            },
        },
        "training": {
            "optimizer": "adam", "learning_rate": 0.001, "weight_decay": 0.0001, "loss_function": "cross_entropy",
            "batch_size": 64, "num_epochs": 150, "validation_frequency": 3,
            "lr_scheduler": {"enabled": True, "type": "cosine_warm_restarts", "T_0": 50, "T_mult": 1, "eta_min": 1e-7},
        },
        "data_split": {"train_split": 0.7, "val_split": 0.15, "test_split": 0.15, "random_seed": 13,
                       "family_split_mode": "ignore", "balancing_strategy": "shuffle", "strict_determinism": True},
        "checkpointing": {"checkpoint_dir": "models", "save_frequency": 50, "save_during_training": True},
        "data_loading": {"loading_strategy": "preload"},
        "wandb": {"use_wandb": False},
        "mode": "train",
        "test_dataset": "test",
    }


def variants(cfg: dict, conditions_all) -> dict:
    out = {"plain": cfg}
    covin = json.loads(json.dumps(cfg))
    covin["model"]["covariate_controls"] = {"input_covariates": COVARIATES}
    out["covin"] = covin
    adv = json.loads(json.dumps(cfg))
    adv["model"]["covariate_controls"] = {"adversarial_covariates": ANCESTRY, "adversarial_weight": 1.0}
    out["adv"] = adv
    strat = json.loads(json.dumps(cfg))
    strat["data_split"]["stratify_fields"] = ["cohort", "anc_afr"]
    out["strat"] = strat
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default="data/abraom/notch1_dataset", help="repository-relative dataset path")
    ap.add_argument("--outputs", default="rna_seq", help="comma-separated: rna_seq, dnase, chip_histone")
    ap.add_argument("--out-dir", type=Path, default=Path("data/abraom/training_configs"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def write(name, cfg, note):
        cfg["metadata"] = {"note": f"ABraOM/SABE NOTCH1, {note}; written by make_training_configs.py"}
        path = args.out_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        written.append(path)

    def arm(cfg, arm_name, signal_rows):
        cfg = json.loads(json.dumps(cfg))
        cfg["dataset_input"].update(ARMS[arm_name])
        rows = {"signals": signal_rows, "masks": MASK_ROWS, "signals+masks": signal_rows + MASK_ROWS,
                "onehot+masks": ONEHOT_ROWS + MASK_ROWS}[arm_name]
        cfg["model"]["cnn2"]["kernel_stage1"][0] = rows
        cfg["model"]["cnn2"]["stride_stage1"][0] = rows
        return cfg

    outputs = [o.strip() for o in args.outputs.split(",") if o.strip()]
    for output in outputs:
        strands = STRANDED[output]
        rows = rows_per_haplotype(Path(args.dataset_dir), output, CONDITIONS, strands)
        rows_neg = rows_per_haplotype(Path(args.dataset_dir), output, NEGATIVE_CONTROL, strands)
        if not rows:
            print(f"{output}: no observed track for the conditions -- skipped")
            continue
        print(f"{output}: {rows} tracks per haplotype ({rows_neg or 'no'} for the negative control)")
        for tname, target in TARGETS.items():
            cfg = base_config(args.dataset_dir, output, CONDITIONS, rows, strands)
            cfg["output"] = json.loads(json.dumps(target))
            for vname, c in variants(cfg, CONDITIONS).items():
                write(f"{output}_{tname}_{vname}", arm(c, "signals", rows), f"AlphaGenome 2 {output}, {tname}, {vname}")
                write(f"{output}+masks_{tname}_{vname}", arm(c, "signals+masks", rows),
                      f"AlphaGenome 2 {output} + variant masks, {tname}, {vname}")
                if output == outputs[0]:  # the genotype-only arm does not depend on the output
                    write(f"genotype_{tname}_{vname}", arm(c, "masks", rows),
                          f"variant masks only (no AlphaGenome), {tname}, {vname}")
                    write(f"onehot+masks_{tname}_{vname}", arm(c, "onehot+masks", rows),
                          f"one-hot haplotype sequence + variant masks (no AlphaGenome), {tname}, {vname}")
            if rows_neg:  # e.g. melanocyte DNase is only imputed in AlphaGenome 2: no negative control
                neg = base_config(args.dataset_dir, output, NEGATIVE_CONTROL, rows_neg, strands)
                neg["output"] = json.loads(json.dumps(target))
                write(f"{output}_{tname}_negctl", arm(neg, "signals", rows_neg),
                      f"AlphaGenome 2 {output}, melanocyte only (negative control), {tname}")
    for p in written:
        print(p)


if __name__ == "__main__":
    main()
