#!/usr/bin/env python3
"""Run the ABraOM/SABE NOTCH1 covariate-control experiments and their analyses.

For every config written by ``make_training_configs.py`` (default: all of
``data/abraom/training_configs/*.yaml``):

1. ``genomics genotype train <config>`` (skipped when the run already has
   ``val_best_accuracy_results.json``, so the suite resumes);
2. evaluation of the best-accuracy checkpoint on the test split
   (``test_best_accuracy_predictions.csv``);
3. option 1 -- ``covariate_baseline``: covariates alone vs covariates + the network's score;
4. option 4 -- ``stratified_evaluation`` by cohort and ancestry tertile.

Results go to each run directory; ``data/abraom/training_summary.tsv`` collects one row per
run (aggregate numbers only). Run from the repository root with an environment that has the
``genotype`` extra (torch, scikit-learn).

    python scripts/experiments/abraom_dataset_stats/run_training_suite.py [--only rna_seq_ureia_resid]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

COVARIATES = "age,sex,cohort,anc_afr,anc_nam,anc_eas"
STRATA = "cohort,anc_afr"


def run(cmd, log):
    print("$", " ".join(map(str, cmd)), flush=True)
    with open(log, "a", encoding="utf-8") as handle:
        return subprocess.run([str(c) for c in cmd], stdout=handle, stderr=subprocess.STDOUT).returncode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", type=Path, default=Path("data/abraom/training_configs"))
    ap.add_argument("--only", default="", help="substring a config name must contain")
    ap.add_argument("--summary", type=Path, default=Path("data/abraom/training_summary.tsv"))
    args = ap.parse_args()

    from genomics.predictors.genotype_based.config import (
        generate_experiment_name, get_dataset_cache_dir, get_experiment_runs_dir, load_config,
    )

    rows = []
    for cfg_path in sorted(args.configs.glob("*.yaml")):
        if args.only and args.only not in cfg_path.stem:
            continue
        config = load_config(cfg_path)
        run_dir = Path(get_experiment_runs_dir(config)) / generate_experiment_name(config)
        log = args.configs / f"{cfg_path.stem}.log"
        print(f"== {cfg_path.stem} -> {run_dir}", flush=True)
        if not (run_dir / "val_best_accuracy_results.json").exists():
            if run([sys.executable, "-m", "genomics", "genotype", "train", cfg_path], log) != 0:
                print(f"   training failed, see {log}", flush=True)
                rows.append({"config": cfg_path.stem, "status": "train_failed"})
                continue
        test_csv = run_dir / "test_best_accuracy_predictions.csv"
        if not test_csv.exists():
            run([sys.executable, "-m", "genomics.predictors.genotype_based.experiments.evaluate_checkpoint", cfg_path,
                 "--split", "test", "--checkpoint", "best_accuracy", "--experiment-dir", run_dir,
                 "--output-name", "test_best_accuracy"], log)
        val_csv = run_dir / "val_best_accuracy_predictions.csv"
        cache = Path(get_dataset_cache_dir(config))
        target = config.output.prediction_target
        label_args = (["--labels", run_dir / "residualized_target.json"]
                      if target in config.output.residualized_targets else ["--target", target])
        base_out, strat_out = run_dir / "covariate_baseline.json", run_dir / "stratified_evaluation.json"
        if val_csv.exists() and test_csv.exists():
            run([sys.executable, "-m", "genomics.predictors.genotype_based.analysis.covariate_baseline",
                 "--dataset-dir", config.dataset_input.dataset_dir, "--split-index", cache / "split_index.json",
                 *label_args, "--covariates", COVARIATES, "--val-predictions", val_csv,
                 "--test-predictions", test_csv, "--output", base_out], log)
            run([sys.executable, "-m", "genomics.predictors.genotype_based.analysis.stratified_evaluation",
                 "--dataset-dir", config.dataset_input.dataset_dir, "--predictions", test_csv,
                 "--strata", STRATA, "--output", strat_out], log)
        row = {"config": cfg_path.stem, "status": "done" if base_out.exists() else "incomplete", "run_dir": str(run_dir)}
        if base_out.exists():
            b = json.loads(base_out.read_text(encoding="utf-8"))
            inc = b.get("increment", {}).get("auc", {})
            row.update({
                "auc_covariates": b.get("covariates_only", {}).get("auc"),
                "auc_genetic": b.get("genetic_only", {}).get("auc"),
                "auc_cov_plus_genetic": b.get("covariates_plus_genetic", {}).get("auc"),
                "delta_auc": inc.get("estimate"), "delta_auc_ci95": inc.get("ci95"), "delta_auc_p": inc.get("permutation_p"),
                "n_test": b.get("covariates_only", {}).get("n"),
            })
        if strat_out.exists():
            s = json.loads(strat_out.read_text(encoding="utf-8"))
            row.update({"stratified_auc": s.get("stratified_auc"),
                        "within_strata_null_auc": s["within_strata_permutation"]["null_auc_mean"],
                        "within_strata_p": s["within_strata_permutation"]["p_value"]})
        rows.append(row)
        print("  ", {k: v for k, v in row.items() if k not in ("run_dir",)}, flush=True)

    if rows:
        import csv

        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "config", k))
        with open(args.summary, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        print(f"summary -> {args.summary}")


if __name__ == "__main__":
    main()
