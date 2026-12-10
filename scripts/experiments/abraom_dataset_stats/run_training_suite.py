#!/usr/bin/env python3
"""Run the ABraOM/SABE NOTCH1 covariate-control experiments and their analyses.

For every config written by ``make_training_configs.py`` (default: all of
``data/abraom/training_configs/*.yaml``):

1. ``genomics genotype train <config>`` (skipped when the run already has
   ``val_best_accuracy_results.json``, so the suite resumes);
2. evaluation of the best-accuracy checkpoint on the test split
   (``test_best_accuracy_predictions.csv``);
3. option 1 -- ``covariate_baseline``: covariates alone vs covariates + the network's score;
4. option 4 -- ``stratified_evaluation`` by cohort and ancestry tertile;
5. does AlphaGenome add anything? ``compare_models`` pairs every AlphaGenome arm
   (``<output>_*`` and ``<output>+masks_*``) with the genotype-only arm (``genotype_*``) and the
   sequence-only arm (``onehot+masks_*``) of the same target and variant, and the sequence-only
   arm with the genotype-only one -- raw and adjusted for the covariates.

Results go to each run directory; ``data/abraom/training_summary.tsv`` collects one row per
run and ``data/abraom/model_comparisons.tsv`` one row per comparison (aggregate numbers only). Run from the repository root with an environment that has the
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
TARGET_NAMES = ("hipertensao", "ureia_resid")  # as in make_training_configs.TARGETS
STRATA = "cohort,anc_afr"


def run(cmd, log):
    """Run ``cmd`` with the interpreter's own bin directory first on PATH: in the conda env that
    is where bcftools/samtools live, which the haplotype alignment calls."""
    import os

    env = dict(os.environ)
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    print("$", " ".join(map(str, cmd)), flush=True)
    with open(log, "a", encoding="utf-8") as handle:
        return subprocess.run([str(c) for c in cmd], stdout=handle, stderr=subprocess.STDOUT, env=env).returncode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", type=Path, default=Path("data/abraom/training_configs"))
    ap.add_argument("--only", default="", help="substring a config name must contain")
    ap.add_argument("--summary", type=Path, default=Path("data/abraom/training_summary.tsv"))
    ap.add_argument("--comparisons", type=Path, default=Path("data/abraom/model_comparisons.tsv"))
    args = ap.parse_args()

    from genomics.predictors.genotype_based.config import (
        generate_experiment_name, get_dataset_cache_dir, get_experiment_runs_dir, load_config,
    )

    rows = []
    runs = {}  # config stem -> (config, run_dir, label args)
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
        runs[cfg_path.stem] = (config, run_dir, label_args, cache)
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

    # does AlphaGenome add anything? every AlphaGenome arm against the genotype-only arm and the
    # sequence-only arm (one-hot + masks), and the sequence-only arm against the genotype-only one
    comparisons = []
    baselines = ("genotype", "onehot+masks")
    for stem, (config, run_dir, label_args, cache) in sorted(runs.items()):
        if stem.endswith("_negctl"):
            continue
        # "<arm>_<target>_<variant>", the arm itself may contain underscores (rna_seq, chip_histone)
        cut = min((stem.find(f"_{t}_") for t in TARGET_NAMES if f"_{t}_" in stem), default=-1)
        if cut < 0:
            continue
        arm, rest = stem[:cut], stem[cut + 1:]
        if arm == "genotype":
            continue
        for base_arm in baselines:
            if base_arm == arm or (arm == "onehot+masks" and base_arm != "genotype"):
                continue
            base_stem = f"{base_arm}_{rest}"
            baseline = runs.get(base_stem)
            if baseline is None:
                continue
            a_dir, b_dir = run_dir, baseline[1]
            files = [a_dir / "test_best_accuracy_predictions.csv", b_dir / "test_best_accuracy_predictions.csv",
                     a_dir / "val_best_accuracy_predictions.csv", b_dir / "val_best_accuracy_predictions.csv"]
            if not all(f.exists() for f in files):
                continue
            out = args.comparisons.parent / "comparisons" / f"{stem}__vs__{base_stem}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            run([sys.executable, "-m", "genomics.predictors.genotype_based.analysis.compare_models",
                 "--a", files[0], "--b", files[1], "--a-val", files[2], "--b-val", files[3],
                 "--dataset-dir", config.dataset_input.dataset_dir, "--split-index", cache / "split_index.json",
                 *label_args, "--covariates", COVARIATES, "--output", out], args.configs / "comparisons.log")
            if out.exists():
                c = json.loads(out.read_text(encoding="utf-8"))
                row = {"a": stem, "b": base_stem}
                for kind in ("raw", "adjusted"):
                    if kind in c:
                        d = c[kind]["a_minus_b"]["auc"]
                        row.update({f"{kind}_auc_a": c[kind]["a"]["auc"], f"{kind}_auc_b": c[kind]["b"]["auc"],
                                    f"{kind}_delta_auc": d["estimate"], f"{kind}_ci95": d.get("ci95"),
                                    f"{kind}_p": d.get("permutation_p")})
                comparisons.append(row)
                print("  ", row, flush=True)
    if comparisons:
        import csv

        keys = sorted({k for r in comparisons for k in r}, key=lambda k: (k not in ("a", "b"), k))
        with open(args.comparisons, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys, delimiter="\t")
            writer.writeheader()
            writer.writerows(comparisons)
        print(f"comparisons -> {args.comparisons}")


if __name__ == "__main__":
    main()
