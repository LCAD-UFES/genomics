from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import yaml

from genomics.core.data_registry import classify_dataset_path, registered_dataset_ids, resolve_dataset
from genomics.workspace import (
    DEFAULT_CONSENSUS_DATASET_DIR,
    DEFAULT_DATASET_DIR,
    DEFAULT_GENOTYPE_RUNS_ROOT,
    DEFAULT_VARIANT_TRANSFORMER_DATASET_DIR,
    results_path,
)


PathLike = Union[str, Path]


def _run_module(module: str, args: Iterable[PathLike]) -> int:
    command = [sys.executable, "-m", module, *[str(arg) for arg in args]]
    try:
        return subprocess.call(command)
    finally:
        _restore_terminal()


def _restore_terminal() -> None:
    if not sys.stdout.isatty():
        return
    try:
        sys.stdout.write("\033[0m\033[?25h")
        sys.stdout.flush()
    except Exception:
        pass
    try:
        with open("/dev/tty") as tty:
            subprocess.run(["stty", "sane"], stdin=tty, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config YAML invalido: {path}")
    return payload


def _write_temp_yaml(payload: Dict[str, Any], prefix: str) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix=prefix))
    path = temp_dir / "config.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return path


def _set_if_present(mapping: Dict[str, Any], key: str, value: Optional[PathLike]) -> None:
    if value is not None:
        mapping[key] = str(Path(value).resolve())


def _resolve_dataset_id_field(mapping: Dict[str, Any], dir_key: str = "dataset_dir") -> None:
    dataset_id = mapping.get("dataset_id") or mapping.get("source_dataset_id")
    if dataset_id and not mapping.get(dir_key):
        mapping[dir_key] = str(resolve_dataset(str(dataset_id)).path)


def _absolutize_existing_path(payload: Dict[str, Any], section: str, key: str, base_dir: Path) -> None:
    mapping = payload.get(section)
    if not isinstance(mapping, dict):
        return
    value = mapping.get(key)
    if not value:
        return
    path = Path(value)
    if not path.is_absolute():
        mapping[key] = str((base_dir / path).resolve())


def _genotype_config_with_overrides(args: argparse.Namespace) -> Path:
    source_config = Path(args.config).resolve()
    payload = _load_yaml(source_config)
    _absolutize_existing_path(payload, "dataset_input", "view_path", source_config.parent)
    dataset_input = payload.setdefault("dataset_input", {})
    _resolve_dataset_id_field(dataset_input, "dataset_dir")
    _set_if_present(dataset_input, "dataset_dir", getattr(args, "dataset_dir", None))
    if getattr(args, "dataset_id", None):
        dataset_input["dataset_id"] = args.dataset_id
        if not getattr(args, "dataset_dir", None):
            dataset_input.pop("dataset_dir", None)
            _resolve_dataset_id_field(dataset_input, "dataset_dir")
    _set_if_present(dataset_input, "view_path", getattr(args, "view_path", None))
    _set_if_present(dataset_input, "processed_cache_dir", getattr(args, "processed_cache_dir", None))
    _set_if_present(dataset_input, "results_dir", getattr(args, "results_dir", None))
    _set_if_present(dataset_input, "consensus_dataset_dir", getattr(args, "consensus_dataset_dir", None))
    return _write_temp_yaml(payload, "genomics_genotype_config_")


def _variant_config_with_overrides(args: argparse.Namespace) -> Path:
    payload = _load_yaml(Path(args.config).resolve())
    dataset = payload.setdefault("dataset", {})
    _resolve_dataset_id_field(dataset, "source_dataset_dir")
    _set_if_present(dataset, "processed_dir", getattr(args, "processed_dir", None))
    if getattr(args, "source_dataset_id", None):
        dataset["source_dataset_id"] = args.source_dataset_id
        dataset.pop("source_dataset_dir", None)
        _resolve_dataset_id_field(dataset, "source_dataset_dir")
    _set_if_present(dataset, "results_dir", getattr(args, "results_dir", None))
    return _write_temp_yaml(payload, "genomics_variant_config_")


def _add_genotype_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--view-path", type=Path, default=None)
    parser.add_argument("--processed-cache-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--consensus-dataset-dir", type=Path, default=None)


def _add_variant_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--source-dataset-id", default=None)
    parser.add_argument("--results-dir", type=Path, default=None)


def cmd_genotype_prepare_cache(args: argparse.Namespace) -> int:
    from pathlib import Path

    from genomics.predictors.genotype_based.config import get_dataset_cache_dir, load_config
    from genomics.predictors.genotype_based.data.pipeline import prepare_cache_only

    config_path = _genotype_config_with_overrides(args)
    config = load_config(config_path)
    prepare_dir = Path(config.dataset_input.processed_cache_dir).resolve() / "prepare_cache"
    prepare_dir.mkdir(parents=True, exist_ok=True)
    prepare_cache_only(config, prepare_dir)
    print(f"Dataset cache: {get_dataset_cache_dir(config)}")
    return 0


def cmd_genotype_split(args: argparse.Namespace) -> int:
    return cmd_genotype_prepare_cache(args)


def cmd_genotype_train(args: argparse.Namespace) -> int:
    return _run_module("genomics.predictors.genotype_based.experiments.train", [_genotype_config_with_overrides(args)])


def cmd_genotype_evaluate(args: argparse.Namespace) -> int:
    config_path = _genotype_config_with_overrides(args)
    command_args: list[PathLike] = [config_path, "--checkpoint", args.checkpoint, "--split", args.split]
    if args.experiment_dir:
        command_args.extend(["--experiment-dir", args.experiment_dir])
    if args.output_name:
        command_args.extend(["--output-name", args.output_name])
    return _run_module("genomics.predictors.genotype_based.experiments.evaluate_checkpoint", command_args)


def cmd_genotype_test(args: argparse.Namespace) -> int:
    config_path = _genotype_config_with_overrides(args)
    command_args: list[PathLike] = [config_path, "--checkpoint", args.checkpoint, "--split", "test"]
    if args.experiment_dir:
        command_args.extend(["--experiment-dir", args.experiment_dir])
    if args.output_name:
        command_args.extend(["--output-name", args.output_name])
    else:
        command_args.extend(["--output-name", "test_best_accuracy"])
    return _run_module("genomics.predictors.genotype_based.experiments.evaluate_checkpoint", command_args)


def cmd_genotype_search(args: argparse.Namespace) -> int:
    return _run_module("genomics.predictors.genotype_based.experiments.search", [_genotype_config_with_overrides(args)])


def cmd_genotype_stability(args: argparse.Namespace) -> int:
    return _run_module("genomics.predictors.genotype_based.experiments.stability", [_genotype_config_with_overrides(args)])


def cmd_genotype_confidence_intervals(args: argparse.Namespace) -> int:
    config_path = _genotype_config_with_overrides(args)
    command_args: list[PathLike] = [config_path, "--checkpoint", args.checkpoint, "--split", args.split]
    if args.experiment_dir:
        command_args.extend(["--experiment-dir", args.experiment_dir])
    output_name = args.output_name or f"{args.split}_{args.checkpoint}_confidence_intervals"
    command_args.extend(["--output-name", output_name])
    return _run_module("genomics.predictors.genotype_based.experiments.evaluate_checkpoint", command_args)


def cmd_genotype_pca_variance(args: argparse.Namespace) -> int:
    config_path = _genotype_config_with_overrides(args)
    command_args: list[PathLike] = [
        config_path,
        "--output",
        args.output,
        "--json-output",
        args.json_output,
    ]
    if args.max_components is not None:
        command_args.extend(["--max-components", str(args.max_components)])
    if args.force:
        command_args.append("--force")
    return _run_module("genomics.predictors.genotype_based.analysis.plot_sklearn_pca_variance", command_args)


def cmd_genotype_compare_aligned_signals(args: argparse.Namespace) -> int:
    config_path = _genotype_config_with_overrides(args)
    command_args: list[PathLike] = [
        config_path,
        "--output-dir",
        args.output_dir,
        "--splits",
        *args.splits,
    ]
    if args.cache_dir:
        command_args.extend(["--cache-dir", args.cache_dir])
    if args.dataset_dir:
        command_args.extend(["--dataset-dir", args.dataset_dir])
    if args.sample_ids:
        command_args.append("--sample-ids")
        command_args.extend(args.sample_ids)
    if args.max_samples is not None:
        command_args.extend(["--max-samples", str(args.max_samples)])
    if args.max_pairs is not None:
        command_args.extend(["--max-pairs", str(args.max_pairs)])
    command_args.extend(["--min-valid-positions", str(args.min_valid_positions)])
    command_args.extend(["--top-k", str(args.top_k)])
    command_args.extend(["--effect-top-k", str(args.effect_top_k)])
    command_args.extend(["--effect-min-samples", str(args.effect_min_samples)])
    command_args.extend(["--effect-min-groups", str(args.effect_min_groups)])
    if args.write_all_position_effects:
        command_args.append("--write-all-position-effects")
    if args.permutations:
        command_args.extend(["--permutations", str(args.permutations)])
    command_args.extend(["--permutation-seed", str(args.permutation_seed)])
    if args.reference_superpopulation:
        command_args.extend(["--reference-superpopulation", args.reference_superpopulation])
    return _run_module("genomics.predictors.genotype_based.analysis.compare_aligned_signals", command_args)


def cmd_visualize(args: argparse.Namespace) -> int:
    return _run_module("genomics.visualizer", _visualizer_args(args))


def _visualizer_args(args: argparse.Namespace) -> list:
    command_args: list[PathLike] = []
    for path in args.dataset:
        command_args.extend(["--dataset", path])
    for dataset_id in args.dataset_id:
        command_args.extend(["--dataset-id", dataset_id])
    for root in args.runs_root:
        command_args.extend(["--runs-root", root])
    for flag in (
        "annotations", "consensus_dataset_dir", "gtf", "cache_dir", "pigmentation_config", "jobs_dir",
        "alphagenome_address", "alphagenome_ca_cert", "alphagenome_server_dir", "alphagenome_server_python", "alphagenome_server_port", "port",
    ):
        value = getattr(args, flag)
        if value is not None and value != "":
            command_args.extend([f"--{flag.replace('_', '-')}", value])
    for flag in ("memory_mb", "workers", "model_window", "lab_port", "host"):
        command_args.extend([f"--{flag.replace('_', '-')}", getattr(args, flag)])
    for flag in ("no_disk_cache", "open", "no_add_datasets", "no_remote", "no_jobs", "verbose"):
        if getattr(args, flag):
            command_args.append(f"--{flag.replace('_', '-')}")
    return command_args


def cmd_genotype_workbench(args: argparse.Namespace) -> int:
    if not args.legacy:
        # The unified visualizer replaces the multi-process workbench.
        command_args: list[PathLike] = [
            "--dataset", args.dataset_dir,
            "--runs-root", args.runs_root,
            "--consensus-dataset-dir", args.consensus_dataset_dir,
            "--host", args.host,
            "--lab-port", args.pigmentation_lab_port,
        ]
        if args.port is not None:
            command_args.extend(["--port", args.port])
        if args.pigmentation_config:
            command_args.extend(["--pigmentation-config", args.pigmentation_config])
        return _run_module("genomics.visualizer", command_args)
    command_args = [
        "--dataset-dir",
        args.dataset_dir,
        "--runs-root",
        args.runs_root,
        "--consensus-dataset-dir",
        args.consensus_dataset_dir,
        "--host",
        args.host,
        "--port",
        args.port if args.port is not None else 8780,
    ]
    if args.aligned_tsv_root:
        command_args.extend(["--aligned-tsv-root", args.aligned_tsv_root])
    if args.pigmentation_config:
        command_args.extend(["--pigmentation-config", args.pigmentation_config])
    command_args.extend(["--pigmentation-lab-port", args.pigmentation_lab_port])
    return _run_module("genomics.predictors.genotype_based.apps.genomics_workbench", command_args)


def cmd_genotype_sync_bcftools(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = [
        "--source-dir",
        args.source_dir,
        "--target-dir",
        args.target_dir,
        "--link-mode",
        args.link_mode,
    ]
    if args.apply:
        command_args.append("--apply")
    if args.sample_limit is not None:
        command_args.extend(["--sample-limit", str(args.sample_limit)])
    if args.genes:
        command_args.append("--genes")
        command_args.extend(args.genes)
    if args.json:
        command_args.append("--json")
    return _run_module("genomics.predictors.genotype_based.tools.sync_bcftools_chain_artifacts", command_args)


def cmd_genotype_single_gene_screen(args: argparse.Namespace) -> int:
    config_path = _genotype_config_with_overrides(args)
    command_args: list[PathLike] = [config_path]
    for name in ["dataset_dir", "genes_file", "output_root", "run_name_prefix"]:
        value = getattr(args, name)
        if value is not None:
            command_args.extend([f"--{name.replace('_', '-')}", value])
    if args.genes:
        command_args.append("--genes")
        command_args.extend(args.genes)
    if args.split_by_ontology:
        command_args.append("--split-by-ontology")
    if args.ontology:
        for ontology in args.ontology:
            command_args.extend(["--ontology", ontology])
    if args.force:
        command_args.append("--force")
    if args.dry_run:
        command_args.append("--dry-run")
    return _run_module("genomics.predictors.genotype_based.experiments.run_single_gene_screen", command_args)


def cmd_variant_materialize(args: argparse.Namespace) -> int:
    output_dir = args.output_dir or DEFAULT_VARIANT_TRANSFORMER_DATASET_DIR
    if args.dataset_id and not args.dataset_dir:
        args.dataset_dir = resolve_dataset(args.dataset_id).path
    command_args: list[PathLike] = ["--output-dir", output_dir]
    for name in [
        "dataset_dir",
        "regions_bed",
        "samples_metadata",
        "vcf_pattern",
        "vcf_root_dir",
        "target",
        "l_max",
        "max_indel_size",
        "sample_batch_size",
        "train_split",
        "val_split",
        "test_split",
        "random_seed",
        "family_split_mode",
        "max_samples",
        "central_window_size",
    ]:
        value = getattr(args, name)
        if value is not None:
            command_args.extend([f"--{name.replace('_', '-')}", str(value)])
    if args.classes:
        command_args.append("--classes")
        command_args.extend(args.classes)
    if args.genes:
        command_args.append("--genes")
        command_args.extend(args.genes)
    return _run_module("genomics.predictors.variant_transformer.materialize_dataset", command_args)


def cmd_variant_train(args: argparse.Namespace) -> int:
    return _run_module("genomics.predictors.variant_transformer.train", [_variant_config_with_overrides(args)])


def cmd_variant_evaluate(args: argparse.Namespace) -> int:
    config_path = _variant_config_with_overrides(args)
    command_args: list[PathLike] = [config_path, "--checkpoint", args.checkpoint, "--split", args.split]
    if args.experiment_dir:
        command_args.extend(["--experiment-dir", args.experiment_dir])
    return _run_module("genomics.predictors.variant_transformer.evaluate_checkpoint", command_args)


def cmd_variant_analyze_counts(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = [args.processed_dir, "--central-window-size", str(args.central_window_size)]
    if args.output_dir:
        command_args.extend(["--output-dir", args.output_dir])
    return _run_module("genomics.predictors.variant_transformer.analyze_variant_counts", command_args)


def cmd_convert_vcf_to_23andme(args: argparse.Namespace) -> int:
    return _run_module("genomics.converters.vcf_to_23andme", ["--config", args.config])


def cmd_snp_ancestry_run(args: argparse.Namespace) -> int:
    config = args.config or args.config_flag
    if args.config and args.config_flag and Path(args.config) != Path(args.config_flag):
        raise SystemExit("Use either positional config or --config, not both with different values")
    if config is None:
        raise SystemExit("snp-ancestry run requires a config path")
    command_args: list[PathLike] = ["--config", config]
    if args.individual:
        command_args.extend(["--individual", args.individual])
    return _run_module("genomics.predictors.snp_ancestry", command_args)


def cmd_snp_ancestry_markers(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = ["--config", args.config, "--output", args.output]
    if args.statistics:
        command_args.extend(["--statistics", args.statistics])
    if args.score:
        command_args.extend(["--score", args.score])
    if args.top is not None:
        command_args.extend(["--top", str(args.top)])
    if args.min_maf is not None:
        command_args.extend(["--min-maf", str(args.min_maf)])
    if args.min_score is not None:
        command_args.extend(["--min-score", str(args.min_score)])
    return _run_module("genomics.predictors.snp_ancestry.markers", command_args)


def cmd_snp_ancestry_prune(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = [
        "--markers",
        args.markers,
        "--output",
        args.output,
        "--window-bp",
        str(args.window_bp),
    ]
    if args.max_markers is not None:
        command_args.extend(["--max-markers", str(args.max_markers)])
    if args.summary:
        command_args.extend(["--summary", args.summary])
    return _run_module("genomics.predictors.snp_ancestry.prune", command_args)


def cmd_snp_ancestry_train_ml(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = [
        "--config",
        args.config,
        "--markers",
        args.markers,
        "--output-dir",
        args.output_dir,
        "--random-seed",
        str(args.random_seed),
    ]
    if args.statistics:
        command_args.extend(["--statistics", args.statistics])
    if args.models:
        command_args.append("--models")
        command_args.extend(args.models)
    if args.top_markers is not None:
        command_args.extend(["--top-markers", str(args.top_markers)])
    return _run_module("genomics.predictors.snp_ancestry.train_ml", command_args)


def cmd_snp_ancestry_ablate(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = [
        "--config",
        args.config,
        "--markers",
        args.markers,
        "--output-dir",
        args.output_dir,
        "--metric-split",
        args.metric_split,
        "--random-seed",
        str(args.random_seed),
    ]
    if args.statistics:
        command_args.extend(["--statistics", args.statistics])
    if args.models:
        command_args.append("--models")
        command_args.extend(args.models)
    if args.remove_top:
        command_args.append("--remove-top")
        command_args.extend(str(value) for value in args.remove_top)
    if args.top_markers is not None:
        command_args.extend(["--top-markers", str(args.top_markers)])
    return _run_module("genomics.predictors.snp_ancestry.ablate", command_args)


def cmd_snp_ancestry_plot(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = ["--output-dir", args.output_dir, "--top-features", str(args.top_features)]
    if args.ml_dir:
        command_args.extend(["--ml-dir", args.ml_dir])
    if args.ablation_dir:
        command_args.extend(["--ablation-dir", args.ablation_dir])
    if args.splits:
        command_args.append("--splits")
        command_args.extend(args.splits)
    if args.metrics:
        command_args.append("--metrics")
        command_args.extend(args.metrics)
    return _run_module("genomics.predictors.snp_ancestry.plots", command_args)


def cmd_genomes_analyzer_run(args: argparse.Namespace) -> int:
    return _run_module("genomics.workflows.genomes_analyzer", ["--config", args.config])


def cmd_non_longevous_build(args: argparse.Namespace) -> int:
    return _run_module("genomics.workflows.dataset_builders.non_longevous", ["--config", args.config])


def cmd_non_longevous_build_window(args: argparse.Namespace) -> int:
    forwarded_args = list(args.forwarded_args)
    if forwarded_args[:1] == ["--"]:
        forwarded_args = forwarded_args[1:]
    return _run_module("genomics.workflows.dataset_builders.non_longevous.build_window_and_predict", forwarded_args)


def cmd_vcf_import(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = ["--spec", args.spec]
    if args.workers:
        command_args.extend(["--workers", str(args.workers)])
    if args.inspect:
        command_args.append("--inspect")
    return _run_module("genomics.workflows.dataset_builders.vcf_import", command_args)


def cmd_alphagenome_predict_dataset(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = [args.dataset_dir, "--outputs", args.outputs, "--ontology", args.ontology, "--haplotypes", args.haplotypes]
    for flag in ("genes", "samples"):
        if getattr(args, flag):
            command_args.extend([f"--{flag}", getattr(args, flag)])
    if args.samples_file:
        command_args.extend(["--samples-file", args.samples_file])
    if args.all_tissues:
        command_args.append("--all-tissues")
    if args.overwrite:
        command_args.append("--overwrite")
    command_args.extend(["--timeout", str(args.timeout), "--max-attempts", str(args.max_attempts), "--rate-limit-delay", str(args.rate_limit_delay)])
    command_args.extend(["--api-version", str(args.api_version), "--track-order", args.track_order])
    if args.track_filter is not None:
        command_args.extend(["--track-filter", args.track_filter])
    if args.predictions_suffix is not None:
        command_args.extend(["--predictions-suffix", args.predictions_suffix])
    if args.expect_tracks:
        command_args.extend(["--expect-tracks", str(args.expect_tracks)])
    if args.no_resolve_conditions:
        command_args.append("--no-resolve-conditions")
    if args.allow_inplace:
        command_args.append("--allow-inplace")
    if args.min_free_gb:
        command_args.extend(["--min-free-gb", str(args.min_free_gb)])
    return _run_module("genomics.workflows.alphagenome.predict_dataset", command_args)


def cmd_doctor(args: argparse.Namespace) -> int:
    from genomics import doctor

    return doctor.run(args)


def cmd_alphagenome_server(args: argparse.Namespace) -> int:
    from genomics.workflows.alphagenome import local_server

    try:
        return local_server.run(args)
    except KeyboardInterrupt:
        return 130


def cmd_alphagenome_catalog(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = ["--output", args.output]
    if args.csv:
        command_args.extend(["--csv", args.csv])
    return _run_module("genomics.workflows.alphagenome.catalog", command_args)


def cmd_non_longevous_visualize(args: argparse.Namespace) -> int:
    return _run_module("genomics.workflows.dataset_builders.non_longevous.alphagenome_output_visualization", [args.config])


def cmd_alphagenome_analyze(args: argparse.Namespace) -> int:
    forwarded_args = list(args.forwarded_args)
    if forwarded_args[:1] == ["--"]:
        forwarded_args = forwarded_args[1:]
    return _run_module("genomics.workflows.alphagenome", forwarded_args)


def cmd_alphagenome_integrate(args: argparse.Namespace) -> int:
    forwarded_args = list(args.forwarded_args)
    if forwarded_args[:1] == ["--"]:
        forwarded_args = forwarded_args[1:]
    return _run_module("genomics.workflows.alphagenome.neural_integration", forwarded_args)


def cmd_alphagenome_tracks(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = []
    if args.api_key:
        command_args.extend(["--api-key", args.api_key])
    if args.output:
        command_args.extend(["--output", args.output])
    return _run_module("genomics.workflows.alphagenome.alphagenome_output_tracks", command_args)


def cmd_alphagenome_chr15_local(args: argparse.Namespace) -> int:
    command_args: list[PathLike] = ["--config", args.config]
    if args.sample:
        command_args.extend(["--sample", args.sample])
    if args.ref_fasta:
        command_args.extend(["--ref-fasta", args.ref_fasta])
    if args.vcf:
        command_args.extend(["--vcf", args.vcf])
    if args.output_dir:
        command_args.extend(["--output-dir", args.output_dir])
    if args.outputs:
        command_args.extend(["--outputs", args.outputs])
    if args.shard_index is not None:
        command_args.extend(["--shard-index", str(args.shard_index)])
    if args.num_shards is not None:
        command_args.extend(["--num-shards", str(args.num_shards)])
    if args.window_shard_index is not None:
        command_args.extend(["--window-shard-index", str(args.window_shard_index)])
    if args.num_window_shards is not None:
        command_args.extend(["--num-window-shards", str(args.num_window_shards)])
    if args.max_windows is not None:
        command_args.extend(["--max-windows", str(args.max_windows)])
    if args.haplotype:
        command_args.extend(["--haplotype", args.haplotype])
    if args.strand:
        command_args.extend(["--strand", args.strand])
    if args.batch_size is not None:
        command_args.extend(["--batch-size", str(args.batch_size)])
    return _run_module("genomics.workflows.alphagenome.chr15_local", command_args)


def cmd_completion_bash(args: argparse.Namespace) -> int:
    print(resources.read_text("genomics.completions", "genomics.bash"))
    return 0


def cmd_references_ensure_grch38(args: argparse.Namespace) -> int:
    from genomics.core.reference_registry import GRCH38_FULL_ANALYSIS_URL, ensure_grch38_full_analysis

    ref = ensure_grch38_full_analysis(
        output_path=args.output,
        url=args.url or GRCH38_FULL_ANALYSIS_URL,
        force=args.force,
        index=not args.skip_index,
    )
    print(str(ref.path))
    return 0


def cmd_data_ensure_1kg_vcf(args: argparse.Namespace) -> int:
    from genomics.core.raw_variants import KG1000_HIGH_COVERAGE_BASE_URL, default_chromosomes, ensure_kg1000_vcfs

    requested_chromosomes = args.chromosomes or ["chr15"]
    chromosomes = default_chromosomes() if requested_chromosomes == ["all"] else requested_chromosomes
    paths = ensure_kg1000_vcfs(
        chromosomes=chromosomes,
        dataset_id=args.dataset_id,
        output_dir=args.output_dir,
        base_url=args.base_url or KG1000_HIGH_COVERAGE_BASE_URL,
        force=args.force,
        include_index=not args.skip_index,
    )
    for path in paths:
        print(str(path))
    return 0


def cmd_audit_configs(args: argparse.Namespace) -> int:
    roots = [
        Path("configs/predictors/genotype_based"),
        Path("configs/predictors/variant_transformer"),
    ]
    rows = []
    for root in roots:
        for path in sorted(root.glob("*.yaml")):
            text = path.read_text(encoding="utf-8")
            try:
                payload = _load_yaml(path)
            except Exception:
                payload = {}
            dataset_section = payload.get("dataset_input") if isinstance(payload.get("dataset_input"), dict) else payload.get("dataset")
            dataset_section = dataset_section if isinstance(dataset_section, dict) else {}
            metadata_section = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            active = metadata_section.get("active", True) is not False
            data_paths = []
            for key in ("dataset_dir", "source_dataset_dir", "processed_dir", "consensus_dataset_dir", "reference_predictions_dataset_dir"):
                if dataset_section.get(key):
                    data_paths.append((key, str(dataset_section[key]), classify_dataset_path(dataset_section[key])))
            rows.append(
                {
                    "path": str(path),
                    "dataset_id": dataset_section.get("dataset_id") or dataset_section.get("source_dataset_id"),
                    "active": active,
                    "data_paths": data_paths,
                    "uses_dados": "/dados" in text,
                    "uses_repo_results": "results/" in text or "results_dir" in text,
                    "has_results_dir": "results_dir" in text,
                    "has_cache_dir": "cache_dir" in text,
                    "has_processed_cache_dir": "processed_cache_dir" in text,
                    "has_processed_dir": "processed_dir" in text,
                    "needs_results_migration": (
                        ("results_dir" not in text and ("processed_cache_dir" in text or "processed_dir" in text))
                        or "non_longevous_results_runs" in text
                    ),
                }
            )
    legacy_rows = [
        row for row in rows
        if any(classification == "legacy-top3" for _key, _value, classification in row["data_paths"])
    ]
    inactive_tokens = ("verify_", "random", "snps_only")
    active_legacy_rows = [
        row for row in legacy_rows
        if row.get("active", True) and not any(token in Path(row["path"]).name for token in inactive_tokens)
    ]
    if args.fail_on_active_legacy:
        output_rows = active_legacy_rows
    elif args.fail_on_legacy or args.legacy_only:
        output_rows = legacy_rows
    else:
        output_rows = rows
    if args.json:
        print(json.dumps(output_rows, indent=2, ensure_ascii=False))
    else:
        for row in output_rows:
            flags = []
            if not row.get("active", True):
                flags.append("inactive")
            if row["dataset_id"]:
                flags.append(f"dataset_id={row['dataset_id']}")
            for key, _value, classification in row["data_paths"]:
                flags.append(f"{key}:{classification}")
            if row["uses_dados"]:
                flags.append("dados-ok")
            if row["needs_results_migration"]:
                flags.append("migrar-resultados")
            if row["has_results_dir"]:
                flags.append("results_dir")
            if row["has_cache_dir"]:
                flags.append("cache_dir")
            if row["has_processed_cache_dir"]:
                flags.append("processed_cache_dir")
            if row["has_processed_dir"]:
                flags.append("processed_dir")
            print(f"{row['path']}: {', '.join(flags) if flags else 'sem paths explicitos'}")
    if args.fail_on_legacy and legacy_rows:
        print(f"ERRO: {len(legacy_rows)} config(s) ainda referenciam paths legacy-top3", file=sys.stderr)
        return 2
    if args.fail_on_active_legacy and active_legacy_rows:
        print(f"ERRO: {len(active_legacy_rows)} config(s) ativos ainda referenciam paths legacy-top3", file=sys.stderr)
        return 2
    return 0


BCFTOOLS_CHAIN_REQUIRED_TEMPLATES = (
    "{sample}.H1.window.raw.fa",
    "{sample}.H2.window.raw.fa",
    "{sample}.window.consensus_ready.vcf.gz",
    "{sample}.window.consensus_ready.vcf.gz.tbi",
    "{sample}.window.vcf.gz",
    "{sample}.window.vcf.gz.tbi",
)


def _load_json_file(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload if isinstance(payload, dict) else {}


def _audit_dataset(dataset_id: str, *, check_bcftools_chain: bool, sample_limit: int, genes: Optional[list[str]]) -> Dict[str, Any]:
    ref = resolve_dataset(dataset_id)
    path = ref.path
    row: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "role": ref.role,
        "path": str(path),
        "exists": path.exists(),
        "metadata_exists": ref.metadata_path.exists(),
        "layout_metadata_exists": (path / "layout_metadata.json").exists(),
        "individuals_dir_exists": (path / "individuals").exists(),
        "references_dir_exists": (path / "references").exists(),
        "reference_windows_dir_exists": (path / "references" / "windows").exists(),
        "status": "ok",
        "errors": [],
        "warnings": [],
    }
    if not row["exists"]:
        row["status"] = "error"
        row["errors"].append("dataset directory missing")
        return row
    if not row["metadata_exists"]:
        row["status"] = "error"
        row["errors"].append("dataset_metadata.json missing")
        return row
    if not row["individuals_dir_exists"]:
        row["status"] = "error"
        row["errors"].append("individuals directory missing")
    if not row["reference_windows_dir_exists"]:
        row["status"] = "error"
        row["errors"].append("references/windows directory missing")

    metadata = _load_json_file(ref.metadata_path)
    individuals = [str(x) for x in metadata.get("individuals", [])]
    metadata_genes = [str(x) for x in metadata.get("genes", [])]
    catalog = metadata.get("window_catalog", {}) or {}
    if not catalog:
        ref_windows = path / "references" / "windows"
        catalog = {p.parent.name: {} for p in sorted(ref_windows.glob("*/window_metadata.json"))}
    row.update(
        {
            "individual_count": len(individuals),
            "gene_count": len(metadata_genes),
            "window_catalog_count": len(catalog),
        }
    )
    if not individuals:
        row["warnings"].append("metadata has no individuals")
    if not metadata_genes:
        row["warnings"].append("metadata has no genes")
    if not catalog:
        row["warnings"].append("no window_catalog and no reference window metadata found")
    else:
        missing_ref_windows = []
        for window_name in sorted(catalog.keys()):
            ref_window_dir = path / "references" / "windows" / str(window_name)
            if not (ref_window_dir / "ref.window.fa").exists() or not (ref_window_dir / "window_metadata.json").exists():
                missing_ref_windows.append(str(window_name))
        if missing_ref_windows:
            row["status"] = "error"
            row["errors"].append("reference window artifacts missing")
            row["missing_reference_windows"] = missing_ref_windows[:50]

    if check_bcftools_chain:
        row["bcftools_chain"] = _audit_bcftools_chain_artifacts(path, individuals, metadata_genes, catalog, sample_limit, genes)
        if row["bcftools_chain"]["missing"]:
            row["status"] = "error"
            row["errors"].append("bcftools_chain artifacts missing")
    if row["status"] == "ok" and row["warnings"]:
        row["status"] = "warning"
    return row


def _audit_bcftools_chain_artifacts(
    dataset_dir: Path,
    individuals: list[str],
    metadata_genes: list[str],
    catalog: Dict[str, Any],
    sample_limit: int,
    genes: Optional[list[str]],
) -> Dict[str, Any]:
    selected_samples = individuals[:sample_limit] if sample_limit > 0 else individuals
    selected_genes = genes or metadata_genes or sorted(catalog)
    stats: Dict[str, Any] = {
        "sample_limit": sample_limit,
        "samples_checked": len(selected_samples),
        "genes_checked": len(selected_genes),
        "required": 0,
        "present": 0,
        "missing": 0,
        "examples": [],
    }
    for sample_id in selected_samples:
        for gene in selected_genes:
            window_dir = dataset_dir / "individuals" / sample_id / "windows" / gene
            for template in BCFTOOLS_CHAIN_REQUIRED_TEMPLATES:
                stats["required"] += 1
                path = window_dir / template.format(sample=sample_id)
                if path.exists():
                    stats["present"] += 1
                else:
                    stats["missing"] += 1
                    if len(stats["examples"]) < 20:
                        stats["examples"].append(str(path))
    return stats


def cmd_audit_data(args: argparse.Namespace) -> int:
    dataset_ids = args.dataset_id or list(registered_dataset_ids())
    rows = [
        _audit_dataset(
            dataset_id,
            check_bcftools_chain=args.check_bcftools_chain,
            sample_limit=args.sample_limit,
            genes=args.genes,
        )
        for dataset_id in dataset_ids
    ]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        for row in rows:
            flags = [row["status"], row["role"]]
            flags.append(f"exists={row['exists']}")
            flags.append(f"metadata={row['metadata_exists']}")
            if "individual_count" in row:
                flags.append(f"individuals={row['individual_count']}")
                flags.append(f"genes={row['gene_count']}")
                flags.append(f"windows={row['window_catalog_count']}")
            if row.get("bcftools_chain"):
                bc = row["bcftools_chain"]
                flags.append(f"bcftools_missing={bc['missing']}/{bc['required']}")
            print(f"{row['dataset_id']}: {', '.join(flags)}")
            for message in row.get("errors", []):
                print(f"  ERROR: {message}")
            for message in row.get("warnings", []):
                print(f"  WARN: {message}")
            if row.get("bcftools_chain", {}).get("examples"):
                print("  Missing examples:")
                for example in row["bcftools_chain"]["examples"][:5]:
                    print(f"    {example}")
    if args.fail_on_missing and any(row["status"] == "error" for row in rows):
        return 2
    return 0


def _resolve_config_kind(kind: Optional[str], config_path: Optional[Path] = None) -> str:
    from genomics.core.config_schema import infer_schema_kind, schema_kinds

    if kind:
        return kind
    if config_path is not None:
        inferred = infer_schema_kind(config_path)
        if inferred:
            return inferred
    raise ValueError(f"Config kind is required. Choices: {', '.join(schema_kinds())}")


def cmd_config_describe(args: argparse.Namespace) -> int:
    from genomics.core.config_schema import describe_config_schema, get_schema_spec

    spec = get_schema_spec(args.kind)
    rows = describe_config_schema(args.kind)
    if args.json:
        print(json.dumps({"kind": spec.kind, "title": spec.title, "fields": rows}, indent=2, ensure_ascii=False))
        return 0
    print(f"{spec.title} config schema ({spec.kind})")
    for row in rows:
        required = "required" if row["required"] else f"default={row['default']}"
        print(f"{row['path']}")
        print(f"  type: {row['type']}")
        print(f"  {required}")
        if row["description"]:
            print(f"  {row['description']}")
    return 0


def cmd_config_schema(args: argparse.Namespace) -> int:
    from genomics.core.config_schema import json_schema_for_kind

    payload = json_schema_for_kind(args.kind)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def cmd_config_validate(args: argparse.Namespace) -> int:
    from pydantic import ValidationError
    from genomics.core.config_schema import load_typed_config

    try:
        kind = _resolve_config_kind(args.kind, args.config)
        load_typed_config(kind, args.config)
    except ValidationError as exc:
        if args.json:
            print(json.dumps({"status": "error", "errors": exc.errors()}, indent=2, ensure_ascii=False, default=str))
        else:
            print(f"ERROR: config validation failed for {args.config}", file=sys.stderr)
            print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        if args.json:
            print(json.dumps({"status": "error", "error": str(exc)}, indent=2, ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"status": "ok", "kind": kind, "path": str(args.config)}, indent=2, ensure_ascii=False))
    else:
        print(f"ok: {args.config} ({kind})")
    return 0


# ----------------------------------------------------------------------------- discovery
def _discovery_config(args: argparse.Namespace):
    from genomics.discovery.config import load_config
    from genomics.workspace import repo_root

    path = args.config or repo_root() / "configs/workflows/discovery/default.yaml"
    return load_config(Path(path))


def cmd_discovery_prepare(args: argparse.Namespace) -> int:
    from genomics.discovery.run import prepare

    prepare(_discovery_config(args), args.vcf_dir, force=args.force)
    return 0


def cmd_discovery_simulate(args: argparse.Namespace) -> int:
    from genomics.discovery.run import simulate

    simulate(_discovery_config(args), args.vcf_dir, force=args.force)
    return 0


def cmd_discovery_verify(args: argparse.Namespace) -> int:
    from genomics.discovery.run import verify

    result = verify(_discovery_config(args), args.hypothesis, statistics=not args.no_statistics)
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["valid"] else 2


def cmd_discovery_baseline(args: argparse.Namespace) -> int:
    from genomics.discovery.run import run_baseline

    print(json.dumps(run_baseline(_discovery_config(args)), indent=2, default=str))
    return 0


def cmd_discovery_agent(args: argparse.Namespace) -> int:
    from genomics.discovery.run import run_agent

    cfg = _discovery_config(args)
    if args.base_url:
        cfg.agent.base_url = args.base_url
    if args.model:
        cfg.agent.model = args.model
    out = run_agent(cfg, args.episodes, parallel=args.parallel)
    print(json.dumps({"log_dir": out["log_dir"], "rewards": [e["reward"] for e in out["episodes"]]}, indent=2))
    return 0


def cmd_discovery_schema(args: argparse.Namespace) -> int:
    from genomics.discovery.hypothesis import json_schema

    print(json.dumps(json_schema(), indent=2))
    return 0


def cmd_discovery_hallmarks(args: argparse.Namespace) -> int:
    from genomics.discovery.hallmarks import describe

    print(json.dumps(describe(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI comum para pipelines de pesquisa genômica")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit-configs", help="Lista configs e status de migracao de resultados")
    audit.add_argument("--json", action="store_true")
    audit.add_argument("--legacy-only", action="store_true")
    audit.add_argument("--fail-on-legacy", action="store_true")
    audit.add_argument("--fail-on-active-legacy", action="store_true")
    audit.set_defaults(func=cmd_audit_configs)

    from genomics.visualizer.cli_args import add_visualizer_arguments

    visualize = subparsers.add_parser("visualize", help="Visualizador interativo de datasets, tracks AlphaGenome, sequencias e experimentos")
    add_visualizer_arguments(visualize)
    visualize.set_defaults(func=cmd_visualize)

    from genomics import doctor

    doctor_parser = subparsers.add_parser("doctor", help="Check which features this machine can run (packages, tools, AlphaGenome backend, GPU, disk) and how to enable the rest")
    doctor.add_arguments(doctor_parser)
    doctor_parser.set_defaults(func=cmd_doctor)

    audit_data = subparsers.add_parser("audit-data", help="Valida existencia fisica dos datasets registrados")
    audit_data.add_argument("--dataset-id", action="append", choices=registered_dataset_ids(), default=None)
    audit_data.add_argument("--check-bcftools-chain", action="store_true")
    audit_data.add_argument("--sample-limit", type=int, default=3)
    audit_data.add_argument("--genes", nargs="*", default=None)
    audit_data.add_argument("--json", action="store_true")
    audit_data.add_argument("--fail-on-missing", action="store_true")
    audit_data.set_defaults(func=cmd_audit_data)

    data = subparsers.add_parser("data", help="Baixa/materializa dados canonicos")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    data_1kg = data_sub.add_parser("ensure-1kg-vcf", help="Baixa VCFs 1000G high coverage para raw_variants")
    data_1kg.add_argument("--chrom", dest="chromosomes", action="append", default=None)
    data_1kg.add_argument("--dataset-id", default="1kg_high_coverage")
    data_1kg.add_argument("--output-dir", type=Path, default=None)
    data_1kg.add_argument("--base-url", default=None)
    data_1kg.add_argument("--force", action="store_true")
    data_1kg.add_argument("--skip-index", action="store_true")
    data_1kg.set_defaults(func=cmd_data_ensure_1kg_vcf)

    completion = subparsers.add_parser("completion", help="Gera scripts de auto-completion")
    completion_sub = completion.add_subparsers(dest="completion_shell", required=True)
    completion_bash = completion_sub.add_parser("bash")
    completion_bash.set_defaults(func=cmd_completion_bash)

    references = subparsers.add_parser("references", help="Gerencia referencias genomicas canonicas")
    references_sub = references.add_subparsers(dest="references_command", required=True)
    ref_grch38 = references_sub.add_parser("ensure-grch38", help="Baixa/registra GRCh38 full analysis set")
    ref_grch38.add_argument("--output", type=Path, default=None)
    ref_grch38.add_argument("--url", default=None)
    ref_grch38.add_argument("--force", action="store_true")
    ref_grch38.add_argument("--skip-index", action="store_true")
    ref_grch38.set_defaults(func=cmd_references_ensure_grch38)

    config = subparsers.add_parser("config", help="Describe and validate typed config files")
    config_sub = config.add_subparsers(dest="config_command", required=True)
    config_describe = config_sub.add_parser("describe", help="Describe fields for a config kind")
    config_describe.add_argument("kind", choices=["discovery", "genotype", "variant"])
    config_describe.add_argument("--json", action="store_true")
    config_describe.set_defaults(func=cmd_config_describe)
    config_schema = config_sub.add_parser("schema", help="Print JSON schema for a config kind")
    config_schema.add_argument("kind", choices=["discovery", "genotype", "variant"])
    config_schema.set_defaults(func=cmd_config_schema)
    config_validate = config_sub.add_parser("validate", help="Validate a typed YAML config")
    config_validate.add_argument("config", type=Path)
    config_validate.add_argument("--kind", choices=["discovery", "genotype", "variant"], default=None)
    config_validate.add_argument("--json", action="store_true")
    config_validate.set_defaults(func=cmd_config_validate)

    convert = subparsers.add_parser("convert", help="Conversores de formatos genomicos")
    convert_sub = convert.add_subparsers(dest="convert_command", required=True)
    c23 = convert_sub.add_parser("vcf-to-23andme")
    c23.add_argument("--config", type=Path, required=True)
    c23.set_defaults(func=cmd_convert_vcf_to_23andme)

    snp = subparsers.add_parser("snp-ancestry", help="Pipeline snp_ancestry_predictor")
    snp_sub = snp.add_subparsers(dest="snp_ancestry_command", required=True)
    snp_run = snp_sub.add_parser("run")
    snp_run.add_argument("config", type=Path, nargs="?", help="Config YAML path")
    snp_run.add_argument("--config", "-c", dest="config_flag", type=Path, default=None, help="Config YAML path (legacy form)")
    snp_run.add_argument("--individual", type=Path, default=None)
    snp_run.set_defaults(func=cmd_snp_ancestry_run)
    snp_markers = snp_sub.add_parser("markers", help="Export ranked ancestry-informative markers from computed statistics")
    snp_markers.add_argument("--config", type=Path, required=True)
    snp_markers.add_argument("--statistics", type=Path, default=None)
    snp_markers.add_argument("--output", type=Path, required=True)
    snp_markers.add_argument("--score", choices=["fst", "maf", "max_delta_frequency"], default="fst")
    snp_markers.add_argument("--top", type=int, default=None)
    snp_markers.add_argument("--min-maf", type=float, default=None)
    snp_markers.add_argument("--min-score", type=float, default=None)
    snp_markers.set_defaults(func=cmd_snp_ancestry_markers)
    snp_prune = snp_sub.add_parser("prune", help="Positionally prune ranked ancestry-informative markers")
    snp_prune.add_argument("--markers", type=Path, required=True)
    snp_prune.add_argument("--output", type=Path, required=True)
    snp_prune.add_argument("--window-bp", type=int, default=50000)
    snp_prune.add_argument("--max-markers", type=int, default=None)
    snp_prune.add_argument("--summary", type=Path, default=None)
    snp_prune.set_defaults(func=cmd_snp_ancestry_prune)
    snp_train_ml = snp_sub.add_parser("train-ml", help="Train sklearn ancestry classifiers from exported AIMs")
    snp_train_ml.add_argument("--config", type=Path, required=True)
    snp_train_ml.add_argument("--markers", type=Path, required=True)
    snp_train_ml.add_argument("--output-dir", type=Path, required=True)
    snp_train_ml.add_argument("--statistics", type=Path, default=None)
    snp_train_ml.add_argument("--models", nargs="+", choices=["logistic", "random_forest"], default=["logistic", "random_forest"])
    snp_train_ml.add_argument("--top-markers", type=int, default=None)
    snp_train_ml.add_argument("--random-seed", type=int, default=13)
    snp_train_ml.set_defaults(func=cmd_snp_ancestry_train_ml)
    snp_ablate = snp_sub.add_parser("ablate", help="Retrain sklearn baselines after removing top AIMs")
    snp_ablate.add_argument("--config", type=Path, required=True)
    snp_ablate.add_argument("--markers", type=Path, required=True)
    snp_ablate.add_argument("--output-dir", type=Path, required=True)
    snp_ablate.add_argument("--statistics", type=Path, default=None)
    snp_ablate.add_argument("--models", nargs="+", choices=["logistic", "random_forest"], default=["logistic"])
    snp_ablate.add_argument("--remove-top", nargs="+", type=int, default=[0, 1, 5, 10, 50, 100])
    snp_ablate.add_argument("--top-markers", type=int, default=None)
    snp_ablate.add_argument("--metric-split", choices=["auto", "train", "val", "test"], default="auto")
    snp_ablate.add_argument("--random-seed", type=int, default=13)
    snp_ablate.set_defaults(func=cmd_snp_ancestry_ablate)
    snp_plot = snp_sub.add_parser("plot", help="Plot SNP ancestry ML and AIM-ablation artifacts")
    snp_plot.add_argument("--ml-dir", type=Path, default=None)
    snp_plot.add_argument("--ablation-dir", type=Path, default=None)
    snp_plot.add_argument("--output-dir", type=Path, required=True)
    snp_plot.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["test", "val", "train"])
    snp_plot.add_argument("--top-features", type=int, default=50)
    snp_plot.add_argument("--metrics", nargs="+", choices=["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"], default=["accuracy", "balanced_accuracy", "macro_f1"])
    snp_plot.set_defaults(func=cmd_snp_ancestry_plot)

    genomes_analyzer = subparsers.add_parser("genomes-analyzer", help="Pipeline operacional FASTQ/BAM/CRAM/VCF")
    genomes_analyzer_sub = genomes_analyzer.add_subparsers(dest="genomes_analyzer_command", required=True)
    ga_run = genomes_analyzer_sub.add_parser("run")
    ga_run.add_argument("--config", "-c", type=Path, required=True)
    ga_run.set_defaults(func=cmd_genomes_analyzer_run)

    builders = subparsers.add_parser("dataset-builders", help="Workflows de construcao de datasets")
    builders_sub = builders.add_subparsers(dest="dataset_builder_command", required=True)
    non_longevous = builders_sub.add_parser("non-longevous", help="Builder 1000G/AlphaGenome non-longevous")
    non_longevous_sub = non_longevous.add_subparsers(dest="non_longevous_command", required=True)
    nlb = non_longevous_sub.add_parser("build")
    nlb.add_argument("--config", type=Path, required=True)
    nlb.set_defaults(func=cmd_non_longevous_build)
    nlw = non_longevous_sub.add_parser("build-window")
    nlw.add_argument("forwarded_args", nargs=argparse.REMAINDER)
    nlw.set_defaults(func=cmd_non_longevous_build_window)
    nlv = non_longevous_sub.add_parser("visualize")
    nlv.add_argument("config", type=Path)
    nlv.set_defaults(func=cmd_non_longevous_visualize)
    vci = builders_sub.add_parser("vcf-import", help="Build a canonical dataset from any phased VCF plus sample metadata")
    vci.add_argument("--spec", type=Path, required=True, help="Import spec (JSON/YAML): name, output_dir, vcf (path, {chrom} pattern or URL), reference_fasta (path or URL), window_size, genes/regions, metadata_file or metadata, optional vcf_overrides")
    vci.add_argument("--workers", type=int, default=None)
    vci.add_argument("--inspect", action="store_true", help="Only print the VCF's samples, contigs and phasing")
    vci.set_defaults(func=cmd_vcf_import)

    alphagenome = subparsers.add_parser("alphagenome", help="Workflow AlphaGenome/neural_module")
    alphagenome_sub = alphagenome.add_subparsers(dest="alphagenome_command", required=True)
    aga = alphagenome_sub.add_parser("analyze")
    aga.add_argument("forwarded_args", nargs=argparse.REMAINDER)
    aga.set_defaults(func=cmd_alphagenome_analyze)
    agi = alphagenome_sub.add_parser("integrate")
    agi.add_argument("forwarded_args", nargs=argparse.REMAINDER)
    agi.set_defaults(func=cmd_alphagenome_integrate)
    agt = alphagenome_sub.add_parser("tracks")
    agt.add_argument("--api-key", default=None)
    agt.add_argument("--output", type=Path, default=None)
    agt.set_defaults(func=cmd_alphagenome_tracks)
    agc = alphagenome_sub.add_parser("chr15-local", help="Predicoes locais AlphaGenome para chr15/1000G")
    agc.add_argument("--config", "-c", type=Path, required=True)
    agc.add_argument("--sample", default=None)
    agc.add_argument("--ref-fasta", type=Path, default=None)
    agc.add_argument("--vcf", type=Path, default=None)
    agc.add_argument("--output-dir", type=Path, default=None)
    agc.add_argument("--outputs", default=None)
    agc.add_argument("--shard-index", type=int, default=None)
    agc.add_argument("--num-shards", type=int, default=None)
    agc.add_argument("--window-shard-index", type=int, default=None)
    agc.add_argument("--num-window-shards", type=int, default=None)
    agc.add_argument("--max-windows", type=int, default=None)
    agc.add_argument("--haplotype", choices=["H1", "H2"], default=None)
    agc.add_argument("--strand", choices=["plus", "minus"], default=None)
    agc.add_argument("--batch-size", type=int, default=None)
    agc.set_defaults(func=cmd_alphagenome_chr15_local)
    agp = alphagenome_sub.add_parser("predict-dataset", help="AlphaGenome predictions for every haplotype window of a canonical dataset")
    agp.add_argument("dataset_dir", type=Path)
    agp.add_argument("--outputs", default="RNA_SEQ", help="Comma separated among RNA_SEQ, CAGE, PROCAP, DNASE, ATAC, CHIP_HISTONE, CHIP_TF, SPLICE_SITES, SPLICE_SITE_USAGE, SPLICE_JUNCTIONS, CONTACT_MAPS, or 'all'")
    agp.add_argument("--ontology", default="", help="Ontology CURIEs, e.g. CL:1000458,UBERON:0002107")
    agp.add_argument("--all-tissues", action="store_true")
    agp.add_argument("--genes", default="")
    agp.add_argument("--samples", default="")
    agp.add_argument("--samples-file", type=Path, default=None)
    agp.add_argument("--haplotypes", default="H1,H2")
    agp.add_argument("--overwrite", action="store_true")
    agp.add_argument("--timeout", type=float, default=600.0)
    agp.add_argument("--max-attempts", type=int, default=3)
    agp.add_argument("--rate-limit-delay", type=float, default=0.0)
    agp.add_argument("--api-version", choices=("1", "2"), default="1", help="AlphaGenome generation; v2 costs one call per --ontology term")
    agp.add_argument("--track-filter", default=None, help="column=value pairs, 'observed' (the v2 default) or 'all'")
    agp.add_argument("--track-order", choices=("as_returned", "v1_compatible"), default="as_returned")
    agp.add_argument("--predictions-suffix", default=None, help="Write to predictions_<H><SUFFIX> (default: '' on v1, '_v2' on v2)")
    agp.add_argument("--expect-tracks", type=int, default=0, help="Abort unless each output stores exactly this many tracks")
    agp.add_argument("--no-resolve-conditions", action="store_true", help="Do not expand v2 ontology terms to composite conditions")
    agp.add_argument("--allow-inplace", action="store_true", help="Let a v2 run write into predictions_<H>")
    agp.add_argument("--min-free-gb", type=float, default=0.0, help="Stop cleanly (resumable) below this much free space")
    agp.set_defaults(func=cmd_alphagenome_predict_dataset)
    agcat = alphagenome_sub.add_parser("catalog", help="List every AlphaGenome output track and ontology term (JSON, optional CSV)")
    agcat.add_argument("--output", type=Path, default=Path("alphagenome_catalog.json"))
    agcat.add_argument("--csv", type=Path, default=None, help="Also write one row per track")
    agcat.set_defaults(func=cmd_alphagenome_catalog)
    from genomics.workflows.alphagenome import local_server

    agsrv = alphagenome_sub.add_parser("server", help="Run AlphaGenome on this machine's GPU (setup | start | check)", description=local_server.DESCRIPTION)
    local_server.add_arguments(agsrv)
    agsrv.set_defaults(func=cmd_alphagenome_server)

    discovery = subparsers.add_parser("discovery", help="Neurosymbolic discovery of longevity biomarkers (cohorts, verifier, agents)")
    discovery_sub = discovery.add_subparsers(dest="discovery_command", required=True)

    def _discovery_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=Path, default=None, help="Discovery config (default: configs/workflows/discovery/default.yaml)")

    dsc_prepare = discovery_sub.add_parser("prepare", help="Build a cohort: samples, family-aware split, ancestry PCs (+ a real phenotype table)")
    _discovery_args(dsc_prepare)
    dsc_prepare.add_argument("--vcf-dir", default=None, help="Directory of per-chromosome VCFs (overrides the config)")
    dsc_prepare.add_argument("--force", action="store_true", help="Rebuild an existing cohort")
    dsc_prepare.set_defaults(func=cmd_discovery_prepare)
    dsc_sim = discovery_sub.add_parser("simulate", help="Plant a semi-synthetic longevity phenotype (prepares the cohort first if needed)")
    _discovery_args(dsc_sim)
    dsc_sim.add_argument("--vcf-dir", default=None, help="Directory of per-chromosome VCFs (overrides the config)")
    dsc_sim.add_argument("--force", action="store_true", help="Rebuild the cohort before simulating")
    dsc_sim.set_defaults(func=cmd_discovery_simulate)
    dsc_verify = discovery_sub.add_parser("verify", help="Score a hypothesis (YAML/JSON): validity, knowledge edges, hold-out replication, reward")
    _discovery_args(dsc_verify)
    dsc_verify.add_argument("hypothesis", type=Path)
    dsc_verify.add_argument("--no-statistics", action="store_true", help="Validity and knowledge only (no hold-out tests)")
    dsc_verify.set_defaults(func=cmd_discovery_verify)
    dsc_base = discovery_sub.add_parser("baseline", help="Run the knowledge-guided gene-scan baseline policy")
    _discovery_args(dsc_base)
    dsc_base.set_defaults(func=cmd_discovery_baseline)
    dsc_agent = discovery_sub.add_parser("agent", help="Run LLM episodes against an OpenAI-compatible server (vLLM, SGLang, Ollama)")
    _discovery_args(dsc_agent)
    dsc_agent.add_argument("--base-url", default=None)
    dsc_agent.add_argument("--model", default=None)
    dsc_agent.add_argument("--episodes", type=int, default=None)
    dsc_agent.add_argument("--parallel", type=int, default=1, help="Episodes run concurrently (the server batches them)")
    dsc_agent.set_defaults(func=cmd_discovery_agent)
    dsc_schema = discovery_sub.add_parser("schema", help="Print the hypothesis JSON schema")
    dsc_schema.set_defaults(func=cmd_discovery_schema)
    dsc_hall = discovery_sub.add_parser("hallmarks", help="Print the hallmarks of aging and their GO/Reactome anchors")
    dsc_hall.set_defaults(func=cmd_discovery_hallmarks)

    genotype = subparsers.add_parser("genotype", help="Pipeline genotype_based_predictor")
    genotype_sub = genotype.add_subparsers(dest="genotype_command", required=True)
    gp_cache = genotype_sub.add_parser("prepare-cache")
    _add_genotype_config_args(gp_cache)
    gp_cache.set_defaults(func=cmd_genotype_prepare_cache)
    gp_split = genotype_sub.add_parser("split", help="Materializa split/cache e relatórios sem treinar")
    _add_genotype_config_args(gp_split)
    gp_split.set_defaults(func=cmd_genotype_split)
    gp_train = genotype_sub.add_parser("train")
    _add_genotype_config_args(gp_train)
    gp_train.set_defaults(func=cmd_genotype_train)
    gp_eval = genotype_sub.add_parser("evaluate")
    _add_genotype_config_args(gp_eval)
    gp_eval.add_argument("--checkpoint", default="best_accuracy")
    gp_eval.add_argument("--split", choices=["train", "val", "test"], default="test")
    gp_eval.add_argument("--experiment-dir", type=Path, default=None)
    gp_eval.add_argument("--output-name", default=None)
    gp_eval.set_defaults(func=cmd_genotype_evaluate)
    gp_test = genotype_sub.add_parser("test")
    _add_genotype_config_args(gp_test)
    gp_test.add_argument("--checkpoint", default="best_accuracy")
    gp_test.add_argument("--experiment-dir", type=Path, default=None)
    gp_test.add_argument("--output-name", default=None)
    gp_test.set_defaults(func=cmd_genotype_test)
    gp_search = genotype_sub.add_parser("search")
    _add_genotype_config_args(gp_search)
    gp_search.set_defaults(func=cmd_genotype_search)
    gp_stability = genotype_sub.add_parser("stability", help="Avalia estabilidade em dev com teste fixo")
    _add_genotype_config_args(gp_stability)
    gp_stability.set_defaults(func=cmd_genotype_stability)
    gp_ci = genotype_sub.add_parser("confidence-intervals")
    _add_genotype_config_args(gp_ci)
    gp_ci.add_argument("--checkpoint", default="best_accuracy")
    gp_ci.add_argument("--split", choices=["train", "val", "test"], default="test")
    gp_ci.add_argument("--experiment-dir", type=Path, default=None)
    gp_ci.add_argument("--output-name", default=None)
    gp_ci.set_defaults(func=cmd_genotype_confidence_intervals)
    gp_pca = genotype_sub.add_parser("pca-variance")
    _add_genotype_config_args(gp_pca)
    gp_pca.add_argument("--output", type=Path, required=True)
    gp_pca.add_argument("--json-output", type=Path, required=True)
    gp_pca.add_argument("--max-components", type=int, default=None)
    gp_pca.add_argument("--force", action="store_true")
    gp_pca.set_defaults(func=cmd_genotype_pca_variance)
    gp_compare = genotype_sub.add_parser("compare-aligned-signals", help="Compara sinais AlphaGenome alinhados usando apenas posicoes validas nos dois individuos")
    _add_genotype_config_args(gp_compare)
    gp_compare.add_argument("--cache-dir", type=Path, default=None)
    gp_compare.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["train"])
    gp_compare.add_argument("--sample-ids", nargs="*", default=None)
    gp_compare.add_argument("--max-samples", type=int, default=None)
    gp_compare.add_argument("--max-pairs", type=int, default=None)
    gp_compare.add_argument("--min-valid-positions", type=int, default=10)
    gp_compare.add_argument("--top-k", type=int, default=1000)
    gp_compare.add_argument("--effect-top-k", type=int, default=1000)
    gp_compare.add_argument("--effect-min-samples", type=int, default=10)
    gp_compare.add_argument("--effect-min-groups", type=int, default=2)
    gp_compare.add_argument("--write-all-position-effects", action="store_true")
    gp_compare.add_argument("--permutations", type=int, default=0)
    gp_compare.add_argument("--permutation-seed", type=int, default=13)
    gp_compare.add_argument("--reference-superpopulation", default=None)
    gp_compare.add_argument("--output-dir", type=Path, required=True)
    gp_compare.set_defaults(func=cmd_genotype_compare_aligned_signals)
    gp_workbench = genotype_sub.add_parser("workbench", help="Abre o visualizador interativo (alias de `genomics visualize`); --legacy abre o workbench antigo")
    gp_workbench.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    gp_workbench.add_argument("--runs-root", type=Path, default=DEFAULT_GENOTYPE_RUNS_ROOT)
    gp_workbench.add_argument("--consensus-dataset-dir", type=Path, default=DEFAULT_CONSENSUS_DATASET_DIR)
    gp_workbench.add_argument("--aligned-tsv-root", type=Path, default=None)
    gp_workbench.add_argument("--host", default="127.0.0.1")
    gp_workbench.add_argument("--port", type=int, default=None, help="Port (default: 8780; without --legacy the next free one if it is taken)")
    gp_workbench.add_argument("--pigmentation-config", type=Path, default=None)
    gp_workbench.add_argument("--pigmentation-lab-port", type=int, default=8781)
    gp_workbench.add_argument("--legacy", action="store_true", help="Launch the old multi-process workbench instead of the unified visualizer")
    gp_workbench.set_defaults(func=cmd_genotype_workbench)
    gp_sync = genotype_sub.add_parser("sync-bcftools-artifacts")
    gp_sync.add_argument("--source-dir", type=Path, default=DEFAULT_CONSENSUS_DATASET_DIR)
    gp_sync.add_argument("--target-dir", type=Path, default=DEFAULT_DATASET_DIR)
    gp_sync.add_argument("--link-mode", choices=["hardlink", "symlink", "copy"], default="hardlink")
    gp_sync.add_argument("--apply", action="store_true")
    gp_sync.add_argument("--sample-limit", type=int, default=None)
    gp_sync.add_argument("--genes", nargs="*", default=None)
    gp_sync.add_argument("--json", action="store_true")
    gp_sync.set_defaults(func=cmd_genotype_sync_bcftools)
    gp_single = genotype_sub.add_parser("single-gene-screen")
    _add_genotype_config_args(gp_single)
    gp_single.add_argument("--genes-file", type=Path, default=None)
    gp_single.add_argument("--genes", nargs="*", default=None)
    gp_single.add_argument("--output-root", type=Path, default=results_path("genotype_based_predictor", "single_gene_screen"))
    gp_single.add_argument("--run-name-prefix", default="single_gene")
    gp_single.add_argument("--split-by-ontology", action="store_true")
    gp_single.add_argument("--ontology", action="append", default=None)
    gp_single.add_argument("--force", action="store_true")
    gp_single.add_argument("--dry-run", action="store_true")
    gp_single.set_defaults(func=cmd_genotype_single_gene_screen)

    variant = subparsers.add_parser("variant", help="Pipeline variant_transformer_predictor")
    variant_sub = variant.add_subparsers(dest="variant_command", required=True)
    vt_mat = variant_sub.add_parser("materialize")
    vt_mat.add_argument("--output-dir", type=Path, default=None)
    vt_mat.add_argument("--dataset-dir", type=Path, default=None)
    vt_mat.add_argument("--dataset-id", default=None)
    vt_mat.add_argument("--regions-bed", type=Path, default=None)
    vt_mat.add_argument("--genes", nargs="*", default=None)
    vt_mat.add_argument("--samples-metadata", type=Path, default=None)
    vt_mat.add_argument("--vcf-pattern", default=None)
    vt_mat.add_argument("--vcf-root-dir", default=None)
    vt_mat.add_argument("--target", default="superpopulation")
    vt_mat.add_argument("--classes", nargs="+", default=None)
    vt_mat.add_argument("--l-max", type=int, default=16)
    vt_mat.add_argument("--max-indel-size", type=int, default=50)
    vt_mat.add_argument("--sample-batch-size", type=int, default=128)
    vt_mat.add_argument("--train-split", type=float, default=0.7)
    vt_mat.add_argument("--val-split", type=float, default=0.15)
    vt_mat.add_argument("--test-split", type=float, default=0.15)
    vt_mat.add_argument("--random-seed", type=int, default=13)
    vt_mat.add_argument("--family-split-mode", choices=["family_aware", "ignore"], default="family_aware")
    vt_mat.add_argument("--max-samples", type=int, default=None)
    vt_mat.add_argument("--central-window-size", type=int, default=None)
    vt_mat.set_defaults(func=cmd_variant_materialize)
    vt_train = variant_sub.add_parser("train")
    _add_variant_config_args(vt_train)
    vt_train.set_defaults(func=cmd_variant_train)
    vt_eval = variant_sub.add_parser("evaluate")
    _add_variant_config_args(vt_eval)
    vt_eval.add_argument("--checkpoint", default="best_accuracy")
    vt_eval.add_argument("--split", choices=["train", "val", "test"], default="test")
    vt_eval.add_argument("--experiment-dir", type=Path, default=None)
    vt_eval.set_defaults(func=cmd_variant_evaluate)
    vt_counts = variant_sub.add_parser("analyze-counts")
    vt_counts.add_argument("processed_dir", type=Path)
    vt_counts.add_argument("--central-window-size", type=int, default=32768)
    vt_counts.add_argument("--output-dir", type=Path, default=None)
    vt_counts.set_defaults(func=cmd_variant_analyze_counts)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


def cli_main() -> int:
    return main()


if __name__ == "__main__":
    raise SystemExit(main())
