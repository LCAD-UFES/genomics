"""Entry points behind ``genomics discovery ...``: build cohorts, run policies, verify hypotheses."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from genomics.discovery.config import DiscoveryConfig, results_dir


def knowledge_for(cfg: DiscoveryConfig):
    from genomics.discovery.knowledge import LongevityKnowledge

    cache = Path(cfg.knowledge.cache_dir).expanduser() if cfg.knowledge.cache_dir else None
    return LongevityKnowledge.default(cache, offline=cfg.knowledge.offline)


def vcf_pattern(cfg: DiscoveryConfig, vcf_dir: Optional[str] = None) -> str:
    from genomics.core.raw_variants import raw_variant_chromosome_dir

    directory = Path(vcf_dir or cfg.cohort.vcf_dir or raw_variant_chromosome_dir(cfg.cohort.dataset_id)).expanduser()
    return str(directory / cfg.cohort.vcf_name)


def check_vcfs(pattern: str, chromosomes) -> None:
    missing = [c for c in chromosomes if not Path(pattern.format(chrom=c)).exists()]
    if missing:
        raise SystemExit(
            f"Missing VCFs for {', '.join(missing)} (pattern {pattern}).\n"
            "Download them with `genomics data ensure-1kg-vcf --chromosomes all`, pass --vcf-dir, or restrict cohort.chromosomes."
        )


def prepare(cfg: DiscoveryConfig, vcf_dir: Optional[str] = None, force: bool = False) -> Path:
    """Build the cohort (samples, split, PCs); attach the phenotype table of a real cohort."""
    from genomics.discovery.cohort import attach_phenotype, Cohort, kg_sample_table, normalize_samples, prepare_cohort, read_table

    root = results_dir(cfg.cohort.dir)
    if (root / "cohort.json").exists() and not force:
        print(f"Cohort already prepared: {root} (use --force to rebuild)")
        return root
    pattern = vcf_pattern(cfg, vcf_dir)
    check_vcfs(pattern, cfg.cohort.chromosomes)
    knowledge = knowledge_for(cfg)
    rows = read_table(Path(cfg.cohort.samples_table)) if cfg.cohort.samples_table else kg_sample_table(knowledge.remote)
    samples = normalize_samples(rows, founders_only=cfg.cohort.founders_only)
    started = time.time()
    cohort = prepare_cohort(root, samples, pattern, name=cfg.cohort.name, chromosomes=cfg.cohort.chromosomes,
                            phenotype=cfg.cohort.phenotype.model_dump(), holdout_fraction=cfg.cohort.holdout_fraction,
                            seed=cfg.cohort.seed, pcs=cfg.cohort.pcs, pca_markers_per_chromosome=cfg.cohort.pca_markers_per_chromosome,
                            covariates=cfg.cohort.covariates, bcftools=cfg.cohort.bcftools, progress=print)
    if cfg.cohort.phenotype_table:
        table = read_table(Path(cfg.cohort.phenotype_table))
        attach_phenotype(cohort, {r["sample"]: float(r["phenotype"]) for r in table if r.get("phenotype") not in (None, "", "NA")})
    print(f"Prepared {len(cohort.samples)} samples in {time.time() - started:.0f} s: {root}")
    return root


def simulate(cfg: DiscoveryConfig, vcf_dir: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
    from genomics.discovery.cohort import Cohort
    from genomics.discovery.simulate import simulate_phenotype

    if cfg.simulation is None:
        raise SystemExit("This config has no 'simulation' section.")
    root = prepare(cfg, vcf_dir, force=force)
    sim = cfg.simulation
    truth = simulate_phenotype(Cohort(root), knowledge_for(cfg), pathway=sim.pathway, n_causal_genes=sim.n_causal_genes,
                               known_fraction=sim.known_fraction, h2=sim.h2, confounder=sim.confounder, c2=sim.c2,
                               prevalence=sim.prevalence, min_maf=sim.min_maf, seed=sim.seed, progress=print)
    print(f"Planted {len(truth['causal'])} causal variants in {truth['pathway_name']} ({truth['pathway']}); truth sealed in {root / 'sealed'}")
    return truth


def environment(cfg: DiscoveryConfig, log_name: Optional[str] = None):
    from genomics.discovery.cohort import Cohort
    from genomics.discovery.environment import DiscoveryEnv, EnvConfig
    from genomics.discovery.verifier import RewardWeights

    env_cfg = EnvConfig(**cfg.environment.model_dump(), weights=RewardWeights(**cfg.reward.model_dump()))
    log = results_dir(cfg.agent.log_dir) / log_name if log_name else None
    return DiscoveryEnv(Cohort(results_dir(cfg.cohort.dir)), knowledge_for(cfg), env_cfg, log_path=log)


def truth_report(env, hypothesis_dict: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    from genomics.discovery.cohort import SealedHoldout
    from genomics.discovery.hypothesis import parse_hypothesis
    from genomics.discovery.simulate import evaluate_against_truth

    if not hypothesis_dict:
        return None
    truth = SealedHoldout(env.cohort).truth()
    return evaluate_against_truth(parse_hypothesis(hypothesis_dict), truth, env.cohort) if truth else None


def run_baseline(cfg: DiscoveryConfig) -> Dict[str, Any]:
    from genomics.discovery.baseline import run_baseline as baseline

    env = environment(cfg, "baseline.jsonl")
    out = baseline(env)
    out["truth"] = truth_report(env, out.get("submitted"))
    env.save({"policy": "baseline", "truth": out["truth"]})
    return out


def run_agent(cfg: DiscoveryConfig, episodes: Optional[int] = None, parallel: int = 1) -> Dict[str, Any]:
    """Run ``episodes`` independent episodes, ``parallel`` at a time (the server batches them: on one DGX
    Spark four concurrent episodes cost about as much wall time as one). One JSONL log per episode."""
    from concurrent.futures import ThreadPoolExecutor

    from genomics.discovery.agent import AgentConfig, run_episode

    settings = cfg.agent.model_dump()
    n = int(episodes or settings["episodes"])
    settings.pop("episodes", None)
    settings.pop("log_dir", None)
    agent_cfg = AgentConfig(**settings)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = agent_cfg.model.replace("/", "_")

    def one(i: int) -> Dict[str, Any]:
        env = environment(cfg, f"agent-{name}-{stamp}-e{i:02d}.jsonl")
        episode = run_episode(env, agent_cfg)
        row = {"episode": i, "reward": episode["reward"], "submitted": episode["submitted"], "queries_used": episode["queries_used"],
               "seconds": episode["seconds"], "error": episode["error"], "log": str(env.log_path),
               "truth": truth_report(env, (env.result or {}).get("hypothesis"))}
        print(json.dumps(row, default=str), flush=True)
        return row

    with ThreadPoolExecutor(max_workers=max(1, int(parallel))) as pool:
        rows = list(pool.map(one, range(n)))
    return {"log_dir": str(results_dir(cfg.agent.log_dir)), "episodes": rows}


def verify(cfg: DiscoveryConfig, hypothesis_path: Path, statistics: bool = True) -> Dict[str, Any]:
    from genomics.core.config_io import load_yaml
    from genomics.discovery.hypothesis import parse_hypothesis

    payload = load_yaml(hypothesis_path) if hypothesis_path.suffix in (".yaml", ".yml") else json.loads(hypothesis_path.read_text(encoding="utf-8"))
    env = environment(cfg)
    hyp = parse_hypothesis(payload)
    result = env.verifier.verify(hyp, statistics=statistics).to_dict()
    if statistics and result["valid"]:
        result["truth"] = truth_report(env, hyp.to_dict())
    return result
