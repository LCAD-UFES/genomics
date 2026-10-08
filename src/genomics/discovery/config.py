"""Typed configuration of the discovery workflow (``configs/workflows/discovery/``)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from genomics.core.config_io import load_yaml


class PhenotypeConfig(BaseModel):
    name: str = "long_lived"
    """Phenotype name shown to the policy."""
    kind: Literal["binary", "quantitative"] = "binary"
    """binary: 1 = long-lived, 0 = not; quantitative: e.g. age at death, higher = longer-lived."""
    description: str = "Semi-synthetic longevity status planted on 1000 Genomes genotypes"
    """Shown to the policy in the task description."""


class CohortConfig(BaseModel):
    dir: str = "discovery/cohorts/semi_synthetic_igf1r"
    """Cohort directory; relative paths are under the results root (GENOMICS_RESULTS_ROOT, default results/)."""
    name: str = "semi_synthetic_igf1r"
    """Cohort name."""
    dataset_id: str = "1kg_high_coverage"
    """Registered dataset whose raw_variants/vcf_chromosomes/ holds the per-chromosome VCFs."""
    vcf_dir: Optional[str] = None
    """Override the VCF directory (or pass --vcf-dir); files must follow vcf_name."""
    vcf_name: str = "1kGP_high_coverage_Illumina.{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
    """Per-chromosome VCF file name with a {chrom} placeholder."""
    chromosomes: List[str] = Field(default_factory=lambda: [f"chr{i}" for i in range(1, 23)])
    """Chromosomes with genotypes (PCA markers and every scan)."""
    samples_table: Optional[str] = None
    """Sample table (SampleID/FamilyID/FatherID/MotherID/Sex/Population/Superpopulation); default: the 1000 Genomes pedigree."""
    phenotype_table: Optional[str] = None
    """Real cohorts: TSV with sample and phenotype columns. Left empty for semi-synthetic cohorts."""
    founders_only: bool = True
    """Drop samples whose parent is also in the cohort."""
    holdout_fraction: float = 0.4
    """Share of samples (whole families, per superpopulation) in the sealed hold-out fold."""
    seed: int = 13
    """Split seed."""
    pcs: int = 10
    """Ancestry principal components used as covariates."""
    pca_markers_per_chromosome: int = 400
    """Evenly spaced common SNPs per chromosome for the PCA."""
    covariates: Optional[List[str]] = None
    """Covariates of every test; default PC1..PCk + sex. 'superpopulation' adds indicator columns."""
    bcftools: Optional[str] = None
    """bcftools executable; default: found on PATH or in the active conda env."""
    phenotype: PhenotypeConfig = Field(default_factory=PhenotypeConfig)
    """Phenotype description."""


class SimulationConfig(BaseModel):
    pathway: str = "R-HSA-2428924"
    """Reactome / GO / KEGG id whose genes receive the causal variants (default: IGF1R signaling cascade)."""
    n_causal_genes: int = 6
    """Number of genes with a planted causal variant."""
    known_fraction: float = 0.5
    """Share of causal genes drawn from known longevity genes (GenAge / LongevityMap)."""
    h2: float = 0.15
    """Liability variance explained by the causal variants."""
    c2: float = 0.05
    """Liability variance explained by the ancestry confounder."""
    confounder: Dict[str, float] = Field(default_factory=lambda: {"EAS": 1.0, "AFR": -0.5})
    """Liability shift per superpopulation (rescaled to variance c2)."""
    prevalence: float = 0.3
    """Share of samples coded long-lived (binary phenotype)."""
    min_maf: float = 0.05
    """Minimum cohort MAF of a causal variant."""
    seed: int = 7
    """Simulation seed."""


class EnvironmentConfig(BaseModel):
    query_budget: int = 60
    """Statistical queries per episode (scan_gene = 1, scan_pathway = 1 per gene, test_variants = 1)."""
    max_check_calls: int = 6
    """check_hypothesis calls per episode."""
    scan_min_maf: float = 0.05
    """Minimum discovery-fold MAF of scanned variants."""
    scan_flank: int = 10000
    """bp around the gene body in scans."""
    max_pathway_genes: int = 60
    """Most genes one scan_pathway call scans."""


class RewardConfig(BaseModel):
    statistics: float = 1.0
    """Weight of hold-out replication."""
    knowledge: float = 0.5
    """Weight of knowledge consistency (multiplied by the statistics score)."""
    novelty: float = 0.25
    """Weight of replicated, linked genes absent from GenAge / LongevityMap."""
    cost: float = 0.1
    """Penalty per full query budget used."""
    invalid: float = 0.0
    """Reward of an invalid hypothesis."""
    target_biomarkers: int = 5
    """Replications needed for full statistical credit."""
    alpha: float = 0.05
    """mFDR level of the alpha-investing hold-out tests."""
    flank: int = 50000
    """in_gene edges: maximum distance from the gene body."""
    min_maf: float = 0.01
    """Biomarkers rarer than this in the cohort are invalid."""


class AgentSettings(BaseModel):
    base_url: str = "http://localhost:8000/v1"
    """OpenAI-compatible endpoint (vLLM, SGLang, llama.cpp, Ollama)."""
    model: str = "Qwen/Qwen3.8-27B-FP8"
    """Model name as the server knows it."""
    api_key_env: str = "OPENAI_API_KEY"
    """Environment variable holding the API key, if the server needs one."""
    temperature: float = 0.6
    """Sampling temperature."""
    max_tokens: int = 8192
    """Max tokens per reply."""
    max_turns: int = 40
    """Max assistant turns per episode."""
    max_tool_chars: int = 6000
    """Tool results are truncated to this many characters."""
    keep_full_results: int = 6
    """Only the latest tool results are sent in full; older ones are shortened (context budget)."""
    old_result_chars: int = 600
    """Length of a shortened older tool result."""
    enable_thinking: Optional[bool] = None
    """Qwen3-style templates: false turns the reasoning off (much faster); null leaves the model's default."""
    timeout: float = 3600.0
    """Seconds to wait for one reply (a long reasoning turn on one DGX Spark takes ~15-20 min)."""
    episodes: int = 1
    """Episodes per run (independent samples: a GRPO group)."""
    log_dir: str = "discovery/runs"
    """Episode logs (JSONL); relative paths are under the results root."""


class KnowledgeSettings(BaseModel):
    cache_dir: Optional[str] = None
    """Cache of knowledge-base responses; default results/cache/discovery."""
    offline: bool = False
    """Serve cached responses only."""


class DiscoveryConfig(BaseModel):
    cohort: CohortConfig = Field(default_factory=CohortConfig)
    """Cohort construction and location."""
    simulation: Optional[SimulationConfig] = Field(default_factory=SimulationConfig)
    """Semi-synthetic phenotype; null for a real cohort (then set cohort.phenotype_table)."""
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    """Tool budgets."""
    reward: RewardConfig = Field(default_factory=RewardConfig)
    """Reward weights."""
    agent: AgentSettings = Field(default_factory=AgentSettings)
    """LLM policy."""
    knowledge: KnowledgeSettings = Field(default_factory=KnowledgeSettings)
    """Knowledge-base cache."""


def load_config(config_path: Path) -> DiscoveryConfig:
    return DiscoveryConfig.model_validate(load_yaml(Path(config_path)) or {})


def results_dir(value: str) -> Path:
    from genomics.workspace import results_root

    path = Path(value).expanduser()
    return path if path.is_absolute() else results_root() / path
