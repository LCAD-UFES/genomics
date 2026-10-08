# Longevity Biomarker Discovery

| | |
|---|---|
| CLI | `genomics discovery prepare \| simulate \| verify \| baseline \| agent \| schema \| hallmarks` |
| Code | `src/genomics/discovery/` |
| Config | `configs/workflows/discovery/default.yaml` (`genomics config describe discovery`) |
| Tests | `tests/test_discovery.py` (offline: fake knowledge bases, in-memory genotypes, mock LLM server) |

The end goal of the repository is a **neurosymbolic pipeline that autonomously proposes genetic biomarkers of human
longevity**. To count, a biomarker has to replicate in a cohort, and it has to be consistent with prior knowledge: Gene Ontology,
Reactome, KEGG, STRING, GTEx, VEP/AlphaMissense and the hallmarks of aging. This component is the environment for that
search:

- a **typed hypothesis language**;
- a deterministic **symbolic verifier** that turns a hypothesis into a reward;
- the **tools** a policy may call;
- **semi-synthetic cohorts**, where the truth is known;
- a **conventional baseline**;
- an **LLM agent loop** over any OpenAI-compatible server.

Training the LLM with reinforcement learning is the next stage (see [Roadmap](#roadmap)). That stage only makes sense once
the reward can be trusted, and this component is built to test the reward.

## Why neurosymbolic, and why an LLM

```text
            ┌────────────── policy (LLM, or the scripted baseline) ──────────────┐
            │ reads the task, plans, calls tools, writes a typed hypothesis      │
            └───────┬─────────────────────────────────────────────▲─────────────┘
                    │ tool calls                                  │ observations
   ┌────────────────▼───────────────────────┐    ┌────────────────┴─────────────────────┐
   │ tools (discovery fold only)            │    │ symbolic verifier                     │
   │ scan_gene / scan_pathway / test_variants│    │ 1 validity: every id resolves         │
   │ gene_info, find_pathways, pathway_genes │    │ 2 knowledge: each edge vs databases   │
   │ annotate_variants (VEP, AlphaMissense,  │    │ 3 statistics: sealed hold-out fold,   │
   │   GTEx), string_partners, hallmarks     │    │   one-sided, alpha-investing          │
   │ check_hypothesis (no statistics)        │    │ 4 novelty: not in GenAge/LongevityMap │
   └─────────────────────────────────────────┘    └────────────────┬─────────────────────┘
                                                                    ▼ reward
```

The neural part is the policy. It brings what no closed-form method has: a prior over biology, read from the literature, and
the ability to plan which pathways, genes and variants are worth the budget. The symbolic part is everything that decides the
reward. That part never trusts the policy's prose: identifiers must resolve, edges are checked against databases, and
statistics are computed on data the policy never sees. An LLM judge would reward plausible text, which a symbolic verifier
cannot be talked into. A network trained from scratch could learn neither the prior nor the tool use, so the from-scratch
models in this repository (genotype CNN, variant transformer, SNP ancestry) are better used as **tools** than as the
policy.

## Hypothesis language

```yaml
title: IGF1R-pathway variants and longevity
biomarkers:                       # most confident first: tested in this order
  - variant: chr1:114721368:G:A   # chrN:pos:ref:alt, as the cohort tools report it
    gene: NRAS                    # approved HGNC symbol
    effect_allele: A              # REF or ALT
    direction: increases_longevity  # or decreases_longevity
mechanism:                        # typed edges, each checked by the verifier
  - {subject: chr1:114721368:G:A, relation: in_gene, object: NRAS}
  - {subject: NRAS, relation: member_of, object: R-HSA-2428924}
  - {subject: R-HSA-2428924, relation: part_of_hallmark, object: deregulated_nutrient_sensing}
```

`genomics discovery schema` prints the JSON schema (used for tool calling). Entities are variants, HGNC symbols, `GO:nnnnnnn`,
`R-HSA-n` (Reactome), `hsannnnn` (KEGG) and the twelve hallmark ids (`genomics discovery hallmarks`).

## The verifier and the reward

| Relation | Supported when | Contradicted when |
|---|---|---|
| `in_gene` | variant within 50 kb of the gene body (Ensembl) | farther away / other chromosome |
| `alters_protein` | VEP: coding consequence in that gene (AlphaMissense reported) | VEP: no coding consequence |
| `regulates_expression` | GTEx v8: significant eQTL for that gene | never (absence is not evidence) |
| `member_of` | gene in the GO term (incl. descendants) / Reactome pathway (incl. sub-pathways) / KEGG pathway | gene not in the set |
| `interacts_with` | STRING combined score ≥ 0.4 | never |
| `part_of_hallmark` | gene in the hallmark's GO/Reactome anchors, or ≥ 20 % overlap | < 5 % overlap |

The reward is:

```text
reward = 0 (or reward.invalid)   if any identifier does not resolve
       = w_stat · S  +  w_kg · K · S  +  w_novel · N  −  w_cost · queries_used / budget
```

- **S, statistics.** The biomarkers are tested on the **sealed hold-out fold**, one-sided (the direction is pre-registered), in the
  submitted order, with ancestry PCs and sex as covariates. The tests run under **alpha-investing** (Foster & Stine 2008:
  online mFDR ≤ α, each level capped at α). With *r* replicated out of *t* tested and target *T* (default 5),
  S = min(1, r/T) · √(r/t).
- **K, knowledge.** The mean chain score over biomarkers: 1 when supported edges lead variant → gene → … → hallmark, ½ when only
  variant → gene is supported. Then 0.5 × the share of contradicted edges is subtracted. K is multiplied by S, so a hypothesis
  that recites known biology without hold-out support earns nothing.
- **N, novelty.** Replicated biomarkers whose variant → gene link is supported and whose gene is in neither GenAge nor
  LongevityMap (significant associations).

The twelve hallmarks (López-Otín et al., *Cell* 2023) are anchored to GO processes and Reactome pathways in
`src/genomics/discovery/hallmarks.py`. That table is the hand-curated part of the prior and is meant to be reviewed.
Dysbiosis has no human-gene anchor and can never be supported.

## Tools

| Tool | Cost | Returns |
|---|---|---|
| `cohort_info` | – | size, phenotype, ancestry mix, chromosomes, budget |
| `search_genes`, `gene_info` | – | HGNC symbols; location, GenAge/LongevityMap status, Reactome, KEGG, GO BP, hallmarks |
| `find_pathways`, `pathway_genes`, `hallmarks`, `string_partners` | – | identifiers and gene sets |
| `annotate_variants` | – | VEP consequences with AlphaMissense, GTEx eQTLs, rsIDs |
| `scan_gene` | 1 | discovery-fold association of every common variant in gene ± 10 kb (score tests) |
| `scan_pathway` | 1 per gene | gene-level scan (best variant, Bonferroni within the gene) |
| `test_variants` | 1 | association plus allele frequency by superpopulation (a confounding check) |
| `check_hypothesis` | 6 per episode | validity and edge verdicts, no statistics |
| `submit_hypothesis` | ends the episode | reward and components |

`adjust_for_ancestry: false` is allowed on the statistical tools, which is deliberate: a policy can check for confounding, and
it can also fall for it.

## Cohorts

`genomics discovery prepare` builds a cohort directory:

- `cohort.json` and `samples.tsv`, the policy-visible part;
- `phenotype.discovery.tsv`, the discovery fold's phenotype;
- `sealed/phenotype.holdout.tsv`, which only the verifier reads;
- `genotypes/`, a per-region dosage cache.

By default the cohort is built from the 1000 Genomes high-coverage panel:
- **samples:** founders only (2,598 of the 3,202 samples);
- **split:** 40 % hold-out, whole families per fold, stratified by superpopulation;
- **covariates:** 10 ancestry PCs from up to 400 evenly spaced common SNPs per chromosome (chr1–22).

Genotypes are read on demand from the per-chromosome VCFs with `bcftools`.

**Semi-synthetic cohorts** (`genomics discovery simulate`). 1000 Genomes has no longevity phenotype, and a proxy label is what
sank the pigmentation experiment (`notebooks/REPORT.md` §2, §14). Until a real cohort is available, the loop is therefore
tested where the truth is known:
- **planted variants:** causal variants go into genes of one pathway (default: Reactome *IGF1R signaling cascade*). Half are in
  known longevity genes, half are not;
- **confounder:** a liability shift by superpopulation (EAS +, AFR −), so variants that differ by ancestry look associated
  unless ancestry is modelled;
- **sealed truth:** the truth goes to `sealed/truth.json`. The reward never reads it; it is used only to report gene
  recall/precision and direction accuracy next to the reward.

**Real cohorts.** Point `cohort.samples_table` at the sample table, `cohort.phenotype_table` at a `sample, phenotype` TSV and
`cohort.vcf_dir` at the VCFs, set `simulation: null`, and run `genomics discovery prepare`. A binary phenotype means 1 =
long-lived. `kind: quantitative` works too (linear models), e.g. age at death.

## First results (2026-10-07)

Default config: IGF1R signaling cascade, 6 causal variants (HRAS, PDPK1, IGF2 known; FGF4, FGF10, NRAS novel), h2 = 0.15,
c2 = 0.05, 1,552 discovery / 1,046 hold-out samples, budget 60 queries.

| Policy | Reward | Hold-out replicated | Planted genes found | Note |
|---|---|---|---|---|
| Oracle (the planted variants and their true chains) | 1.65 | 6 / 6 | 6 / 6 | upper bound |
| Ancestry shortcut (unadjusted scans of the MTOR anchor, top 5) | 0.00 | 0 / 5 | 0 | discovery p ≈ 1e-5 unadjusted; hold-out one-sided p 0.11–0.87; knowledge K = 1.0 still earns nothing |
| Baseline, all hallmark anchors (smallest first) | 0.00 | – | 0 | budget spent on Inflammasomes and MTOR; nothing passes BH, abstains |
| Baseline given the planted pathway | 0.46 | 2 / 3 | 3 / 6 (precision 1.0) | HRAS, NRAS, FGF10, directions all correct |
| Directions flipped / an unknown identifier | 0.00 | 0 | – | gated |

So the reward separates the cases it has to. Confounded hits and recited biology earn nothing, and invalid identifiers are
gated. A conventional scan earns something only when told where to look, so a policy has to work out *which* pathway is worth the budget,
which is the job an LLM's prior is for. On a DGX Spark, building the cohort takes ~85 s (PCA) and a 51-gene pathway scan ~10 s.

## Running it

```bash
genomics data ensure-1kg-vcf --chromosomes all        # once (~31 GB), or pass --vcf-dir DIR below
genomics discovery simulate                            # cohort + planted phenotype (results/discovery/cohorts/...)
genomics discovery baseline                            # the bar to beat
genomics discovery verify my_hypothesis.yaml           # reward breakdown (+ recovery of the truth)
```

**A small model first.** Any OpenAI-compatible server with tool calling works. The default is Qwen3.8-27B in FP8
(~31 GB of weights), served by vLLM on one DGX Spark:

```bash
scripts/env/install_vllm.sh --download    # conda env "vllm" with vLLM 0.31.0 + the weights
scripts/ops/serve_llm.sh                  # http://127.0.0.1:8000/v1, tool calling (qwen3_xml), reasoning parser qwen3, MTP
genomics discovery agent --episodes 8 --parallel 4
```

`serve_llm.sh` follows the [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B), adapted to the Spark: it serves text only
(`--language-model-only`) with an FP8 KV cache, a 64k context and `--gpu-memory-utilization 0.55`. That cap matters because the
128 GB are shared with the CPU, the visualizer and the AlphaGenome server. Multi-token-prediction speculative decoding is on by default (`--no-mtp` turns it off), and `MODEL=...`, `PORT=...` and `GPU_MEMORY_UTILIZATION=...` override the defaults.

Measured on one DGX Spark (GB10, driver 580, CUDA 13.0, vLLM 0.31.0, torch 2.13.0+cu130, 2026-10-07):

| | |
|---|---|
| Weights | 27.6 GiB; loading takes ~3 min from disk |
| Start-up | ~7 min in total: loading, kernel JIT for sm_121, CUDA graphs |
| KV cache | 34 GiB = ~975k tokens (about 14 concurrent 64k-token requests); with MTP 30.7 GiB = ~693k tokens (about 10) |
| Decoding | 7.9 tokens/s per request without MTP; with MTP (3 draft tokens, mean acceptance ~2.5): 13.8 tokens/s, and 50 tokens/s in total with 4 concurrent requests |
| One episode | thinking off: 34 turns; thinking on: ~3,500 reasoning tokens per turn, so 4–5 h per episode without MTP. Run episodes in parallel |

Kernels are JIT-compiled for sm_121, which needs `ninja` and `nvcc`; `serve_llm.sh` puts the env and `/usr/local/cuda` on
`PATH`. Ollama works as well
(`--base-url http://localhost:11434/v1`).

MoE models with few active parameters (e.g. Qwen3-30B-A3B) suit the Spark's memory bandwidth. A large model such as DeepSeek
V4 Flash (284B total, ~13B active) needs 2–3 Sparks per replica and is the last step, not the first. Every episode is appended to
`results/discovery/runs/*.jsonl`: messages, tool calls and the verifier's result, with recovery of the truth for semi-synthetic
cohorts.

## Roadmap

1. **Prompted small models.** Run groups of episodes (`--episodes 8`) with 8B–30B models, then read the logs: which tools
   they use, where they fail (invalid ids, confounding, budget). Tighten the tool descriptions before training anything.
2. **Benchmark suite.** Planted pathways that are *not* hallmark anchors (the baseline is favoured when they are),
   polygenic background, rarer variants, quantitative phenotypes, several seeds. Report reward next to truth recovery: RL is
   only safe if the two move together.
3. **Rejection-sampling SFT.** Keep the verifier-approved trajectories (e.g. of a larger teacher such as DeepSeek V4 Flash)
   and fine-tune the small student on them.
4. **GRPO** (TRL or verl) with LoRA on the student, groups of episodes per cohort, with this verifier as the reward function.
   Hold out cohorts *and* pathways, so the policy is evaluated on biology it was not rewarded for.
5. **More tools:** AlphaGenome variant effects (`visualizer.alphagenome.predict_cached`; the local server on a Spark),
   ESMFold/AlphaFold structure changes, the gene products of `visualizer/products.py`, fine-mapping, and the genotype
   CNN as a learned scorer.
6. **Real cohorts and replication:** a longevity cohort with genotypes (centenarian / long-lived-family studies, or Brazilian
   elderly cohorts), plus published longevity and parental-lifespan GWAS summary statistics as an external replication term.

**Caveats.**
- **Annotation bias.** The knowledge term favours well-studied genes. That is why only contradictions are penalized and
  missing evidence is not.
- **The LLM has read the literature.** Rediscovering APOE or FOXO3 proves little, so novelty is rewarded separately, and
  truth recovery in semi-synthetic cohorts is the honest test.
- **KEGG** is free for academic use only. Reactome (CC0) and GO carry most of the verification.
