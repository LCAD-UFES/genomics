"""Discovery workflow: hypothesis language, statistics, cohort split, verifier, environment and agent loop.

Everything here runs offline: knowledge bases are replaced by :class:`FakeKnowledge` and genotypes by
an in-memory source, so neither network access nor bcftools is needed.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from genomics.discovery.agent import AgentConfig, run_episode, tool_calls_of
from genomics.discovery.cohort import Cohort, RegionGenotypes, attach_phenotype, family_split, normalize_samples, principal_components, write_tsv
from genomics.discovery.environment import DiscoveryEnv, EnvConfig
from genomics.discovery.hypothesis import entity_kind, json_schema, normalize_variant, parse_hypothesis
from genomics.discovery.simulate import evaluate_against_truth
from genomics.discovery.stats import AlphaInvesting, association, score_tests
from genomics.discovery.verifier import RewardWeights, Verifier

CAUSAL = "chr15:1000:A:G"
NULL = "chr15:2000:C:T"
OTHER = "chr15:3000:G:A"


# ----------------------------------------------------------------------------- fixtures
class FakeKnowledge:
    """The subset of LongevityKnowledge the verifier and environment use, with a tiny world."""

    genes = {"IGF1R": ("chr15", 900, 1500), "NULLG": ("chr15", 1900, 2100), "FOXO3": ("chr6", 10, 20)}
    pathways = {"R-HSA-2428924": ("IGF1R signaling cascade", {"IGF1R", "IRS1"})}
    hallmark = {"deregulated_nutrient_sensing": {"IGF1R", "IRS1", "FOXO3"}}

    class kb:  # noqa: N801 - mimics the attribute of the real facade
        @staticmethod
        def go_search(query, limit=15):
            return []

    def resolve_gene(self, symbol):
        return symbol if symbol in self.genes or symbol == "IRS1" else None

    def entity_exists(self, entity, kind):
        if kind == "reactome":
            return entity in self.pathways
        if kind == "hallmark":
            return entity in self.hallmark or entity in ("genomic_instability",)
        return kind == "gene" and self.resolve_gene(entity) is not None

    def entity_name(self, entity, kind):
        return self.pathways.get(entity, (entity, set()))[0]

    def gene_location(self, symbol):
        if symbol not in self.genes:
            return None
        chrom, start, end = self.genes[symbol]
        return {"chrom": chrom, "start": start, "end": end, "strand": 1, "biotype": "protein_coding"}

    def gene_locations(self, symbols):
        return {s: self.gene_location(s) for s in symbols}

    def members(self, entity, kind):
        if kind == "gene":
            return {entity}
        if kind == "reactome":
            return set(self.pathways.get(entity, ("", set()))[1])
        if kind == "hallmark":
            return self.hallmark_genes(entity)
        return set()

    def hallmark_genes(self, hallmark):
        return set(self.hallmark.get(hallmark, set()))

    def hallmarks_of(self, symbol):
        return [h for h, genes in self.hallmark.items() if symbol in genes]

    def string_score(self, a, b):
        return 0.99 if {a, b} == {"IGF1R", "IRS1"} else 0.0

    def eqtls(self, variant):
        return [{"gene": "IGF1R", "tissue": "Liver", "nes": 0.3, "p": 1e-8}] if variant == CAUSAL else []

    def variant_consequences(self, variants):
        return {v: {"most_severe": "missense_variant" if v == CAUSAL else "intron_variant",
                    "genes": {"IGF1R": {"consequences": ["missense_variant"] if v == CAUSAL else ["intron_variant"], "coding": v == CAUSAL,
                                        "alphamissense": {"score": 0.8, "class": "likely_pathogenic"} if v == CAUSAL else None}}} for v in variants}

    def known_longevity_gene(self, symbol):
        known = symbol == "FOXO3"
        return {"known": known, "genage": known, "genage_why": "", "longevity_map_significant": 0}

    def search_genes(self, query, limit=15):
        return [{"symbol": g, "name": g, "match": "symbol"} for g in self.genes if query.upper() in g]

    def reactome(self):
        return self.pathways

    def reactome_pathways_of(self, symbol):
        return [{"id": pid, "name": name, "size": len(genes)} for pid, (name, genes) in self.pathways.items() if symbol in genes]

    def kegg_pathways_of(self, symbol):
        return []

    def kegg_names(self):
        return {}

    def gene_go(self, symbol, aspect="biological_process"):
        return []


class MemorySource:
    """GenotypeSource stand-in: fixed dosages per variant."""

    def __init__(self, dosages):
        self.dosages = dosages

    def variants(self, variants):
        return {v: self.dosages[v] for v in variants if v in self.dosages}

    def region(self, chrom, start, end, min_af=0.01):
        names = [v for v in self.dosages if v.split(":")[0] == chrom and start <= int(v.split(":")[1]) <= end]
        return RegionGenotypes(variants=names, dosage=np.vstack([self.dosages[v] for v in names]) if names else np.zeros((0, 1)))


@pytest.fixture()
def cohort(tmp_path: Path) -> Cohort:
    rng = np.random.default_rng(0)
    n = 2000
    pops = np.where(np.arange(n) % 2 == 0, "EUR", "AFR")
    samples = [{"sample": f"S{i}", "sex": str(1 + i % 2), "population": "X", "superpopulation": pops[i], "family": f"F{i // 2}"} for i in range(n)]
    split = family_split(samples, 0.4, seed=1)
    pc = np.where(pops == "AFR", 1.0, -1.0) + rng.normal(0, 0.1, n)
    rows = [dict(s, split=split[s["sample"]], PC1=f"{pc[i]:.4f}") for i, s in enumerate(samples)]
    write_tsv(tmp_path / "samples.tsv", rows, ["sample", "sex", "population", "superpopulation", "family", "split", "PC1"])
    (tmp_path / "cohort.json").write_text(json.dumps({"name": "toy", "phenotype": {"name": "long_lived", "kind": "binary"},
                                                      "vcf_pattern": "/nonexistent/{chrom}.vcf.gz", "chromosomes": ["chr15"],
                                                      "covariates": ["PC1", "sex"]}), encoding="utf-8")
    causal = rng.binomial(2, 0.3, n).astype(np.float32)
    null = rng.binomial(2, 0.3, n).astype(np.float32)
    other = rng.binomial(2, np.where(pops == "AFR", 0.6, 0.1)).astype(np.float32)  # ancestry-differentiated
    liability = 0.8 * (causal - causal.mean()) + 1.0 * (pops == "AFR") + rng.normal(0, 1, n)
    phenotype = (liability > np.quantile(liability, 0.7)).astype(float)
    c = Cohort(tmp_path)
    attach_phenotype(c, {f"S{i}": float(phenotype[i]) for i in range(n)})
    c._source = MemorySource({CAUSAL: causal, NULL: null, OTHER: other})
    return c


def good_hypothesis(direction="increases_longevity"):
    return {
        "title": "toy",
        "biomarkers": [{"variant": CAUSAL, "gene": "IGF1R", "effect_allele": "G", "direction": direction}],
        "mechanism": [
            {"subject": CAUSAL, "relation": "in_gene", "object": "IGF1R"},
            {"subject": CAUSAL, "relation": "alters_protein", "object": "IGF1R"},
            {"subject": "IGF1R", "relation": "member_of", "object": "R-HSA-2428924"},
            {"subject": "R-HSA-2428924", "relation": "part_of_hallmark", "object": "deregulated_nutrient_sensing"},
        ],
    }


# ----------------------------------------------------------------------------- hypothesis language
def test_variant_and_entity_syntax():
    assert normalize_variant("15:98700123:a:g") == "chr15:98700123:A:G"
    assert normalize_variant("chrX:5:A:<DEL>") is None
    assert entity_kind("GO:0008286") == "go"
    assert entity_kind("R-HSA-2428924") == "reactome"
    assert entity_kind("hsa04211") == "kegg"
    assert entity_kind("cellular_senescence") == "hallmark"
    assert entity_kind("IGF1R") == "gene"
    assert json_schema()["required"] == ["biomarkers", "mechanism"]


def test_parse_hypothesis_collects_errors():
    hyp = parse_hypothesis(good_hypothesis())
    assert hyp.valid_syntax and hyp.biomarkers[0].sign == 1
    flipped = parse_hypothesis(good_hypothesis("decreases_longevity"))
    assert flipped.biomarkers[0].sign == -1
    bad = parse_hypothesis({
        "biomarkers": [{"variant": "chr15:1000:A:G", "gene": "IGF1R", "effect_allele": "T", "direction": "up"}],
        "mechanism": [{"subject": "IGF1R", "relation": "in_gene", "object": "IGF1R"}, {"subject": "a", "relation": "causes", "object": "b"}],
    })
    text = " ".join(bad.errors)
    assert "neither REF" in text and "direction" in text and "expects variant" in text and "causes" in text
    assert parse_hypothesis("nope").errors


# ----------------------------------------------------------------------------- statistics
def test_association_and_score_tests_agree():
    rng = np.random.default_rng(1)
    n = 4000
    g = rng.binomial(2, 0.3, n).astype(float)
    cov = rng.normal(size=(n, 2))
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1 + 0.3 * g + 0.5 * cov[:, 0])))).astype(float)
    wald = association(y, g, cov, binary=True)
    assert 0.2 < wald["beta"] < 0.4 and wald["p"] < 1e-6
    score = score_tests(y, np.vstack([g, rng.binomial(2, 0.3, n)]), cov, binary=True)
    assert abs(score["beta"][0] - wald["beta"]) < 0.05
    assert score["p"][0] < 1e-6 and score["p"][1] > 1e-3
    q = 0.5 * g + rng.normal(size=n)
    assert abs(association(q, g, None, binary=False)["beta"] - 0.5) < 0.1


def test_alpha_investing_spends_and_earns():
    ai = AlphaInvesting(alpha=0.05)
    start = ai.wealth
    assert ai.next_level() <= 0.05
    assert ai.test(1e-9) and ai.wealth > start
    for _ in range(40):
        ai.test(0.9)
    assert ai.wealth < start and ai.next_level() < 0.01


# ----------------------------------------------------------------------------- cohort
def test_split_keeps_families_and_drops_children():
    rows = [{"SampleID": "A", "FamilyID": "F1", "FatherID": "0", "MotherID": "0", "Sex": "1", "Population": "GBR", "Superpopulation": "EUR"},
            {"SampleID": "B", "FamilyID": "F1", "FatherID": "0", "MotherID": "0", "Sex": "2", "Population": "GBR", "Superpopulation": "EUR"},
            {"SampleID": "C", "FamilyID": "F1", "FatherID": "A", "MotherID": "B", "Sex": "1", "Population": "GBR", "Superpopulation": "EUR"}]
    founders = normalize_samples(rows)
    assert [s["sample"] for s in founders] == ["A", "B"]
    assert len(normalize_samples(rows, founders_only=False)) == 3
    many = [{"sample": f"S{i}", "superpopulation": "EUR" if i < 100 else "AFR", "family": f"F{i // 3}"} for i in range(300)]
    split = family_split(many, 0.4, seed=3)
    for fam in {s["family"] for s in many}:
        assert len({split[s["sample"]] for s in many if s["family"] == fam}) == 1
    assert 0.3 < sum(v == "holdout" for v in split.values()) / 300 < 0.5


def test_principal_components_separate_populations():
    rng = np.random.default_rng(2)
    freqs_a, freqs_b = rng.uniform(0.1, 0.9, 300), rng.uniform(0.1, 0.9, 300)
    markers = np.hstack([rng.binomial(2, freqs_a[:, None], (300, 50)), rng.binomial(2, freqs_b[:, None], (300, 50))]).astype(float)
    pc1 = principal_components(markers, 2)[:, 0]
    assert (pc1[:50].mean() > 0) != (pc1[50:].mean() > 0)


# ----------------------------------------------------------------------------- verifier
def test_verifier_rewards_true_mechanistic_biomarker(cohort):
    verifier = Verifier(cohort, FakeKnowledge())
    good = verifier.verify(parse_hypothesis(good_hypothesis()))
    assert good.valid and good.tests[0]["replicated"]
    assert good.chains[0]["hallmarks"] == ["deregulated_nutrient_sensing"]
    assert good.components["knowledge"] == 1.0 and good.reward > 0.2
    flipped = verifier.verify(parse_hypothesis(good_hypothesis("decreases_longevity")))
    assert not flipped.tests[0]["replicated"] and flipped.reward < good.reward


def test_verifier_gates_invalid_identifiers(cohort):
    hyp = good_hypothesis()
    hyp["biomarkers"][0]["gene"] = "NOTAGENE"
    hyp["mechanism"].append({"subject": "IGF1R", "relation": "member_of", "object": "R-HSA-999"})
    result = Verifier(cohort, FakeKnowledge(), RewardWeights(invalid=-0.1)).verify(parse_hypothesis(hyp))
    assert not result.valid and result.reward == -0.1
    assert any("NOTAGENE" in e for e in result.errors) and any("R-HSA-999" in e for e in result.errors)
    missing = good_hypothesis()
    missing["biomarkers"][0]["variant"] = "chr15:7777:A:G"
    missing["mechanism"] = []
    assert any("not in the cohort" in e for e in Verifier(cohort, FakeKnowledge()).verify(parse_hypothesis(missing)).errors)


def test_contradicted_edges_cost_knowledge_credit(cohort):
    hyp = good_hypothesis()
    hyp["mechanism"] = [{"subject": CAUSAL, "relation": "in_gene", "object": "FOXO3"},       # other chromosome
                        {"subject": "FOXO3", "relation": "member_of", "object": "R-HSA-2428924"}]  # not a member
    result = Verifier(cohort, FakeKnowledge()).verify(parse_hypothesis(hyp))
    assert result.valid and result.components["contradicted_edges"] == 2 and result.components["knowledge"] == 0.0
    assert result.components["novelty"] == 0.0  # no supported variant -> gene link: no novelty bonus


# ----------------------------------------------------------------------------- environment and agent
def test_environment_budget_and_submission(cohort):
    env = DiscoveryEnv(cohort, FakeKnowledge(), EnvConfig(query_budget=2))
    assert "sealed hold-out" in env.task()
    assert "toy" not in env.task() and "name" not in env.call("cohort_info", {})  # the cohort's name can leak the answer
    scan = env.call("scan_gene", {"gene": "IGF1R"})
    assert scan["hits"][0]["variant"] == CAUSAL and scan["hits"][0]["p"] < 1e-6
    confounded = env.call("test_variants", {"variants": [OTHER], "adjust_for_ancestry": False})
    assert confounded["results"][0]["alt_frequency_by_superpopulation"]["AFR"] > 0.4
    assert "budget exhausted" in env.call("scan_gene", {"gene": "NULLG"})["error"]
    assert "Unknown tool" in env.call("nope", {})["error"]
    assert env.call("check_hypothesis", {"hypothesis": good_hypothesis()})["valid"]
    out = env.call("submit_hypothesis", {"hypothesis": json.dumps(good_hypothesis())})
    assert out["valid"] and out["replicated"] == [CAUSAL] and env.done
    assert env.call("cohort_info", {})["error"] == "The episode is over."


def test_tool_calls_parsing():
    native = {"tool_calls": [{"id": "x", "function": {"name": "cohort_info", "arguments": "{}"}}]}
    assert tool_calls_of(native) == [("x", "cohort_info", "{}")]
    inline = {"content": 'thinking <tool_call>{"name": "scan_gene", "arguments": {"gene": "IGF1R"}}</tool_call>'}
    assert tool_calls_of(inline) == [("inline_0", "scan_gene", {"gene": "IGF1R"})]


def test_agent_episode_against_mock_server(cohort, tmp_path):
    script = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "scan_gene", "arguments": json.dumps({"gene": "IGF1R"})}}]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "submit_hypothesis", "arguments": json.dumps({"hypothesis": good_hypothesis()})}}]},
    ]
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            reply = json.dumps({"choices": [{"message": script[min(len(seen) - 1, len(script) - 1)]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = DiscoveryEnv(cohort, FakeKnowledge(), log_path=tmp_path / "episodes.jsonl")
        episode = run_episode(env, AgentConfig(base_url=f"http://127.0.0.1:{server.server_port}/v1", model="mock", api_key_env=""))
    finally:
        server.shutdown()
    assert episode["submitted"] and episode["reward"] > 0.2 and episode["queries_used"] == 1
    assert {t["function"]["name"] for t in seen[0]["tools"]} >= {"scan_gene", "submit_hypothesis", "check_hypothesis"}
    assert any(m["role"] == "tool" and m["tool_call_id"] == "1" for m in seen[1]["messages"])
    assert not (tmp_path / "episodes.partial.json").exists()  # the checkpoint is dropped once the episode is saved
    logged = json.loads((tmp_path / "episodes.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert logged["policy"] == "agent" and logged["result"]["verification"]["valid"]


def test_truth_evaluation(cohort):
    truth = {"causal": [{"gene": "IGF1R", "variant": CAUSAL, "known": False, "sign": 1.0}]}
    report = evaluate_against_truth(parse_hypothesis(good_hypothesis()), truth, cohort)
    assert report["gene_recall"] == 1.0 and report["direction_accuracy"] == 1.0 and report["novel_found"] == ["IGF1R"]
    wrong = evaluate_against_truth(parse_hypothesis(good_hypothesis("decreases_longevity")), truth, cohort)
    assert wrong["direction_accuracy"] == 0.0


def test_compact_shortens_old_tool_results():
    from genomics.discovery.agent import compact

    messages = [{"role": "user", "content": "task"}] + [{"role": "tool", "tool_call_id": str(i), "content": "x" * 1000} for i in range(5)]
    out = compact(messages, keep=2, chars=100)
    assert [len(m["content"]) < 1000 for m in out[1:]] == [True, True, True, False, False]
    assert messages[1]["content"] == "x" * 1000  # the original history is untouched
