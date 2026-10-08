"""The hypothesis language: what a policy submits and the verifier checks.

A hypothesis is a small typed graph, never free text::

    {
      "title": "IGF1R regulatory variant and longevity",
      "biomarkers": [
        {"variant": "chr15:98700123:A:G", "gene": "IGF1R", "effect_allele": "G",
         "direction": "increases_longevity", "rationale": "..."}
      ],
      "mechanism": [
        {"subject": "chr15:98700123:A:G", "relation": "in_gene", "object": "IGF1R"},
        {"subject": "IGF1R", "relation": "member_of", "object": "R-HSA-2428924"},
        {"subject": "R-HSA-2428924", "relation": "part_of_hallmark", "object": "deregulated_nutrient_sensing"}
      ],
      "summary": "..."
    }

Biomarkers are listed in order of confidence: the verifier tests them in that order under an
alpha-investing budget, so ranking matters. Parsing never raises: problems are collected in
``Hypothesis.errors`` so that a policy can be told what to fix.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from genomics.discovery.hallmarks import HALLMARKS

VARIANT_RE = re.compile(r"^(?:chr)?([0-9]{1,2}|X|Y):(\d+):([ACGTN]+):([ACGTN]+)$", re.IGNORECASE)
GENE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-.@]*$")
GO_RE = re.compile(r"^GO:\d{7}$")
REACTOME_RE = re.compile(r"^R-HSA-\d+$")
KEGG_RE = re.compile(r"^(?:path:)?hsa\d{5}$")

DIRECTIONS = ("increases_longevity", "decreases_longevity")
# relation -> (allowed subject kinds, allowed object kinds)
RELATIONS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "in_gene": (("variant",), ("gene",)),
    "alters_protein": (("variant",), ("gene",)),
    "regulates_expression": (("variant",), ("gene",)),
    "member_of": (("gene",), ("go", "reactome", "kegg")),
    "interacts_with": (("gene",), ("gene",)),
    "part_of_hallmark": (("gene", "go", "reactome", "kegg"), ("hallmark",)),
}
MAX_BIOMARKERS = 20
MAX_EDGES = 80


def normalize_variant(text: str) -> Optional[str]:
    """``15:98700123:a:g`` / ``chr15:98700123:A:G`` -> ``chr15:98700123:A:G``; None if malformed."""
    m = VARIANT_RE.match(str(text).strip())
    if not m:
        return None
    chrom, pos, ref, alt = m.groups()
    return f"chr{chrom.upper()}:{int(pos)}:{ref.upper()}:{alt.upper()}"


def split_variant(variant: str) -> Tuple[str, int, str, str]:
    chrom, pos, ref, alt = variant.split(":")
    return chrom, int(pos), ref, alt


def entity_kind(text: str) -> Optional[str]:
    """variant | go | reactome | kegg | hallmark | gene, from the identifier's syntax alone."""
    value = str(text).strip()
    if normalize_variant(value):
        return "variant"
    if GO_RE.match(value.upper()):
        return "go"
    if REACTOME_RE.match(value.upper()):
        return "reactome"
    if KEGG_RE.match(value.lower()):
        return "kegg"
    if value.lower() in HALLMARKS:
        return "hallmark"
    if GENE_RE.match(value):
        return "gene"
    return None


def normalize_entity(text: str, kind: str) -> str:
    value = str(text).strip()
    if kind == "variant":
        return normalize_variant(value) or value
    if kind in ("go", "reactome"):
        return value.upper()
    if kind == "kegg":
        return value.lower().replace("path:", "")
    if kind == "hallmark":
        return value.lower()
    return value


@dataclass
class Biomarker:
    variant: str
    gene: str
    effect_allele: str
    direction: str
    rationale: str = ""

    @property
    def sign(self) -> int:
        """+1 when the ALT allele is predicted to increase longevity (the phenotype coded 1)."""
        _, _, ref, alt = split_variant(self.variant)
        towards_alt = 1 if self.effect_allele == alt else -1
        return towards_alt * (1 if self.direction == "increases_longevity" else -1)


@dataclass
class Edge:
    subject: str
    relation: str
    object: str
    subject_kind: str = ""
    object_kind: str = ""

    def key(self) -> str:
        return f"{self.subject} {self.relation} {self.object}"


@dataclass
class Hypothesis:
    title: str = ""
    biomarkers: List[Biomarker] = field(default_factory=list)
    mechanism: List[Edge] = field(default_factory=list)
    summary: str = ""
    errors: List[str] = field(default_factory=list)

    @property
    def valid_syntax(self) -> bool:
        return not self.errors and bool(self.biomarkers)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "biomarkers": [asdict(b) for b in self.biomarkers],
            "mechanism": [{"subject": e.subject, "relation": e.relation, "object": e.object} for e in self.mechanism],
            "summary": self.summary,
        }

    def genes(self) -> List[str]:
        return sorted({b.gene for b in self.biomarkers})


def parse_hypothesis(payload: Any) -> Hypothesis:
    """Parse a hypothesis dict (or a JSON/YAML-loaded object); syntax problems go to ``errors``."""
    hyp = Hypothesis()
    if not isinstance(payload, dict):
        hyp.errors.append("The hypothesis must be a JSON object with 'biomarkers' and 'mechanism'.")
        return hyp
    hyp.title = str(payload.get("title") or "")[:300]
    hyp.summary = str(payload.get("summary") or "")[:4000]
    raw_biomarkers = payload.get("biomarkers") or []
    raw_edges = payload.get("mechanism") or []
    if not isinstance(raw_biomarkers, list) or not raw_biomarkers:
        hyp.errors.append("'biomarkers' must be a non-empty list.")
        raw_biomarkers = []
    if not isinstance(raw_edges, list):
        hyp.errors.append("'mechanism' must be a list of {subject, relation, object} edges.")
        raw_edges = []
    if len(raw_biomarkers) > MAX_BIOMARKERS:
        hyp.errors.append(f"At most {MAX_BIOMARKERS} biomarkers per hypothesis (got {len(raw_biomarkers)}).")
    if len(raw_edges) > MAX_EDGES:
        hyp.errors.append(f"At most {MAX_EDGES} mechanism edges per hypothesis (got {len(raw_edges)}).")

    seen = set()
    for i, raw in enumerate(raw_biomarkers[:MAX_BIOMARKERS]):
        where = f"biomarkers[{i}]"
        if not isinstance(raw, dict):
            hyp.errors.append(f"{where}: must be an object.")
            continue
        variant = normalize_variant(raw.get("variant", ""))
        if variant is None:
            hyp.errors.append(f"{where}.variant: '{raw.get('variant')}' is not chrom:pos:ref:alt (e.g. chr15:98700123:A:G).")
            continue
        if variant in seen:
            hyp.errors.append(f"{where}.variant: {variant} is listed twice.")
            continue
        seen.add(variant)
        gene = str(raw.get("gene") or "").strip()
        if not GENE_RE.match(gene):
            hyp.errors.append(f"{where}.gene: '{gene}' is not a gene symbol.")
        _, _, ref, alt = split_variant(variant)
        allele = str(raw.get("effect_allele") or "").strip().upper()
        if allele not in (ref, alt):
            hyp.errors.append(f"{where}.effect_allele: '{allele}' is neither REF ({ref}) nor ALT ({alt}).")
        direction = str(raw.get("direction") or "").strip().lower()
        if direction not in DIRECTIONS:
            hyp.errors.append(f"{where}.direction: must be one of {', '.join(DIRECTIONS)}.")
        hyp.biomarkers.append(Biomarker(variant=variant, gene=gene, effect_allele=allele, direction=direction,
                                        rationale=str(raw.get("rationale") or "")[:2000]))

    for i, raw in enumerate(raw_edges[:MAX_EDGES]):
        where = f"mechanism[{i}]"
        if not isinstance(raw, dict):
            hyp.errors.append(f"{where}: must be an object.")
            continue
        relation = str(raw.get("relation") or "").strip()
        if relation not in RELATIONS:
            hyp.errors.append(f"{where}.relation: '{relation}' is not one of {', '.join(RELATIONS)}.")
            continue
        subjects, objects = RELATIONS[relation]
        s_kind, o_kind = entity_kind(raw.get("subject", "")), entity_kind(raw.get("object", ""))
        if s_kind not in subjects:
            hyp.errors.append(f"{where}.subject: '{raw.get('subject')}' is a {s_kind or 'malformed id'}; {relation} expects {'/'.join(subjects)}.")
            continue
        if o_kind not in objects:
            hyp.errors.append(f"{where}.object: '{raw.get('object')}' is a {o_kind or 'malformed id'}; {relation} expects {'/'.join(objects)}.")
            continue
        hyp.mechanism.append(Edge(subject=normalize_entity(raw["subject"], s_kind), relation=relation,
                                  object=normalize_entity(raw["object"], o_kind), subject_kind=s_kind, object_kind=o_kind))
    return hyp


def json_schema() -> Dict[str, Any]:
    """JSON schema of a hypothesis, for structured outputs / tool definitions."""
    entity = {"type": "string", "description": "variant chrN:pos:ref:alt | HGNC symbol | GO:nnnnnnn | R-HSA-n | hsannnnn (KEGG) | hallmark id"}
    return {
        "type": "object",
        "required": ["biomarkers", "mechanism"],
        "properties": {
            "title": {"type": "string"},
            "biomarkers": {
                "type": "array", "minItems": 1, "maxItems": MAX_BIOMARKERS,
                "description": "Most confident first: they are tested on the hold-out fold in this order.",
                "items": {
                    "type": "object",
                    "required": ["variant", "gene", "effect_allele", "direction"],
                    "properties": {
                        "variant": {"type": "string", "description": "chrN:pos:ref:alt exactly as the cohort tools report it"},
                        "gene": {"type": "string", "description": "HGNC symbol"},
                        "effect_allele": {"type": "string", "description": "REF or ALT allele the direction refers to"},
                        "direction": {"type": "string", "enum": list(DIRECTIONS)},
                        "rationale": {"type": "string"},
                    },
                },
            },
            "mechanism": {
                "type": "array", "maxItems": MAX_EDGES,
                "items": {
                    "type": "object",
                    "required": ["subject", "relation", "object"],
                    "properties": {"subject": entity, "relation": {"type": "string", "enum": list(RELATIONS)}, "object": entity},
                },
            },
            "summary": {"type": "string"},
        },
    }
