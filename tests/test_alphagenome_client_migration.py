"""Every AlphaGenome call site goes through ``genomics.workflows.alphagenome.api``.

The installed client decides where the v1 API lives (``alphagenome.models.dna_client`` in 0.x,
``alphagenome.models.v1.dna_client`` in 2.x), so a direct import breaks on one of them. These
tests use a fake client module for both generations: no network, no ``alphagenome`` install.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from genomics.workflows.alphagenome import api

REPO = Path(__file__).resolve().parents[1]

#: Modules allowed to import the client by its module path: the abstraction itself, and the
#: model server, which runs inside the separate ``alphagenome`` env (stdlib-only at import).
ALLOWED = {
    "src/genomics/workflows/alphagenome/api.py",
    "src/genomics/workflows/alphagenome/model_server.py",
}


def test_no_direct_dna_client_import():
    pattern = re.compile(r"^\s*from alphagenome\.models import dna_client|^\s*import alphagenome\.models\.dna_client", re.M)
    offenders = [
        str(path.relative_to(REPO))
        for path in (REPO / "src" / "genomics").rglob("*.py")
        if str(path.relative_to(REPO)) not in ALLOWED and pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


# ---------------------------------------------------------------------------
# Default version
# ---------------------------------------------------------------------------

def test_default_version_comes_from_environment(monkeypatch):
    monkeypatch.delenv(api.API_VERSION_ENV, raising=False)
    assert api.default_api_version() == "1"
    assert api.normalize_api_version(None) == "1"
    monkeypatch.setenv(api.API_VERSION_ENV, "v2")
    assert api.default_api_version() == "2"
    assert api.normalize_api_version(None) == "2"
    assert api.normalize_api_version("1") == "1"  # an explicit version still wins


def test_bad_environment_version_is_an_error(monkeypatch):
    monkeypatch.setenv(api.API_VERSION_ENV, "3")
    with pytest.raises(ValueError):
        api.default_api_version()


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def _track(curies, column, length=4, offset=0.0):
    values = np.arange(length * len(curies), dtype=np.float32).reshape(length, len(curies)) + offset
    meta = pd.DataFrame({column: curies, "strand": ["+"] * len(curies)})
    return SimpleNamespace(values=values, metadata=meta, resolution=1)


def _fake_module():
    return SimpleNamespace(
        OutputType=SimpleNamespace(RNA_SEQ="RNA_SEQ", CAGE="CAGE"),
        Organism=SimpleNamespace(HOMO_SAPIENS="human"),
    )


class FakeV2Client:
    """Answers one condition per call, like v2, and lists composite conditions."""

    def __init__(self):
        self.calls = []

    def supported_conditions(self, organism=None):
        return pd.DataFrame({
            "condition": ["UBERON:0002107", "UBERON:0002097_CL:1000458", "EFO:0002067"],
            "biosample_name": ["liver", "skin melanocyte", "K562"],
        })

    def predict_sequence(self, sequence, requested_outputs=None, condition=None, **kwargs):
        assert "ontology_terms" not in kwargs, "v2 takes condition=, not ontology_terms="
        self.calls.append(condition)
        return SimpleNamespace(rna_seq=_track([condition], "biosample_curie", offset=len(self.calls) * 100))

    def observed_metadata(self, organism=None):
        table = pd.DataFrame({"biosample_curie": ["UBERON:0002107"], "strand": ["+"], "output_type": ["RNA_SEQ"]})
        return SimpleNamespace(concatenate=lambda: table, rna_seq=table.drop(columns="output_type"))


class FakeV1Client:
    def __init__(self):
        self.calls = []

    def predict_sequence(self, sequence, requested_outputs=None, ontology_terms=None, **kwargs):
        self.calls.append(ontology_terms)
        return SimpleNamespace(rna_seq=_track(list(ontology_terms or ["ALL"]), "ontology_curie"))

    def output_metadata(self, organism=None):
        table = pd.DataFrame({"ontology_curie": ["UBERON:0002107"], "strand": ["+"], "output_type": ["RNA_SEQ"]})
        return SimpleNamespace(concatenate=lambda: table, rna_seq=table.drop(columns="output_type"))


# ---------------------------------------------------------------------------
# merge_outputs / predict_by_plan
# ---------------------------------------------------------------------------

def test_merge_outputs_single_answer_is_untouched():
    out = SimpleNamespace(rna_seq=_track(["A"], "ontology_curie"))
    assert api.merge_outputs([out], ["rna_seq"]) is out


def test_merge_outputs_concatenates_tracks_in_call_order():
    a = SimpleNamespace(rna_seq=_track(["A"], "biosample_curie"))
    b = SimpleNamespace(rna_seq=_track(["B", "C"], "biosample_curie", offset=10))
    merged = api.merge_outputs([a, b], ["rna_seq"])
    assert merged.rna_seq.values.shape == (4, 3)
    assert list(merged.rna_seq.metadata["biosample_curie"]) == ["A", "B", "C"]
    np.testing.assert_array_equal(merged.rna_seq.values[:, 0], a.rna_seq.values[:, 0])
    assert merged.rna_seq.resolution == 1
    assert merged.cage is None  # outputs nobody asked for are absent, as on a real Output


def test_merge_outputs_refuses_junctions_across_conditions():
    j = SimpleNamespace(splice_junctions=SimpleNamespace(values=np.zeros((2, 1)), metadata=None))
    with pytest.raises(ValueError, match="junction"):
        api.merge_outputs([j, j], ["splice_junctions"])


def test_predict_by_plan_v1_is_one_call_with_ontology_terms():
    client = FakeV1Client()
    out = api.predict_by_plan(lambda **sel: client.predict_sequence("ACGT", **sel), "1",
                              ["UBERON:0002107", "CL:1000458"], ["rna_seq"], client=client)
    assert client.calls == [["UBERON:0002107", "CL:1000458"]]
    assert out.rna_seq.values.shape[-1] == 2


def test_predict_by_plan_v2_one_call_per_resolved_condition():
    client = FakeV2Client()
    out = api.predict_by_plan(lambda **sel: client.predict_sequence("ACGT", **sel), "2",
                              ["UBERON:0002107", "CL:1000458"], ["rna_seq"], client=client)
    # the bare CL term is expanded to its composite condition
    assert client.calls == ["UBERON:0002107", "UBERON:0002097_CL:1000458"]
    assert list(out.rna_seq.metadata["biosample_curie"]) == client.calls
    assert out.rna_seq.values.shape == (4, 2)


def test_predict_by_plan_v2_without_terms_is_one_call():
    client = FakeV2Client()
    api.predict_by_plan(lambda **sel: client.predict_sequence("ACGT", **sel), "2", [], ["rna_seq"], client=client)
    assert client.calls == [None]


def test_fetch_track_metadata_maps_v2_curie_column():
    module = _fake_module()
    v2 = api.fetch_track_metadata(FakeV2Client(), module, "2")
    assert list(v2["ontology_curie"]) == ["UBERON:0002107"]
    v1 = api.fetch_track_metadata(FakeV1Client(), module, "1")
    assert list(v1["ontology_curie"]) == ["UBERON:0002107"]


# ---------------------------------------------------------------------------
# Call sites
# ---------------------------------------------------------------------------

def test_catalog_uses_observed_metadata_on_v2(monkeypatch):
    from genomics.workflows.alphagenome import catalog

    monkeypatch.setattr(api, "load_client_module", lambda version=None: _fake_module())
    cat = catalog.fetch_catalog(FakeV2Client(), source="test", api_version="2")
    assert cat["api_version"] == "2"
    assert [t["curie"] for t in cat["ontologies"]] == ["UBERON:0002107"]


def test_output_tracks_table_has_ontology_curie_on_v2():
    from genomics.workflows.alphagenome.alphagenome_output_tracks import tracks_table

    table = tracks_table(FakeV2Client().observed_metadata())
    assert list(table["ontology_curie"]) == ["UBERON:0002107"]
    assert list(table["output_type"]) == ["RNA_SEQ"]


def test_live_predictor_v2_merges_conditions_and_versions_its_cache(monkeypatch, tmp_path):
    from genomics.predictors.genotype_based.analysis import live_alphagenome_prediction as live

    client = FakeV2Client()
    monkeypatch.setattr(api, "load_client_module", lambda version=None: _fake_module())
    monkeypatch.setattr(live, "create_dna_client", lambda **kwargs: client)
    predictor = live.LiveAlphaGenomePredictor(cache_dir=tmp_path, api_version="2")
    values, records = predictor.predict_sequence(
        cache_key="win", sequence="ACGT", interval=None, output_type="RNA_SEQ",
        ontology_terms=["UBERON:0002107", "EFO:0002067"],
    )
    assert client.calls == ["UBERON:0002107", "EFO:0002067"]
    assert values.shape == (4, 2)
    assert [r["ontology_curie"] for r in records] == ["UBERON:0002107", "EFO:0002067"]
    assert (tmp_path / "win.v2.npz").exists() and not (tmp_path / "win.npz").exists()


def test_visualizer_predict_cached_v2(monkeypatch, tmp_path):
    from genomics.visualizer import alphagenome as vis

    client = FakeV2Client()
    monkeypatch.setattr(api, "load_client_module", lambda version=None: _fake_module())
    backend = SimpleNamespace(api_version="2", reasons=lambda: [], create_client=lambda: client)
    result = vis.predict_cached(backend, tmp_path, b"ACGT", ["rna_seq"], ["UBERON:0002107", "CL:1000458"])
    values, records = result["rna_seq"]
    assert client.calls == ["UBERON:0002107", "UBERON:0002097_CL:1000458"]
    assert values.shape == (4, 2)
    assert [r["biosample_curie"] for r in records] == client.calls
    # cached: a second call does not reach the client
    vis.predict_cached(backend, tmp_path, b"ACGT", ["rna_seq"], ["UBERON:0002107", "CL:1000458"])
    assert len(client.calls) == 2
