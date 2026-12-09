"""The AlphaGenome v1/v2 abstraction: call planning, track selection and the write-path guards.

No network and no dataset on disk: the pieces under test are the ones that decide *what* is
asked of the API and *which* of its tracks are stored, which is exactly where the two
generations differ.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from genomics.workflows.alphagenome import api

#: The six RNA-seq tracks AlphaGenome 1 wrote for this experiment's three cell types, in the
#: order they sit in ``predictions_H1/rna_seq_metadata.json`` on disk: strand-major,
#: biosample-minor. ``--track-order v1_compatible`` has to reproduce exactly this.
V1_RECORDS = [
    {"ontology_curie": "CL:0000346", "strand": "+", "Assay title": "total RNA-seq", "endedness": "paired"},
    {"ontology_curie": "CL:1000458", "strand": "+", "Assay title": "total RNA-seq", "endedness": "paired"},
    {"ontology_curie": "CL:2000092", "strand": "+", "Assay title": "total RNA-seq", "endedness": "paired"},
    {"ontology_curie": "CL:0000346", "strand": "-", "Assay title": "total RNA-seq", "endedness": "paired"},
    {"ontology_curie": "CL:1000458", "strand": "-", "Assay title": "total RNA-seq", "endedness": "paired"},
    {"ontology_curie": "CL:2000092", "strand": "-", "Assay title": "total RNA-seq", "endedness": "paired"},
]


def _v2_records():
    """A v2 answer: three conditions concatenated, each contributing observed and imputed tracks.

    Deliberately in a different order from the v1 file -- condition-major, because the three
    calls are concatenated -- and padded with imputed tracks, which is what a real v2 condition
    returns alongside the observed ones.
    """
    records = []
    for condition in ("UBERON:0002097_CL:1000458", "UBERON:0002073_CL:0000346", "UBERON:0002097_CL:2000092"):
        for strand in ("+", "-"):
            records.append({
                "biosample_curie": condition, "strand": strand, "Assay title": "total RNA-seq",
                "endedness": "paired", "data_pipeline": "encode", "imputation_mode": "observed",
            })
            records.append({
                "biosample_curie": condition, "strand": strand, "Assay title": "polyA plus RNA-seq",
                "endedness": "single", "data_pipeline": "recount3", "imputation_mode": "imputed_exploratory",
            })
    return records


# ---------------------------------------------------------------------------
# Version handling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "value,expected",
    [(None, "1"), ("", "1"), (1, "1"), ("1", "1"), (2, "2"), ("v2", "2"), ("2.0.0", "2"), ("V1", "1")],
)
def test_normalize_api_version(value, expected):
    assert api.normalize_api_version(value) == expected


@pytest.mark.parametrize("value", ["3", "v9", "two", "0"])
def test_normalize_api_version_rejects_unknown(value):
    with pytest.raises(ValueError):
        api.normalize_api_version(value)


def test_v1_client_module_candidates_cover_both_client_generations():
    """Client 2.x moved the v1 API into ``alphagenome.models.v1``; 0.x only has the flat path."""
    assert api._CLIENT_MODULES["1"] == (
        "alphagenome.models.v1.dna_client",
        "alphagenome.models.dna_client",
    )
    assert api._CLIENT_MODULES["2"] == ("alphagenome.models.v2.dna_client",)


def test_load_client_module_names_the_installed_version_when_absent(monkeypatch):
    monkeypatch.setitem(api._CLIENT_MODULES, "2", ("genomics._definitely_not_a_module",))
    with pytest.raises(ImportError) as excinfo:
        api.load_client_module(2)
    assert "genomics._definitely_not_a_module" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Call planning
# ---------------------------------------------------------------------------

def test_plan_calls_v1_asks_for_every_tissue_in_one_call():
    calls = api.plan_calls(1, ["CL:1000458", "CL:0000346"])
    assert len(calls) == 1
    assert calls[0].kwargs == {"ontology_terms": ["CL:1000458", "CL:0000346"]}


def test_plan_calls_v2_is_one_call_per_condition_in_order():
    terms = ["UBERON:0002097_CL:1000458", "UBERON:0002073_CL:0000346"]
    calls = api.plan_calls(2, terms)
    assert [c.kwargs["condition"] for c in calls] == terms
    assert [c.label for c in calls] == terms


@pytest.mark.parametrize("version,key", [(1, "ontology_terms"), (2, "condition")])
def test_plan_calls_without_terms_is_a_single_all_tissue_call(version, key):
    calls = api.plan_calls(version, [])
    assert len(calls) == 1
    assert calls[0].kwargs == {key: None}


class _FakeConditions:
    """Stands in for ``client.supported_conditions()``'s dataframe."""

    def __init__(self, rows):
        self._rows = rows

    def __getitem__(self, column):
        return [row[column] for row in self._rows]

    def iterrows(self):
        return enumerate(self._rows)


class _FakeClient:
    def __init__(self, conditions):
        self._conditions = conditions

    def supported_conditions(self):
        return _FakeConditions([{"condition": c, "biosample_name": c.lower()} for c in self._conditions])


def test_resolve_conditions_expands_a_bare_curie_to_its_unique_composite():
    client = _FakeClient(["UBERON:0002097_CL:1000458", "UBERON:0002107"])
    assert api.resolve_conditions(client, ["CL:1000458"]) == {"CL:1000458": "UBERON:0002097_CL:1000458"}


def test_resolve_conditions_passes_a_supported_term_through_unchanged():
    client = _FakeClient(["UBERON:0002097_CL:1000458"])
    term = "UBERON:0002097_CL:1000458"
    assert api.resolve_conditions(client, [term]) == {term: term}


def test_resolve_conditions_refuses_to_guess_between_composites():
    client = _FakeClient(["UBERON:0002097_CL:1000458", "UBERON:0000014_CL:1000458"])
    with pytest.raises(ValueError, match="matches 2 v2 conditions"):
        api.resolve_conditions(client, ["CL:1000458"])


def test_resolve_conditions_rejects_an_unsupported_term():
    client = _FakeClient(["UBERON:0002107"])
    with pytest.raises(ValueError, match="not a supported"):
        api.resolve_conditions(client, ["CL:9999999"])


# ---------------------------------------------------------------------------
# Track selection
# ---------------------------------------------------------------------------

def test_track_filter_defaults_differ_per_generation():
    assert api.parse_track_filter(None, 1) == {}
    assert api.parse_track_filter(None, 2) == {"imputation_mode": "observed"}


@pytest.mark.parametrize("text", ["all", "none", "*", "ALL"])
def test_track_filter_all_keeps_everything(text):
    assert api.parse_track_filter(text, 2) == {}


def test_track_filter_parses_column_value_pairs_with_spaces_in_values():
    assert api.parse_track_filter("Assay title=total RNA-seq,strand=+", 2) == {
        "Assay title": "total RNA-seq",
        "strand": "+",
    }


def test_track_filter_rejects_a_pair_without_a_value():
    with pytest.raises(api.TrackSelectionError):
        api.parse_track_filter("imputation_mode", 2)


def test_v2_observed_filter_keeps_two_tracks_per_condition():
    records = _v2_records()
    keep = api.select_tracks(records, {"imputation_mode": "observed"})
    assert len(keep) == 6
    assert all(records[i]["imputation_mode"] == "observed" for i in keep)


def test_v1_compatible_order_reproduces_the_order_v1_wrote_on_disk():
    """The point of the ordering: a fixed ``selected_track_index`` is the same channel in both arms."""
    records = _v2_records()
    keep = api.select_tracks(records, {"imputation_mode": "observed"}, "v1_compatible")
    reordered = [(records[i]["strand"], records[i]["biosample_curie"].split("_")[-1]) for i in keep]
    expected = [(r["strand"], r["ontology_curie"]) for r in V1_RECORDS]
    assert reordered == expected


def test_as_returned_order_keeps_the_concatenation_order():
    records = _v2_records()
    keep = api.select_tracks(records, {"imputation_mode": "observed"}, "as_returned")
    assert keep == sorted(keep)


def test_select_tracks_rejects_a_filter_column_that_does_not_exist():
    with pytest.raises(api.TrackSelectionError, match="absent from the track metadata"):
        api.select_tracks(_v2_records(), {"imputaton_mode": "observed"})


def test_select_tracks_rejects_a_filter_that_keeps_nothing():
    with pytest.raises(api.TrackSelectionError, match="kept none"):
        api.select_tracks(_v2_records(), {"imputation_mode": "observed_typo"})


def test_select_tracks_rejects_an_unknown_order():
    with pytest.raises(api.TrackSelectionError):
        api.select_tracks(_v2_records(), {}, "alphabetical")


def test_describe_tracks_reports_the_source_column_of_each_kept_track():
    """The log must name where a stored track sat in what the API returned, not its new position."""
    records = _v2_records()
    keep = api.select_tracks(records, {"imputation_mode": "observed"}, "v1_compatible")
    lines = api.describe_tracks(records, keep).splitlines()
    assert len(lines) == 6
    assert [line.split()[1] for line in lines] == [f"src#{i}" for i in keep]
    assert keep != list(range(6))  # otherwise the assertion above would be vacuous


def test_curie_of_reads_either_generations_column():
    assert api.curie_of({"ontology_curie": "CL:1"}) == "CL:1"
    assert api.curie_of({"biosample_curie": "UBERON:1_CL:1"}) == "UBERON:1_CL:1"
    assert api.curie_of({"strand": "+"}) is None


# ---------------------------------------------------------------------------
# Merging several conditions into one stored array
# ---------------------------------------------------------------------------

def test_concat_track_axis_joins_conditions_on_the_last_axis():
    pieces = [
        (np.ones((8, 2), dtype=np.float32), [{"a": 1}, {"a": 2}]),
        (np.zeros((8, 3), dtype=np.float32), [{"a": 3}, {"a": 4}, {"a": 5}]),
    ]
    values, records = api.concat_track_axis(pieces, "tracks")
    assert values.shape == (8, 5)
    assert [r["a"] for r in records] == [1, 2, 3, 4, 5]


def test_concat_track_axis_passes_a_single_condition_straight_through():
    values, records = api.concat_track_axis([(np.ones((4, 6), dtype=np.float32), [{"a": 0}] * 6)], "tracks")
    assert values.shape == (4, 6)
    assert len(records) == 6


def test_concat_track_axis_rejects_mismatched_position_counts():
    pieces = [(np.ones((8, 2)), [{}, {}]), (np.ones((7, 2)), [{}, {}])]
    with pytest.raises(ValueError, match="mismatched shapes"):
        api.concat_track_axis(pieces, "tracks")


def test_concat_track_axis_refuses_to_merge_junctions_across_conditions():
    pieces = [(np.ones((5, 1)), [{}]), (np.ones((5, 1)), [{}])]
    with pytest.raises(ValueError, match="junction set"):
        api.concat_track_axis(pieces, "junctions")


# ---------------------------------------------------------------------------
# The write-path guard: a v2 run must not land on a v1 arm's predictions
# ---------------------------------------------------------------------------

def _dataset(tmp_path: Path) -> Path:
    dataset_dir = tmp_path / "dataset"
    (dataset_dir / "references" / "windows" / "MC1R").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "dataset_metadata.json").write_text(
        json.dumps({"dataset_name": "t", "genes": ["MC1R"], "individuals": ["HG00096"]}), encoding="utf-8"
    )
    return dataset_dir


def _predictor(tmp_path, **kwargs):
    from genomics.workflows.alphagenome.predict_dataset import DatasetPredictor

    options = {"outputs": ["RNA_SEQ"], "ontology_terms": ["CL:1000458"]}
    options.update(kwargs)
    return DatasetPredictor(_dataset(tmp_path), **options)


def test_v1_writes_to_the_canonical_predictions_directory(tmp_path):
    predictor = _predictor(tmp_path, api_version="1")
    assert predictor.predictions_suffix == ""
    assert predictor._pred_dir(tmp_path, "H1").name == "predictions_H1"


def test_v2_writes_to_a_parallel_directory_by_default(tmp_path):
    predictor = _predictor(tmp_path, api_version="2")
    assert predictor.predictions_suffix == "_v2"
    assert predictor._pred_dir(tmp_path, "H1").name == "predictions_H1_v2"


def test_v2_refuses_to_write_over_a_v1_arm_without_an_explicit_opt_in(tmp_path):
    with pytest.raises(ValueError, match="allow-inplace"):
        _predictor(tmp_path, api_version="2", predictions_suffix="")


def test_v2_can_write_in_place_when_asked_deliberately(tmp_path):
    predictor = _predictor(tmp_path, api_version="2", predictions_suffix="", allow_inplace=True)
    assert predictor._pred_dir(tmp_path, "H1").name == "predictions_H1"


def test_v2_defaults_to_the_observed_track_filter(tmp_path):
    assert _predictor(tmp_path, api_version="2").track_filter == {"imputation_mode": "observed"}
    assert _predictor(tmp_path, api_version="1").track_filter == {}
