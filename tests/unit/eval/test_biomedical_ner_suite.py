"""Unit tests for the public biomedical NER benchmark suite."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import pytest

from openmed.cli import main_module
from openmed.core.labels import CONDITION, MEDICATION, MICROORGANISM, OTHER
from openmed.eval.cache import hash_fixture_set
from openmed.eval.datasets import (
    BC2GM,
    BC5CDR,
    BIOMEDICAL_NER,
    BIOMEDICAL_NER_CORPORA,
    JNLPBA,
    NCBI_DISEASE,
    SPECIES_800,
    biomedical_ner_suite_metadata,
    license_for,
    load_biomedical_ner_corpus,
    load_biomedical_ner_fixtures,
    map_biomedical_ner_label,
    run_biomedical_ner_benchmark,
)
from openmed.eval.datasets.biomedical_ner import records_from_rows
from openmed.eval.metrics import EvalSpan
from openmed.eval.suites import load_suite_fixtures, suite_metadata


def test_biomedical_ner_label_mapping_is_canonical() -> None:
    assert map_biomedical_ner_label(BC5CDR, "Chemical") == MEDICATION
    assert map_biomedical_ner_label(BC5CDR, "Disease") == CONDITION
    assert map_biomedical_ner_label(NCBI_DISEASE, "SpecificDisease") == CONDITION
    assert map_biomedical_ner_label(JNLPBA, "protein") == OTHER
    assert map_biomedical_ner_label(SPECIES_800, "Species") == MICROORGANISM
    assert map_biomedical_ner_label(BC2GM, "GENE") == OTHER


def test_biomedical_ner_loader_builds_fixtures_from_synthetic_sources(
    tmp_path: Path,
) -> None:
    _write_synthetic_suite(tmp_path)

    fixtures = load_biomedical_ner_fixtures(tmp_path)

    labels_by_dataset: dict[str, list[str]] = defaultdict(list)
    text_by_dataset: dict[str, str] = {}
    for fixture in fixtures:
        dataset = str(fixture.metadata["dataset"])
        labels_by_dataset[dataset].extend(span.label for span in fixture.gold_spans)
        text_by_dataset[dataset] = fixture.text
        assert fixture.metadata["suite"] == BIOMEDICAL_NER
        assert fixture.metadata["license"] == license_for(dataset).to_dict()

    assert set(labels_by_dataset) == set(BIOMEDICAL_NER_CORPORA)
    assert labels_by_dataset[BC5CDR] == [MEDICATION, CONDITION]
    assert labels_by_dataset[NCBI_DISEASE] == [CONDITION]
    assert labels_by_dataset[JNLPBA] == [OTHER]
    assert labels_by_dataset[SPECIES_800] == [MICROORGANISM]
    assert labels_by_dataset[BC2GM] == [OTHER, OTHER]
    assert text_by_dataset[SPECIES_800] == "Escherichia coli grows"
    assert text_by_dataset[BC2GM] == "TP53 regulates EGFR"


def test_biomedical_ner_loader_uses_rows_loader_and_cache_dir(tmp_path: Path) -> None:
    calls = []

    def rows_loader(source, split, cache_dir):
        calls.append((source.corpus, split, cache_dir))
        return [_bigbio_row("bc5-rows", "Aspirin treats melanoma.", "Chemical", 0, 7)]

    corpus = load_biomedical_ner_corpus(
        BC5CDR,
        cache_dir=tmp_path,
        rows_loader=rows_loader,
        split="validation",
    )

    assert calls == [(BC5CDR, "validation", tmp_path)]
    assert len(corpus.records) == 1
    assert corpus.records[0].spans[0].canonical_label == MEDICATION


def test_biomedical_ner_report_contains_per_corpus_exact_and_relaxed_f1(
    tmp_path: Path,
) -> None:
    _write_synthetic_suite(tmp_path)
    fixtures = load_biomedical_ner_fixtures(tmp_path)

    def runner(fixture, model_name, device):
        assert model_name == "fixture-model"
        assert device == "cpu"
        return list(fixture.gold_spans)

    report = run_biomedical_ner_benchmark(
        fixtures,
        model_name="fixture-model",
        runner=runner,
        metadata=biomedical_ner_suite_metadata(),
    )

    data = report.to_dict()
    assert data["suite"] == BIOMEDICAL_NER
    assert data["metadata"]["scoring_protocol"] == "canonical_char_span"
    assert "entity_f1" not in data["metrics"]
    assert data["fixture_count"] == 5
    assert data["metrics"]["exact_span_f1"]["f1"] == 1.0
    assert set(data["metrics"]["per_corpus"]) == set(BIOMEDICAL_NER_CORPORA)
    for corpus in BIOMEDICAL_NER_CORPORA:
        corpus_metrics = data["metrics"]["per_corpus"][corpus]
        assert corpus_metrics["fixture_count"] == 1
        assert corpus_metrics["exact_span_f1"]["f1"] == 1.0
        assert corpus_metrics["relaxed_span_f1"]["f1"] == 1.0


def _native_fixture(*, include_token_offsets: bool = True):
    record = records_from_rows(
        JNLPBA,
        [
            {
                "id": "synthetic",
                "tokens": ["alpha", "binds", "beta"],
                "tags": ["B-protein", "O", "B-DNA"],
            }
        ],
        include_token_offsets=include_token_offsets,
    )[0]
    return record.to_benchmark_fixture()


def test_canonical_report_and_fixture_fingerprint_remain_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openmed.eval import harness

    native_fixture = _native_fixture()
    legacy_fixture = _native_fixture(include_token_offsets=False)
    expected_fixture = replace(
        native_fixture,
        metadata={
            key: value
            for key, value in native_fixture.metadata.items()
            if key != "token_offsets"
        },
    )
    assert legacy_fixture == expected_fixture
    assert hash_fixture_set([legacy_fixture]) == hash_fixture_set([expected_fixture])
    assert "token_offsets" not in legacy_fixture.metadata
    monkeypatch.setattr(harness.time, "perf_counter", lambda: 0.0)
    monkeypatch.setattr(harness, "_peak_rss_bytes", lambda: 100)

    def runner(fixture, *_):
        return fixture.gold_spans

    # The previous runner invoked the existing canonical harness and appended
    # one exact/relaxed F1 slice per corpus. Reconstruct its complete report.
    baseline = harness.run_benchmark(
        [expected_fixture],
        suite=BIOMEDICAL_NER,
        model_name="fixture-model",
        runner=runner,
        metadata=biomedical_ner_suite_metadata(),
    ).to_dict()
    corpus_metrics = harness.run_benchmark(
        [expected_fixture],
        suite=f"{BIOMEDICAL_NER}:{JNLPBA}",
        model_name="fixture-model",
        runner=runner,
        metadata={"corpus": JNLPBA, "suite": BIOMEDICAL_NER},
    ).to_dict()["metrics"]
    baseline["metrics"]["per_corpus"] = {
        JNLPBA: {
            "exact_span_f1": corpus_metrics["exact_span_f1"],
            "relaxed_span_f1": corpus_metrics["relaxed_span_f1"],
            "fixture_count": 1,
            "span_count": 2,
        }
    }
    actual = run_biomedical_ner_benchmark(
        [legacy_fixture],
        model_name="fixture-model",
        runner=runner,
    ).to_dict()
    assert actual["metadata"].pop("scoring_protocol") == "canonical_char_span"
    assert actual == baseline


def test_native_biomedical_loader_automatically_retains_token_offsets(
    tmp_path: Path,
) -> None:
    _write_synthetic_suite(tmp_path)
    report = run_biomedical_ner_benchmark(
        path=tmp_path,
        model_name="fixture-model",
        label_space="native",
        runner=lambda fixture, *_: fixture.gold_spans,
    )
    assert report.metrics["entity_f1"]["f1"] == 1.0
    assert set(report.metrics["per_corpus"]) == set(BIOMEDICAL_NER_CORPORA)
    with pytest.raises(ValueError, match="requires source token offsets"):
        run_biomedical_ner_benchmark(
            [_native_fixture(include_token_offsets=False)],
            model_name="fixture-model",
            label_space="native",
            runner=lambda fixture, *_: fixture.gold_spans,
        )


def test_native_biomedical_ner_strict_entity_f1_and_label_map() -> None:
    fixture = _native_fixture()
    assert [span.label for span in fixture.gold_spans] == [OTHER, OTHER]
    assert fixture.metadata["token_offsets"] == ((0, 5), (6, 11), (12, 16))
    calls = []

    def runner(fixture, model_name, device):
        calls.append((fixture.fixture_id, model_name, device))
        return [
            {"start": 0, "end": 5, "entity_group": "MODEL_PROTEIN"},
            EvalSpan(0, 5, "MODEL_PROTEIN"),  # duplicate is a false positive
            {"start": 13, "end": 16, "label": "MODEL_DNA"},  # partial token
        ]

    report = run_biomedical_ner_benchmark(
        [fixture],
        model_name="fixture-model",
        runner=runner,
        label_space="native",
        model_label_map={"MODEL_PROTEIN": "protein", "MODEL_DNA": "DNA"},
    ).to_dict()
    assert calls == [(fixture.fixture_id, "fixture-model", "cpu")]
    assert report["metadata"]["scoring_protocol"] == "native_entity_f1"
    assert report["metadata"]["fixture_set_sha256"] == (
        "sha256:" + hash_fixture_set([fixture])
    )
    assert report["metadata"]["model_label_map_sha256"] == (
        "sha256:5356df766fdc90003079a3c1c479e3a9bd5acdf3b2e39ddbca58e213c1c323a3"
    )
    metrics = report["metrics"]
    assert "exact_span_f1" not in metrics
    assert metrics["entity_f1"] == {
        "true_positives": 1,
        "false_positives": 2,
        "false_negatives": 1,
        "precision": 1 / 3,
        "recall": 1 / 2,
        "f1": pytest.approx(2 / 5),
    }
    by_label = metrics["entity_f1_by_label"]
    assert set(by_label) == {"protein", "DNA"}
    assert by_label["protein"]["f1"] == pytest.approx(2 / 3)
    assert by_label["DNA"]["f1"] == 0
    assert metrics["per_corpus"][JNLPBA]["entity_f1"] == metrics["entity_f1"]
    assert metrics["per_corpus"][JNLPBA]["span_count"] == 2
    assert "alpha" not in json.dumps(report)
    assert "beta" not in json.dumps(report)


def test_native_biomedical_ner_does_not_match_entities_across_documents() -> None:
    fixtures = [
        record.to_benchmark_fixture()
        for record in records_from_rows(
            JNLPBA,
            [
                {"id": "one", "tokens": ["alpha"], "tags": ["B-protein"]},
                {"id": "two", "tokens": ["alpha"], "tags": ["O"]},
            ],
            include_token_offsets=True,
        )
    ]

    def runner(fixture, _model_name, _device):
        return [EvalSpan(0, 5, "protein")] if not fixture.gold_spans else []

    metrics = run_biomedical_ner_benchmark(
        fixtures, model_name="fixture-model", label_space="native", runner=runner
    ).metrics["entity_f1"]
    assert metrics["true_positives"] == 0
    assert metrics["false_positives"] == metrics["false_negatives"] == 1


def test_native_biomedical_ner_bigbio_uses_strict_character_entities() -> None:
    fixture = records_from_rows(
        BC5CDR,
        [_bigbio_row("synthetic", "alpha", "Chemical", 0, 5)],
    )[0].to_benchmark_fixture()
    report = run_biomedical_ner_benchmark(
        [fixture],
        model_name="fixture-model",
        label_space="native",
        runner=lambda *_: [EvalSpan(0, 5, "Chemical")],
    )
    assert report.metrics["entity_f1"]["f1"] == 1
    assert set(report.metrics["entity_f1_by_label"]) == {"Chemical"}


def test_native_biomedical_ner_requires_explicit_raw_model_runner() -> None:
    # No implicit PII model post-processing or corpus download in native mode.
    with pytest.raises(ValueError, match="source-label-preserving runner"):
        run_biomedical_ner_benchmark(model_name="fixture-model", label_space="native")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"label_space": "unknown"}, "unsupported biomedical NER label_space"),
        ({"model_label_map": {}}, "requires native label_space"),
        (
            {"label_space": "native", "model_label_map": {}},
            "missing an emitted model label",
        ),
        (
            {"label_space": "native", "model_label_map": {"protein": "OTHER"}},
            "not registered",
        ),
    ],
)
def test_native_biomedical_ner_rejects_bad_protocol_or_mapping(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        run_biomedical_ner_benchmark(
            [_native_fixture()],
            model_name="fixture-model",
            runner=lambda *_: [EvalSpan(0, 5, "protein")],
            **kwargs,
        )


def test_biomedical_ner_suite_registry_and_metadata(tmp_path: Path) -> None:
    _write_synthetic_suite(tmp_path)

    fixtures = load_suite_fixtures(BIOMEDICAL_NER, path=tmp_path, task="ner")
    metadata = suite_metadata(BIOMEDICAL_NER)

    assert len(fixtures) == 5
    assert metadata["suite"] == BIOMEDICAL_NER
    assert metadata["licenses"][BC5CDR] == license_for(BC5CDR).to_dict()
    assert metadata["sources"][BC2GM]["repository"] == "bigbio/blurb"


def test_biomedical_ner_rejects_relation_task(tmp_path: Path) -> None:
    _write_synthetic_suite(tmp_path)

    with pytest.raises(ValueError, match="only supports task='ner'"):
        load_biomedical_ner_fixtures(tmp_path, task="relation")


def test_cli_benchmark_clinical_biomedical_ner_emits_benchmark_report(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from openmed.eval import harness

    _write_synthetic_suite(tmp_path)

    def runner(fixture, model_name, device):
        return list(fixture.gold_spans)

    monkeypatch.setattr(harness, "default_model_runner", runner)

    result = main_module.main(
        [
            "benchmark",
            "clinical",
            "--suite",
            BIOMEDICAL_NER,
            "--task",
            "ner",
            "--input",
            str(tmp_path),
        ]
    )

    assert result == 0
    output = json.loads(capsys.readouterr().out)
    assert output["suite"] == BIOMEDICAL_NER
    assert output["model_name"] == "disease_detection_superclinical"
    assert output["metadata"]["licenses"][SPECIES_800]["license_id"]
    assert output["metrics"]["per_corpus"][BC5CDR]["exact_span_f1"]["f1"] == 1.0
    assert output["metrics"]["per_corpus"][SPECIES_800]["relaxed_span_f1"]["f1"] == 1.0


def test_biomedical_ner_licenses_are_registered() -> None:
    for corpus in BIOMEDICAL_NER_CORPORA:
        dataset_license = license_for(corpus)
        assert dataset_license.dataset == corpus
        assert dataset_license.redistribution == "download-on-demand"
        assert dataset_license.source_url


def _write_synthetic_suite(root: Path) -> None:
    _write_json(
        root / f"{BC5CDR}.json",
        [
            _bigbio_row("bc5-1", "Aspirin treats melanoma.", "Chemical", 0, 7),
            _bigbio_entity_row("Disease", 15, 23, "melanoma"),
        ],
    )
    _write_json(
        root / f"{NCBI_DISEASE}.json",
        [_bigbio_row("ncbi-1", "Breast cancer progresses.", "Disease", 0, 13)],
    )
    _write_json(
        root / f"{JNLPBA}.json",
        [_bigbio_row("jnlpba-1", "BRCA1 protein activates T cells.", "protein", 0, 13)],
    )
    (root / f"{SPECIES_800}.conll").write_text(
        "Escherichia B-Species\ncoli I-Species\ngrows O\n",
        encoding="utf-8",
    )
    (root / f"{BC2GM}.conll").write_text(
        "TP53 B-GENE\nregulates O\nEGFR B-GENE\n",
        encoding="utf-8",
    )


def _write_json(path: Path, rows: list[dict[str, object]]) -> None:
    if len(rows) == 2 and "entities" in rows[0] and "type" in rows[1]:
        rows[0]["entities"].append(rows[1])
        rows = [rows[0]]
    path.write_text(json.dumps({"documents": rows}), encoding="utf-8")


def _bigbio_row(
    record_id: str,
    text: str,
    label: str,
    start: int,
    end: int,
) -> dict[str, object]:
    return {
        "entities": [_bigbio_entity_row(label, start, end, text[start:end])],
        "id": record_id,
        "passages": [{"offsets": [[0, len(text)]], "text": text}],
    }


def _bigbio_entity_row(
    label: str,
    start: int,
    end: int,
    text: str,
) -> dict[str, object]:
    return {
        "id": f"T{start}-{end}",
        "offsets": [[start, end]],
        "text": [text],
        "type": label,
    }
