import json

import pytest

from engine.agent.benchmarks.officeqa_index import build_officeqa_index
from engine.agent.benchmarks.officeqa_manifest import load_officeqa_manifest
from engine.agent.retrieval_tools import search_reference_corpus


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    root = tmp_path / "corpus"
    root.mkdir()
    monkeypatch.setenv("OFFICEQA_CORPUS_DIR", str(root))
    monkeypatch.delenv("OFFICEQA_INDEX_DIR", raising=False)
    for year in (1940, 1953):
        (root / f"defense_{year}.json").write_text(json.dumps({"title": f"Defense {year}"}))
    return root


@pytest.mark.parametrize("location", [".officeqa_index", "custom/index", "."])
def test_rebuild_does_not_index_generated_metadata(corpus, location):
    target = corpus / location
    build_officeqa_index(corpus, target)
    summary = build_officeqa_index(corpus, target)
    assert summary["document_count"] == 2
    assert [r["relative_path"] for r in load_officeqa_manifest(corpus, target)] == [
        "defense_1940.json",
        "defense_1953.json",
    ]


def test_bad_explicit_root_does_not_silently_use_environment(corpus):
    with pytest.raises(FileNotFoundError):
        build_officeqa_index(corpus / "missing")


@pytest.mark.parametrize("indexed", [False, True])
def test_hard_sources_stay_scoped_when_unresolved_or_partially_matched(corpus, indexed):
    if indexed:
        build_officeqa_index(corpus)
    args = {"query": "defense", "source_files_policy": "hard", "source_files": ["absent.json"]}
    missing = search_reference_corpus.invoke(args)
    assert missing["results"] == missing["documents"] == []
    assert missing["source_files_filter_applied"] is True
    args["source_files"].append("defense_1940")
    result = search_reference_corpus.invoke(args)
    assert [item["path"] for item in result["documents"]] == ["defense_1940.json"]
    assert result["result_count"] == 1
    for mode in ("soft", "off"):
        assert search_reference_corpus.invoke({**args, "source_files_policy": mode})["result_count"] == 2


@pytest.mark.parametrize("indexed", [False, True])
def test_hard_source_prefers_exact_path_over_colliding_aliases(corpus, indexed):
    other = corpus / "more"
    other.mkdir()
    (other / "defense_1940.json").write_text('{"title": "Other defense"}')
    if indexed:
        build_officeqa_index(corpus)
    args = {"query": "defense", "source_files_policy": "hard", "source_files": ["defense_1940.json"]}
    result = search_reference_corpus.invoke(args)
    assert [item["path"] for item in result["documents"]] == ["defense_1940.json"]


@pytest.mark.parametrize("indexed", [False, True])
def test_ambiguous_basename_does_not_select_an_arbitrary_document(corpus, indexed):
    for folder in ("one", "two"):
        (corpus / folder).mkdir()
        (corpus / folder / "summary.txt").write_text("defense")
    if indexed:
        build_officeqa_index(corpus)
    args = {"query": "defense", "source_files_policy": "hard", "source_files": ["summary.txt"]}
    assert search_reference_corpus.invoke(args)["documents"] == []
    result = search_reference_corpus.invoke({**args, "source_files": ["two/summary.txt"]})
    assert [item["path"] for item in result["documents"]] == ["two/summary.txt"]


def test_invalid_file_limit_does_not_overwrite_existing_index(corpus):
    build_officeqa_index(corpus)
    with pytest.raises(ValueError):
        build_officeqa_index(corpus, max_files=0)
    assert len(load_officeqa_manifest(corpus)) == 2


@pytest.mark.parametrize("indexed", [False, True])
def test_hard_sources_do_not_substitute_a_different_extension(corpus, indexed):
    if indexed:
        build_officeqa_index(corpus)
    args = {"query": "defense", "source_files_policy": "hard", "source_files": ["defense_1940.pdf"]}
    assert search_reference_corpus.invoke(args)["documents"] == []
    soft = search_reference_corpus.invoke({**args, "source_files_policy": "soft"})
    assert soft["source_files_prior_applied"] is True
