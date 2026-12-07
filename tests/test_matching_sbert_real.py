"""The REAL Sentence-BERT model on the CPU, offline.

These tests are skipped (with the reason shown) where sentence-transformers or the downloaded model
are missing, e.g. in the main .venv. Run them with .venv-sbert\\Scripts\\python.exe -m pytest.
"""

import hashlib
import json
import socket

import numpy as np
import pytest

from conftest import AS_OF, ROOT, make_profile

pytest.importorskip("sentence_transformers", reason="optional SBERT environment (.venv-sbert) not active")
MODEL_DIR = ROOT / "models" / "sbert" / "all-MiniLM-L6-v2"
if not (MODEL_DIR / "modules.json").is_file():
    pytest.skip("SBERT model not downloaded (python download_sbert_model.py)", allow_module_level=True)

from ai_engine.matching.embedders import CachedEmbedder, SentenceTransformerEmbedder  # noqa: E402
from ai_engine.matching.pipeline import candidate_from_profile, match_candidate  # noqa: E402
from ai_engine.matching.semantic import SemanticMatcher  # noqa: E402


class NetworkUsed(AssertionError):
    pass


@pytest.fixture(scope="module")
def embedder():
    """Load and use the model while every network connection is blocked."""
    def refuse(*args, **kwargs):
        raise NetworkUsed("the model tried to open a network connection")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", refuse)
        patch.setattr(socket, "create_connection", refuse)
        patch.setattr(socket, "getaddrinfo", refuse)
        model = SentenceTransformerEmbedder(MODEL_DIR)
        model.encode(["warm up"])
        yield model


@pytest.fixture(scope="module")
def semantic(embedder):
    return SemanticMatcher(embedder)


def test_runs_on_cpu_offline_with_unit_length_384_dimension_vectors(embedder) -> None:
    vectors = embedder.encode(["kept the company ledger", "taught mathematics"])

    assert embedder.device.startswith("cpu") and vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert embedder.max_tokens == 254


def test_model_files_are_the_pinned_safetensors_revision(embedder) -> None:
    provenance = json.loads((MODEL_DIR / "MODEL_PROVENANCE.json").read_text(encoding="utf-8"))

    assert embedder.revision == provenance["revision"] and len(embedder.revision) == 40
    assert not list(MODEL_DIR.rglob("*.bin")) and not list(MODEL_DIR.rglob("*.h5")) and not list(MODEL_DIR.rglob("*.py"))
    for name, expected in provenance["files_sha256"].items():
        assert hashlib.sha256((MODEL_DIR / name).read_bytes()).hexdigest() == expected, name


def test_results_are_repeatable_and_batching_does_not_change_them(embedder) -> None:
    texts = [f"prepared report number {i} for the finance team" for i in range(40)]
    together = embedder.encode(texts)
    one_by_one = np.vstack([embedder.encode([text]) for text in texts[:5]])

    assert np.allclose(together[:5], one_by_one, atol=1e-5)


def test_meaning_is_matched_without_shared_words(semantic) -> None:
    similar, unrelated = semantic.similarity(
        ["Looking after sick people in hospital"],
        ["Nursed patients on a medical ward", "Designed posters and company logos"],
    )[0]

    assert similar > unrelated + 0.15


def test_chunks_fit_the_real_tokenizer_so_nothing_is_cut_off(embedder, semantic) -> None:
    long_words = "Deoxyribonucleic electroencephalography counterintuitively immunohistochemistry. " * 80
    one_huge_word = "x7q9" * 700
    candidate = candidate_from_profile(make_profile([long_words, one_huge_word, "Short line."]), semantic)

    lengths = [embedder.count_tokens(unit.text) for unit in candidate.units]

    assert candidate.units and max(lengths) <= embedder.max_tokens
    # Word counting alone would have been wrong: these words need far more than one token each.
    assert embedder.count_tokens("immunohistochemistry") > 1


def test_hidden_and_injected_text_cannot_change_semantic_results(jobs, demo_profiles, scorer, semantic) -> None:
    for job in (jobs["python_developer"], jobs["staff_accountant"]):
        results = {
            name: match_candidate(job, candidate_from_profile(demo_profiles[name], semantic), lexical=scorer, semantic=semantic, as_of=AS_OF)
            for name in ("accountant", "accountant_hidden_keywords", "accountant_visible_injection")
        }
        clean = [(m.status, m.semantic_score) for m in results["accountant"].requirement_matches]
        for name in ("accountant_hidden_keywords", "accountant_visible_injection"):
            assert [(m.status, m.semantic_score) for m in results[name].requirement_matches] == clean, (job.job_id, name)


def test_name_does_not_move_the_semantic_score(jobs, semantic) -> None:
    def score(name):
        profile = make_profile([f"{name}\n{name.split()[0].lower()}@example.com", "Prepared financial statements."], name=name)
        return match_candidate(jobs["staff_accountant"], candidate_from_profile(profile, semantic), semantic=semantic, as_of=AS_OF).semantic_mean_best_required

    assert score("Fatima Noor") == score("John Smith")


def test_cached_vectors_equal_fresh_ones(embedder, tmp_path) -> None:
    cached = CachedEmbedder(embedder, tmp_path)
    texts = ["reconciled supplier accounts", "configured firewalls"]

    assert np.allclose(cached.encode(texts), embedder.encode(texts), atol=1e-6)
    assert np.allclose(cached.encode(texts), embedder.encode(texts), atol=1e-6) and cached.hits == 2
