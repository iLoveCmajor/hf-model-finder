from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from embedding_cache import load_or_build
from retrieval_trials import TRIALS, trial_cache_key, trial_text


def test_bge_trials_match_window_and_initial_text():
    for version in ("short", "card"):
        small = TRIALS[f"bge-small-{version}"]
        base = TRIALS[f"bge-base-{version}"]
        assert (small.max_tokens, small.text, small.query_prefix, small.pooling) == (
            base.max_tokens, base.text, base.query_prefix, base.pooling,
        )
        assert (small.dimensions, base.dimensions) == (384, 768)


def test_trial_cache_key_includes_revision_window_pooling_and_text():
    trial = TRIALS["bge-small-card"]
    for variation in (
        replace(trial, revision="different"),
        replace(trial, max_tokens=128),
        replace(trial, pooling="mean"),
        replace(trial, text="short"),
    ):
        assert trial_cache_key(trial) != trial_cache_key(variation)


def test_experimental_cache_does_not_reuse_vectors_with_different_settings(tmp_path):
    calls = []

    def encode_batch(texts):
        calls.extend(texts)
        return np.ones((len(texts), 2))

    embedder = SimpleNamespace(path="same-model", encode_batch=encode_batch)
    path = str(tmp_path / "matrix.npy")
    load_or_build(["same input"], embedder, path, identity="384d_128_tokens")
    load_or_build(["same input"], embedder, path, identity="384d_128_tokens")
    load_or_build(["same input"], embedder, path, identity="384d_256_tokens")

    assert calls == ["same input", "same input"]


def test_long_card_preserves_the_task_header_and_extra_card_content():
    doc = {
        "embed_text": "Short summary", "pipeline_tag": "translation", "library_name": "transformers",
        "languages": ["en", "fr"], "topic_tags": [], "card_text": "Full card " * 100,
    }
    assert trial_text(doc, "short") == "Short summary"
    text = trial_text(doc, "card")
    assert text.startswith("machine translation:")
    assert text.endswith(doc["card_text"])
