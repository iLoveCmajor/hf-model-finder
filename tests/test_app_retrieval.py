import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openai
from streamlit.testing.v1 import AppTest

import db
import embedder
from model_finder import Recommendation

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_f4_streamlit_applies_filters_keeps_history_and_links_verified_candidate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APP_PASSWORD", "")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "monitoring.db")
    source = tmp_path / "data"
    source.mkdir()
    records = [
        {"id": "org/translator", "pipeline_tag": "translation", "license": "mit", "params": 20_000_000,
         "languages": ["en", "fr"], "embed_text": "translation", "card_text": "French and English translator"},
        {"id": "org/irrelevant", "pipeline_tag": "text-generation", "license": "apache-2.0", "params": 200_000_000,
         "languages": ["en"], "embed_text": "generation", "card_text": "Generates English text"},
    ]
    (source / "models.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    calls = []

    class FakeEmbedder:
        path = "local-test"

        def __init__(self, *args, **kwargs):
            pass

        def encode_batch(self, texts):
            return np.tile([1.0, 0.0], (len(texts), 1))

        def encode(self, _text):
            return np.array([1.0, 0.0])

    def parse(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(output_parsed=Recommendation(model_id="org/translator", reason="Verified fit."))

    monkeypatch.setattr(embedder, "Embedder", FakeEmbedder)
    monkeypatch.setattr(openai, "OpenAI", lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))

    app = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert not app.exception
    app.selectbox(key="filter_task").select("translation")
    app.selectbox(key="filter_license").select("apache-2.0")
    app.chat_input[0].set_value("Need an English to French translator").run()
    assert not app.exception
    assert not calls
    assert any("No verified match" in item.value for item in app.markdown)
    assert any("translation, apache-2.0" in item.value for item in app.caption)

    app.selectbox(key="filter_license").select("mit")
    app.chat_input[0].set_value("Find an MIT English to French translator").run()
    assert not app.exception
    assert len(calls) == 1
    prompt = json.loads(calls[0]["input"][-1]["content"])
    assert [doc["id"] for doc in prompt["candidates"]] == ["org/translator"]
    assert any("https://huggingface.co/org/translator" in item.value for item in app.markdown)
    link = "**Recommended: [org/translator](https://huggingface.co/org/translator)**"
    assert any(item.value == link for item in app.markdown)
    assert not any("ANSWER:" in item.value for item in app.markdown)
    assert len(app.chat_message) == 4
    assert db.get_stats()["total"] == 2
