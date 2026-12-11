import json
import time
from pathlib import Path
from types import SimpleNamespace

import openai
from streamlit.testing.v1 import AppTest

from model_finder import Recommendation

calls = []


def parse(**kwargs):
    candidate = json.loads(kwargs["input"][-1]["content"])["candidates"][0]["id"]
    calls.append(candidate)
    return SimpleNamespace(output_parsed=Recommendation(model_id=candidate, reason="Smoke-test provider response."))


openai.OpenAI = lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse))
cache = Path("data/model_embeddings.npy")
before = cache.stat().st_mtime_ns
started = time.perf_counter()
app = AppTest.from_file("app.py", default_timeout=60).run()
startup = time.perf_counter() - started
assert not app.exception, app.exception
assert cache.stat().st_mtime_ns == before, "The image should reuse its prebuilt MiniLM cache"
assert any("3,613" in caption.value for caption in app.caption)

app.selectbox(key="filter_task").select("table-question-answering")
app.selectbox(key="filter_license").select("apache-2.0")
app.chat_input[0].set_value("Find Apache-2.0 table question answering").run()
assert not app.exception, app.exception
assert not calls
assert any("No verified match" in element.value for element in app.markdown)

app.selectbox(key="filter_license").select("mit")
app.chat_input[0].set_value("Find MIT table question answering").run()
assert not app.exception, app.exception
assert calls == ["microsoft/tapex-base-finetuned-wikisql"]
assert any("https://huggingface.co/microsoft/tapex-base-finetuned-wikisql" in element.value for element in app.markdown)
assert len(app.chat_message) == 4
print(json.dumps({
    "cold_app_session_seconds": startup, "prebuilt_cache_reused": True, "case_count": 2,
    "zero_candidates_without_provider": True, "eligible_model": calls[0],
    "cgroup_peak_mib": int(Path("/sys/fs/cgroup/memory.peak").read_text()) / 2**20,
}))
