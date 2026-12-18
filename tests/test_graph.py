"""Tests for the LangGraph pipeline in src/graph/.

ChatAnthropic is replaced with a fake, so the real graph, routing, parsing
and caching run end to end with no network access.
"""

import json

import pytest
from langchain_core.messages import AIMessage
from test_pipeline import FAKE_RESPONSES

from src import cache
from src.graph import nodes, pipeline

PROFILE = {
    "niche": "n",
    "audience": "a",
    "platform": "Instagram",
    "format": "reel",
    "brand_voice": "v",
    "cta": "c",
}


class FakeLLM:
    """Stands in for ChatAnthropic and records every prompt it receives."""

    def __init__(self):
        self.responses = dict(FAKE_RESPONSES)
        self.stop_reason = "end_turn"
        self.calls: list[tuple[str, str]] = []  # (agent name, prompt)

    def __call__(self, **kwargs):
        return self

    def invoke(self, messages):
        prompt = messages[0].content
        agent = next(name for name in self.responses if f"the {name.title()} Agent" in prompt[:40])
        self.calls.append((agent, prompt))
        return AIMessage(
            content=self.responses[agent], response_metadata={"stop_reason": self.stop_reason}
        )

    def agents_called(self):
        return [agent for agent, _ in self.calls]


@pytest.fixture
def llm(monkeypatch, tmp_path):
    """Install the fake model and keep cache/examples/history out of the repo."""
    fake = FakeLLM()
    monkeypatch.setattr(nodes, "ChatAnthropic", fake)
    monkeypatch.setattr(nodes, "_acquire_token", lambda: None)
    monkeypatch.setattr(nodes, "RETRY_DELAYS", (0, 0))
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(pipeline, "EXAMPLES_DIR", tmp_path / "examples")
    monkeypatch.setattr(pipeline, "log_run", lambda *args: 7)
    return fake


def _verdict(final_call):
    growth = json.loads(FAKE_RESPONSES["growth"])
    growth["final_call"] = final_call
    return json.dumps(growth)


def test_runs_all_agents_in_order_and_reports_progress(llm):
    progress = []
    outputs = pipeline.run_graph_pipeline(PROFILE, "material", lambda *p: progress.append(p))

    assert llm.agents_called() == ["research", "hook", "script", "visual", "growth"]
    assert [step for step, _, _ in progress] == [1, 2, 3, 4, 5]
    assert outputs["growth"].final_call == "POST"
    assert outputs["run_id"] == 7
    # The Hook prompt gets the idea's text, not the TopPick object's repr.
    assert "i1" in llm.calls[1][1]
    assert "TopPick" not in llm.calls[1][1]


def test_rework_loops_back_to_hook_only_once(llm):
    llm.responses["growth"] = _verdict("REWORK")

    outputs = pipeline.run_graph_pipeline(PROFILE, "material", use_cache=False)

    rework_pass = ["hook", "script", "visual", "growth"]
    assert llm.agents_called() == ["research", *rework_pass, *rework_pass]
    assert outputs["growth"].final_call == "REWORK"


def test_cache_is_used_except_for_the_reworked_hook(llm):
    llm.responses["growth"] = _verdict("REWORK")
    pipeline.run_graph_pipeline(PROFILE, "material")
    llm.calls.clear()

    pipeline.run_graph_pipeline(PROFILE, "material")

    assert llm.agents_called() == ["hook"]


def test_use_cache_false_calls_the_api_every_time(llm):
    pipeline.run_graph_pipeline(PROFILE, "material", use_cache=False)
    pipeline.run_graph_pipeline(PROFILE, "material", use_cache=False)

    assert len(llm.calls) == 10


def test_fenced_reply_with_mismatched_bracket_parses(llm):
    broken = FAKE_RESPONSES["growth"].replace('"j6"}', '"j6"]')
    llm.responses["growth"] = f"```json\n{broken}\n```"

    outputs = pipeline.run_graph_pipeline(PROFILE, "material")

    assert outputs["growth"].justifications["cta_strength"] == "j6"


def test_missing_key_is_retried_then_raises_and_is_not_cached(llm):
    llm.responses["research"] = "{}"

    with pytest.raises(RuntimeError, match="research agent failed"):
        pipeline.run_graph_pipeline(PROFILE, "material")

    assert llm.agents_called() == ["research"] * 3
    assert not cache.CACHE_DIR.exists()


def test_truncated_reply_raises(llm):
    llm.stop_reason = "max_tokens"

    with pytest.raises(RuntimeError, match="truncated"):
        pipeline.run_graph_pipeline(PROFILE, "material")


# --- RAG context in the Research prompt ---------------------------------------


def _research_prompt(llm):
    return next(prompt for agent, prompt in llm.calls if agent == "research")


def test_research_prompt_gets_retrieved_chunks_before_the_user_material(llm, monkeypatch):
    queries = []

    def fake_retrieve(query, collection):
        queries.append((query, collection))
        return [
            {"text": "chunk one", "source": "brand_guide.pdf", "chunk_index": 0},
            {"text": "chunk two", "source": "competitor_analysis.md", "chunk_index": 3},
        ]

    monkeypatch.setattr(nodes, "retrieve", fake_retrieve)

    pipeline.run_graph_pipeline(PROFILE, "my audience comments", rag_collection="docs")

    prompt = _research_prompt(llm)
    assert queries == [("n a", "docs")]  # niche + audience
    assert (
        "Reference context from uploaded documents:\n"
        "[From brand_guide.pdf] chunk one\n\n"
        "[From competitor_analysis.md] chunk two"
    ) in prompt
    assert prompt.index("chunk two") < prompt.index("my audience comments")
    assert "Audience material:\nmy audience comments" in prompt


@pytest.mark.parametrize("retrieved", [[], None])
def test_research_prompt_unchanged_without_documents(llm, monkeypatch, retrieved):
    """No collection, or a collection with no matches, leaves the prompt as before."""
    monkeypatch.setattr(nodes, "retrieve", lambda query, collection: retrieved or [])

    pipeline.run_graph_pipeline(
        PROFILE, "my audience comments", rag_collection="docs" if retrieved == [] else None
    )

    prompt = _research_prompt(llm)
    assert "Reference context" not in prompt
    assert "my audience comments" in prompt


def test_retrieval_failure_is_reported_as_runtime_error(llm, monkeypatch):
    def broken(query, collection):
        raise OSError("model download failed")

    monkeypatch.setattr(nodes, "retrieve", broken)

    with pytest.raises(RuntimeError, match="retrieval failed"):
        pipeline.run_graph_pipeline(PROFILE, "material", rag_collection="docs")
