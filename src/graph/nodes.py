"""LangGraph node functions — one per agent in the ContentForge pipeline.

Each node:
1. Loads a prompt template from src/prompts/<name>.txt
2. Fills its [PLACEHOLDER] tokens from the shared PipelineState
3. Calls ChatAnthropic (the LangChain wrapper around Anthropic's API)
4. Parses the JSON response into the matching dataclass from src/models
5. Returns a partial state dict that LangGraph merges back into PipelineState

The nodes reuse the EXACT same prompt templates and dataclass models as
the original agents — this is a wiring change, not a prompt rewrite.
Placeholder matching, JSON cleanup, the response cache and the visual-plan
formatting are imported from the original code, so the two pipelines
build identical prompts and can't drift apart.
"""

import json
import logging
import re
import threading
import time
from typing import Any, TypeVar

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

from src import cache
from src.agents.base import (
    PLACEHOLDER_PATTERN,
    PROMPTS_DIR,
    _repair_mismatched_brackets,
    _strip_code_fence,
)
from src.graph.state import PipelineState
from src.models import GrowthReview, HookOutput, ResearchOutput, ScriptOutput, VisualOutput
from src.pipeline import _format_visual_plan
from src.rag import retrieve

load_dotenv()  # ChatAnthropic reads ANTHROPIC_API_KEY from the environment

logger = logging.getLogger(__name__)

MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 4000
RETRY_DELAYS = (1, 2)  # seconds to wait after the 1st and 2nd bad response

ModelT = TypeVar("ModelT", ResearchOutput, HookOutput, ScriptOutput, VisualOutput, GrowthReview)

# Simple token-bucket rate limiter (shared across nodes and runs). Locked
# because run_graph_pipeline_async runs each pipeline in its own thread.
_bucket_capacity = 5.0
_bucket_tokens = _bucket_capacity
_bucket_last_refill = time.monotonic()
_bucket_refill_rate = 2.0  # tokens per second
_bucket_lock = threading.Lock()


def _refill_bucket() -> None:
    """Add tokens for the time elapsed since the last refill."""
    global _bucket_tokens, _bucket_last_refill
    now = time.monotonic()
    elapsed = now - _bucket_last_refill
    _bucket_tokens = min(_bucket_capacity, _bucket_tokens + elapsed * _bucket_refill_rate)
    _bucket_last_refill = now


def _acquire_token() -> None:
    """Block until a token is available, then consume it."""
    global _bucket_tokens
    with _bucket_lock:
        _refill_bucket()
        while _bucket_tokens < 1.0:
            time.sleep(0.1)
            _refill_bucket()
        _bucket_tokens -= 1.0


def _fill_template(template: str, inputs: dict[str, str]) -> str:
    """Replace [PLACEHOLDER] tokens in one pass.

    One pass (not repeated str.replace) so bracketed text inside a value,
    such as the script's own [PAUSE] or [HOOK] labels, is never re-filled.
    """

    def substitute(match: re.Match) -> str:
        return str(inputs.get(match.group(1).lower(), match.group(0)))

    return PLACEHOLDER_PATTERN.sub(substitute, template)


def _parse_json(text: str) -> dict[str, Any]:
    """Parse a model reply, tolerating code fences and mismatched brackets."""
    return json.loads(_repair_mismatched_brackets(_strip_code_fence(text)))


def _call_llm(prompt: str) -> str:
    """Send one prompt to Claude and return the text of the reply.

    Raises:
        ValueError: If the reply was cut off by max_tokens.
    """
    _acquire_token()
    # mypy only sees the pydantic alias names (model_name=...), hence the ignore.
    llm = ChatAnthropic(model=MODEL, max_tokens=MAX_TOKENS)  # type: ignore[call-arg]
    response = llm.invoke([HumanMessage(content=prompt)])
    if response.response_metadata.get("stop_reason") == "max_tokens":
        raise ValueError(f"Response was truncated (hit max_tokens={MAX_TOKENS})")
    # .content is a plain string for text-only replies, else a list of blocks.
    if isinstance(response.content, str):
        return response.content
    return "".join(
        block["text"]
        for block in response.content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _generate(prompt: str, model_class: type[ModelT], use_cache: bool) -> ModelT:
    """Return the parsed reply for `prompt`, from cache or from the API.

    A reply that doesn't parse is retried, and only a reply that does
    parse is ever written to the cache.
    """
    key = cache.cache_key(prompt)
    if use_cache:
        cached = cache.get(key)
        if cached is not None:
            logger.info("[cache hit] %s", model_class.__name__)
            return model_class.from_dict(_parse_json(cached))

    for delay in (*RETRY_DELAYS, None):
        try:
            raw_text = _call_llm(prompt)
            result = model_class.from_dict(_parse_json(raw_text))
            break
        # ValueError covers bad JSON and a missing key in from_dict().
        except (ValueError, TypeError) as exc:
            if delay is None:
                raise
            logger.warning("Bad response, retrying in %ds: %s", delay, exc)
            time.sleep(delay)

    if use_cache:
        cache.set(key, raw_text)
    return result


def _run_agent_step(
    template_name: str,
    inputs: dict[str, str],
    model_class: type[ModelT],
    use_cache: bool,
) -> ModelT:
    """Run one agent: fill its template, call the model, parse the reply.

    Raises:
        RuntimeError: On any failure (API or parsing), naming the agent.
            app.py only catches RuntimeError.
    """
    try:
        template = (PROMPTS_DIR / f"{template_name}.txt").read_text()
        return _generate(_fill_template(template, inputs), model_class, use_cache)
    except Exception as exc:
        logger.error("%s agent failed: %s", template_name, exc)
        raise RuntimeError(f"{template_name} agent failed: {exc}") from exc


def _with_reference_context(state: PipelineState) -> str:
    """Return the research material, with retrieved document chunks prepended.

    Returns the material unchanged if no collection was chosen or nothing
    was found, so runs without uploaded documents behave exactly as before.
    The user's own material stays in the prompt, under its own label, so
    the model doesn't mistake reference documents for audience comments.

    Raises:
        RuntimeError: If retrieval fails (the app only catches RuntimeError).
    """
    material = state["research_material"]
    collection = state.get("rag_collection")
    if not collection:
        return material

    profile = state["profile"]
    try:
        chunks = retrieve(f"{profile['niche']} {profile['audience']}", collection)
    except Exception as exc:
        logger.error("RAG retrieval failed: %s", exc)
        raise RuntimeError(f"Reference document retrieval failed: {exc}") from exc
    if not chunks:
        return material

    logger.info("Retrieved %d reference chunks from '%s'", len(chunks), collection)
    # Attribution lets the Research agent tell which document each passage is from.
    context = "\n\n".join(f"[From {chunk['source']}] {chunk['text']}" for chunk in chunks)
    return (
        f"Reference context from uploaded documents:\n{context}\n\n"
        f"Audience material:\n{material}"
    )


def research_node(state: PipelineState) -> dict:
    """Turn the raw audience material into ideas and pick one."""
    profile = state["profile"]
    research_material = _with_reference_context(state)
    result = _run_agent_step("research", {
        "niche": profile["niche"],
        "audience": profile["audience"],
        "platform": profile["platform"],
        "brand_voice": profile["brand_voice"],
        "research_material": research_material,
    }, ResearchOutput, state["use_cache"])

    best = result.top_picks[0] if result.top_picks else result.ideas[0]
    return {
        "research": result,
        "chosen_idea": best.idea,
        "current_step": 1,
    }


def hook_node(state: PipelineState) -> dict:
    """Write hooks for the chosen idea and pick a winner."""
    profile = state["profile"]
    # On a rework the prompt is unchanged, so a cache hit would just return
    # the hook Growth already rejected.
    use_cache = state["use_cache"] and state.get("rework_count", 0) == 0
    result = _run_agent_step("hook", {
        "niche": profile["niche"],
        "audience": profile["audience"],
        "platform": profile["platform"],
        "brand_voice": profile["brand_voice"],
        "chosen_idea": state["chosen_idea"],
    }, HookOutput, use_cache)

    return {
        "hook": result,
        "winning_hook": result.winner.text,
        "current_step": 2,
    }


def script_node(state: PipelineState) -> dict:
    """Expand the winning hook into a full script."""
    profile = state["profile"]
    result = _run_agent_step("script", {
        "niche": profile["niche"],
        "audience": profile["audience"],
        "platform": profile["platform"],
        "format": profile["format"],
        "brand_voice": profile["brand_voice"],
        "cta": profile["cta"],
        "winning_hook": state["winning_hook"],
    }, ScriptOutput, state["use_cache"])

    return {
        "script": result,
        "script_text": result.script,
        "current_step": 3,
    }


def visual_node(state: PipelineState) -> dict:
    """Plan the frames and cover for the script."""
    profile = state["profile"]
    result = _run_agent_step("visual", {
        "platform": profile["platform"],
        "format": profile["format"],
        "brand_voice": profile["brand_voice"],
        # Optional, same default as src/pipeline.py.
        "person_preference": profile.get("person_preference", "Face visible"),
        "script": state["script_text"],
    }, VisualOutput, state["use_cache"])

    return {
        "visual": result,
        "visual_plan_text": _format_visual_plan(result),
        "current_step": 4,
    }


def growth_node(state: PipelineState) -> dict:
    """Score the finished package and decide POST / REWORK / SKIP."""
    profile = state["profile"]
    result = _run_agent_step("growth", {
        "niche": profile["niche"],
        "audience": profile["audience"],
        "platform": profile["platform"],
        "cta": profile["cta"],
        "hook": state["winning_hook"],
        "script": state["script_text"],
        "visual_plan": state["visual_plan_text"],
    }, GrowthReview, state["use_cache"])

    rework_count = state.get("rework_count", 0)
    if result.final_call == "REWORK":
        rework_count += 1

    return {
        "growth": result,
        "final_call": result.final_call,
        "rework_count": rework_count,
        "current_step": 5,
    }
