"""LangGraph StateGraph definition for the ContentForge pipeline.

Flow:
    START -> research -> hook -> script -> visual -> growth -> (conditional)
                                                                   |
                                                        POST/SKIP -> END
                                                        REWORK -> hook (max 1 rework)
"""

import asyncio
import json
import logging
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.graph.nodes import (
    growth_node,
    hook_node,
    research_node,
    script_node,
    visual_node,
)
from src.graph.state import PipelineState
from src.history import log_run

logger = logging.getLogger(__name__)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent.parent / "examples"
TOTAL_STEPS = 5

# Called after each step as on_progress(step_num, total_steps, agent_name).
ProgressCallback = Callable[[int, int, str], None]


def _should_rework(state: PipelineState) -> str:
    """Route back to Hook on the first REWORK verdict, otherwise finish."""
    verdict = state.get("final_call", "POST")
    rework_count = state.get("rework_count", 0)

    if verdict == "REWORK" and rework_count <= 1:
        logger.info("Growth said REWORK — looping back to Hook (attempt %d)", rework_count)
        return "hook"
    return END


def build_graph() -> CompiledStateGraph:
    """Wire the five nodes and the rework edge into a runnable graph."""
    graph = StateGraph(PipelineState)

    graph.add_node("research", research_node)
    graph.add_node("hook", hook_node)
    graph.add_node("script", script_node)
    graph.add_node("visual", visual_node)
    graph.add_node("growth", growth_node)

    graph.add_edge(START, "research")
    graph.add_edge("research", "hook")
    graph.add_edge("hook", "script")
    graph.add_edge("script", "visual")
    graph.add_edge("visual", "growth")

    graph.add_conditional_edges(
        "growth",
        _should_rework,
        {"hook": "hook", END: END},
    )

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


def _save_run(
    profile: dict[str, str], research_material: str, outputs: dict[str, Any]
) -> Path:
    """Save a run as JSON to examples/, in the same shape src/pipeline.py uses."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    unique_id = uuid.uuid4().hex[:8]
    record = {
        "timestamp": timestamp,
        "profile": profile,
        "research_material": research_material,
        "outputs": {name: asdict(result) for name, result in outputs.items()},
    }
    EXAMPLES_DIR.mkdir(exist_ok=True)
    path = EXAMPLES_DIR / f"run_{timestamp}_{unique_id}.json"
    path.write_text(json.dumps(record, indent=2))
    return path


def _stream_graph(
    initial_state: PipelineState, on_progress: ProgressCallback | None
) -> dict[str, Any]:
    """Run the graph, reporting each finished node, and return the final state."""
    config: RunnableConfig = {"configurable": {"thread_id": uuid.uuid4().hex}}
    final_state: dict[str, Any] = {}
    # "updates" says which node just finished; "values" is the merged state.
    events = build_graph().stream(initial_state, config, stream_mode=["updates", "values"])
    # With a list of modes each event is a (mode, chunk) pair; LangGraph's
    # type hints don't express that, hence the cast.
    for mode, chunk in cast(Iterator[tuple[str, dict[str, Any]]], events):
        if mode == "values":
            final_state = chunk
        elif on_progress:
            for node_name, update in chunk.items():
                on_progress(update["current_step"], TOTAL_STEPS, node_name.title())
    return final_state


def run_graph_pipeline(
    profile: dict[str, str],
    research_material: str,
    on_progress: ProgressCallback | None = None,
    use_cache: bool = True,
    rag_collection: str | None = None,
) -> dict[str, Any]:
    """Run the LangGraph pipeline and save the result.

    Same return keys as src.pipeline.run_pipeline. Two differences: a REWORK
    verdict reruns Hook through Growth once, so on_progress reports steps 2-5
    a second time; and rag_collection (optional) names a collection of
    uploaded documents whose relevant chunks Research gets as extra context.

    Raises:
        RuntimeError: If any agent fails.
    """
    start_time = time.perf_counter()

    initial_state: PipelineState = {
        "profile": profile,
        "research_material": research_material,
        "use_cache": use_cache,
        "rework_count": 0,
        "current_step": 0,
    }
    if rag_collection:
        initial_state["rag_collection"] = rag_collection
    final_state = _stream_graph(initial_state, on_progress)

    outputs: dict[str, Any] = {
        "research": final_state["research"],
        "hook": final_state["hook"],
        "script": final_state["script"],
        "visual": final_state["visual"],
        "growth": final_state["growth"],
    }

    saved_path = _save_run(profile, research_material, outputs)
    outputs["saved_path"] = str(saved_path)
    outputs["profile"] = profile

    latency_seconds = time.perf_counter() - start_time
    try:
        outputs["run_id"] = log_run(outputs, latency_seconds, use_cache)
    except sqlite3.Error as error:
        logger.error("Failed to log run: %s", error)
        outputs["run_id"] = None

    return outputs


async def run_graph_pipeline_async(
    profile: dict[str, str],
    research_material: str,
    on_progress: ProgressCallback | None = None,
    use_cache: bool = True,
    rag_collection: str | None = None,
) -> dict[str, Any]:
    """Run run_graph_pipeline in a worker thread so the event loop isn't blocked."""
    return await asyncio.to_thread(
        run_graph_pipeline, profile, research_material, on_progress, use_cache, rag_collection
    )
