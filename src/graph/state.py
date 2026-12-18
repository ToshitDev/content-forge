"""Typed state that flows through every node in the LangGraph pipeline.

LangGraph merges each node's return dict into this shared state, so
a node only needs to return the keys it sets — everything else
carries forward untouched. Using TypedDict (not a dataclass) because
that's what LangGraph's StateGraph expects: a dict subtype whose
keys it can introspect for channel definitions.
"""

from typing import TypedDict

from src.models import GrowthReview, HookOutput, ResearchOutput, ScriptOutput, VisualOutput


class PipelineState(TypedDict, total=False):
    """Everything the graph's nodes read and write during one run."""

    # --- Inputs (set once at the start) ---
    profile: dict[str, str]
    research_material: str
    use_cache: bool
    rag_collection: str  # optional: collection of uploaded docs to retrieve from

    # --- Agent outputs (set by their respective nodes) ---
    research: ResearchOutput
    chosen_idea: str
    hook: HookOutput
    winning_hook: str
    script: ScriptOutput
    script_text: str
    visual: VisualOutput
    visual_plan_text: str
    growth: GrowthReview

    # --- Control flow ---
    final_call: str  # POST / REWORK / SKIP — drives conditional edge
    rework_count: int  # how many times Growth has said REWORK

    # --- Metadata ---
    current_step: int
    saved_path: str
    run_id: int | None
    error: str | None
