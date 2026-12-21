# ContentForge

![CI](https://github.com/ToshitDev/content-forge/actions/workflows/ci.yml/badge.svg)

A multi-agent LLM pipeline orchestrated with LangGraph that turns real audience
input into a ready-to-post piece of social media content, and scores its own
output for quality before you publish.

Built on the Anthropic API (`claude-haiku-4-5`), LangGraph, and a Streamlit front end.

![ContentForge in action](docs/contentforge-hero.png)

## Why agents, not one prompt

Making good short-form content is not one task, it's five: figuring out what's
actually worth saying, finding an angle that stops the scroll, writing the thing,
deciding what it looks like on screen, and knowing whether it will travel. Ask a
single LLM prompt to do all five and you get a mediocre average of all of them.

ContentForge splits the work across five specialised agents, each with its own
prompt template and its own narrow job, and pipes the structured output of one
into the next.

One rule holds the whole thing together: the system never invents audience data.
You paste real comments, DMs, or competitor posts, and every agent works from
that. Human truth in, machine craft applied, human judgment at the end.

## Architecture

The pipeline is a LangGraph `StateGraph`: five agent nodes that read from and
write to one shared state, plus a conditional edge after Growth.

```
START
  |
  v
Research -> Hook -> Script -> Visual -> Growth
              ^                           |
              |                  (conditional edge)
              |                           |
              +------ REWORK (once) ------+
                                          |
                           POST / SKIP -> END
```

Every agent returns **structured JSON**, so each stage is inspectable on its own.
You can see exactly where a weak post went wrong instead of re-rolling the whole
thing.

![Frame-by-frame visual plan from the Visual agent](docs/contentforge-plan.png)

### Key design decisions

- **Conditional edge for the rework loop.** After Growth, a routing function
  reads the verdict. POST or SKIP ends the run; REWORK sends the post back to
  Hook, at most once, so the loop can't run away.
- **Typed state.** `PipelineState` is a `TypedDict` in `src/graph/state.py`.
  Each node returns only the keys it sets and LangGraph merges them in, so
  what every node reads and writes is explicit.
- **Checkpointing.** The graph is compiled with `MemorySaver`, so each run
  keeps a checkpoint after every node. It lives in memory only, for the length
  of one run, and is not persisted between runs.
- **Shared rate limiter.** Every node's API call goes through one token-bucket
  limiter, guarded by a lock so concurrent runs share it safely.
- **Content-addressed cache.** Responses are cached by the SHA-256 of the exact
  filled prompt, and a reply is cached only after it parses. A rework would
  just get the rejected hook back, so the reworked Hook call skips the cache.

### RAG layer

When you upload reference documents (.txt, .md, .pdf) through the sidebar,
they are split into overlapping chunks, embedded with ChromaDB's built-in
embedder, and stored in a local collection. Before the Research node runs,
the retriever pulls the five closest chunks and prepends them to the prompt,
so the pipeline's output is grounded in your actual source material rather
than the model's general knowledge.

## Quality scoring

The Growth agent is the differentiator. Rather than ending at "here's your post,"
the pipeline closes the loop: it grades the output against explicit criteria
(hook strength, clarity, payoff, platform fit) and returns a score plus specific
revision notes. That makes the system measurable. You can A/B a prompt change and
see whether the score moves.

It also has teeth. On its very first full run, the Growth agent scored the
pipeline's own output and refused to approve it: final call REWORK, with specific
notes on the CTA. The quality gate actually gates, and a REWORK verdict now sends the post back
through Hook, Script, Visual, and Growth once.

## Concurrency

The 5-agent chain within one run is sequential by nature, each stage needs
the previous stage's output, so parallelizing it wouldn't help (Amdahl's
law: you can't speed up work that has to happen in order).

The real opportunity is running multiple independent pipeline runs at once.
Benchmarked 3 separate jobs: 130.0s running one after another, 51.4s running
concurrently with asyncio.gather. 2.53x speedup.

Caching helps the other way: average latency was 47.18s uncached vs 0.99s
cached, about 47x faster on a cache hit, measured from the history database.

## Reliability

Every API call goes through a token-bucket rate limiter before it's sent,
so the pipeline slows itself down proactively instead of waiting to get
rejected. Exponential backoff remains as a safety net underneath it.

All internal events (agent calls, cache hits and misses, retries) are
logged with timestamps to logs/contentforge.log, not just printed to a
terminal that disappears when you close it.

## Analytics

Every run logs to a local SQLite database alongside the JSON files. A small
pandas script (scripts/analyze_history.py) reads it back for real analysis.

Ran 5 varied pipeline calls across different niches. Average scores: clarity
7.8, retention 7.0, save potential 8.0, shareability 6.4, audience fit 9.0,
CTA strength 6.6.

![Score trends](docs/score_trends.png)

## Project layout

```
app.py                    Streamlit UI
Dockerfile, docker-compose.yml   Container build + run
src/
  agents/                 One module per agent, all inheriting a shared BaseAgent
  prompts/                Prompt templates as .txt files, never inlined in code
  graph/                  LangGraph orchestration (the pipeline the app runs)
    state.py                Typed PipelineState shared by every node
    nodes.py                One node per agent: fill prompt, call model, parse JSON
    pipeline.py             StateGraph wiring, rework edge, progress, saves every run
  rag/                    Document chunking, ChromaDB storage and retrieval
    ingest.py               Split uploaded docs into overlapping chunks
    store.py                ChromaDB collection management
    retrieve.py             Query stored chunks for relevant context
  models.py                Dataclasses for each agent's output
  pipeline.py               Legacy sequential pipeline (fallback)
  cache.py                  Content-addressed response cache
  rate_limiter.py           Token-bucket rate limiter for API calls
  logging_config.py         Console + rotating file log setup
  history.py                SQLite run history (scores, latency, per run)
scripts/
  benchmark_concurrency.py   Sequential vs. concurrent timing
  analyze_history.py         pandas/matplotlib analysis of history.db
tests/                    pytest suite (parsing, pipeline, cache, history, ...)
examples/                 Saved pipeline runs with full inputs and outputs
```

## Setup

### Run with Docker

```bash
cp .env.example .env      # then add your real key
docker compose up --build
```

Open http://localhost:8501. The API key comes in at container *start* time via
`env_file` in `docker-compose.yml`, not baked into the image at build time.

### Manual setup (for development)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then add your real key
streamlit run app.py
```

Config is read from `.env` via `python-dotenv`. `.env` is gitignored, so API keys
are never hardcoded or committed.

`ANTHROPIC_API_KEY` is required. `ELEVENLABS_API_KEY` (voiceover) and
`BFL_API_KEY` (optional AI-generated poster backgrounds) are both
optional — those features fall back gracefully without them.

For linting/type-checking/tests, install `requirements-dev.txt` instead (it
pulls in `requirements.txt` too); for `scripts/analyze_history.py`, install
`requirements-analysis.txt`.

## Roadmap

- [x] Phase 1: Setup, repo, prompt templates, API working
- [x] Phase 2: BaseAgent with retry logic + first working agent
- [x] Phase 3: Clean JSON outputs from every agent + tests
- [x] Phase 4: Chain all 5 agents into one pipeline
- [x] Phase 5: Streamlit UI so it's usable without a terminal
- [x] Phase 6: CI with tests, lint, and type checks on every push
- [x] Phase 7: Response caching so repeat runs cost nothing
- [x] Phase 8: Parallelize independent stages, measure speedup
- [x] Phase 9: Client-side rate limiting + proper logging
- [x] Phase 10: SQLite run history + score analytics
- [x] Phase 11: Docker + final docs, then v1.0.0
- [x] Phase 12: Style extraction from a reference image or PDF into a shared style kit
- [x] Phase 13: Face/no-face toggle + AI voiceover (cloned or generic voice)
- [x] Phase 14: Poster generator using the shared style kit
- [x] Phase 15: LangGraph orchestration — migrate pipeline to a StateGraph with conditional rework edges and checkpointing
- [x] Phase 16: RAG layer — upload reference docs, chunk and embed with ChromaDB, retrieve relevant context before Research runs

![Full run, input to visual plan](docs/contentforge-spread.png)
