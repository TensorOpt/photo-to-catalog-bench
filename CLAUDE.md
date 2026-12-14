# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Message format

Start every message to the user with:

`aye, aye Captain; TL;DR: <one-sentence summary of what follows>`

Reports from one agent to another (subagent results) are exempt.

## Project

photo-to-catalog-bench measures how well three ways of finding a catalog product from a customer photo work: a VLM caption followed by text search (A, plus A+R with reranking), visual search over catalog images (B), and cross-modal search of the photo against the text index (C). It reports accuracy, latency and cost per query with bootstrap CIs and paired significance tests.

- `DESIGN.md` is the source of truth for architecture, methodology and decisions. Read the relevant sections before changing code. When code and `DESIGN.md` disagree on a name or schema, `DESIGN.md` wins.
- `docs/data-notes.md` holds the findings of the `DESIGN.md` section 2 checks and of every probe.
- `PLAN.md` holds the task plan and its status. Each task has a Jira ticket under epic [TO-216](https://crsw.atlassian.net/browse/TO-216); the plan id (for example `M1.T3`) and the Jira key (for example `TO-220`) name the same task.
- Agent roles are in `.claude/agents/`: `fable` (architect, auditor), `opus` (planner, reviewer), `sonnet` (developer).
- Start sessions with `claude --agent fable`, so the main thread is the architect and can delegate to `opus` and `sonnet`.

## Status

Delete each line below once it stops being true, and this section when it is empty.

- Implemented so far: config and prices loading, the SQLite cache and the `bench cache` commands, the HTTP client with the Cohere and VLM connectors, exact search, metrics, statistics, the CSV writers, `bench data fetch` and `bench data prepare` (complete: gallery, documents, catalog images, relevance groups, MVR and spin queries, exclusions, `prepare_meta.json`; fetch and prepare ran on the real data on 2026-12-13, results in `docs/data-notes.md`), `bench verify cross-modal` and `rerank-pointwise`, and `bench index build` for the two Cohere indexes (`--index text|image`) with the one checked loader `benchmark.index.load_index`, the per-query caption and image pipelines in `benchmark/pipelines.py` (A, A+R, `a+r-fast`, `a-large`, B, C and the pipeline order), the live pass in `benchmark/runner.py` (`plan_run` and `plan_resume` check everything before a paid call; `execute` runs the plan: run directory and `run_config_{ts}.json`, warm-up, `progress.jsonl`, the proxy cache-hit abort, the failure limit, smoke runs and resume; `materialize(run_dir)`: per-query, result, calls and query-vector files plus diagnostics; `make_client_factory`: the real connectors behind the caching decorators), the budget guard in `benchmark/budget.py`, `bench run` (`--smoke`, `--resume`, `--materialize`, `--variability` in `benchmark/variability_run.py`, measured mode behind the guard), `bench analyze` (`benchmark/analyze.py` loads, `benchmark/evaluation/analysis.py` computes; also reads variability runs from hand-built fixtures only) and `bench replay` (`benchmark/replay.py`: new rankings from a materialised run's recorded captions, vectors and rerank scores, with the cache `read_only`; the paid `--fill-missing-rerank` behind `--confirm-cost`), all tested with fake HTTP and stubbed clients only; never run against the API. The pass cannot run open-weight variants. Not implemented: the open-weight variant indexes and variants (`--variant b-dinov2|b-siglip2`; a source run with one cannot be replayed). List each script under Commands when its task adds it.
- Section 2 data checks (items 1 to 6) ran and are in `docs/data-notes.md`; MVR renders are only inside `archives/abo-benchmark-material.tar`, and the owner chose `Range` reads into it, with the mechanism (member index by a parallel resynchronised header walk) specified in `DESIGN.md` section 3.1. Items 7 to 10 (API checks) have not run. Pipeline code that depends on unconfirmed API facts waits until they pass (`DESIGN.md` section 2).

## Workflow

Work moves through the roles in a fixed loop. The agent files hold the details.

1. **Design** (`fable`): decisions and their rationale go into `DESIGN.md`. Only `fable` edits it. `sonnet` records section 2 findings and probe results in `docs/data-notes.md`.
2. **Plan** (`opus`): `PLAN.md` holds milestones and tasks with ids like `M1.T3` and their Jira keys, each with context, dependencies, tasks and acceptance criteria. The Jira ticket carries the same four parts.
3. **Implement** (`sonnet`): one task per delegation, one commit per task. Corrections after review are separate commits (see Commits).
4. **Validate** (`opus`): verdict is PASS or CHANGES REQUESTED with `file:line` items.
5. **Sign off** (`fable`): per task, after running the suite and reading the diff; `fable` also audits each milestone as a whole.

Task status: `todo` -> `in progress` -> `done` (sonnet) -> `validated` (opus) -> `signed off` (fable).

Jira follows the same loop: a ticket moves to In Progress when `fable` delegates it and to Done only at sign-off. A task starts only when every task it depends on is signed off.

Subagents start with a fresh context. Every delegation names the Jira key and the `DESIGN.md` sections to read.

## Architecture

Commands run in order: `data fetch` -> `data prepare` -> `verify` -> `index build` -> `run` -> `analyze` -> `report` (`DESIGN.md` sections 9.3, 9.5). Each command owns its outputs, so a downstream step can be redone without paying for the upstream ones. The rules that span modules:

- **Who writes what** (sections 3.7, 9.3): `data fetch` writes only `data/raw/`, `data prepare` only `data/prepared/`, and every later command reads data only from `data/prepared/`. No command writes another command's outputs; `analyze` never modifies run files and `report` never computes statistics. Prepare is byte-reproducible for the same inputs and seed.
- **One helper per rule** (section 3): every seeded pick goes through `derive_rng(seed, purpose, ...)`, after sorting candidates by their fixed key; the built-in `hash()` is never used for seeding. Everything hashed is serialised by the one `canonical_json()`. Bootstrap and permutation draws keep the house `Comparator` seeding (section 10.2).
- **Fairness by type** (section 4.7): pipelines receive an `ImageQuery` (`query_id`, image bytes, SHA-512) and nothing else. Ground truth stays in the runner. Every system gets the identical materialised query bytes.
- **Exact search, fixed tie-break** (section 4.1): FAISS `IndexFlatIP` on client-side L2-normalised vectors; ranked lists sort by score descending, then ID ascending. This is the one place where exact float comparison is intended.
- **Index integrity** (section 4.8): `run` loads indexes only through the one function that checks row count, hashes, model, dimension, preprocessing and gallery. Directory names carry `<cfg8>`, a hash of every index-relevant setting.
- **One cache, modes set by the command** (section 5.9): one SQLite cache, one key builder, one entry per item. The measured pass is always `write_only`, replay `read_only`, index build and smoke `read_write`; no flag changes this. Failed or refused results are never cached.
- **Timing lives in the connector** (section 5.3): latency is `CallRecord.ms` from inside the HTTP client or the synchronised GPU timer, never a timer around a caching decorator. Connections are persistent, handshakes and stale-connection checks happen before the timer, and requests run at concurrency 1.
- **No provider SDKs** (sections 9.1, 10.3): every API call goes through `HttpClient.post_json` (the house `_post_json` rebuilt as a class) on stdlib `http.client`.
- **Pre-registered statistics** (section 6.5): only a measured MVR run on the `full` gallery at `small` resolution is confirmatory. The two Holm families in `config.yaml -> stats.families` are the pre-registration; changing them after a run must be stated in the report.
- **Paid guard** (section 9.6): `index build` and `run` refuse to start without prices for every model they call, and a full build or measured run needs `--confirm-cost` after an estimate.
- **House code is copied, not imported** (section 10): modules come from `TensorOpt/search-rag-evaluation` at commit `af05a46` and are adapted here. Sections 10.5 and 10.6 list what must be written new or must not be reused (the house `Evaluator` among them).

## Principles

- **Simple, working solutions first.** Choose the most direct implementation that meets the requirement, and make it work before making it elegant. Match the style of surrounding code.
- **DRY.** Every rule, constant, schema, and piece of knowledge has exactly one home. This applies to knowledge, not to any two lines that happen to look alike: don't extract an abstraction from a single occurrence.
- **YAGNI.** Build what the current task needs. No speculative options, extension points, or configuration for hypothetical futures. If something seems useful later, ask `fable` to note it under "Later" in `DESIGN.md` instead of building it.
- **SOLID.** Single responsibility per class and module. Pipelines depend on the protocols in `benchmark/common/protocols.py`, never on a provider's wire format. A new model is a new connector, not an edit to a pipeline.
- **Standard library first.** `DESIGN.md` section 9.1 lists the allowed dependencies. Add another only when the standard library can't reasonably do the job; justify it in the commit message and add it to `pyproject.toml`.
- **Don't assume API or runtime behavior.** When unsure how a library, API, or Python feature behaves, probe it: write a minimal script in `scratch/` (gitignored), run it, and record the finding with its date and version in `docs/data-notes.md` or in a comment next to the code that depends on it. A probe that calls a paid API needs the user's go-ahead (see Guardrails).
- **TDD, in this order:**
  1. Skeleton: modules, classes, signatures, types, docstrings, bodies raising `NotImplementedError`.
  2. Unit tests, including edge cases and failure paths.
  3. Run the tests and confirm they fail for the expected reason.
  4. Implement until the tests pass.
  5. Refactor with the tests green, then run the full suite, lint and type check.
- **Think about what can go wrong.** Before implementing, list the edge cases and failure modes (bad input, partial failure, provider errors, retries, refusals, encoding, ties) and cover them with tests or explicit handling. `DESIGN.md` sections 5.6 and 9.4 are the starting list.

## Conventions

Copied from the house repository's `CLAUDE.md` (`DESIGN.md` section 9.1) and adapted.

- **Declare the interface a concrete class satisfies.** Every concrete implementation, or its shared base, explicitly subclasses the ABC or `Protocol` it fulfils (for example `_BaseEmbedder(_Connector, Embedder)`, `CohereReranker` via `_BaseReranker(_Connector, RerankClient)`), even for structural `Protocol`s where Python does not require it. This makes implementations greppable and lets mypy check conformance at the class definition.
- **Move with certainty.** Resolve unknowns at build time, not at runtime. If a dependency's capability, version or behavior is uncertain, pin the version that guarantees it and call it directly. No runtime feature detection (`getattr(mod, "feature", None)` probes) and no best-effort fallbacks.
- **Never test float equality.** Don't compare floats with `==` or `!=` (including `== 0.0`). Use `math.isclose(a, b, abs_tol=1e-6)`, or `np.isclose(x, y, rtol=0.0, atol=1e-6)` for arrays, with a named tolerance (for example `ZERO_ABS_TOL = 1e-6`). The one exception is the FAISS cut-off tie check of `DESIGN.md` section 4.1.
- **Exhaustive branching on enumerated values.** When behavior branches on an enumerated or config value, handle every valid value explicitly and raise a clear error on no match. Never fall through to a silent default.
- **Descriptive names, without padding.** Prefer `mean_delta` over `obs`; a short idiomatic name is fine where context makes it plain (`idx`, `rank`, `k`).
- **Handle exceptions meaningfully, never `except ...: pass`.** Catch the specific exception. If the condition is expected, say so: log at `debug` or `info` and continue (prefer `try/except/else`). If it is unexpected, log a `warning` or `error` with context, or let it propagate. Don't widen a `try` to swallow errors you did not mean to catch.
- **Use logging, not `print()`.** Get a logger with `benchmark.common.logging_setup.get_logger(__name__)` and call `setup_logging()` once per entry point, passing the run's timestamp so the log lines up with the run's artifacts. The Markdown summaries on stdout of the verify commands and of `bench cache stats` and `bench cache verify` are the documented exception (`DESIGN.md` section 9.3).
- **Check names and schemas against `DESIGN.md` before changing them,** and keep code and design consistent.
- **Cross-references** in code and docs point only to `DESIGN.md` sections (for example `DESIGN.md §5.9`) or `docs/data-notes.md`, never to task ids or other transient documents. Re-point any reference in copied house code to the matching `DESIGN.md` section.

## Commands

Requires Python 3.11 or later and hatch (`pipx install hatch`, or `pip install --user hatch`). hatch creates the environments on first use. The open-weight variants (`b-dinov2`, `b-siglip2`) also need a CUDA GPU and the optional dependency group.

- Tests: `hatch run dev:test`
- One test file: `hatch run dev:test tests/unit/test_config.py`
- One test by name: `hatch run dev:test -k test_name`
- Lint: `hatch run dev:lint .`
- Type check: `hatch run dev:typecheck`
- Pipeline: each logical command of `DESIGN.md` section 9.3 (`bench data fetch`, `bench data prepare`, `bench verify ...`, `bench index build`, `bench run`, `bench replay`, `bench analyze`, `bench report`, `bench cache ...`) is a module under `scripts/`, run as `hatch run eval:<script> [args]`. Run order is in section 9.5.
- Data fetch (`DESIGN.md` section 3.1): `hatch run eval:data-fetch [--config config.yaml] [--allow-large-fetch]`. It downloads several GB from the public bucket into `data/raw/` (about 4 to 5 h for the render archive's member-index walk, about 3 GB of request traffic, and a disk footprint of about 15 GB under `data/raw/`: archives 3.2 GB, extracted small images 3.6 GB, member index and walk progress 1.3 GB, spin frames 6.5 GB, renders 0.3 GB) and needs the owner's go-ahead (see Guardrails); it logs to `logs/data_fetch_{ts}.log`; it refuses the `full` gallery at `original` without `--allow-large-fetch`.
- Data prepare (`DESIGN.md` sections 3.2 to 3.7): `hatch run eval:data-prepare [--config config.yaml]`. Reads `data/raw/`, writes `data/prepared/`; no network; logs to `logs/data_prepare_{ts}.log`; writes `prepare_meta.json` last, so a failed run leaves none. Needs fetched data, so do not run it before the owner approves the fetch.
- Verify commands (`DESIGN.md` section 2 items 7 and 8, section 9.3), **paid; the owner runs them** (see Guardrails): `hatch run eval:verify-cross-modal [--config config.yaml] [--prices prices.yaml]` (about 110 Cohere embeddings) and `hatch run eval:verify-rerank-pointwise [--model ID]... [--config ...] [--prices ...]` (about 6,200 document scorings per model; the configured rerank model is always checked, `--model` adds more). Both need fetched and prepared data and `COHERE_API_KEY`, need neither prices nor `--confirm-cost`, run with the cache off, write `verify/cross_modal_{ts}.json` or `verify/rerank_pointwise_{ts}.json`, print a Markdown summary to paste into `docs/data-notes.md`, and exit 1 when the check fails or a proxy cache hit (`X-Cache`) is seen (then no JSON is written); they log to `logs/verify_cross_modal_{ts}.log` and `logs/verify_rerank_pointwise_{ts}.log`. The rerank command refuses to start when the prepared document caps exceed `max_tokens_per_doc` or differ from the config (`DESIGN.md` section 3.2).
- Index build (`DESIGN.md` sections 4.8, 5.5, 9.6), **paid; the owner runs it** (see Guardrails): `hatch run eval:index-build --index text|image --gallery full|small-mvr|small-spin [--confirm-cost] [--config config.yaml] [--prices prices.yaml]`. Needs prepared data, `COHERE_API_KEY`, prices for the embedding model (`image_input` for the image index), a non-null `models.embed.output_dimension` and, for the image index, `batch_size_image`. Without `--confirm-cost` it embeds a seeded sample of 100 items through the cache (the only paid part), logs them to `probe_log.jsonl`, logs the token and dollar estimate and exits; with it, it builds `indexes/<index>-<gallery>-[<resolution>-]<model>-<cfg8>/` (`index.faiss`, `index_map.csv`, `index_meta.json` last, `build_log.jsonl`) and a rerun resumes from the cache. A directory that already holds a complete matching index is left untouched (exit 0). It logs to `logs/index_build_{ts}.log`; exit 1 when a batch fails or the existing directory fails its integrity check, 2 for a config, price or prepared-data problem found before a paid call. No `--variant` yet.
- Run (`DESIGN.md` sections 5.3, 5.7, 9.3, 9.6), **paid; the owner runs it** (see Guardrails): `hatch run eval:run [--query-set mvr|spin] [--gallery full|small|small-mvr|small-spin] [--variant a-large|a+r-fast]... [--estimate-from <smoke_run_id>] [--confirm-cost] [--config config.yaml] [--prices prices.yaml]` is the measured pass (cache `write_only`, 20 warm-up queries first). The budget guard comes first: prices for every model it calls, then the average usage per query of the latest materialised smoke run with `estimate_eligible: true` that matches the config (or `--estimate-from`), and a logged estimate of all calls x (measured + warm-up queries); it stops there unless `--confirm-cost` is given. Other modes: `--smoke [--gallery full|small|small-mvr] [--variant ID]...` (the 20 MVR smoke queries, cache `read_write`, no warm-up, no `--confirm-cost`, still needs prices; the source of estimates), `--resume <run_id>` (continues from `progress.jsonl`, inherits the approval, logs the estimate of what is left), `--materialize <run_id>` (rebuilds the CSVs of a killed run; no calls), `--variability <run_id>` (**paid, needs `--confirm-cost`**; captions a seeded subset of `run.variability.n_queries` measured queries of that materialised measured run `run.variability.repeats` times with its VLM settings, searched as in A, cache `write_only`, no warm-up, into a run directory of its own with `run_mode: variability` and `variability_of`; it writes `run_config`, `progress.jsonl`, `variability_{ts}.csv`, `result_{ts}.csv` (systems `A-rep<i>`) and `calls_{ts}.jsonl` and no per-query or vector file; query set, gallery and variants come from the source run, so `--query-set`, `--gallery`, `--variant` and `--estimate-from` are refused with it; the guard prices for the VLM and the text embedding, then (pairs to run) x (the source run's average VLM and caption-embedding usage per query); `--resume <run_id>` continues it at the next (query, repeat) pair and `--materialize` works on it; `bench analyze --variability-run` reads it). Needs prepared data, built indexes, a pinned VLM, `COHERE_API_KEY` and `VLM_API_KEY`. Logs to `logs/run_{ts}.log`; exit 0 on success, 1 when a main system is above `run.max_failure_rate`, a smoke run stopped on `empty_output` or the proxy answered from its cache, 2 for a config, price, prepared-data, index or progress-log problem before a paid call. Open-weight variants (`b-dinov2`, `b-siglip2`) are refused until their task lands.
- Replay (`DESIGN.md` sections 5.9, 9.3, 9.6), free unless `--fill-missing-rerank` is given: `hatch run eval:replay --run <run_id> [--fill-missing-rerank [--confirm-cost]] [--config config.yaml] [--prices prices.yaml]`. Searches every query of a materialised run again from its recorded captions and vectors (indexes from the directories the run recorded, through the integrity check), keeps the recorded rerank scores wherever A's top documents are unchanged, and writes a new `runs/<ts>/` (`run_mode = replay`, `replay_of`) with the timings, usage, failures and calls of the source copied; it is written to a temporary directory and renamed only on success. The cache is `read_only`; a changed top set needs rerank scores for new documents, and a missing pair aborts the replay (exit 2) and lists the keys. `--fill-missing-rerank` is **paid; the owner runs it** (see Guardrails): it needs `prices.yaml` and `COHERE_API_KEY`, searches locally first, logs the count of missing pairs and their estimated cost, and stops unless `--confirm-cost` is given (which is invalid without it); it then scores the missing pairs live with the cache `read_write` (exit 1 if a call fails, nothing written). Refuses a variability run, a run with `materialized: false` and a run with an open-weight variant (exit 2). Logs to `logs/replay_{ts}.log`.
- Analyze (`DESIGN.md` sections 5.4, 5.6, 6, 7.1, 9.3, 10.4), free: `hatch run eval:analyze --run <run_id> [--variability-run <run_id>] [--allow-high-failure-rate] [--allow-degenerate] [--config config.yaml] [--prices prices.yaml]`. Reads the materialised run, `data/prepared/` (`groups.csv`, `products.jsonl`, the run's queries), the `index_meta.json` files the run names and `prices.yaml`; no network, no API key, no model call. Writes `metrics_{ts}.csv`, `comparison_{ts}.csv`, `latency_comparison_{ts}.csv`, `analysis_{ts}.json` and `summary.json` into the run directory and changes no other file of the run; logs to `logs/analyze_{ts}.log`. Exit 0, or 2 for a refused or inconsistent analysis (a main system above `run.max_failure_rate` without `--allow-high-failure-rate`, an untestable family member without `--allow-degenerate`, a missing or mismatched price, a variability run given as `--run`). Only a measured MVR run on the `full` gallery at `small` resolution gets the two Holm families; every other run, smoke runs included, is exploratory.
- Report (`DESIGN.md` sections 6.4 to 6.6, 7, 8, 9.3, 10.4), free: `hatch run eval:report --run <run_id> [--related-run <run_id>]... [--config config.yaml]`. Reads only `runs/<run_id>/summary.json` and the example images it names (relative paths from the current directory, so run it from the repository root); no network, no API key, no model call, no run file, no other prepared data; computes no statistic. Writes `runs/<run_id>/report/`: `report.md` (main section, appendix, limitations), `examples.html` (thumbnails inlined), `assets/` (copies of the example images; the directory works without `data/`), `plots/*.png` and `plots/*.svg` (Hit@1 and Hit@5, latency ECDF, cost per 1,000). The directory is rewritten whole: `assets/` and `plots/` are cleared and rewritten only after `summary.json` and every example image have been checked, so a refused report keeps the previous one and a re-report leaves no stale file. Every setting it shows (alpha, thresholds, quotas, families, pre-registration change, token means) is read from `summary.json -> settings`, `flags` and `systems`; the same `summary.json` gives the same bytes. `--related-run` adds a link by ID to `../../<id>/report/report.md` and reads nothing of that run. Logs to `logs/report_{ts}.log`. Exit 0, 1 when the report directory cannot be cleared or written, or 2 for a refused report (no `summary.json`, a `summary.json` that is not strict JSON or lacks a key of `DESIGN.md` section 10.4, a missing example image, a malformed `--related-run` ID).
- Cache commands (`DESIGN.md` section 5.9): `hatch run eval:cache-stats`, `hatch run eval:cache-purge --namespace <ns>` (deletes paid-for entries; see Guardrails) and `hatch run eval:cache-verify [--sample N]`. Each takes `--config` (default `config.yaml`) and reads `paths.cache_file`.

API keys come from the environment: `COHERE_API_KEY` (embedding and rerank) and `VLM_API_KEY` (the pinned VLM).

## Commits

The user has authorized agents to commit and push to a working branch without asking (2026-12-12). Never push to `main`.

- Commit on the working branch: in a cloud session, the branch the session was assigned; otherwise a branch named after the Jira key. Push it after each commit.
- Format: Conventional Commits, `<type>(<scope>): <summary>`. Pick the type from the content: `feat`, `fix`, `test`, `refactor`, `docs`, `build`, or `chore`.
- The scope is the task's Jira key, for example `chore(TO-217): initial repo setup` or `feat(TO-218): add derive_rng and canonical_json`. Work outside any task uses the epic key, `TO-216`.
- One commit per implemented task.
- Corrections requested by the reviewer go in a new commit with the same scope. Never amend or squash them into the implementation commit.
- Each role commits its own changes before handing back, so the working tree is clean at every handoff.

## Guardrails

- Never call a paid model API (Cohere embed or rerank, the VLM) unless the user explicitly asked for it in the current session. That covers commands that spend money without `--confirm-cost`: `bench verify cross-modal`, `bench verify rerank-pointwise`, `bench index build` (its cost probe embeds 100 items), `bench run --smoke` and `bench run --resume`. Never pass `--confirm-cost` or `--fill-missing-rerank` unless asked. Unit tests use stubbed clients and fake HTTP responses, never the network.
- Ask before running `bench data fetch`, which downloads several GB. Never pass `--allow-large-fetch` (all original images, about 110 GB per `DESIGN.md` section 3.1) unless asked.
- Never modify or delete files in `data/raw/`, `data/prepared/` (only `bench data prepare` writes there), existing run directories in `runs/`, or index directories in `indexes/`. Never run `bench cache purge` or delete `cache/cache.sqlite`: cache entries were paid for.
- Pinning the VLM (`PIN_BEFORE_RUN` in `config.yaml`) and filling in `prices.yaml` are the owner's decisions. Don't fill them in.
- No prompt tuning or model selection on measured queries; use only the reserved smoke groups (`DESIGN.md` section 4.7).
- Never put secrets in code, config, cache keys, logs or artifacts. Config refers to them as `${VAR}`.
