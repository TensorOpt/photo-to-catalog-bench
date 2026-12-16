# PLAN.md

Task plan for the photo-to-catalog retrieval benchmark, Jira epic [TO-216](https://crsw.atlassian.net/browse/TO-216). `DESIGN.md` is the source of truth; every task names the sections it implements. Section numbers below (§) refer to `DESIGN.md`.

Each task has one Jira ticket under TO-216, and its Jira key is the commit scope, for example `feat(TO-218): add derive_rng and canonical_json`.

Status: `todo` -> `in progress` -> `done` -> `validated` -> `signed off`.

## Overview

| Id | Jira | Task | Depends on | Status |
|---|---|---|---|---|
| M0.T1 | TO-217 | Initial repo setup | none | signed off |
| M1.T1 | TO-218 | Common models, protocols, ranking, logging, determinism helpers | M0.T1 | signed off |
| M1.T2 | TO-219 | Config and prices loader | M1.T1 | signed off |
| M1.T3 | TO-220 | CSV and JSON artifact writers | M1.T2 | signed off |
| M1.T4 | TO-221 | Local SQLite cache and `bench cache` commands | M1.T1, M1.T2 | signed off |
| M1.T5 | TO-222 | Persistent-connection HTTP client (`_post_json`) | M1.T1, M1.T2 | signed off |
| M1.T6 | TO-223 | Cohere embedding and rerank connectors | M1.T4, M1.T5 | signed off |
| M1.T7 | TO-224 | VLM captioner connectors | M1.T4, M1.T5 | signed off |
| M1.T8 | TO-225 | Sample size power check | M1.T2 | signed off |
| M1.T9 | TO-251 | M1 audit fixes: docs and test guards | M1.T1 to M1.T8 | signed off |
| M1.T10 | TO-252 | Frozen config data and the rerank `top_n` removal | M1.T2, M1.T4 | signed off |
| M1.T11 | TO-253 | Call and cache reports, protocol batch limits, one builder per connector | M1.T4 to M1.T7 | signed off |
| M2.T1 | TO-226 | Section 2 data checks (items 1 to 6) | M0.T1 | signed off |
| M2.T2 | TO-227 | `bench data fetch` | M1.T5, M2.T1 | signed off |
| M2.T3 | TO-228 | `bench data prepare`: gallery, documents, catalog images | M2.T2 | signed off |
| M2.T4 | TO-229 | `bench data prepare`: relevance groups and MVR queries | M2.T3, M1.T8 | signed off |
| M2.T5 | TO-230 | `bench data prepare`: turntable (spin) query set | M2.T4 | signed off |
| M2.T6 | TO-254 | Opaque query IDs, all-or-nothing prepare, data logs, docs | M2.T1 to M2.T5 | signed off |
| M2.T7 | TO-255 | One home for the fetch and prepare rules | M2.T6 | signed off |
| M2.T8 | TO-256 | Fetch robustness and end-to-end data tests | M2.T7 | signed off |
| M3.T1 | TO-231 | `bench verify cross-modal` and `bench verify rerank-pointwise` | M1.T6, M2.T4 | signed off |
| M3.T2 | TO-232 | Section 2 API checks (items 7, 8 and 10) | M3.T1 | signed off |
| M4.T1 | TO-233 | Exact search with deterministic cut-off and B's adaptive k | M1.T1 | signed off |
| M4.T2 | TO-234 | `bench index build` and checked index loading | M4.T1, M1.T6, M1.T3, M2.T3, M1.T11 | signed off |
| M4.T3 | TO-235 | Open-weight image variants (`b-dinov2`, `b-siglip2`) | M4.T2 | signed off |
| M5.T1 | TO-236 | Caption and image pipelines | M4.T2, M1.T7, M1.T11 | signed off |
| M5.T2 | TO-237 | `bench run`: measured live pass and materialisation | M5.T1, M1.T3 | signed off |
| M5.T3 | TO-238 | `bench run`: resume, materialize, smoke and budget guard | M5.T2 | signed off |
| M5.T4 | TO-239 | `bench run --variability` | M5.T3 | signed off |
| M5.T5 | TO-240 | `bench replay` | M5.T3 | signed off |
| M5.T6 | TO-258 | M4/M5 audit fixes: local errors, resume, revisions, refusals, DRY | M6.T5 | signed off |
| M6.T1 | TO-241 | Retrieval metrics | M1.T1 | signed off |
| M6.T2 | TO-242 | Statistics: house `Comparator` with five extensions | M1.T2 | signed off |
| M6.T3 | TO-243 | `bench analyze` | M5.T2, M6.T1, M6.T2 | signed off |
| M6.T4 | TO-244 | `bench report` | M6.T3 | signed off |
| M6.T5 | TO-257 | M6 audit fixes: replay drift, report settings and contents, DRY | M6.T1 to M6.T4, M5.T5, M4.T3 | signed off |
| M7.T1 | TO-245 | Build the `small-mvr` and `full` indexes (paid) | M3.T2, M4.T2 | signed off |
| M7.T2 | TO-246 | Pin the VLM, its settings and prices (owner) | M1.T7, M3.T2 | signed off |
| M7.T3 | TO-247 | Smoke run and end-to-end check (paid) | M7.T1, M7.T2, M5.T3, M6.T4 | signed off |
| M7.T4 | TO-248 | Measured primary run, analysis and report (paid) | M7.T3 | signed off |
| M7.T5 | TO-249 | Optional runs: spin set, `small` gallery, variants, variability (paid) | M7.T4, M4.T3, M5.T4 | signed off |
| M7.T6 | TO-250 | Search-engine deployment path for the report (section 2 item 11) | M0.T1 | signed off |
| M7.T7 | TO-259 | Larger caption model (`a-large`) with Claude Opus 5.5 (paid) | M7.T4 | signed off |
| M7.T8 | TO-260 | Open-weight variants on Apple GPUs (detect CUDA or MPS) | M4.T3 | signed off |
| M7.T9 | TO-261 | Check whether at least 1,000 real customer photos exist for our products | M2.T3 | signed off |
| M7.T10 | TO-262 | Add Hit@10, document the metrics left out, rewrite the reports | M7.T5 | signed off |
| M7.T11 | TO-263 | Customer photo query set: build and screen | M7.T5, M7.T9 | signed off |
| M7.T12 | TO-264 | Customer photo run: A, A+R, B and C on real customer photos | M7.T11 | in progress |

Milestones M0 to M6 need no paid API call: tests use stubbed clients and fake HTTP responses. M3.T2 and M7 spend money and need the owner's go-ahead (`CLAUDE.md`, Guardrails).

---

## M0: Repository setup

### M0.T1: Initial repo setup (TO-217)

**Context.** The repository holds only a license and a one-line README. Before any code, it needs the design, the agent rules, the plan, and the tooling of the house repository `TensorOpt/search-rag-evaluation` (§9.1, §9.2, §10.1).

**Dependencies.** None.

**Tasks.**
- Add `DESIGN.md`, `CLAUDE.md` (adapted to this project), `README.md` and `PLAN.md`.
- Agent definitions for the workflow of `CLAUDE.md`: `.claude/agents/fable.md` (architect, auditor), `opus.md` (planner, reviewer), `sonnet.md` (developer).
- `.gitignore`: add `data/`, `cache/`, `logs/`, `indexes/`, `runs/`, `verify/`, `scratch/`.
- `pyproject.toml` (hatchling, Python >= 3.11): project dependencies of §9.1 (`numpy`, `scipy>=1.13`, `pyyaml`, `faiss-cpu`, `pillow`, `imagehash`, `matplotlib`, `jinja2`); an optional dependency group for `torch` and a pinned `transformers`; hatch environments `eval` (command scripts) and `dev` (`pytest`, `ruff`, `mypy`, scripts `test`, `lint`, `typecheck`) as in the house repo; ruff and mypy settings.
- Package skeleton of §9.2: `benchmark/` with its subpackages, `scripts/`, `tests/unit/`, `docs/`, `config/doc_template.txt`, `prompts/caption_v1.txt` (text of §4.2).
- CI running the three dev jobs (unit tests, lint, type check). The repository is on GitHub, so this is a GitHub Actions workflow mirroring the house `.gitlab-ci.yml` jobs.
- `NOTICE` (or file headers) carrying the MIT notice of the house code that later tasks copy.

**Acceptance criteria.**
- `hatch run dev:test`, `hatch run dev:lint .` and `hatch run dev:typecheck` pass on the skeleton.
- The layout matches §9.2; the gitignored directories of §9.2 are ignored.
- `prompts/caption_v1.txt` matches the prompt in §4.2 byte for byte (plus a final newline).
- CLAUDE.md's Status section lists only what is still untrue.
- The three agent files exist and agree with the Workflow section of `CLAUDE.md`.

---

## M1: Foundations

### M1.T1: Common models, protocols, ranking, logging, determinism helpers (TO-218)

**Context.** Shared types and helpers that every later module uses: the house `ScoredDoc`, `RankedResult`, protocols, `rerank_local` and logging (§10.1), plus this benchmark's types and the two helpers every seeded pick and hash goes through (§3).

**Dependencies.** M0.T1.

**Tasks.**
- Copy and adapt from the house repo at `af05a46`: `benchmark/common/logging_setup.py` (unchanged), `models.py` (`ScoredDoc`, `RankedResult`), `protocols.py` (`Searcher`, `Reranker`, `RerankClient`, `Embedder`), `ranking.py` (`rerank_local`, tie-break: score descending, then ID ascending). Re-point doc references to `DESIGN.md` sections.
- Add `ImageQuery` (only `query_id`, image bytes, SHA-512; §4.7), `Product`, `CallRecord` (§10.3, fields of `calls_{ts}.jsonl` in §10.4), and the protocols `ImageEmbedder` and `Captioner`.
- Add `derive_rng(seed, *parts)` (SHA-256 of `f"{seed}:" + ":".join(parts)`, first 16 bytes big-endian into `numpy.random.SeedSequence`) and `canonical_json(obj)` (§3), each the only implementation.
- Copy the house layering test (`tests/unit/test_import_graph.py`) adapted to this module list.

**Acceptance criteria.**
- `derive_rng` gives identical draws in two subprocesses started with different `PYTHONHASHSEED` values; a lint test fails if any module calls the built-in `hash()` (§9.4).
- `canonical_json` output equals `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)` and raises on NaN.
- `ImageQuery` exposes no `group_id` or `product_id`.
- `rerank_local` raises when the reranker returns a different number of scores and breaks equal scores by ID ascending.
- Import-graph test passes in a fresh interpreter.

### M1.T2: Config and prices loader (TO-219)

**Context.** All settings come from `config.yaml` and `prices.yaml`, loaded into frozen dataclasses with `${VAR}` secrets, house style (§9.1, §9.7, §10.1).

**Dependencies.** M1.T1.

**Tasks.**
- Copy `_SECRET_KEY_RE`, the whole-value `${VAR}` placeholder rule of `_substitute_env`, `ConfigError` and the `load_config` pattern from the house `config.py`; secrets are read at first use (§9.1, v2.8.12).
- Frozen dataclasses for every block of §9.7 (`paths`, `dataset`, `defaults`, `models`, `variants`, `http`, `proxy`, `search`, `run`, `stats`, `report`) and for `prices.yaml`.
- Unknown keys and out-of-range values are `ConfigError`s (`search.overfetch`, `top_k`, `b_initial_k` >= 1; `stats.alpha`, `stats.power.alpha` in (0, 1); `doc_byte_cap` >= 4; `proxy.layer` and `proxy.epoch` set together).
- `a-large` inheritance from `models.vlm`: a set field replaces the inherited one whole (§10.3).
- Ship `config.yaml` and `prices.yaml` with the values of §9.7, VLM fields as `PIN_BEFORE_RUN`.
- Helpers the commands will use: `PIN_BEFORE_RUN` check, null `output_dimension` check, per-command price validation (§9.6).

**Acceptance criteria.**
- The shipped files load; a literal secret is rejected; `${VAR}` resolves from the environment.
- `search.overfetch: 0` and `stats.power.alpha: 1.0` raise `ConfigError` (§9.4); an unknown key raises.
- `a-large` with `extra_params` set does not merge the main VLM's `extra_params`.
- Price validation lists every missing key for a given command and model set.

### M1.T3: CSV and JSON artifact writers (TO-220)

**Context.** Artifacts must be byte-stable and match the schemas of §5.2 and §10.4 (§10.1, §10.3).

**Dependencies.** M1.T2.

**Tasks.**
- Copy `write_results_csv`, `write_comparison_csv`, `write_run_config`, `_redact_secrets`, `_float_cell`, `_bool_cell` from the house `io_csv.py`.
- Add writers for `per_query_{ts}.csv` (column order of §5.2, variant columns in fixed order), `calls_{ts}.jsonl`, `metrics_{ts}.csv` and `latency_comparison_{ts}.csv`; atomic write (temporary name, then rename).
- Copy the house schema-lint test, checking headers against §10.4.

**Acceptance criteria.**
- Writing the same rows twice gives byte-identical files; NaN becomes an empty cell; floats use `repr`.
- `run_config` redacts secrets to their `${VAR}` names.
- Header lint passes for every artifact schema of §10.4.

### M1.T4: Local SQLite cache and `bench cache` commands (TO-221)

**Context.** Every model call goes through one local cache with per-item granularity and command-set modes (§5.9, §10.3).

**Dependencies.** M1.T1, M1.T2.

**Tasks.**
- Adapt the house `DiskCache`, `_serve_cached`, `CachingEmbedder`, `CachingRerankClient`: table `cache(namespace, key, value)` with the pragmas of §5.9, SHA-512 keys over canonical JSON requests, zlib-compressed JSON values, float32 vectors as base64.
- One key builder for all clients; namespaces `<call type>/<model ID>` with the optional proxy suffix.
- Modes `read_write`, `write_only`, `read_only`, `off`; deduplication only in `read_write`; failed and refused results never stored; `batch` record with the number of items actually sent.
- Pointwise rerank keys, and the whole-request fallback when `pointwise_cache: false`.
- Commands `bench cache stats`, `bench cache purge --namespace`, `bench cache verify [--sample N]`.

**Acceptance criteria.** The `cache` tests of §9.4, plus:
- `batch_size` equals unique items sent in `read_write` (70 of a 96-item chunk with 26 hits) and the shares sum to the batch usage; a `write_only` rerank request of 100 documents with one duplicate stores 99 entries with `batch_size = 100`.
- A corrupt stored value fails fast; entries persist across instances.

### M1.T5: Persistent-connection HTTP client (TO-222)

**Context.** Latency is measured inside the client, on kept-alive connections, with handshakes and stale-connection checks outside the timer (§5.3, §5.6, §10.3).

**Dependencies.** M1.T1, M1.T2.

**Tasks.**
- Rebuild the house `_post_json` on `http.client.HTTPSConnection`, one connection per `(scheme, host, port)` per client instance.
- Return a `CallRecord`: attempts, failed attempts, `ms` of the successful attempt, `ms_incl_retries`, raw usage, `connection_reused`, `stale_reconnects`.
- Idle check with `selectors` and a non-blocking TLS read; `Keep-Alive` `timeout=` and `max=`; explicit `connect()` before the timer; one transparent resend on a reused connection.
- Retries per §5.6 (429, 5xx, connection errors, timeouts, `IncompleteRead`, `BadStatusLine`), backoff with jitter and cap, `Retry-After` as seconds or HTTP date up to the timeout; per-call-type timeouts set before every `connect()` and request.
- Drain every response; bounded error bodies; streaming download helper with `Range` resume for `data fetch`.
- `ProviderError`, `RateLimiter` (index build only) from the house code; proxy `Cache-Control` and `X-Cache` handling (§5.3).

**Acceptance criteria.** The HTTP client tests of §9.4 (`run` section), including: two calls reuse one connection; a 500 ms TLS handshake delay adds nothing to `ms`; an idle-closed connection is replaced before the timer with attempts 1; a post-handshake TLS record keeps the connection (skipped without `openssl`); a close noticed after sending gives `stale_reconnects = 1`; a 429 with `Retry-After: 6` waits about 6 s despite `backoff_cap_s = 4`; `Retry-After: 3600` with a 60 s timeout stops retries; a body cut short is retried as `connection`; a 3 MB 200 response is read in full; a reconnect keeps the call type's timeout.

### M1.T6: Cohere embedding and rerank connectors (TO-223)

**Context.** Embed 5 Pro serves every text and image embedding; Rerank 5 serves A+R (§4.1, §4.3, §10.1, §10.3).

**Dependencies.** M1.T4, M1.T5.

**Tasks.**
- Extend the house `CohereEmbedder`: text and image inputs (base64 data URLs), `input_type`, output dimension, `embedding_types`, `truncate: NONE`, batching, client-side L2 normalisation, vector-length check (`invalid_response` on mismatch), image token parsing.
- Adapt `CohereReranker`: `max_tokens_per_doc`, `top_n = len(documents)`, realignment by index, the `meta.billed_units` unit check on every response.
- Request JSON for image inputs as a placeholder until §2 item 7 confirms it, isolated in one function.
- Refine `ImageEmbedder` in `benchmark/common/protocols.py` so a caller states whether images are queries or documents (`input_type`, §4.1), as the text `Embedder` does with `embed_queries` and `embed_documents`.
- Each connector provides a `read_call() -> CallMeta | None` reader for its most recent API call (raw usage, `model_id_returned`), passed to the caching decorators (§10.3, v2.8.14).
- A caching decorator for the refined `ImageEmbedder` on the existing `CacheScope`, `cache_key` and `_serve_cached` (`embed_image` scope, images keyed by SHA-512, §5.9).

**Acceptance criteria.**
- Connector tests with fake HTTP responses, no network: request bodies, usage parsing, realignment, missing index raises, wrong billed unit gives `invalid_response`, wrong vector length gives `invalid_response`.
- A stubbed vector of norm 3 ranks like its unit-norm version.
- Caching decorators chunk the misses at the connector's batch limit (v2.8.24): 5 misses with limit 2 give 3 inner calls with `batch_size` 2, 2 and 1, distinct `batch_id`s and per-chunk usage whose shares sum to the total; a failure on chunk 3 leaves chunks 1 and 2 stored. A null `batch_size_image` means a limit of 1, so one-image calls work (§9.6).

### M1.T7: VLM captioner connectors (TO-224)

**Context.** System A captions the photo with the pinned VLM through OpenAI-compatible, Anthropic or Gemini APIs, without SDKs (§4.2, §5.6, §10.3).

**Dependencies.** M1.T4, M1.T5.

**Tasks.**
- `Captioner` connectors per provider: message layout (one user message, image first), auth headers, request paths, token-limit field, `temperature` (or omitted), recursive `extra_params` merge with conflicts as `ConfigError`.
- Caption from text parts only (Gemini `thought` parts and Anthropic `thinking` blocks excluded); Gemini prompt-level blocks checked first; missing `content` or `parts` read with empty defaults.
- Refusal and token-limit mappings of §5.6; `empty_output`; `a_caption_truncated`; output tokens including Gemini `thoughtsTokenCount`.
- `read_call() -> CallMeta | None` reader on each captioner (§10.3, v2.8.14), and a caching decorator for `Captioner` on the existing `CacheScope`, `cache_key` and `_serve_cached` (`vlm` scope, `repeat_index` in the key for variability calls, refusals and failures never stored, §5.9).

**Acceptance criteria.** The VLM connector and refusal tests of §9.4: thinking text never reaches the caption; a Gemini prompt-level block gives `refused`; the Gemini URL never contains the key; per provider, content filter, refusal stop, safety finish and empty caption set `refused`; a `max_tokens` stop with text sets `caption_truncated`, without text gives `empty_output`.

### M1.T8: Sample size power check (TO-225)

**Context.** `prepare` and `analyze` report the minimum detectable Hit@1 difference with exact binomial power (§6.7).

**Dependencies.** M1.T2.

**Tasks.**
- Exact power over `M ~ Binomial(N, d)` with precomputed rejection bounds `c_m` (sentinel -1), integer basis-point grid, `θ` clamped to 1, `"unreachable"` when 80% is not reached; lives in `benchmark/evaluation/stats.py`.

**Acceptance criteria.** The power tests of §9.4: agreement with a 20,000-draw simulation within 0.01 for N = 500, d = 0.2, delta = 0.06; monotonic in delta; no delta above d evaluated; N = 20 gives `"unreachable"`; the d = 0.30 grid ends exactly at 0.30; `c_m = -1` for every `m <= 6` at alpha 0.025 and `c_7 = 0`.

### M1.T9: M1 audit fixes: docs and test guards (TO-251)

**Context.** The M1 audit (2026-12-13) found stale docs and tests that do not enforce their rule (§3, §9.2, `CLAUDE.md` Status and Conventions).

**Dependencies.** M1.T1 to M1.T8.

**Tasks.**
- `CLAUDE.md` Status lines and `README.md` brought up to date (implemented modules, design version, renders decision, licence treated as non-commercial).
- Stale module docstrings (`providers/inference.py`, `common/protocols.py`, `common/models.py`) and bare `§x.y` references without `DESIGN.md` fixed; unused `tmp_path` in `tests/unit/test_config.py` removed.
- `tests/unit/test_no_builtin_hash.py` catches every use of the built-in `hash` (`builtins.hash`, `from builtins import hash`, aliases, `key=hash`).
- A golden test pins `derive_rng` to the §3 formula.
- `tests/unit/test_import_graph.py` covers `search`, `evaluation.*`, `providers.inference` and `scripts`, including "evaluation and report never import providers".
- An autouse test guard removes `COHERE_API_KEY` and `VLM_API_KEY` and blocks non-loopback connections.

**Acceptance criteria.** Each new guard test fails on a planted violation; `CLAUDE.md` Status and README describe the repository as it is; suite, lint and type check pass.

### M1.T10: Frozen config data and the rerank `top_n` removal (TO-252)

**Context.** Mutable dicts inside frozen config dataclasses can make a cache key and its request differ; `models.rerank.top_n` has no consumer (§9.7, §10.1, §5.9, v2.8.27).

**Dependencies.** M1.T2, M1.T4.

**Tasks.**
- `VlmConfig.extra_params` and `Prices.models` read-only (nested), with the `a-large` inheritance and every deep-copy path handled.
- `dataclasses.replace` works on `CacheScope`.
- `models.rerank.top_n` removed from `config.yaml`, `benchmark/config.py` and the tests.
- Optional: Holm families checked for being disjoint at load.
- `tests/unit/test_no_builtin_hash.py` also flags `__builtins__['hash']` (carried over from the M1.T9 review).

**Acceptance criteria.** Mutating a loaded config's `extra_params` or `Prices.models` raises, and `a-large` still inherits correctly; `dataclasses.replace(scope, ...)` gives the same key for the same fields; `models.rerank.top_n` in a config is an unknown-key `ConfigError`; suite, lint and type check pass.

### M1.T11: Call and cache reports, protocol batch limits, one builder per connector (TO-253)

**Context.** Embedding and rerank calls do not expose their `CallRecord` on success and the decorators report nothing per call, so later commands could not fill latency, attempts, `calls_{ts}.jsonl` or token cells on hits without breaking §5.3 (§5.2, §5.3, §5.5, §5.9, §10.3, §10.4, v2.8.27).

**Dependencies.** M1.T4 to M1.T7.

**Tasks.**
- `CallMeta` carries the request's `CallRecord`; every connector's `read_call()` returns it.
- `Embedder.text_batch_limit` and `ImageEmbedder.image_batch_limit` protocol properties; decorators read the limit from the inner connector (no `batch_limit` argument).
- `last_report() -> CacheReport` on every caching decorator (§10.3).
- Each connector builds its request body and its cache-scope parameters from one function.
- One home each for the image SHA-512, the output-dimension refusal, the rerank billing units, `_invalid`, the `CallMeta` builder and the retryable error codes.

**Acceptance criteria.** A successful embed, image embed, rerank and caption expose a `CallRecord` (attempts, ms, connection reuse) through the report; 10 texts with 4 cached report `n_items_cached = 4`, `n_items_sent = 6` and one `CallMeta` per chunk; a full hit reports the stored usage and model ID and no `CallMeta`; a rerank of 100 documents with 30 cached reports `n_items_cached = 30`; adding a parameter to a request body changes the cache key; a call that fails on a later chunk reports the `CallMeta` of the completed chunks (their entries stay stored) and the failure with its error code and `CallRecord` (v2.8.28); suite, lint and type check pass.

---

## M2: Data

### M2.T1: Section 2 data checks, items 1 to 6 (TO-226)

**Context.** Several data facts come from papers and listings and must be confirmed against the bucket before pipeline code relies on them (§2). The bucket is public and free to read.

**Dependencies.** M0.T1.

**Tasks.**
- Scratch probes (in `scratch/`) against `https://amazon-berkeley-objects.s3.amazonaws.com`: license files; `abo-mvr.csv.xz` columns, splits, group IDs, groups in several splits; whether BG renders are individual objects; listing fields and language tags (including bare `en`); small-image coverage, `images/metadata`, resolution and mode distribution; spin metadata key, `spin_id` mapping, per-frame azimuth and unit; usable group counts per split; spin and shared-`spin_id` counts.
- Write `docs/data-notes.md` with each finding, its date and the object keys used.

**Acceptance criteria.**
- Every item 1 to 6 has a recorded answer or an explicit "could not confirm" with the reason.
- Any failure that §2 says stops the work (renders only inside the archive, no group IDs, fewer than 300 usable groups, many `spin_id`s shared across MVR groups) is reported to the owner before M2.T2 starts.
- No paid API call; downloads limited to metadata and samples (no full image archive unless the owner approves).

### M2.T2: `bench data fetch` (TO-227)

**Context.** Fetch downloads the archives and the individual objects the benchmark needs over plain HTTPS, resumably and verifiably (§3.1).

**Dependencies.** M1.T5, M2.T1.

**Tasks.**
- `ListObjectsV2` paging (`IsTruncated`, `NextContinuationToken`), listings saved under `data/raw/s3_listings/`.
- Streamed downloads to `.part`, size check against the listing, `Range` resume with the 206/200/416 rules, skip of complete files, `http.fetch_workers` parallel workers each with its own client.
- Archive extraction with `.extracted` markers.
- Render member index of `archives/abo-benchmark-material.tar` by a parallel, resynchronised tar header walk (`http.fetch_workers` segments, valid-header resync, segment-boundary check, resumable progress files), then one `Range` read per selected render into `data/raw/renders/` (§3.1, v2.8.22).
- `select_candidates_for_fetch()` in `benchmark/datasets/abo.py` (renders per candidate listing, oversampled spin groups excluding validation-split groups, originals only for galleries set to `original`); `--allow-large-fetch` for `full` at `original`.
- `data/raw/fetch_manifest.csv` with `ok` and `absent` rows, merged on re-run.

**Acceptance criteria.** The fetch tests of §9.4: selection needs only metadata, listings and small images; originals only for candidate groups; a 2,500-key listing is read across three pages; an interrupted download leaves only a `.part` file and resumes; a short stream is retried with `Range`; spin frames only for the oversampled selection. Render index (against a local tar served by a stub server): resync finds the first valid header after an arbitrary offset; adjacent segments meet at the same header; a false header inside file data or a pax/GNU record is an error; an interrupted walk resumes; a selected render is fetched by its byte range and a render missing from the index is `absent`. No test touches the network.

### M2.T3: `bench data prepare`: gallery, documents, catalog images (TO-228)

**Context.** Prepare builds the shared gallery: the English language rule, the product document text, image validity and preprocessing (§3.2, §3.6, §3.7).

**Dependencies.** M2.T2.

**Tasks.**
- Language rule per field (`en_US`, then alphabetical `en_*`, then bare `en`), bullets from the winning tag without duplicates, `lang_tags`.
- Document text via `config/doc_template.txt` (jinja2, `StrictUndefined`) with the variable contract and rendering rules; NFC; character and byte caps; `doc_capped`; `max_doc_text_bytes`.
- Image validity on small images (`img.load()`, `min_image_side`); hard-link predicate or re-encode; `catalog_512` for `original` galleries with the small-file fallback.
- `products.jsonl`, `catalog_images.csv`, `exclusions.csv`, the parts of `prepare_meta.json` this step owns; canonical sorting; byte-identical reruns.

**Acceptance criteria.** The prepare tests of §9.4 for language, caps, template, image validity, RGBA/EXIF/CMYK handling, `full` membership independent of originals, original fallback rows, and byte-identical reruns.

### M2.T4: `bench data prepare`: relevance groups and MVR queries (TO-229)

**Context.** Relevance groups, reserved warm-up and smoke groups, and one materialised query per group make the primary query set (§3.3, §3.5, §3.6, §6.7).

**Dependencies.** M2.T3, M1.T8.

**Tasks.**
- Groups: MVR groups, `turntable-<spin_id>` merges, joins into MVR groups, singletons, the two-MVR-group rule; merge counts.
- Validation-split predicate; 40 reserved groups drawn after filtering; stop below 40 usable validation groups or 300 measured groups (usable minus the 40 reserved, §3.3).
- One query per group from the seeded listing order, render validity and `absent` handling, query image materialisation (Lanczos to 768 px, baseline JPEG 90, no metadata), SHA-512.
- `groups.csv`, `queries_mvr.csv`, `queries/mvr/*.jpg`, `small_galleries` in `products.jsonl`, the remaining `prepare_meta.json` fields including the power check.
- `catalog_512` and `resolution = original` rows for the `small` galleries when `defaults.catalog_images.small` is `original` (§3.2, §3.6): remove the interim `PrepareError` in `run_prepare` that refuses `small` at `original` while `full` is not, now that `small_galleries` is known.

**Acceptance criteria.** The prepare tests of §9.4 for reserved groups after filtering, next listing on a failed first pick, `absent` renders, turntable and singleton groups, every query having a relevant product in each gallery, reserved groups never in the measured set, and query bytes matching their recorded SHA-512. With `full: small` and `small: original`, prepare succeeds; `catalog_images.csv` has `resolution = original` rows exactly for the products whose `small_galleries` is non-empty (with the small-file fallback for an `absent` or invalid original), and none for the other products; the test that expected `PrepareError` for this configuration is replaced.

### M2.T5: `bench data prepare`: turntable (spin) query set (TO-230)

**Context.** The optional secondary query set uses real studio frames from angles the catalog lacks, capped and checked for leakage (§3.4).

**Dependencies.** M2.T4.

**Tasks.**
- Seeded group walk skipping validation-split groups, stopping at `max_queries` or the fetched slice end with a warning; seeded product and frame picks within the yaw window; yaw from metadata or frame index.
- pHash leakage check after EXIF transpose and alpha compositing, with fallbacks to other frames and products; exclusions as `<product_id>:<frame_index>`.
- `queries_spin.csv`, `queries/spin/*.jpg`, `small-spin` membership; `max_queries: 0` disables the set.

**Acceptance criteria.** The spin tests of §9.4: frame 6 of 24 has yaw 90°; a 13-group slice with 5 failures gives 8 queries and a warning, reading no frame outside the slice; one query per group; pHash fallback order; `small-spin` contents.

### M2.T6: Opaque query IDs, all-or-nothing prepare, data logs, docs (TO-254)

**Context.** The M2 audit (2026-12-13) found that `query_id` leaked ground truth to pipelines, that a failed prepare could leave a mixed state, and stale docs (§3.3, §3.4, §3.7, §4.7, §9.3, §10.4, v2.8.36).

**Dependencies.** M2.T1 to M2.T5.

**Tasks.**
- `query_id` = `<query_set>-<first 16 hex of SHA-256 of canonical_json([query_set, group_id])>` for MVR and spin queries, from one helper; query image names follow it.
- Prepare deletes `prepare_meta.json` before writing anything and writes it last.
- Logs `logs/data_fetch_{ts}.log` and `logs/data_prepare_{ts}.log`; fetch logs absent counts per kind.
- `CLAUDE.md` Status and Commands (prepare complete; fetch duration and disk footprint), README (version, implemented list, disk and time), `scripts/data_prepare.py` docstring, and the changelog reference in `fetch.py` replaced by a section reference.

**Acceptance criteria.** No `query_id` contains a `group_id` or `product_id`, IDs are stable across reruns and differ between sets; a prepare that fails after writing query images leaves no `prepare_meta.json`; log names as specified with per-kind absent counts; docs true to the repository; suite, lint and type check pass.

### M2.T7: One home for the fetch and prepare rules (TO-255)

**Context.** Fetch and prepare agree today, but several rules are written twice (§3.1 to §3.5, §3.7; `CLAUDE.md` DRY).

**Dependencies.** M2.T6.

**Tasks.**
- One gallery-inclusion predicate in `abo.py` (returns the exclusion reason or none), used by fetch and prepare.
- One spin-candidate helper (walk, slice, eligible products per group, blocked `spin_id`s) used by both; one computation of `spin_id`s shared by two MVR groups, also feeding `assign_groups`.
- One home for the raw layout (keys, roots, paths) and the manifest vocabulary (kinds, statuses), used by `abo`, `fetch`, `prepare` and the test fixtures.
- One home for the `products.jsonl` schema and the English item-name tag; `abo` errors surface as `FetchError` or `PrepareError`.
- Fetch's and the member index's `.part`-then-rename writers reuse the one atomic writer where the pattern is the same.

**Acceptance criteria.** Fetch selections and prepare outputs byte-identical before and after on the fixtures; no second copy of these rules remains; suite, lint and type check pass.

### M2.T8: Fetch robustness and end-to-end data tests (TO-256)

**Context.** Robustness gaps for the first real fetch, and fetch/prepare agreement tested only through fixture copies (§3.1, §3.7, §9.4).

**Dependencies.** M2.T7.

**Tasks.**
- Render member name and destination built from the CSV path string (integers only for sorting).
- Standalone metadata wins over archive members with the same key.
- Stop the remaining walk workers on the first failure; the resync-mismatch message names the progress files; `data_fetch` reports "config file not found" only for a missing config; explicit kind branching in `_listing_prefix`.
- End-to-end test: `run_fetch` against the stub bucket, then `run_prepare` on its output; a prepare rerun in two subprocesses with different `PYTHONHASHSEED` gives a byte-identical `data/prepared/`.
- Tests carried from the M2.T6 review: a stale `prepare_meta.json` is removed even when prepare fails on an early path (missing raw input, too few groups); "written last" checked by write order (spy on the atomic writer), not by mtime.

**Acceptance criteria.** A zero-padded render name in `abo-mvr.csv` is found in the member index; an archive holding a different `images.csv.gz` does not replace the standalone file; a failing walk segment ends the fetch promptly with a `FetchError`; the end-to-end and two-process tests pass; suite, lint and type check pass.

---

## M3: Verification commands

### M3.T1: `bench verify cross-modal` and `bench verify rerank-pointwise` (TO-231)

**Context.** Two standalone checks confirm the assumptions behind system C and the pointwise rerank cache before any index is built (§2 items 7 and 8, §9.3, §9.6).

**Dependencies.** M1.T6, M2.T4.

**Tasks.**
- `verify cross-modal`: 5 seeded measured MVR queries against own `doc_text` and 20 seeded others; pass at 4 of 5; cache off; null dimension accepted.
- `verify rerank-pointwise [--model ID]...`: 20 queries by `item_name`, 100 documents each; repeat, permutation and subset requests; tolerance `max(pointwise_tolerance, 3 × noise floor)`; cache off.
- JSON outputs of §10.4 under `verify/`, Markdown summary on stdout, non-zero exit on failure; cost printed only if prices are set.

**Acceptance criteria.** With stubbed clients: a failing check exits non-zero after writing its JSON; the rerank check refuses to start when the document caps exceed `max_tokens_per_doc`; neither command needs prices or `--confirm-cost`.

### M3.T2: Section 2 API checks, items 7, 8 and 10 (TO-232)

**Context.** Model IDs, dimensions, batch limits, billing units and request shapes must be confirmed against the live APIs (§2 items 7, 8 and 10; item 9, the VLM, is in M7.T2). This task spends money and needs the owner's keys and go-ahead.

**Dependencies.** M3.T1.

**Tasks.**
- Confirm the Embed 5 Pro and Rerank 5 facts listed in §2 items 7 and 8; run both verify commands; record results in `docs/data-notes.md`.
- Set `output_dimension`, `batch_size_image`, `billing_unit`, `query_budget_tokens`, `pointwise_cache` and the confirmed prices.
- Item 10 only if the model proxy is used.

**Acceptance criteria.** Both verify commands pass (or the fallback of §2 item 8, `pointwise_cache: false`, is configured); every config value marked "set from section 2" is filled; findings recorded in `docs/data-notes.md` with dates and a working example request for image embedding.

---

## M4: Indexes

### M4.T1: Exact search with deterministic cut-off and B's adaptive k (TO-233)

**Context.** All systems use exact FAISS search with a tie-safe cut-off; B aggregates images to products with an adaptive k (§4.1, §4.4).

**Dependencies.** M1.T1.

**Tasks.**
- Over-fetch loop with doubling, clamp to `ntotal`, no `-1` entries, sort by score then entry ID.
- B: complete boundary tie group, max per product, top 100 products, adaptive nominal k, `b_k_final` and `b_n_images_kept`; `faiss_threads` setting and assertion.

**Acceptance criteria.** The search tests of §9.4: 130 identical vectors with k = 100 keep the 100 smallest IDs; 80 identical vectors return 80 results without `-1`; one product owning more than 1,000 top images still yields 100 products; a product tied at the k-th score with a smaller ID enters the top 100.

### M4.T2: `bench index build` and checked index loading (TO-234)

**Context.** The text and image indexes are built once through the cache, with a cost probe, build logs and integrity metadata, and loaded only through one checking function (§4.8, §5.5, §9.6).

**Dependencies.** M4.T1, M1.T6, M1.T3, M2.T3, M1.T11.

**Tasks.**
- Index hash and `<cfg8>` directory names; existing-meta comparison; complete-index exit.
- Cost probe (100 seeded items, `probe_log.jsonl`) without `--confirm-cost`; full build with it; `build_log.jsonl` with sessions; abort on failed batch without final files.
- `index.faiss`, `index_map.csv`, `index_meta.json` with paid and from-scratch usage and `wall_s_total`.
- One load function checking row count, both hashes, model, dimension, preprocessing and gallery.
- Price and `output_dimension` checks; `RateLimiter` only here.

**Acceptance criteria.** The `index` and build-log tests of §9.4, including stale index refused after prepare with another seed, all-cached build with from-scratch cost from batch shares, resumed build appending with `session = 1`, a single 2.2 s call adding 2.2 s, and a complete index left byte-identical.

### M4.T3: Open-weight image variants (TO-235)

**Context.** `b-dinov2` and `b-siglip2` are open-weight references for B, run on a GPU with pad-to-square preprocessing and synchronised timing (§3.6, §4.6, §5.4).

**Dependencies.** M4.T2.

**Tasks.**
- `benchmark/providers/local_image.py`: processor classes loaded explicitly (`BitImageProcessorPil`, `SiglipImageProcessorPil`), pad to square, resize with the processor's resample, `do_resize=False`; DINOv2 CLS feature, SigLIP2 `SiglipVisionModel` `pooler_output`; fp16 to float32; revision resolved to the commit SHA.
- GPU timing with `torch.cuda.synchronize()`; `gpu_seconds` usage; `local_embed` cache namespace; variant index builds.

**Acceptance criteria.** The variant tests of §9.4: a 4:1 image keeps the whole object; tensors are 224 × 224 and 384 × 384; the SigLIP2 feature is a 2D float tensor from `pooler_output`. Tests that need a GPU or model weights are skipped when unavailable.

---

## M5: Pipelines and runs

### M5.T1: Caption and image pipelines (TO-236)

**Context.** Each query runs a caption pipeline (A, A+R, `a+r-fast`) and an image pipeline (B and C sharing one embedding), plus variant pipelines (§4.2 to §4.5, §5.1, §5.6).

**Dependencies.** M4.T2, M1.T7, M1.T11.

**Tasks.**
- Caption pipeline: caption, embed, text search, rerank (Pro and optional Fast in `rerank_order`); upstream failures skip later calls with attempts 0; empty captions never embedded.
- Image pipeline: one query-image embedding, B and C searches in `search_order`.
- Pipeline order from one seeded shuffle over a canonical list; per-query record fields and composite timings of §5.2.

**Acceptance criteria.** The pipeline tests of §9.4: B and C share one vector object; A+R never introduces a product outside A's top 100; pipeline order independent of `--variant` flag order; a failing Pro rerank does not block Fast and the reverse; a measured run sends all 100 rerank documents even with duplicates; refused caption gives zero downstream attempts and no cache write.

### M5.T2: `bench run`: measured live pass and materialisation (TO-237)

**Context.** One sequential live pass produces every measurement, logged per query and materialised into the run artifacts (§5.3, §5.7, §10.4).

**Dependencies.** M5.T1, M1.T3.

**Tasks.**
- Run directory and `run_config_{ts}.json` at start; `write_only` cache, fixed; warm-up of every active pipeline; FAISS thread assertion.
- `progress.jsonl` with fsync per query (warm-up lines with calls only); materialisation into `per_query`, `result`, `calls` and `query_vectors` files plus diagnostics.
- Failure limit: finish, materialise, exit non-zero above `max_failure_rate` for a main system.
- Proxy cache-hit abort; `PIN_BEFORE_RUN` and null dimension refusal in the runner's pre-flight.
- Scope: the runner and materialisation as library code (`benchmark/runner.py`) that M5.T3's CLI calls; the `bench run` script and its flags come with the budget guard in M5.T3, so no paid measured mode exists without it.

**Acceptance criteria.** The `run` tests of §9.4 for: no mode other than `write_only` for measured queries; 3 of 50 failures materialise and exit non-zero with NaN vector rows; `query_vectors` loads with `allow_pickle=False` and has the variant array names; empty-caption handling; warm-up calls present with `phase = warmup` after a kill and `--materialize`.

### M5.T3: `bench run`: resume, materialize, smoke and budget guard (TO-238)

**Context.** Runs must survive crashes, smoke runs feed the cost estimate, and paid runs need explicit approval (§5.7, §9.3, §9.6).

**Dependencies.** M5.T2.

**Tasks.**
- `--resume`: config, index and query-set hash checks, skip set, warm-up again, `session` increments; `--materialize`; truncated final line handling.
- `--smoke`: 20 smoke groups, `read_write` cache, `estimate_eligible`, stop on `empty_output`.
- Budget guard: price checks, smoke-run matching on the `models` block and active variants, estimate × (measured + 20), `--confirm-cost`, `--estimate-from`.
- `scripts/run.py` (`bench run`) and its hatch entry, calling the M5.T2 runner; the measured mode only behind the budget guard.
- Every invalid CLI combination of §9.3 fails before any work.

**Acceptance criteria.** The tests of §9.4 for resume equivalence after 7 of 20 queries, config-hash abort, truncated and corrupt progress lines, smoke eligibility (one `http_500`, all refused), `empty_output` exit, duplicate-document smoke rerank billing, partial rerank hits, caps mismatch refusal, and invalid CLI combinations.

### M5.T4: `bench run --variability` (TO-239)

**Context.** An optional run measures how stable A's captions and results are across repeated calls (§5.8).

**Dependencies.** M5.T3.

**Tasks.**
- Seeded subset of a run's measured queries, `repeats` captions each, `repeat_index` in cache keys, `write_only`; `variability_{ts}.csv`, `result_{ts}.csv` with `A-rep<i>`, `calls_{ts}.jsonl`; resume by (query, repeat); budget estimate.

**Acceptance criteria.** Caption calls with different `repeat_index` values get different cache keys; a run interrupted after 4 of 10 queries (12 repeats written) resumes from the next (query, repeat) pair; no `per_query_{ts}.csv` or `query_vectors_{ts}.npz` is written; `--query-set`, `--gallery` and `--variant` are rejected with `--variability`.

### M5.T5: `bench replay` (TO-240)

**Context.** Replay recomputes rankings for an existing run from its recorded inputs after a change in search or aggregation code (§5.9).

**Dependencies.** M5.T3.

**Tasks.**
- Indexes from the source run's directories through the integrity check; captions, vectors and rerank scores from the source run; rerank reuse when A's top 100 set is unchanged; missing pairs abort or, with `--fill-missing-rerank --confirm-cost`, are scored live.
- Failures carried over; `r_billed` and `r_billed_live` rules; temporary directory renamed on success; calls copied plus `replay_fill`.

**Acceptance criteria.** The `replay` tests of §9.4, and replay of an unchanged run reproduces its metrics and comparison files byte for byte (house reproducibility test).

---

### M5.T6: M4/M5 audit fixes: local errors, resume, revisions, refusals, DRY (TO-258)

**Context.** The M4/M5 milestone audit ran a full stubbed chain without a blocking finding and found smaller issues: tracebacks instead of logged exits on some paths, a resume that refuses when its smoke run is gone, an open-weight resume that breaks once upstream `main` moves, and knowledge kept in several places (DESIGN.md "Changes in v2.8.61", §3, §4.8, §5.2, §5.6, §5.7, §5.8, §9.6).

**Dependencies.** M6.T5 (lands first).

**Tasks.**
- `LocalImageEmbedder` wraps every exception raised while preprocessing or running the model into `LocalEmbeddingError`; `run` logs and exits 1; `index build` logs the failed batch and exits 1.
- A resume loads open-weight variants at the revision recorded in `resolved_models`.
- A resume with no matching eligible smoke run logs "no estimate" and continues.
- `--materialize` of a replay and a second run in the same second are refused with exit 2 before any client.
- `huggingface_hub` declared and pinned in the `open-weight` group.
- DRY: exit codes, the run-ID timestamp format, `_clock`, `FIRST_SESSION`/`_LOG_EVERY`, finding a run's config, artifact file names, a named index-build cache mode, variant-ID literals in `runner.py`, `_plan_variant_build` reusing `_resolve`.
- A test that every `derive_rng` label is in DESIGN §3's list; CLAUDE.md cache-mode line, run synopsis, run docstring exit codes and report exit codes corrected.

**Acceptance criteria.** A `RuntimeError` in the fake model forward makes `run` exit 1 with a logged message and `index build` write an `error` line for the batch and exit 1; a resume after the fake hub's `main` moved loads the recorded SHA and finishes; a resume whose smoke run was deleted finishes and logs that no estimate is available; `--materialize` of a replay and a same-second second run exit 2 with a message and no traceback; a test fails on a `derive_rng` label not in DESIGN §3's list.

---

## M6: Analysis and report

### M6.T1: Retrieval metrics (TO-241)

**Context.** Accuracy is computed only by `analyze`, from ranked lists and groups (§6.1, §10.5).

**Dependencies.** M1.T1.

**Tasks.**
- `benchmark/evaluation/metrics.py`: Hit@k, reciprocal rank, first relevant rank, with multiple relevant products per group. Do not reuse the house `Evaluator`.

**Acceptance criteria.** The `metrics` tests of §9.4 on hand-made rankings, including no-hit cases.

### M6.T2: Statistics: house `Comparator` with five extensions (TO-242)

**Context.** Paired bootstrap CIs and tests come from the house `Comparator`, extended for this benchmark's metrics, latency, Holm and two families (§6, §10.2).

**Dependencies.** M1.T2.

**Tasks.**
- Copy `Comparator`, `Contrast`, `StatsCfg`, `ComparisonResult` and their tests; metric list as a parameter; `compare_latency()` with median-of-differences CI, `share_first_faster` and pinned Wilcoxon; p95 bootstrap helper; Holm; two families applied by one function; contrast direction (alternative, A).

**Acceptance criteria.** The `stats` tests of §9.4: permutation vs exact McNemar within 0.015; latency estimand checks; pinned asymptotic Wilcoxon at N = 30 and N = 400; sign-flip and bootstrap determinism; Holm on hand-computed examples; untestable family member fails without `--allow-degenerate` and gets p = 1.0 with m unchanged.

### M6.T3: `bench analyze` (TO-243)

**Context.** Analyze turns a materialised run into metrics, comparisons, cost tables and `summary.json`, without calling a model (§5.4, §5.6, §6, §7.1, §10.4).

**Dependencies.** M5.T2, M6.T1, M6.T2.

**Tasks.**
- `metrics_{ts}.csv` (one row per system and measured query, failures as misses); confirmatory detection; families; latency eligibility and exclusions; sensitivity rows; cost per 1,000 queries, cost contrasts, actual spend, indexing cost, GPU ranges; billing-unit check; power for the run's own N; observed discordance; product-type breakdown; example selection; variability shares.
- `comparison_{ts}.csv`, `latency_comparison_{ts}.csv`, `analysis_{ts}.json`, `summary.json` (strict JSON, nulls for empty denominators).
- `--allow-high-failure-rate`, `--allow-degenerate`, `--variability-run` validation.

**Acceptance criteria.** The `analyze` tests of §9.4, analyze twice gives identical files, a fully cached smoke run gives null latency and no NaN, spin and smoke runs are not confirmatory.

### M6.T4: `bench report` (TO-244)

**Context.** The report explains the result to a non-technical reader and holds the technical appendix; it reads only `summary.json` and images (§7).

**Dependencies.** M6.T3.

**Tasks.**
- `report.md` main section and appendix per §7.1 and §7.2; smoke and replay headings; exploratory rows without p-values; Wilcoxon wording of §6.4; limitations of §8.
- `examples.html` with inline thumbnails; `assets/` copies; plots (Hit@1 and Hit@5 with CIs, latency ECDF, cost per 1,000) as PNG and SVG; `--related-run` links.

**Acceptance criteria.** On a fixture `summary.json`: the report never reads run files; no p-value appears for exploratory rows; empty top-3 lists render as "no result"; the report directory works without `data/`.

---

### M6.T5: M6 audit fixes: replay drift, report settings and contents, DRY (TO-257)

**Context.** The M6 milestone audit found that a replay made with a changed config was priced, seeded and classified from the new config although every input came from the source run, plus report content DESIGN asks for but the report does not show, two hard-coded settings, and knowledge kept in more than one place (DESIGN.md "Changes in v2.8.57", §5.9, §6.6, §7.1, §7.2, §10.4).

**Dependencies.** M6.T1 to M6.T4, M5.T5, M4.T3 (lands first: same modules).

**Tasks.**
- Replay refuses config drift in `models`, `defaults`, `dataset`, `variants`, `seed` and the prompt hash; only `search` may differ.
- `summary.json -> settings` gains `ci_level` and `power_target`; the report reads them.
- Report: excluded and refused query IDs with their reason per system in the appendix; `p95.approximate` read; open-weight token cells "n/a"; `has_cache_hits` noted; related runs in the appendix under "Results for variants"; §5.2 order of systems and stages; no "-0 ms"; combined alpha with two decimals.
- DRY: main system lists, the "B+C" call label, the 0/1 metrics, the bucket IDs, the "failed or refused per main system" rule, `A_R_FAST`/`A_LARGE`, and the column-to-price mapping each get one home.
- Import-graph rules for every `benchmark.datasets.*` module and `benchmark.verify`; a chain test from analyze's real `summary.json` into `report`; CLAUDE.md Status names `bench report`.
- Test isolation: `setup_logging` state must not leak between CLI entry points in one process (`test_analyze_cli` fails after `test_run_cli`); a test runs two entry points in one process and finds both logs.

**Acceptance criteria.** A replay whose config differs from its source in a refused section exits 2 before any work and names the sections, and a `search`-only change replays; report tests with `ci_level` 0.90 and `power_target` 0.85 show those values and no literal "95%" or "80%" remains in `benchmark/report`; the appendix lists each excluded and refused query ID with its reason and related runs appear only there; the import-graph test covers every `benchmark` module; a real measured stub run goes through `analyze` and `report` in one test; the CLI test files pass in either order.

---

## M7: Execution

These tasks spend money or need owner decisions; each starts only with the owner's go-ahead.

### M7.T1: Build the `small-mvr` and `full` indexes (TO-245)

**Context.** Indexing cost is reported separately; `small-mvr` first because it is cheap, and its image build is the check of what §2 item 7 left open: tokens per catalog image and whether a greyscale JPEG is accepted (§2 item 7, §3.6, §5.5, §9.5).

**Dependencies.** M3.T2, M4.T2.

**Tasks.** Probe and build the text and image indexes for `small-mvr`, then `full`, under the rate limit of §5.5 (`http.index_rate_limit_per_min`); record indexing cost, the measured tokens per catalog image and whether a greyscale (mode `L`) JPEG was accepted.

**Acceptance criteria.** Four complete indexes pass the load check; paid and from-scratch costs recorded in each `index_meta.json` and summarised in `docs/data-notes.md`; the builds ran under the rate limit of §5.5 (`http.index_rate_limit_per_min` set, not null, for both kinds); `small-mvr` was built first, and `docs/data-notes.md` records the measured tokens per catalog image and whether a greyscale (mode `L`) JPEG was accepted.

### M7.T2: Pin the VLM, its settings and prices (TO-246)

**Context.** System A must use the VLM the target platform deploys; its settings must give non-empty captions within `max_tokens` (§2 item 9, §4.2).

**Dependencies.** M1.T7, M3.T2.

**Tasks.** Owner pins provider, model ID and base URL; set `temperature`, `max_tokens`, `max_tokens_field` and `extra_params` from the pinned provider's documentation for item 9 (base64 JPEG input, token reporting, refusal and token-limit stops, default reasoning and how to turn it off, temperature support, token-limit field); fill `prices.yaml`; record the findings with their sources and dates in `docs/data-notes.md`, and list what the documentation leaves open. The 20 test captions of item 9 need a paid call on the reserved smoke queries, so they are checked by the smoke run (M7.T3, §9.5 step 4).

**Acceptance criteria.** No `PIN_BEFORE_RUN` remains in `config.yaml` or `prices.yaml`; `config.yaml` loads and the connector built for it by `make_captioner` (stubbed HTTP, no network) sends the model ID, `max_tokens`, `extra_params` and temperature setting (`null`: no `temperature` field) that `docs/data-notes.md` records; `require_run_prices` passes for the main systems (VLM `input` and `output` set); every VLM price has a source and a date; `docs/data-notes.md` records the item 9 findings with sources and dates and names the facts left to the smoke run.

### M7.T3: Smoke run and end-to-end check (TO-247)

**Context.** The smoke run validates the whole chain on 20 reserved queries and is the source of the measured run's cost estimate (§9.5). Its 20 captions are also the test captions of §2 item 9: they confirm the VLM settings pinned in M7.T2 and the facts its documentation left open.

**Dependencies.** M7.T1, M7.T2, M5.T3, M6.T4.

**Tasks.** `bench run --smoke --gallery small`; inspect captions and rankings; check fresh connections per host; `analyze` and `report` on the smoke run; record in `docs/data-notes.md` what the 20 captions confirm of §2 item 9.

**Acceptance criteria.** No `empty_output`; the 20 captions are non-empty and none stopped at `max_tokens` (`a_caption_truncated` false); about one fresh connection per host; `estimate_eligible: true`; a smoke report headed as such; `docs/data-notes.md` records that the pinned VLM accepted the request as configured (the `anthropic-version` header and `extra_params` of M7.T2) and whether its reported input tokens include the image tokens.

### M7.T4: Measured primary run, analysis and report (TO-248)

**Context.** The confirmatory result: a measured run on the MVR queries, `full` gallery, `small` catalog resolution; the main paid run, which needs the owner's go-ahead on the printed estimate (§6.5, §7, §9.5 steps 5 and 7, §9.6).

**Dependencies.** M7.T3.

**Tasks.** `bench run --confirm-cost` (estimate from the smoke run), then `bench analyze` and `bench report`. If search or aggregation code changes afterwards, use `bench replay` instead of a new live pass.

**Acceptance criteria.** Failure rate within `max_failure_rate` for every main system; `analysis_{ts}.json -> confirmatory` is true and both families are filled; the report contains every section of §7.1 and §7.2.

### M7.T5: Optional runs (TO-249)

**Context.** Sensitivity and exploratory runs: spin set, `small` gallery, `original` resolution, variants, caption variability (§9.5 step 6).

**Dependencies.** M7.T4, M4.T3, M5.T4.

**Tasks.** Run the options the owner selects, each with its own `analyze` and `report`; link them from the main report with `--related-run`.

**Acceptance criteria.** Each selected run has a report; the main report links them.

### M7.T6: Search-engine deployment path for the report (TO-250)

**Context.** Report section 7.1 explains how each system maps onto a typical search stack (§2 item 11).

**Dependencies.** M0.T1.

**Tasks.** Find the Elasticsearch versions the target platform's customers run, the status of the multimodal `embedding` inference task, and whether Elastic's Cohere service accepts image input; record with sources in `docs/data-notes.md`.

**Acceptance criteria.** Each question is answered with a cited source and lookup date, or marked unconfirmed with the reason.

### M7.T7: Larger caption model, `a-large` (TO-259)

**Context.** Does a larger caption model narrow the gap between A and B? Asked for by the owner on 2026-12-15, after the measured run, so it is exploratory and the confirmatory run stays as it is (§4.6, §6.5). Claude Opus 5.5 cannot turn thinking off, so it gets its own effort level and token limit. Approved by the owner on 2026-12-15: `claude-opus-5-5`, effort `low`, `max_tokens` 2000, $4 / $20 per 1M tokens, and the paid smoke and measured runs if the estimate after the smoke run is under $20.

**Dependencies.** M7.T4.

**Tasks.** Set `variants.a-large` and its price as confirmed by the owner; smoke run with `--variant a-large` and check for truncated, empty and refused captions; measured MVR run on the `full` gallery after the estimate; add `stats.confirmatory_run` (§6.5, v2.8.67), so this second run of the pre-registered setting is exploratory; `analyze`, `report`, `docs/data-notes.md`; link it from the main report.

**Acceptance criteria.** Settings and price are confirmed by the owner with their source; the run has its own report, marked exploratory, with `a-large` against A and B; the main report links it.

### M7.T8: Open-weight variants on Apple GPUs (TO-260)

**Context.** `b-dinov2` and `b-siglip2` name the CUDA device in code; PyTorch also supports Apple GPUs (§4.6, §4.8, §5.3, §5.7, §5.9, v2.8.66). The owner approved downloading PyTorch and both models and timing a small sample afterwards (2026-12-15); an index build, the model revisions and the GPU price are still the owner's decisions.

**Dependencies.** M4.T3.

**Tasks.** Detect the device once in `load_variant` (CUDA, then MPS, otherwise a config error); use it for the model, the copies and the synchronised timer; record it in the resolved model, the cache scope, the open-weight index hash and the GPU description; refuse `PYTORCH_ENABLE_MPS_FALLBACK=1` on MPS; update `CLAUDE.md` and the README.

**Acceptance criteria.** Tests with fake libraries cover CUDA only, MPS only, both and neither; the MPS timer synchronises before and after the forward pass; an index or cached vector of one device is never used on the other, and a resume on another device is refused; the hash of a Cohere index is unchanged; the CUDA path keeps its behaviour; suite, lint and type check pass.

### M7.T9: Real customer photos, feasibility (TO-261)

**Context.** The queries are renders and turntable photos, not customer photos (§8). The Amazon Reviews 2023 dataset has photos posted with reviews, keyed by product ID. This task only finds out whether enough of them belong to our products (§3.1 to §3.4, §4.7, §6.7); it builds no query set and calls no paid model.

**Dependencies.** M2.T3.

**Tasks.** Record the dataset's licence and terms; stream the six matching category files (24.7 GB compressed, sizes read on 2026-12-15) and keep only the entries of our products (approved by the owner on 2026-12-15); confirm on a sample that ABO IDs and `asin` / `parent_asin` mean the same products, counting matches on each separately; count products with at least one photo, photos in total and the split by product type; on a seeded sample check that the links work and screen by hand for usable photos; record the result in `docs/data-notes.md`.

**Acceptance criteria.** A clear yes or no on 1,000 usable photos with one photo per product, using the usable share of the screened sample; matched products and total photos are reported too; the licence finding covers use in the benchmark and display in a report, or says it is unresolved; no photo is committed. If a query set is built later, its report may show a few example photos (owner's decision of 2026-12-15, `docs/data-notes.md`); photos with recognisable people or personal details are left out when the set is screened.

### M7.T10: Hit@10 and the metrics left out (TO-262)

**Context.** Asked for by the owner on 2026-12-16, after the runs: add Hit@10 and document why recall, precision and nDCG are not used (§6.1, §6.5, §7.1 to §7.3, §10.4, v2.8.76). It is computed from the recorded rankings, so nothing is searched or paid for again.

**Dependencies.** M7.T5.

**Tasks.** Add `hit@10` to the metrics file, the analysis and the report (main table, appendix, plot); refuse it in a family; run `analyze` and `report` again on the five published runs and refresh `results/`; update the README and `docs/data-notes.md`.

**Acceptance criteria.** Every system has Hit@10 with its CI and every accuracy contrast a Hit@10 row, marked exploratory; the two families, their p-values and every other published figure are unchanged; the copies in `results/` are byte-identical to the local runs; no paid call is made.

### M7.T11: Customer photo query set (TO-263)

**Context.** No run has used real customer photos. M7.T9 found enough of them in Amazon Reviews 2023. Asked for by the owner on 2026-12-16 (§3.8, §3.7, §6.5, §8, §9.3, v2.8.77). No paid model call.

**Dependencies.** M7.T5, M7.T9.

**Tasks.** Add `bench data customer --fetch N | --build` and the query set `customer` to `run`, `analyze` and `report`; screen the photos with the rule of §3.8 until 1,000 are usable (`fable`), with a second reader on 100 of them (`opus`); build the set; record the counts in `docs/data-notes.md`.

**Acceptance criteria.** Selection and build give the same files from the same inputs and seed; one query per relevance group, no reserved group, no ambiguous `asin` or link; rejected photos are counted per label; the files of `prepare` are byte-identical before and after; a run on the set is exploratory and refuses any gallery but `full`; no photo, link or label file is committed; suite, lint and type check pass.

### M7.T12: Customer photo run (TO-264)

**Context.** The exploratory run on the set of M7.T11 (§3.8, §6.5, §8). Paid: it starts only after the owner has approved the estimate.

**Dependencies.** M7.T11.

**Tasks.** Log the estimate and ask the owner; run on the `full` gallery; analyze and report; make the report texts that name the origin of the photos depend on the query set (§7.1, §8, v2.8.78); look at every example photo before publishing; copy the report to `results/`; update the README, `results/README.md` and `docs/data-notes.md`.

**Acceptance criteria.** The run is marked exploratory; the report carries the `customer` limitation of §8, and the share of rejected photos is in `docs/data-notes.md` and `results/README.md`; no published example shows a recognisable person or personal details; the figures of the earlier runs are unchanged.
