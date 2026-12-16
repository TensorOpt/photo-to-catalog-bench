# Photo-to-Catalog Retrieval Benchmark: Caption-then-Search vs. Visual Search vs. Cross-Modal Search

Status: design v2.8.78, implemented; the confirmatory run and the optional runs are done (`results/`)
Owner: TensorOpt (Laszlo)
Suggested repo: `TensorOpt/photo-to-catalog-bench`

### Changes in v2.8.78

- **Report wording per query set (7.1, 7.2, 8):** the first report on customer photos called the right product "the listing the photo was made from", said that the number of 3D models limits the queries, and credited only ABO. These three texts now depend on the query set, as the query-photo limitation already did. Reports on `mvr` and `spin` keep their text, so the published ones stay byte-identical. No figure changes.

### Changes in v2.8.77

- **Customer photo query set (3.8 new; 3, 3.7, 6.5, 8, 9.2, 9.3, 9.7):** asked for by the owner on 2026-12-16. No run had used real customer photos; both existing query sets are close to the catalog's own pictures. The photos come from Amazon Reviews 2023 (`docs/data-notes.md`). The set is exploratory and has a command of its own, so `prepare`, its output files and the published runs stay as they are. The rule for a usable photo was written before the screening and before any search; `fable` and `opus` had seen the 120 photos of the feasibility sample.

### Changes in v2.8.76

- **Hit@10 added (6.1, 6.3, 6.5, 7.1 to 7.3, 9.4, 10.4):** asked for by the owner on 2026-12-16, after all runs. It is computed from the recorded rankings, so no run is repeated; the published runs are analysed and reported again. Because it was chosen after the confirmatory run, it is exploratory everywhere, also on that run, and no family may contain it. The two families, their p-values and all other figures stay as they were.
- **Metrics left out (6.1):** the reasons for not using recall, precision and nDCG are now written down. They were not recorded before the runs.

### Changes in v2.8.75

- **Which VLM was pinned (4.2):** the benchmark has no single target deployment, so the owner chose Claude Sonnet 5.5 as the middle of Anthropic's range (2026-12-14). The section now says so. Found in the final audit, with the status line above, which still said "ready for implementation".

### Changes in v2.8.74

- **The report states the upscaling handicap of `b-siglip2` (8):** section 4.6 asks for it, but no limitation carried it, so the report of the first real run was silent. The new limitation appears only when `b-siglip2` is an active variant; other reports do not change. Its wording covers both resolutions, because `summary.json` has no field for the catalog resolution.

### Changes in v2.8.73

- **Published results (9.2):** the final reports are committed in `results/<run_id>/`, with `summary.json`, `run_config`, and the statistics files, copied unchanged from `runs/` (decision of the owner, 2026-12-16). `runs/` stays local: its rankings, call logs and vectors are too large for git. The copy is by hand, not by a command, and `results/README.md` carries the credit that the licence of the images requires.

### Changes in v2.8.72

- **torch must not reset the FAISS thread count (5.3):** torch sets the OpenMP thread count lazily, in the first parallel region of a thread, and with one shared runtime (v2.8.71) that also changes the count of FAISS. Measured on the owner's Mac: FAISS set to 1 thread, one parallel torch operation on the CPU, FAISS at 8. The single check before the warm-up would pass, and later searches could run at 8 threads while `run_config` records 1. Loading an open-weight model now sets torch to `search.faiss_threads` too, and the count is checked before every warm-up and measured query.
- **Correction of v2.8.71 (5.9):** `run` and `replay` both set FAISS to `search.faiss_threads`, so a replay of an open-weight run needs no environment variable; `OMP_NUM_THREADS` has no effect there. The change from 10 to 8 threads was seen in a probe that sets no count.

### Changes in v2.8.71

- **One OpenMP runtime in the `gpu` environment on macOS (9.1):** the macOS wheels of torch 2.15.0 and faiss-cpu 1.16.1 each ship a `libomp.dylib`. With both loaded, loading a model crashed (segmentation fault in `libomp`, or OpenMP error 15 when torch was imported first). Creating the environment now replaces the copy of faiss with a link to the copy of torch. `KMP_DUPLICATE_LIB_OK` is not used: OpenMP documents it as able to produce incorrect results silently.
- *(The bullet on replaying an open-weight run was wrong and is replaced by v2.8.72.)*

### Changes in v2.8.70

- **Replay ignores inactive variants (5.9):** of the `variants` section only the blocks of the source run's active variants must be equal, as for smoke-run matching (9.6). Found on the first replay of a real run: the main run, which has no variant, was refused because `a-large` was configured later. An inactive variant decided nothing of what ran. Resume keeps comparing the whole config.

### Changes in v2.8.69

Follow-up to the Apple GPU support, from its review and from the first real run of both models on an Apple M1 Pro (`docs/data-notes.md`):
- **CPU fallback (4.6):** refused for every value of `PYTORCH_ENABLE_MPS_FALLBACK` except unset and exactly `0`. The old rule refused only `1`, but torch 2.15.0 switches the fallback on for anything that is not `0`, the empty string included (probed 2026-12-16).
- **torch pinned (9.1):** `torch==2.15.0`, the version that was checked. v2.8.66 called it pinned, but `pyproject.toml` had no version.
- **Estimates (9.6):** a smoke run matches only if its open-weight variants ran on the device the new run uses.
- **GPU price (9.6, 7.2):** on an owned machine the price is a reference price: the hourly rental of a comparable machine, named in `prices.yaml -> gpu.type`. The report names the machine measured and the machine priced.
- **Schemas (4.8, 10.4):** `device` named as the conditional hash key; the keys of the `gpu` object written out.

### Changes in v2.8.68

- **Related runs (7.2):** the sentence above the links covers any kind of run; it named only the gallery, query set and resolution, and was wrong for a run with a variant.
- **Variant settings in the report (7.2, 10.4):** the manifest summary names the models and settings of the variants that call an API (`a-large`, `a+r-fast`), and the main VLM's `extra_params`. Before, a report with `a-large` never said which model it was.
- **Replays (6.5):** only direct replays of the named run are confirmatory, not a replay of a replay.

### Changes in v2.8.67

- **One confirmatory run (6.5):** the `a-large` run of 2026-12-15 is a second measured MVR run on the `full` gallery, and by the old rule (the setting alone) it got the Holm verdicts too. The pre-registered tests belong to one run, so `stats.confirmatory_run` now names it, and any other run of the same setting is exploratory. Decided after both runs, and it changes no result: the named run is the first one, whose verdicts were already reported, and both runs agree on all primary verdicts.

### Changes in v2.8.66

Open-weight variants also run on Apple GPUs (owner, 2026-12-15; nothing had been built or run with them yet):
- **Device (4.6):** detected once when the model is loaded: CUDA if available, otherwise MPS, otherwise a config error. No setting and no CPU fallback. This checks the hardware present, not a library's features, so "move with certainty" still holds: the `torch` version stays pinned by the environment.
- **No mixing (4.8, 5.9):** the device is part of an open-weight index's hash and of the `local_embed` cache scope, because fp16 results differ slightly between devices. The hash of a Cohere index does not get the key, so the built indexes keep their names.
- **Record (5.7, 10.4):** `resolved_models` entries and `gpu` gain `device`.

### Changes in v2.8.65

- **Caption repeatability (8):** new limitation. The owner decided on 2026-12-15 to keep the pinned VLM without a temperature setting and not to add a run with an older model that still accepts `temperature: 0`: current models of the major providers no longer offer the setting, so the measured variation is what a new system would have. Evidence and sources: `docs/data-notes.md`, "Temperature as a setting".

### Changes in v2.8.64

From the review of the first measured run (2026-12-15). Report wording only; no metric, test or threshold changes:
- **Render queries (8):** the limitation now says which way the renders probably bias the result (towards B, against A), and its text depends on the query set, because the spin queries are real photos.
- **Shares of faster queries (6.4):** never rounded to 0% or 100% unless exactly 0 or 1.
- **Re-listed copies (8):** a listing of the same product outside its relevance group counts as wrong; stated as a limitation.

### Changes in v2.8.63

From the section 2 checks of items 7 and 8 (2026-12-14) and their review:
- **Index rate limit per index kind (5.5, 9.7).** `http.index_rate_limit_rps` (one request rate for every build) is replaced by `http.index_rate_limit_per_min: {text, image}` in inputs per minute, the unit of Cohere's limits, which differ between texts (2,000) and images (400). Defaults 1,800 and 360. Without it both full builds would exceed the limit and fail on 429s.
- **Image index estimate (5.5)** restated for the real gallery (583,194 catalog image rows, about 330,000 distinct images, which is what the build embeds) and the confirmed image price.
- **Fetch (3.1):** the stale "default 16" for `http.fetch_workers` corrected to 512; the probe's first, uncounted read at offset 0 stated.

### Changes in v2.8.62

From the first fetch on the owner's machine (2026-12-14):
- **`http.fetch_workers` 16 → 512 (3.1, 9.7).** At 16 workers the render archive walk ran at about 104 headers/s from the owner's network (about 15 h); the rate scales with the worker count up to 512 (about 3,300 headers/s) and falls at 1024, where the bucket drops connections. The count affects no result.
- **New command `bench data fetch-probe` (3.1, 9.3).** Measures reads per second and failed reads per worker count on the render archive, without retries, and names the best count without a failure. Free; writes only its log.

### Changes in v2.8.61

Settled with the M4/M5 milestone audit:
- **Purpose labels in one place (3).** Every `derive_rng` label is listed in section 3 with its use; a label not listed there is a bug.
- **Open-weight revisions.** A resume loads each variant at the revision recorded in `resolved_models`, never re-resolving `main`. Before the first real variant index build the owner pins `variants.b-dinov2.revision` and `variants.b-siglip2.revision` (with the VLM and prices, TO-246), so an upstream change of `main` cannot change `<cfg8>` between build and run.
- **Local model errors.** The open-weight connector wraps every exception raised while preprocessing or running the model (CUDA out-of-memory, shape errors) into `LocalEmbeddingError`, with the original as its cause, so `run` logs it and exits 1 and `index build` logs the failed batch in `build_log.jsonl` and exits 1 (4.8, v2.8.58).
- **Resume without a smoke run.** A resume inherits the approval (9.6); if no eligible smoke run matches any more, it logs that no estimate is available and continues instead of refusing.
- **`--materialize` of a replay** is refused (exit 2): a replay is materialised when it finishes. Two runs started within the same second: the second refuses (exit 2) before building any client, naming the existing run directory.
- **Proxy cache hits** are checked in measured runs only (5.3). Index builds and the replay fill-in have no latency to protect; a proxy-served response there is a valid response.
- **A replay's `r_billed_live`** is empty where the source's stage failed or was refused (v2.8.52), otherwise 0.0 unless a fill-in call was made.
- **Variability sources** may be a measured run or a replay of one, never a smoke run (5.8, v2.8.53).
- **`huggingface_hub`** is imported directly by the open-weight connector, so it is declared and pinned in the `open-weight` dependency group.

### Changes in v2.8.60

- Replay drift, stated exactly: the refused sections are `models`, `defaults`, `dataset`, `variants`, `seed` and the prompt hash. Every other section may differ: `search` (what a replay exists to change) and the operational ones (`paths`, `http`, `proxy`, `run`, `stats`, `report`). A changed `proxy` layer or epoch changes the cache namespaces, so a replay that needs rerank scores then stops on missing keys (or fills them with `--fill-missing-rerank`), which is the intended behaviour.

### Changes in v2.8.59

- `summary.json -> systems.<s>.failed_query_ids`: the sorted IDs of queries with a transport failure in the system's chain, next to `refused_query_ids`; the appendix lists both with their reason (v2.8.57). When `p95.approximate` is false, no mark is printed.

### Changes in v2.8.58

Settled with TO-235 (open-weight variants):
- **Revision resolution.** transformers 5.27.1 no longer exposes `model.config._commit_hash`; the revision is resolved with `huggingface_hub.HfApi().resolve_revision(hf_model, revision=...)` (a dependency of the pinned transformers), must be a 40-character hex SHA, and is passed as `revision` to both the processor and the model, so every file comes from that commit (probe in `docs/data-notes.md`, 2026-12-14).
- **`run_config_{ts}.json`:** each `resolved_models` entry also holds `dimension` (the variant's vector length, which materialisation needs without loading the index); `gpu` is null for a run without open-weight variants, otherwise `{"type", "driver", "cuda", "torch", "transformers", "dtype"}` (driver from `nvidia-smi --query-gpu=driver_version`). A replay records `gpu: null` (it loads no model).
- **Cache keys of `local_embed`** keep the query/document role, like the Cohere image keys; index-build entries and query entries never share a key.
- **Local model errors** (wrong output shape, non-finite values) abort a run (progress is kept) and fail an index build with exit 1 after logging the batch; they are bugs or setup errors, not per-query failures.
- **Environment.** The open-weight variants run in a hatch environment `gpu` (the `eval` scripts plus the `open-weight` dependency group), so `hatch run gpu:index-build --variant ...` and `hatch run gpu:run --variant b-dinov2 ...`; the `eval` environment stays free of torch.

### Changes in v2.8.57

Settled with the M6 audit:
- **Replay config drift is refused** (replaces the warning of v2.8.52). A replay recomputes rankings from recorded inputs, so everything that decided what ran must equal the source's snapshot: the `models`, `defaults`, `dataset`, `variants` and `seed` sections and the prompt hash; a difference is a config error naming the sections. Only `search` may differ (the settings a replay exists to change); `stats`, `report` and `run.max_failure_rate` are read by `analyze` from the current config anyway (v2.8.48). A replay's `run_config_{ts}.json` therefore prices, seeds and classifies exactly as its source.
- **`summary.json -> settings`** also carries `ci_level` (`stats.ci_level`) and `power_target` (`stats.power.power`); the report reads them instead of printing "95%" and "80%".
- **Report contents (7.2, 6.6):** the appendix lists the excluded and refused query IDs with their reason per system (from `systems.<s>.refused_query_ids` and the failure lists analyze writes), reads `p95.approximate` instead of printing a literal, shows open-weight token cells as "n/a", and notes `has_cache_hits` under the indexing table. Related runs (`--related-run`) are listed in the appendix under "Results for variants", not in the main section. Systems and stages are shown in the order of 5.2 (A, A+R, B, C, then variants; caption, embed, search, rerank), whatever the key order of `summary.json`.

### Changes in v2.8.56

Settled with the TO-240 review (a replay's own calls versus copied ones):
- A replay's `calls_{ts}.jsonl` is the source run's `calls_{ts}.jsonl` copied byte for byte, in order (including any `replay_fill` lines of a source that is itself a replay), followed by the replay's own `replay_fill` lines. Materialisation takes the copied lines from the source file, never from the replay's `progress.jsonl`, and `run_config_{ts}.json -> diagnostics.n_copied_calls` records how many lines were copied. The replay's own calls are exactly the lines after that prefix.
- A replay's diagnostics (`retries`, `cache`, `connections`) count its own calls only.
- **Actual spend of a replay** prices its own calls only (the lines after `n_copied_calls`); the source's spend belongs to the source run's analysis. `actual_spend_usd.by_phase` of a replay therefore holds only `replay_fill`.

### Changes in v2.8.55

- `stats.power.discordance_rates` must contain 0.20: the 6.7 warning ("MDE at d = 20%") reads that row, so the config loader refuses a list without it, before any paid command runs. The rate stays design knowledge (one constant), not a setting.

### Changes in v2.8.54

Owner's answer to section 2 item 11 (2026-12-14): the target platform's customers run Elasticsearch 9.5.x or 8.19.x behind Liferay. Elasticsearch counts only as a storage engine for vectors and text; the benchmark does not rely on its built-in features (inference endpoints and the like), and a concrete search-engine implementation is out of scope. The point of the project is to compare retrieval paths for finding a catalog product from a photo of it. Section 7.1 item 5 is rewritten accordingly; the lookups in `docs/data-notes.md` stay as background.

### Changes in v2.8.53

Settled with TO-239 (variability runs, 5.8):
- **Sample.** `derive_rng(seed, "variability_sample", <source run_id>)` permutes the source run's measured `query_id`s (from its `per_query_{ts}.csv`) sorted ascending; the first `n_queries` are taken, so a larger sample extends a smaller one. Pairs run query-major in that order, repeats `0..R-1` within each query.
- **Source run.** A materialised measured run or replay that is not a smoke run. The variability run's `models.vlm`, `models.embed` and prompt hash must equal the source's; it searches only the source's recorded text index. Its `run_config_{ts}.json` copies `query_set`, `gallery` and `rerank_billing_unit` from the source, has `variants: []` and lists the text index only.
- **Calls.** `phase = variability`, `pipeline = caption`, `system = A-rep<i>` for the VLM and caption-embedding calls. `A-rep<i>` has one home, shared by the run and `analyze`.
- **Proxy cache-hit abort** applies to variability runs too: a cached caption would fake identical repeats. The aborted pair writes no progress line, so a resume runs it again.
- **No failure limit** for variability runs (exit 0); diagnostics count distinct sampled queries in `n_queries` and (query, repeat) pairs in `failures` and `refusals`.
- **Invalid combinations (9.3):** `--variability` with `--estimate-from`, `--smoke`, `--resume` or `--materialize` (besides `--query-set`, `--gallery`, `--variant`); resume and materialise of a variability run go by its stored `run_mode`.

### Changes in v2.8.52

Settled with TO-240:
- `replay` logs to `logs/replay_{ts}.log`. `--confirm-cost` without `--fill-missing-rerank` is an invalid combination (9.3).
- The failure limit is checked by `run` and `analyze`; `replay` never exits non-zero for it.
- A stage that failed in the source keeps its empty `r_billed` and `r_billed_live`; every other replayed rerank has `r_billed_live` 0.0 unless a fill-in call was made for it.
- `calls_{ts}.jsonl` of a replay holds the source's lines in their original order, unchanged, followed by the `replay_fill` lines. A `replay_fill` line is written for each live request only; its `n_items_total` is the number of documents that request scored.
- The fill-in estimate counts unique missing cache keys (a later query reuses an earlier query's fill-in), priced per slot at the source run's mean `r_billed` per document under token billing, and at one search unit per started block of 100 documents per live request under search-unit billing.
- Diagnostics of a replay: `n_queries`, `failures` and `refusals` from the replayed records; `retries`, `cache`, `connections` from the `replay_fill` calls; one session.
- Config drift between the replay's config and the source's: a warning, except a different rerank `billing_unit` or embedding dimension, which is a config error. Indexes are checked against their recorded `index_meta.json` (hash, rows, dimension, gallery, model), never re-derived from `data/prepared/`.

### Changes in v2.8.51

Shapes for v2.8.50, settled with the TO-244 review (10.4):
- **`summary.json -> settings`:** `{"alpha": <stats.alpha>, "combined_alpha_bound": <alpha x number of families>, "families": <stats.families as configured: per family correction, metrics, contrasts>, "exploratory_contrasts": <stats.exploratory_contrasts>, "mde_warn_pp": <stats.power.mde_warn_pp>, "report": {"examples": <report.examples>, "top_product_types": <report.top_product_types>}, "families_at_run": null}`. Every family uses `stats.alpha` (there is no per-family alpha); `combined_alpha_bound` is the "at most 0.10" of 6.5. `families_at_run` holds the run snapshot's `stats.families` when they differ from the current ones, otherwise `null`.
- **`summary.json -> flags.preregistration_changed`:** boolean, next to the existing flags.
- **Token means:** `systems.<s>.token_means` for every system: the mean per completed query of each token or billed-unit column of `per_query_{ts}.csv` that the system's chain uses, keyed by column name (null where no completed query). This replaces the top-level `cost.token_means` of v2.8.50; the appendix shows A's and A+R's.
- **Main section contrasts.** The main section describes the contrast x metric pairs of `settings.families`: on a confirmatory run from `contrasts.primary` and `contrasts.secondary` (with Holm verdicts), on any other run from the matching rows of `contrasts.exploratory` (effects and CIs, no verdicts). The report never hard-codes contrasts, metrics, alphas or thresholds.
- 5.7: `session` on every record supports resume and the run diagnostics (`diagnostics.sessions`); the report does not compare latency between sessions.

### Changes in v2.8.50

Settled with TO-244 (the report computes nothing, so every number and setting it shows must be in `summary.json`):
- **`summary.json -> settings`** (new, written by `analyze`): each Holm family's `alpha`, `mde_warn_pp`, `report.examples` and `report.top_product_types`, copied from the settings analyze used. The report never hard-codes them.
- **Pre-registration changes.** `analyze` compares `stats.families` of the current config with the snapshot in the run's `run_config_{ts}.json`; `summary.json -> flags.preregistration_changed` is `true` when they differ, and `settings.families_at_run` then holds the snapshot's families. The report states the change in the main section and the appendix (6.5).
- **Token breakdown.** `summary.json -> cost.token_means` holds, for A and A+R, the mean usage per completed query of every token and billed-unit column of `per_query_{ts}.csv` that the system's chain uses, keyed by the column name; the appendix shows it next to the cost table.
- **Report outputs.** `report` owns `runs/<ts>/report/` and rewrites it whole: it clears `assets/` and `plots/` before writing, so a re-report never leaves stale files. It logs to `logs/report_{ts}.log`.
- **Paths.** Image paths in `summary.json` are relative to the repository root, like every configured path; `report` runs from the repository root. A related run's link is `../../<run_id>/report/report.md` relative to the report.

### Changes in v2.8.49

- `analysis_{ts}.json -> stats_settings` records every analyze setting taken from the current config: the `stats` block, the power settings, `report.examples`, `report.top_product_types` and `run.max_failure_rate`. Analyze output is a pure function of the run, the prepared data, the index metadata, `prices.yaml` and those settings.

### Changes in v2.8.48

Settled with TO-243:
- **`analysis_{ts}.json` has no `analyzed_at`.** Analyze output is a pure function of the run, the prepared data, the index metadata, `prices.yaml` and the analyze settings of the current config (v2.8.49), so analysing twice gives byte-identical files; when analyze ran is in its log.
- `analyze` logs to `logs/analyze_{ts}.log` (`{ts}` = the command's start time).
- Smoke runs, and replays of smoke runs, are exempt from the failure limit in analyze as in `run` (9.6).
- A variant's image index is the `index_meta.json` named in `run_config_{ts}.json` whose `model_id` equals that variant's `hf_model`; a mismatch is an analysis error. `a+r-fast` has A's three stages plus `rerank`, like A+R.
- Example selection shuffles each bucket with `derive_rng(seed, "example_order", <bucket>)` over the bucket sorted by `query_id`, with the run's recorded seed; `example_bucket_sizes` counts each full eligible bucket.
- Settings: the `stats`, power, report and failure-limit settings come from the current `config.yaml` (recorded in `analysis_{ts}.json -> stats_settings`; a change after the run is stated in the report, 6.5); models, billing unit, seed and providers come from the run's own `run_config_{ts}.json`, so re-analysis prices what actually ran.
- `--variability-run`: `run_mode` is `variability`, `variability_of` names the analysed run, and every sampled query has every repeat `0..R-1`; variability spend is priced with the analysed run's models.

### Changes in v2.8.47

Settled with the TO-238 review:
- **Smoke completeness.** "Every smoke query completed" means the number of distinct smoke `query_id`s in `progress.jsonl` equals `dataset.reserved_groups.smoke` of the run's stored config snapshot; a smoke run also refuses to start unless `queries_mvr.csv` holds exactly that many smoke rows, as for warm-up.
- **Resume resets `materialized`.** A resume sets `materialized` back to `false` when it starts, so a half-resumed run is never taken as finished by `replay`, `analyze` or the budget guard; the next materialisation sets it to `true` again (5.7).

### Changes in v2.8.46

Settled with TO-238:
- **Smoke eligibility needs a complete smoke run.** A smoke run is `estimate_eligible` only if every smoke query completed (besides having no call error or `empty_output`); a killed smoke run materialised part-way is not eligible.
- **Refused queries in estimates.** A refused caption leaves that query out of the caption-pipeline averages (VLM, caption embedding, rerank; for `a-large`, its own refusal) only; image-pipeline averages use every query.
- **More invalid combinations (9.3):** `--confirm-cost` or `--estimate-from` with `--smoke` or `--materialize`.
- Confirmed as implemented: `--estimate-from` must name a materialised, eligible smoke run that matches the config like the default choice; resume also compares the prompt hash; a resume with no queries left skips the warm-up and only materialises; a smoke run's query order is `derive_rng(seed, "query_order", "mvr")` over its rows; a measured run without `--confirm-cost` logs the estimate and exits 0; the proxy cache-hit abort applies to measured runs only.

### Changes in v2.8.45

Settled with the TO-237 review:
- **Query order.** A run's measured queries run in the order `derive_rng(seed, "query_order", query_set)` gives as a permutation of the measured rows sorted by `query_id`; warm-up queries run in `query_id` order. A resume runs the same order, skipping completed queries.
- **Warm-up is never skipped.** A measured run whose `queries_mvr.csv` does not hold exactly `dataset.reserved_groups.warmup` warm-up rows stops before any call with a prepared-data error.
- **Proxy-hit responses in the local cache.** The `write_only` decorators may already have stored the response of a call that the runner then aborts on for a proxy cache hit. That is allowed: the response is genuine model output, and the resume overwrites the entry. "Failed or refused results are never cached" (5.9) is unchanged.

### Changes in v2.8.44

Settled with TO-237:
- `run_config_{ts}.json` keeps the shape of 10.4: the resolved config snapshot sits under `config`, and `variants` (the active list) and `seed` are top-level keys; the house `write_run_config` is adapted to nest the snapshot rather than the schema to it.
- `diagnostics.sessions`: for every session, `started_at` and `ended_at` are the earliest and latest `completed_at` of that session's `progress.jsonl` lines (warm-up included), one rule for all sessions; `started_at` therefore understates a session by its first warm-up query's duration.
- Diagnostics scope: `cache` and `connections` count every call, warm-up included; `n_queries`, `failures`, `refusals` and `retries` count measured (non-warm-up) queries only.
- Proxy cache-hit abort (5.3): checked when the query's calls have returned; the query in flight writes no `progress.jsonl` line, so a resume runs it again.
- `refusal_reason` is the provider's refusal field when it reports one (`message.refusal` and the like), otherwise the raw stop reason (`content_filter`, or `stop` for an empty caption).

### Changes in v2.8.43

Settled with the TO-236 review:
- `search_order` and `rerank_order` record the seeded order whenever it applies (`search_order` always; `rerank_order` whenever `a+r-fast` is active), even if the calls it orders never ran (failed or refused caption, failed query embedding). The order is a pure function of the seed and `query_id`, so recording it keeps the column uniform and costs nothing.

### Changes in v2.8.42

Settled with TO-236:
- **`r_billed` under search-unit billing.** When every document slot was sent live, `r_billed` is the live usage. Otherwise (a partial or full local cache hit, or duplicates removed before sending, all possible only in smoke runs), `r_billed = ceil(n_items_total / 100)` search units: one unit per started block of 100 documents, assuming no document is split into several (the 3.2 guard keeps every document within `max_tokens_per_doc`). Section 2 item 8 confirms the 100-document block; if it finds otherwise, this rule changes with it.
- **Timing on a partial rerank cache hit.** A call served partly from the local cache is not a full live call: its timing cells (`r_ms_rerank`, `r_ms_rerank_incl_retries`, the composites that include it) are empty, while `r_attempts`, `r_billed` and `r_billed_live` stay filled (5.2 "Empty cells").

### Changes in v2.8.41

Settled with the TO-234 review:
- The cost probe's 100 items are drawn with `derive_rng(seed, "index_probe_sample", index_id)` from the index's unique cache keys in row order (5.5).
- "From scratch" counts cached items by batch share only: the cache stores usage per batch, not per item, for every connector (Cohere tokens and open-weight GPU seconds alike).
- `session` counts the sessions that made calls: a session served entirely from the cache writes no log line and does not use up a number.
- B's row ranking key encodes `(image_id, product_id)` as one string joined by NUL; an ID containing NUL is refused, so the order is certain.

### Changes in v2.8.40

Settled with TO-234:
- **Shared catalog images.** About 21k gallery listings share a `main_image_id` (`docs/data-notes.md`), so `catalog_images.csv` repeats an `image_id` across products. The image index has one row per `(image_id, product_id)` row of `catalog_images.csv`; a shared image is embedded once (one cache key) and its vector is repeated on each of its rows. In `index_map.csv`, `entry_id` (the `image_id`) may repeat; the pair `(entry_id, product_id)` is unique. B's ranked rows sort by score descending, then `image_id` ascending, then `product_id` ascending (4.1, 4.4); aggregation to products by max score is unchanged, and `k`, `index.ntotal` and `b_n_images_kept` count index rows, so a shared image kept for two products counts twice.
- `index build` logs to `logs/index_build_{ts}.log`, and its cost estimate is logged (console and log file), not printed as a separate stdout summary.
- With Cohere, which reports usage per request only, every item served from a cache entry outside the index's own logs is counted in "from scratch" by its batch share. `has_cache_hits` is true exactly when there is at least one such item; items an earlier session of the same build cached are not counted, since that session's wall time is already in `wall_s_total`.

### Changes in v2.8.39

Settled with the TO-231 review:
- A proxy cache hit on a verify request aborts the command at once with exit 1 and no JSON file, like a failed API call: a report built on a cached response is not a measurement. The log names the model, the request kind and the header value. One predicate, `is_proxy_cache_hit(cache_status)` in `benchmark/providers/inference.py`, decides what counts as a hit, for verify now and `run` later (5.3): the first whitespace-separated token of `X-Cache`, upper-cased, ends in `HIT` (`HIT`, `RefreshHit`) or is `STALE`; anything else, or no header, is not a hit.
- With `billing_unit: null`, a rerank response without billed units is recorded as `null` usage rather than aborting (9.6).
- The verify commands log to `logs/verify_cross_modal_{ts}.log` and `logs/verify_rerank_pointwise_{ts}.log`.

### Changes in v2.8.38

Settled with TO-231 (section 2 items 7 and 8):
- Cross-modal check: a case passes only if its own similarity is strictly greater than each of the 20 others (a tie fails).
- Pointwise check: the 99 other documents come from all other rows of `products.jsonl` (the query's group is not excluded); the subset (c) is 10 of the 100 documents drawn with the seed, in their original relative order; Pro is always checked and `--model` adds models. A proxy cache hit (`X-Cache`) on any verify request fails the check, since a cached repeat would fake a zero noise floor.

### Changes in v2.8.37

- `pillow` and `imagehash` are pinned to exact versions (`pillow==13.0.0`, `imagehash==4.3.2`): prepare's byte-identical outputs (re-encoded images, pHash decisions) and the golden fixture digests depend on the encoder and hash implementation, so a different version on another machine must be a deliberate upgrade, not a silent drift (9.1).

### Changes in v2.8.36

M2 audit:
- **Opaque query IDs (3.3, 3.4, 4.7).** `query_id` is `<query_set>-<16 hex>`, the first 16 hex characters of the SHA-256 of `canonical_json([query_set, group_id])`. The former `mvr-<group_id>` and `spin-<group_id>` leaked ground truth to pipelines through `ImageQuery.query_id` (a singleton spin group carried the relevant `product_id` in plain text). `group_id` and `product_id` stay in the query CSV columns, which only the runner reads.
- **Prepare is all or nothing (3.7).** Prepare deletes `prepare_meta.json` before it writes anything and writes it last; every later command requires it, so a prepare that failed half-way can never be read as valid. Commands that load query images check their SHA-512 against the query CSV.
- **Logs of the data commands** are `logs/data_fetch_{ts}.log` and `logs/data_prepare_{ts}.log`, separate from run logs (9.3). Fetch logs the number of `absent` objects per kind; there is no failure threshold (the first real run is checked against `docs/data-notes.md`).

### Changes in v2.8.35

Settled with TO-230 (3.4, 3.7, 10.4):
- Seeded spin picks: the product within a group is `derive_rng(seed, "spin_product_order", group_id)` over the eligible `product_id`s sorted ascending; the frame is `derive_rng(seed, "spin_frame_order", product_id)` over the in-window frames sorted by frame index, and that one order also gives the fallbacks.
- Exclusion reasons: a frame rejected by the leakage check is `phash_match`; a group dropped from the spin set is `no_spin_query` (distinct from the MVR set's `no_query_listing`, so a group dropped from both is counted twice, once per set).
- `prepare_meta.json`: the spin metadata checksum key is `spins.csv.gz`; `spin` is `null` when the set is off.
- `dataset.spin.max_queries` accepts 0 (the loader required at least 1, against 3.4).

### Changes in v2.8.34

- "The listing itself is in that group" (3.2) means through its own images; a listing that joined an MVR group through a shared `spin_id` (3.5) is relevant and belongs to that group's small gallery, but never yields an MVR query (fetch never downloads renders for it).

### Changes in v2.8.33

Settled with TO-229 (3.3, 3.7):
- The 300-group minimum applies to the **measured** groups (usable groups minus the 40 reserved), since it guards the power of the measured comparison (6.7).
- Seeded picks: a group's listing order is `derive_rng(seed, "mvr_listing_order", group_id)` over its candidate `product_id`s sorted ascending; the reserved groups are `derive_rng(seed, "reserved_groups")` over the usable validation-split groups sorted ascending, the first `warmup` of the permutation for warm-up and the next `smoke` for smoke.
- A dropped group's exclusion reason is `no_query_listing`; `queries_*.csv -> source_path` is the source image's path relative to `data/raw/`.

### Changes in v2.8.32

- Duplicate values of a multi-valued field are dropped after cleaning (3.2's whitespace and trailing-period rules), so "Oak frame." and "Oak frame" count as one bullet; empty values after cleaning are dropped too (3.2).
- `prepare_meta.json -> source_checksums` also covers `images/metadata/images.csv.gz` and `fetch_manifest.csv`, which prepare reads (10.4).

### Changes in v2.8.31

- `prepare_meta.json` no longer records a `prepared_at` time, so every prepared file, including it, is byte-identical on a rerun (3.7, 10.4).
- Exclusion reasons are fixed: products `no_english_item_name`, `two_mvr_groups`, `no_valid_image` (tested in that order, one reason per listing); images, renders and spin frames `invalid` or `absent`; spin frames also the pHash rejection (3.2 to 3.4, 3.7).
- Fetch and prepare clean text with the same function, so an `item_name` that is empty after cleaning excludes the listing in both (3.1, 3.2).

### Changes in v2.8.30

- Fetch always downloads `images/metadata/images.csv.gz` (about 6 MB), whether or not an extracted archive also holds it; each socket read during fetch has a fixed 60 s timeout (fetch measures nothing, so it needs no per-call-type setting) (3.1).

### Changes in v2.8.29

`data fetch` details settled with TO-227 (3.1, 3.4):
- Metadata downloaded whole also includes `images/metadata/images.csv.gz` (image ID to path); every bucket key keeps its relative path under `data/raw/`; archives are saved as `data/raw/archives/<name>.tar` with the `.extracted` marker next to them.
- Candidate listings exclude `two_mvr_groups` listings (3.2), so fetch and prepare walk the same groups. A candidate MVR group (for originals) is a group with at least one candidate listing that has renders for it.
- Spin order: one permutation from `derive_rng(seed, "spin_group_order")` over all candidate spin groups sorted by `group_id`, validation-split groups included in the draw and skipped in the walk; fetch cuts the walk at `ceil(fetch_oversample × max_queries)`. Spin products that are never query products (3.4) get no frames, but their group keeps its place. A sequence shared by several listings is fetched once, recorded under the smallest `product_id`.
- Saved bucket listings are reused on re-run (the bucket is static; delete a listing file to list again). A duplicate member name in the render archive keeps the later member, as tar extraction would, and logs a warning.

### Changes in v2.8.28

- A call that fails still leaves a report: `last_report()` then holds the `CallMeta` of every API request that completed before the failure (their entries stay stored) and the failure itself (error code and the failed request's `CallRecord` from `ProviderError.record`); the exception still propagates. Spend from completed chunks of a failed call is therefore logged (5.5, 10.3, 10.4). `last_report()` stays on the concrete decorator classes, not in the protocols.

### Changes in v2.8.27

M1 audit:
- **Call and cache reports (10.3).** `CallMeta` also carries the API request's `CallRecord`, so latency, attempts, failed attempts and connection reuse reach the runner from the connector (5.3). After every public call a caching decorator's `last_report()` returns a `CacheReport` (namespace, cache keys in input order, `n_items_total`, `n_items_cached`, `n_items_sent`, the `CallMeta` of each API request made, and the stored `model_id_returned`, `batch_size` and batch `usage` of every hit), which feeds `calls_{ts}.jsonl`, the build log, token cells on hits and from-scratch cost (5.2, 5.5, 10.4).
- **Batch limits are part of the protocols:** `Embedder.text_batch_limit` and `ImageEmbedder.image_batch_limit`; the decorators read the limit from the inner connector instead of taking it as an argument.
- **One builder per connector** for the request body and the cache-scope parameters, so no parameter can reach a request without reaching its key (5.9).
- `models.rerank.top_n` is removed: the connector always sends `top_n = len(documents)` and the rerank window is `search.top_k` (9.7, 10.1).
- Names follow the code: the persistent-connection client is `HttpClient.post_json` (the house `_post_json` rebuilt as a class, one pool per instance); CI is GitHub Actions, `.github/workflows/ci.yml` (9.1, 9.2, 10.1, 10.3).

### Changes in v2.8.26

- Image-detail options inside message parts (OpenAI `detail`) are never sent: `extra_params` merges only into objects, so it cannot reach a list element; options that live in an object (Gemini `generationConfig` fields) can still be set there (4.2). A caption cache hit returns the stored token counts, so token cells stay filled on a hit (5.2); the stored caption entry therefore holds them (5.9). `Caption.stop_reason` holds the raw provider value only (5.6).

### Changes in v2.8.25

- `Captioner.caption()` returns a `Caption` result (text, `truncated`, `refused`, the raw stop reason, input, output and image tokens, and the `CallRecord`); a refusal is a result, not an exception, while `empty_output`, HTTP failures and `invalid_response` raise `ProviderError`. An unknown or missing stop reason is `invalid_response` (5.6, 10.3).

### Changes in v2.8.24

- One API request per decorator call: `read_call()` describes only the connector's most recent API request, so the caching decorators send the misses in chunks of at most the connector's batch limit (the connector exposes it), one inner call per chunk, and store each chunk's `CallMeta` with its own entries (`batch_size` = that chunk's items, 5.9, 10.3). `ImageEmbedder` has `embed_image_queries` and `embed_image_documents`, mirroring the text `Embedder` (4.1, 9.2).

### Changes in v2.8.23

- A listing's renders count for a query only in the MVR group they are listed under in `abo-mvr.csv` and only if the listing itself is in that group (two listings have renders but no MVR group through their images; they never yield an MVR query). Render paths in `abo-mvr.csv` start with `train/` or `test/`, not with the split label (3.1, 3.2).

### Changes in v2.8.22

- **Render fetch (3.1):** renders are read out of `archives/abo-benchmark-material.tar` with HTTP `Range` requests and never downloaded as an archive. Fetch first builds an index of the archive's members by walking the tar headers in `http.fetch_workers` parallel byte segments, each resynchronised on the first valid header at or after its start (a sequential walk takes about 65 h, `docs/data-notes.md` item 3), then fetches each selected render by one `Range` read of its data.
- **Correction to v2.8.21:** after the `two_mvr_groups` exclusion only one `spin_id` is shared by gallery listings of two different MVR groups; the other 12 of the 13 were single listings in two groups, now excluded from the gallery (3.4).

### Changes in v2.8.21

Section 2 items 1 to 6 ran (`docs/data-notes.md`); owner decisions of 2026-12-13 and the design gaps they exposed:

- **Licence:** the bucket's files say CC BY 4.0, the AWS registry CC BY-NC 4.0; the owner decided to treat the data as non-commercial (CC BY-NC 4.0 terms), and the report says so (2 item 1, 7.2).
- **Product identity:** `item_id` is not unique (1,932 occur in several marketplaces), so a listing's `product_id` is `<item_id>@<domain_name>`. A listing has renders when its `3dmodel_id` field names a 3D model with renders in `abo-mvr.csv` (3.2, 3.3).
- **Group membership:** a listing belongs to the MVR groups of its main and other images (the `image` rows of `abo-mvr.csv`). The 29 listings whose images span two MVR groups (19 in the gallery) are excluded from the gallery for every system, reason `two_mvr_groups` (3.2, 3.5).
- **Spin set:** a listing whose `spin_id` is shared by gallery listings of two different MVR groups is not eligible as a spin query product (it stays in the gallery); the owner accepted the 13 borderline cases of section 2 item 6 on this condition (3.4).
- **Spin yaw:** the metadata is `spins/metadata/spins.csv.gz`; `azimuth` is a frame index in 5° steps with frame 0 at 0°, so `yaw_deg = 5 × azimuth` (3.4).
- **Tag-less list fields:** `product_type` and `model_number` are lists of `{"value": ...}` without language tags; their values are used in source order (3.2).
- **Validation split:** its rows carry `val-query` and `val-target` (3.3).
- **Renders** exist only inside `archives/abo-benchmark-material.tar`; the owner chose to read only the needed members with HTTP `Range` requests (3.1). The mechanism is specified once a capped trial walk of the archive's headers has been measured.

### Changes in v2.8.20

- `search.top_k` must be exactly 100, the depth of Hit@100 and MRR@100 (6.1), checked at load; a different value would make every ranking invalid or compute the @100 metrics on a shorter list (9.7).

### Changes in v2.8.19

- Metric inputs (6.1): a ranking holds at most 100 unique product IDs and the relevant set is never empty; anything else is an error, never scored. The first relevant rank is 1-based within the top 100 and empty on a miss; MRR uses the cut-off 100. A failed or refused query is scored on an empty ranking (a miss).

### Changes in v2.8.18

- Adaptive k (4.4): "`index.ntotal` reached" means the kept set holds all `index.ntotal` images; the example now states that the boundary tie group runs to the end of the index. The kept set is always the tie group at or above `scores[k - 1]`, never the whole over-fetch. Exact search lives in `benchmark/search.py` (9.2).

### Changes in v2.8.17

- Power grid: the last point `round(d × 10000)` can lie up to half a basis point above a `d` with more than four decimals; it is evaluated, with θ clamped to `[0, 1]`, which is what the clamp is for. `grid_step_pp × 100` must be a whole number of basis points, checked when the config is loaded (9.7). "Unreachable" is recorded only as `"mde": null, "reachable": false` (6.7, 10.4).

### Changes in v2.8.16

- What a call's retry timing includes: `CallRecord.ms_incl_retries` is the wall time from the start of the first attempt's timed region to the end of the call, so it covers failed attempts (each including any connect it made), backoff and the reconnects before retries; only the connect before the first attempt is excluded, as in `ms`. A failed attempt's `ms` is its whole wall time, including a connect that failed or timed out (5.2, 5.6, 10.4).

### Changes in v2.8.15

- `bench cache stats` and `bench cache verify` print a Markdown summary on stdout, like the verify commands (9.3).

### Changes in v2.8.14

- The protocols return only vectors, scores and captions, so the caching decorators get the metadata they store through a reader passed at construction, `read_call() -> CallMeta | None`, where `CallMeta` holds the last API call's raw `usage` and `model_id_returned`; each connector provides one for its most recent call (10.3). `batch.batch_size` is always the number of items actually sent, so a whole-request rerank entry (section 2 item 8) has `batch_size` equal to its document count, and its `usage` is the whole call's usage (5.9).

### Changes in v2.8.13

- The config part of `run_config_{ts}.json` is the typed config's snapshot, in which every secret is already its `${VAR}` name; `_redact_secrets` applies only to the extra, non-config entries. Its key-name rule would otherwise turn non-secret keys such as `max_tokens_field` into `${REDACTED}`. Resume compares that snapshot (5.7, 10.1).

### Changes in v2.8.12

- `${VAR}` secrets are checked for form at load but read from the environment only when a connector first needs them, so commands that call no model (`data fetch`, `data prepare`, `analyze`, `report`, `cache`) and the unit tests run without API keys (9.1). The house `_substitute_env` is therefore not copied, only its placeholder rule (10.1).

### Changes in v2.8.11

- SigLIP2 features come from `SiglipVisionModel(...).pooler_output`: in transformers 5.27.1 `get_image_features` returns the output object, not a tensor (checked in the library source). Processors load by their own class, never `AutoProcessor`; SigLIP2 resamples bilinearly (2), DINOv2 bicubically (3), per the checkpoints' configs.
- Bootstrap and permutation draws keep the house `Comparator` seeding (a fresh `default_rng(seed)` per contrast and metric), so the copied tests stay valid; `derive_rng` covers every other seeded pick.
- `summary.json` carries per-system ECDF values and the `confirmatory` flag, so `report` really reads only `summary.json` and images.
- HTTP: `conn.timeout` is set before every `connect()`; `SSLWantWriteError` counts as healthy in the idle check. Proxy headers are checked only when the proxy is configured, and a proxy cache hit aborts a measured run.
- Replay's `r_billed_live` holds only the replay's own fill-in usage; absent renders and spin frames fall back like invalid ones; `a-large` fields replace inherited ones whole; run diagnostics counting pinned; bare `en` tags, azimuth units and the checksum list pinned.

### Changes in v2.8.10

- Only the pre-registered setting (measured MVR run, `full` gallery, small images) is confirmatory; every other run, smoke runs included, is analysed as exploratory. Power is computed for the analysed run's own query count.
- Open-weight variants get a `_gpu_seconds` usage column, so a cached smoke run still feeds the budget guard and the GPU cost range.
- HTTP: `IncompleteRead` and `BadStatusLine` are not `OSError`s and are now caught, the connection evicted and the call retried; a download stream that ends short is retried; `SSLWantReadError` is caught before `OSError` (all checked on Python's standard library).
- VLM connectors: Gemini responses without `content`, request paths per provider, recursive `extra_params` merge (part of the cache key); open-weight processors use the Pillow backend with a pinned transformers version, and `resample` is hashed as a plain integer (checked on transformers 5.27.1).
- Resolved model revisions live in `resolved_models`, outside the config snapshot; smoke-run matching ignores inactive variants; `is_smoke` drives the phase filter, also on replays; the rerank check uses the prepared data and an optional query budget.
- Schemas for `prepare_meta.json`, `run_config_{ts}.json` and `analysis_{ts}.json`; lone turntable listings stay singletons; stages use the system's eligible set; `exclusions.csv` sorted by reason too; `a-large` column order matches A; replay rejects variability and unmaterialised runs; variability resume skips (query, repeat) pairs; GPU spend handled separately.

### Changes in v2.8.9

- Build and probe logs gain `session`, `started_at` and `finished_at`, so wall time is measured per session, including single-call sessions.
- Any `summary.json` statistic whose count or denominator is 0 is null, so `analyze` works on a fully cached or failed smoke run.
- VLM connector rules per provider without SDKs: thinking parts never reach the caption, per-provider token-limit field and auth header, Gemini key in a header (never the URL), prompt-level blocks checked first.
- Open-weight `preprocess` is a pinned object with `image_size` per variant; proxy layer and epoch get config keys.
- Turntable merging runs on gallery listings only, and never merges two MVR groups; full-hit rerank usage follows the `r_billed` rule; smoke estimates read `per_query_{ts}.csv` and match on the whole `models` and `variants` blocks.
- HTTP connections are per client instance (one client per fetch worker); C vs B search-time row and the sensitivity and product-type scopes pinned.
- Housekeeping: replay recomputes every adaptive-k column, scales kept rerank shares by `n_items_total`, and carries over variant failures; `CohereReranker` changes listed; `a+r-fast` call rows; S3 listing format, extraction markers and manifest re-runs; `small-spin` absent when the spin set is skipped; re-encoded images are always RGB.

### Changes in v2.8.8

- Image tokens get their own price (`image_input` in `prices.yaml`): Embed v4 charged image tokens about four times the text rate, so pricing B's and C's image tokens at the text rate could understate their cost several times over.
- Gemini output tokens include `thoughtsTokenCount`; every provider's output count is total billed output.
- Open-weight preprocessing resizes the padded square in Pillow (224 px for DINOv2, 384 px for SigLIP2) and calls the processor without resize or crop; turning off the crop alone gives DINOv2 256 × 256.
- `fetch_manifest.csv` and saved S3 listings: prepare rebuilds render picks offline and fails instead of silently falling back when originals were never fetched; `small-spin` originals cover the validation-split groups.
- HTTP: per-call socket timeout on pooled connections; 1 s margin before a server's `Keep-Alive: timeout=`.
- Replay keeps recorded rerank scores and only needs the cache for products new to A's top 100; `progress.jsonl` shape for variability runs; `--variant` forbidden on resume and materialise; resume compares the redacted config.
- Listings outside MVR groups that share a turntable sequence form one relevance group; `derive_rng` is big-endian and the canonical pre-sort covers every command.
- `summary.json`: degenerate `statistic` values, retry and exclusion counting rules, all phases in `by_phase`, `is_smoke`; analyze and report run on smoke runs; the appendix shows p-values only for the 8 family tests; `{cfg8}` keys pinned; config range checks; verify commands exit non-zero on failure; `ImageQuery` carries no ground truth.

### Changes in v2.8.7

- Handshakes are never timed: `http.client` connects lazily inside `request()`, so every new connection is opened with an explicit `connect()` before the timer starts.
- Warm-up calls are written to `progress.jsonl` (each line gains `phase`), so a crash, `--resume` or `--materialize` keeps them.
- Documents are capped by bytes as well as characters (`dataset.doc_byte_cap`), so prepare cuts an over-long document instead of `run` refusing it after the index is built.
- Power grid on integer basis points with θ clamped to 1; exact search uses `min(k, ntotal)`; the combined false-positive bound across both families (0.10) is stated.
- GPU seconds mean the synchronised embedding interval everywhere; `n_items_sent` in `calls_{ts}.jsonl`; `r_billed` sums per-slot shares; per-system connection and retry aggregation defined.
- Pro and Fast rerank failures are independent; SQLite `busy_timeout`; `.part` downloads resume with HTTP `Range`; one predicate for validation-split groups; fallback rows in `catalog_images.csv` defined; top product types ranked over measured queries.
- Verify commands need no prices and accept null billing unit, image batch size and output dimension; `--query-set` and `--gallery` default from config; `paths.verify_dir`; the VLM's temperature and token limit are defaults that section 2 item 9 may change.

### Changes in v2.8.6

- Stale-connection check: a readable idle socket gets one non-blocking read through the TLS layer, so post-handshake TLS records (session tickets, key updates) no longer cause healthy connections to be replaced (tested locally against OpenSSL 3.5); the smoke run checks fresh-connection counts.
- Rerank truncates silently at `max_tokens_per_doc` (Cohere API reference): `prepare` records the longest `doc_text` in bytes, and `run` and `verify rerank-pointwise` refuse documents that could be truncated.
- Holm ranks are 1-based; the power check uses `c_m = -1` where no rejection region exists.
- Canonical input order before every seeded pick in fetch and prepare; candidate listings equal gallery listings, so fetch and prepare walk the same spin groups.
- `bench verify cross-modal`; a complete index makes `index build` a no-op; `http.index_rate_limit_rps` replaces `http.rate_limit_rps`; `--resume` inherits cost approval; `output_dimension` must be set before index build and run; the run config records every index directory, and replay loads indexes from there.
- `batch_size` is the number of items sent; an all-refused smoke run is not estimate-eligible; a smoke run stopped by `empty_output` exits non-zero; the rerank billing unit is checked against both rerank models.
- `summary.json`: per-system cost CIs, `cost_contrasts`, and every structure that was left as an empty object; actual spend excludes local cache hits; the report copies example images into `report/assets/` and renders empty result lists; caption-text instability; variant columns in a fixed order; a broken code fence in 10.4 fixed.

### Changes in v2.8.5

- Drift fixed: the data test about original-image validity now matches 3.2; "cross-resolution validity" wording removed; cost source of truth stated once (steady-state cost from `per_query_{ts}.csv`, actual spend from `calls_{ts}.jsonl`).
- Cost: steady-state cost per 1,000 queries over completed queries per system; actual spend (failures, warm-up, fill-in) reported separately.
- Warm-up only in measured runs, included in the budget estimate and logged as `phase = warmup`; `calls_{ts}.jsonl` gains `phase`, and replay copies the source calls and appends fill-in calls.
- Canonical pre-shuffle orders; measured runs send every rerank document (no deduplication); fixed VLM message layout; spin set optional (`max_queries: 0`) with a one-sided yaw window.
- Failed fill-in aborts replay without a run directory; query renders and frames get the same validity check; `analyze` rejects variability runs as `--run`.
- `models.rerank.billing_unit`; `summary.json` gains bucket sizes, cost CIs and GPU ranges, test statistics and discordant counts, retry and exclusion details; `index_meta.json` gains wall time; reconstructed usage is float; canonical JSON pinned; `prices.yaml` nulls allowed until used.
- Original-resolution rows only for galleries that use them, no upscaling; greyscale converted before padding; 0-based cut-off indexing.

### Changes in v2.8.4

- The rerank billing unit is actually recorded in `run_config_{ts}.json` and checked by `analyze` (listed in the v2.8.3 changelog but missing from the text).

### Changes in v2.8.3

- One shared `derive_rng(seed, *parts)` helper based on SHA-256 for every seeded pick; Python's `hash()` is banned (it is salted per process).
- `small` galleries use small images by default, so `full` vs `small` isolates distractors; gallery membership is decided on small images only; originals become an explicit resolution sensitivity.
- Holm families fail fast on an untestable member; report wording follows the Holm decision; exploratory contrasts show CIs only in the report; `share_first_faster`.
- Spin oversampling skips reserved groups and stops cleanly when the fetched candidates run out; B's two loops nested explicitly; GPU batch size and float32 normalisation for open-weight variants; pHash parameters; document template contract.
- Smoke runs used for estimates must be clean; `ssl.SSLError` handled as a stale connection; response-drain bound applies to error bodies only, downloads stream to disk; replay fill-in covers both rerank models.
- Schemas: `search_ms` in the latency metric list, `verify` output wrapped, top-level eligible count dropped, `local_embed` rows defined, `product_type` and `lang_tags` rules, rerank billing unit recorded.
- `small`-gallery and spin runs get their own reports; `--gallery` values aligned; smoke runs always MVR; text index hash ignores image settings; Cohere request shape recorded; thumbnails from the first valid small image.

### Changes in v2.8.2

- Spin set capped (`dataset.spin.max_queries`, default 1,000) and fetched for an oversampled seeded selection only; `small` gallery is per query set (`small-mvr`, `small-spin`); fetch may use parallel workers.
- Latency eligibility follows each system's own call chain; latency contrasts use the pairwise intersection.
- B vs C latency row defined as `search_ms`; all-zero guard in `compare_latency()`; variability metric defined.
- Document text: bullets joined with ". ", NFC normalisation before the cap; exact Pillow validity and hard-link predicates; batch size means unique items sent; GPU seconds in cached batch usage.
- Open-weight feature extraction and CUDA timer placement pinned.
- HTTP: section 10.3 aligned with the transparent stale-connection resend of 5.3; `selectors` instead of `select`; `Retry-After` longer than the timeout ends retries; HTTP-date parsing.
- Fail-fast checks: fewer than 40 reserved groups; invalid CLI combinations; `a-large` without a model ID. Failure limit scoped to main systems.
- Schemas: null rules for composite timings and cache hits, `run_mode` and `materialized` in `run_config`, pre-joined report fields in `summary.json`, `verify` output schema; `verify` no longer edits `docs/data-notes.md`.
- Cross-modal sanity check in section 2 item 7; whole-request fill-in under `pointwise_cache: false`.

### Changes in v2.8.1

- Stale keep-alive connections are detected and reopened before the timer starts, so a long VLM call no longer knocks the next Cohere call out of the latency set; error bodies are always drained.
- `Retry-After` is honoured up to the call timeout; the backoff cap applies only to computed backoff.
- MVR queries are drawn only from gallery listings (renders fetched per candidate listing); spin linkage via `spin_id`.
- Document template rendered with explicit clause rules; image preprocessing handles alpha, CMYK and EXIF orientation.
- `bench verify rerank-pointwise` defined end to end (sampling, cache off, `pointwise_cache` config key).
- Index hash ingredients and resolved model revisions pinned; `index_meta.json` schema with raw usage.
- Truncated last line of `progress.jsonl` discarded on resume; failed index batches abort cleanly; provider token-limit mappings and `max_completion_tokens`.
- Schema gaps closed (B and C retry columns, `b_n_images_kept`, `v_a_r_fast_billed_live`, cache-hit cases in `calls_{ts}.jsonl`, `.npz` keys and dtypes, per-system latency counts, `summary.json` sections); `analyze` reads `products.jsonl` and `index_meta.json`; replay fill-in has a budget guard; example selection skips transport errors; FAISS threads set after torch loads; `scipy>=1.13`.

### Changes in v2.8

- HTTP client keeps connections alive (stdlib `http.client`); `urllib` closes every connection, which would add a handshake to each call and penalise the systems with more calls.
- B keeps whole tie groups at the image cut-off, so the product-level top 100 is exact; adaptive k stops at the index size.
- Exact (deterministic) power calculation instead of simulation; Wilcoxon `method = asymptotic` pinned; B vs C latency compares search time only; FAISS thread count pinned and recorded.
- Fetch and prepare split selection into candidate and final steps (no circular dependency); fetch extracts archives and retries with `.part` files; prepare links valid small images into `data/prepared/`; reserved groups drawn after filtering; split disjointness checked.
- Index hash covers the prepared gallery data; smoke runs accept `--gallery`; the rerank pointwise check is a standalone `bench verify` command.
- Reasoning VLMs: temperature and reasoning settings configurable; empty captions are never embedded (`empty_output` error); stricter refusal checks.
- Partial rerank cache hits: `n_items_total` and `n_items_cached`, `r_billed` reconstructed as a full live call; replay covers changed rerank candidates only with `--fill-missing-rerank`.
- `products.jsonl` gains `item_name` and `product_type`; variability runs write a reduced artifact set; top-level schemas for `progress.jsonl` and `summary.json`; the 14 comparison columns inline; composite timing formulas; lowercase variant IDs everywhere; `a-large` inherits from `models.vlm`; `s3_base_url`; from-scratch cost over unique cache keys.

### Changes in v2.7.1

- Cache hits report the stored usage, so smoke-run cost estimates never count cached stages as free.
- `--confirm-cost` and `--allow-high-failure-rate` added to the CLI block; the variability estimate reads its sizes from config.
- Stage timers come only from the inner connector, never from around the cache layer.

### Changes in v2.7

- Cached items keep their batch's usage, so a fully cached index build still has measured token counts.
- Over-fetch loop clamps to the index size and stops there.
- Budget guard: smoke runs need no prior smoke run or `--confirm-cost`; variability runs do; smoke-run matching ignores query set and gallery; GPU variants are priced from `prices.yaml -> gpu`.
- Variant query embeddings run in `write_only` during measured passes and warm-ups.
- Spin runs take their warm-up from `queries_mvr.csv`; an image must be valid at every prepared resolution; the pHash check tries other eligible frames before dropping a group.
- Exceeding the failure limit still materialises all artifacts, then exits non-zero; `analyze` needs an explicit flag to proceed.
- `query_vectors_{ts}.npz` uses NaN rows for missing vectors; `calls_{ts}.jsonl` has `cache_keys` (a list); latency comparison uses a `compare_latency()` wrapper and a share-faster column (renamed `share_first_faster` in v2.8.3); exploratory contrasts for variants are added automatically; `ListObjectsV2` pagination.

### Changes in v2.6

- Spin queries: at most one per relevance group. `small` gallery covers every group in any query file, reserved groups included.
- Query vectors L2-normalised client-side; exact search over-fetches so ties at the cut-off resolve deterministically.
- Latency effects go to a separate `latency_comparison_{ts}.csv` (median of paired differences), so the house comparison file keeps its mean-based invariant. Latency eligibility requires every main call to succeed first time with no refusal.
- Power check uses an explicit multinomial model with an "unreachable" outcome; Monte-Carlo tolerance for the permutation-versus-McNemar test.
- Rerank pointwise check with a repeat-call noise floor and a 1e-3 floor tolerance; `top_n` removed from pointwise keys.
- Data fetched over plain HTTPS from the public bucket; original images only for products in galleries that use them.
- Budget guard needs prices before spending; cost probe logged separately; run estimates from a named or latest matching smoke run.
- `a+r-fast` runs inside the caption pipeline; warm-up includes active variants; variant columns use a `v_<variant>_` prefix.
- Accuracy lives only in `metrics_{ts}.csv`, computed by `analyze` (one row per system and query, misses included); the runner never reads ground truth.
- Errors and refusals are never cached; replay uses the source run's recorded captions, vectors and rerank scores.
- Exact JSONL schemas; fixed `index_map.csv` header; index directory names safe for model IDs with slashes and tied to a config hash; variability run artifacts; deterministic example selection.

### Changes in v2.5

- Prepared-data contract on disk (3.7); query JPEGs materialised once in prepare.
- Deterministic English-tag rule, local character cap with API truncation disabled, catalog image validity rule, spin yaw rule (3.2, 3.4).
- Live run writes `progress.jsonl` and materialises CSVs only at the end; `--resume`, `--materialize`, `--smoke`, `--variability` and `--variant` flags (5.7, 9.3).
- `pipeline_order` and `search_order` columns; list-valued retry details only in `calls_{ts}.jsonl`; error codes (5.2, 5.6).
- Replay carries over original failures and refusals; concrete VLM refusal rule per provider (5.6, 5.9).
- Artifact ownership per command (9.3); `analysis_{ts}.json` holds analysis diagnostics; example `config.yaml` and `prices.yaml` (9.7).

### Changes in v2.4

- Rerank caching is pointwise everywhere: one entry per (query, document text) pair, as in the house cache, with a pointwise-independence check in section 2 item 8 and a request-level fallback if the check fails.
- File names unified: `config.yaml` and `prices.yaml` at the top level; the run manifest is `run_config_{ts}.json`.

### Changes in v2.3

- New section 10: what to reuse from `TensorOpt/search-rag-evaluation` (commit `af05a46`), what to extend, and what not to reuse.
- Stack and layout aligned with that repo: hatch, stdlib HTTP connectors, PyYAML, frozen dataclasses, argparse, CSV and JSONL artifacts (no SDKs, polars, pyarrow, typer, pydantic or statsmodels).
- Hit@1 and Hit@5 are tested with the house sign-flip permutation test, which for 0/1 outcomes is the exact McNemar test up to Monte-Carlo error; the power check uses the exact binomial form.
- Cache key material includes the endpoint (base URL), as in the house cache.
- Ranked lists use the house tie-break (score descending, then product ID ascending).

### Changes in v2.2

- Attempts are counted per API call (`a_vlm_attempts`, `a_embed_attempts`, `r_attempts`, `q_attempts`); a clean call has 1.
- Index builds keep one append-only build log per index across restarts; indexing cost is reported as paid cost and as from-scratch cost (5.5).
- `PIN_BEFORE_RUN` blocks only `bench run`, not `bench index build`, because neither index uses the VLM.

### Changes in v2.1

- Local SQLite cache for every model call (section 5.9), with cache modes that keep the measured live pass free of cache reads, a `replay` command, cache CLI commands and tests.

### Changes from v1.2

- Three systems instead of two: caption-then-search (A), visual search (B) and cross-modal search (C), plus reranking as a variant of A (A+R).
- All three systems use **one embedding model, Cohere Embed 5 Pro,** for text and images. Visual search no longer runs a self-hosted image model; DINOv2 becomes an optional open-weight reference variant.
- System A's text embedding model is fixed (Embed 5 Pro); only the VLM is left to pin before the run.
- Costs are now token-based for every main system; the GPU cost range applies only to the DINOv2 variant.
- B and C share one query-image embedding call per query.
- Two primary comparisons (A vs B, A vs C) with a Holm correction; the secondary family grows accordingly.

---

## 1. Purpose

A customer takes a photo of a product or part and wants the matching catalog entry. Teams building on LLM platforms often plan to solve this as follows:

1. Send the photo to a vision-language model (VLM) and ask for a description.
2. Embed that description as text.
3. Run a text search over the catalog descriptions.

This benchmark compares that pipeline with two alternatives that need no VLM, all built on the same multimodal embedding model:

| | System | Query | Searches |
|---|---|---|---|
| A | Caption-then-search | VLM caption, embedded as text | Text index (one vector per product) |
| A+R | Caption-then-search with reranking | As A, then a text reranker over A's top 100 | Text index |
| B | Visual search | Photo, embedded as an image | Image index (one vector per catalog image) |
| C | Cross-modal search | Photo, embedded as an image | **The same text index as A** |

The comparison of A with C isolates the captioning step: same model, same catalog index, and the only difference is whether a VLM first turns the photo into text. The comparison of A with B shows what a separate image index adds.

The audience has no background in ML or statistics, and can build systems by integrating an LLM or by using a search engine's inference endpoints. The deliverable has to make one point clear: **you only know which approach is better because it was measured.** The benchmark measures retrieval accuracy, latency, tokens and cost per query for every system, with confidence intervals and paired significance tests, so that a skeptical engineer cannot dismiss the result.

The benchmark does not try to find the best possible system. It compares a typical implementation of each approach under identical conditions.

### Non-goals

- No fine-tuning of any model.
- No hybrid fusion (for example BM25 plus vectors, or B plus C). Reranking appears only as variant A+R.
- No approximate nearest-neighbour (ANN) tuning. Search is exact, so the comparison is not affected by ANN approximation.
- No Elasticsearch or other production search engine in the measurement. The report explains how each system maps onto a stack that uses the search engine only as storage (section 7.1), but the benchmark itself uses exact in-memory search; a concrete search-engine implementation is out of scope.
- No claims about machine-part catalogs specifically (see Limitations).

---

## 2. Verify first (before writing pipeline code)

Several facts below come from papers, vendor pages and third-party listings, and must be confirmed against the actual files and APIs. Record the findings in `docs/data-notes.md` and stop to report back if any of them fail.

**Data**

1. **License.** The AWS Open Data registry lists ABO as CC BY-NC 4.0; the dataset index page mentions CC BY 4.0. Read `LICENSE*` and `README.md` in the bucket and record which applies. Treat the data as non-commercial until confirmed otherwise.
2. **`abo-mvr.csv.xz`** (the splits for the CVPR 2022 multi-view retrieval benchmark). Confirm its columns: instances per split, catalog image targets, rendered query views, and whether the union-find **group IDs** used for relevance are included. Check whether any `group_id` appears in more than one split, and record the count (the pool in 3.3 is built per group, so this does not break anything, but it should be known).
3. **Rendered query images.** The MVR queries are background renders ("BG renders") of the 3D models, expected to be part of `abo-benchmark-material.tar` (about 271 GB). Confirm that the renders are **also exposed as individual objects** in the public bucket (listable under a prefix, fetchable over HTTPS, 3.1), so that only the files for the query pool are downloaded. If they exist only inside the archive, stop and report. (They do; the owner chose `Range` reads into the archive, 3.1.)
4. **Listings metadata.** Confirm the fields in `abo-listings.tar` (expected: `item_id`, `item_name`, `brand`, `bullet_point`, `product_type`, `color`, `model_name`, `model_number`, `material`, `main_image_id`, `other_image_id`, `spin_id`, the link to a 360° spin), which fields carry language tags and which do not, and how often a field has several English tags (for the language rule in 3.2), and whether any field uses a bare `en` tag without a region (3.2 ranks it after every `en_*` tag).
5. **Images.** Confirm that `abo-images-small.tar` (about 3 GB, long side at most 256 px) covers all catalog images, and how `images/metadata` maps `image_id` to path. Record the resolution distribution, and the size of `abo-images-original` for the products in the query groups. For the spin set, find the standalone object key of the spin metadata (so the roughly 45 GB `abo-spins.tar` is never needed), check how `spin_id` maps listings to spin sequences, and whether the metadata gives a per-frame azimuth (3.4), in which unit, and whether frame 0 is at 0°. Check that `small` images are baseline RGB or greyscale JPEGs (record any CMYK, palette or alpha images; 3.6 handles them). Confirm that original images and spin frames are individual objects in the bucket, not only inside archives.
6. **Usable query groups.** The paper reports that only about 1,334 relevance groups have 3D models, and the test split holds 836 *instances*, so the test split may contain only a few hundred *groups*. Count groups with renders per split (train, validation, test), and how many keep at least one listing after the English filter in 3.2. Confirm that background renders exist for train and validation instances too. Also count gallery listings with a `spin_id`, and how many of them are outside any MVR group (they form groups of their own for the spin set, 3.4, 3.5). Count gallery listings outside MVR groups that share a `spin_id` with another listing (3.5), and any `spin_id` shared by listings of two different MVR groups (stop and report if there are more than a handful), and, for the record only, listings that share a `main_image_id`.

**Models and APIs**

7. **Cohere Embed 5 Pro.** Confirm the exact API model ID (expected `embed-v5.0-pro`), supported output dimensions and the default, the maximum batch size for texts and for images, how image inputs are billed (Embed v4 used about pixels ÷ 784 × 4 tokens per image; check whether Embed 5 differs) and at what price per image token (third-party price lists show Embed v4 image tokens at $0.47 per million against $0.12 for text; set `prices.yaml -> image_input`), whether a 1-channel greyscale JPEG is accepted (prepare passes baseline greyscale small images through unchanged, 3.6), whether the model has an announced deprecation date, whether `input_type` (`search_query`, `search_document`) applies to image inputs, the exact request JSON shape for image inputs (for example a top-level `images` list or an `inputs` list of content parts; record a working example request in `docs/data-notes.md`), and the account's rate limits. **Cross-modal sanity check** before building any index, run with `bench verify cross-modal` (9.3; cache off; neither prices nor `--confirm-cost` needed, 9.6; it writes `verify/cross_modal_{ts}.json`, 10.4, and prints a Markdown summary): for 5 measured MVR query images (seeded) embedded as image queries, the cosine similarity to their own product's `doc_text` (embedded as a document) must exceed the similarity to each of 20 other products' `doc_text` (seeded, from the `full` gallery, outside the query's group) in at least 4 of 5 cases; otherwise the image and text sides are not aligned as assumed, and system C (and the `input_type` choice) needs another look before going further.
8. **Cohere Rerank 5.** Confirm the exact API model IDs for Pro and Fast (Pro expected `rerank-v5.0-pro`), the maximum documents per request, the default and maximum of `max_tokens_per_doc` (longer documents are truncated silently; 3.2 guards against it), whether Pro and Fast are billed in the same unit, whether `max_tokens_per_doc` counts the document alone or the query and document together (in the latter case set `models.rerank.query_budget_tokens` to the longest query it will see, captions included, plus special tokens, and record it), and how usage is reported and billed (tokens or search units).
   **Pointwise check:** the rerank cache (5.9) stores one score per (query, document) pair, which is valid only if a document's score does not depend on the other documents in the request. Hosted models running in reduced precision can return slightly different scores for the same pair in different batches even when strictly pointwise, so the check separates that noise from real dependence. Run it with `bench verify rerank-pointwise` (9.3), which needs no VLM and no index: it takes 20 products (seeded) from the measured MVR queries, uses each one's `item_name` as the query, and pairs it with 100 documents (seeded): that product's own `doc_text` and 99 `doc_text`s drawn from all other rows of `products.jsonl` (the `full` gallery). It checks every rerank model in use: `rerank-v5.0-pro` always, and the Fast model too when `a+r-fast` will be run (`--model` repeatable). The local cache is **off** for this command (a cache hit on the repeat would fake a zero noise floor); neither prices nor `--confirm-cost` are needed (9.6) (about 20 × 310 document scorings). Steps per query:
   - (a) **repeat:** send the identical 100-document request twice; the largest absolute score difference is the noise floor;
   - (b) **permutation:** send the same 100 documents in a shuffled order;
   - (c) **subset:** send 10 of the 100 documents alone (drawn with the seed, in their original relative order).

   The reranker counts as pointwise if every score in (b) and (c) matches the original 100-document request within `max(pointwise_tolerance, 3 × noise floor)`, with `pointwise_tolerance` = 1e-3 (9.7). Record the three maxima. The command writes `verify/rerank_pointwise_{ts}.json` (10.4) and prints a Markdown summary to paste into `docs/data-notes.md`; it never edits that file. If the check fails, set `models.rerank.pointwise_cache: false` (9.7): the rerank key becomes the whole request (query plus the ordered list of document texts), and the partial-hit splitting is bypassed for rerank (10.3).
9. **VLM for system A.** Confirm that the chosen model accepts base64 JPEG input and reports input and output tokens, whether it reports image tokens separately, and which response fields signal a refusal or a safety stop (5.6). Check whether it reasons internally by default (hidden reasoning tokens count against `max_tokens` and can leave the visible caption empty) and whether it accepts `temperature = 0`; set `models.vlm.temperature` (or `null` to omit it) and `models.vlm.extra_params` (provider-specific, for example a minimal reasoning effort or a disabled thinking budget) so that 20 test captions come back non-empty within `max_tokens`. Record whether reasoning tokens are billed inside the output token count, and which request field carries the token limit (newer OpenAI reasoning models reject `max_tokens` and require `max_completion_tokens`; set `models.vlm.max_tokens_field`).
10. **Model proxy (optional).** If the TensorOpt model proxy is used, confirm it forwards multimodal message bodies (VLM image content parts), Cohere image embedding requests and rerank requests unchanged, and returns provider usage. If it does not, call the provider APIs directly through the house connectors (10.3).

**For the report only (does not block implementation)**

11. **Search-engine deployment path.** Answered by the owner (v2.8.54): customers run Elasticsearch 9.5.x or 8.19.x behind Liferay, used only as storage; built-in features such as inference endpoints are not relied on, and a concrete search-engine implementation is out of scope. Elastic's own documentation was also checked (`docs/data-notes.md`).

---

## 3. Data

**Seeded randomness, everywhere.** Every seeded pick in this document (renders, spin frames, reserved groups, query order, pipeline order, example selection, verify samples) uses one helper, `derive_rng(seed: int, *parts: str) -> numpy.random.Generator`: it hashes the UTF-8 string `f"{seed}:" + ":".join(parts)` with SHA-256, takes the first 16 bytes as a big-endian unsigned integer (`int.from_bytes(digest[:16], "big")`), and passes it to `numpy.random.SeedSequence`. Python's built-in `hash()` must never be used for this: it is salted per process (`PYTHONHASHSEED`), so fetch, prepare, run and resume would each make different picks. Each use passes a fixed purpose label as the first part (for example `derive_rng(seed, "render", product_id)`). The one exception is bootstrap and permutation draws, which keep the house `Comparator` seeding (10.2): a fresh `np.random.default_rng(stats seed)` per (contrast, metric), so every contrast uses the same resample indices, independent of iteration order and of `PYTHONHASHSEED`. `compare_latency()` and the p95 helper do the same, and the copied house test values stay valid.

**Purpose labels** (the one list; v2.8.61): `render` and `spin_*` (fetch selection, 3.1, 3.4), `mvr_listing_order` and `reserved_groups` (3.3), `pipeline_order`, `search_order` and `rerank_order` (5.1), `query_order` (5.3), `index_probe_sample` (5.5), `variability_sample` (5.8), `example_order` (7.1), `customer_group_order`, `customer_photo` and `customer_second_reader` (3.8), `http_backoff` (retry jitter, 5.6), `cache_verify_sample` (`bench cache verify`, 5.9), and `verify_cross_modal_*` and `verify_rerank_*` (section 2 items 7 and 8).

**Canonical JSON, everywhere it is hashed** (cache keys 5.9, index hash 4.8, config hashes 5.7): `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)`, encoded as UTF-8 before hashing. One helper, `canonical_json()`, is the only implementation.

**Canonical input order before every seeded pick.** Before any `derive_rng` draw or shuffle, in every command (fetch, prepare, the verify samples, the index cost probe, variability sampling, example selection in `analyze`), the candidates are sorted ascending by a fixed key: groups by `group_id`, listings and products by `product_id`, queries by `query_id`, index items by `entry_id`, renders by `(env_map, view_id)`, frames by `frame_index`, images by `image_id`. Archive member order, S3 listing order, directory listing order and file row order therefore never reach a seeded pick.

### 3.1 Source

Amazon Berkeley Objects (ABO): about 147,702 product listings with multilingual metadata, about 398,212 catalog images, 360° turntable sequences for about 8,222 products, and 3D models for about 7,953 products. Download: `https://amazon-berkeley-objects.s3.amazonaws.com/index.html`.

| File | Use |
|---|---|
| `abo-listings.tar` | Catalog text for the text index, product IDs |
| `abo-images-small.tar` | Catalog images for the image index |
| `abo-mvr.csv.xz` | Query definitions, relevance groups |
| Rendered query views (`Range` reads from `archives/abo-benchmark-material.tar`) | Primary query set |
| `abo-spins.tar` (selective) | Secondary query set (optional, 3.4) |

**Fetching.** `bench data fetch` uses plain HTTPS against the public bucket at `dataset.s3_base_url` (default `https://amazon-berkeley-objects.s3.amazonaws.com`, anonymous): `GET` for objects, and S3's `ListObjectsV2` REST call (`?list-type=2&prefix=...`, XML parsed with the standard library) to enumerate keys. `ListObjectsV2` returns at most 1,000 keys per response, so the listing loops on `IsTruncated` and `NextContinuationToken` until the prefix is exhausted. No AWS CLI and no SDK. Downloads use the same persistent-connection HTTP client as the model calls (10.3) with the retry policy of 5.6 (5xx, timeouts, connection resets), stream each response in chunks straight to `<name>.part` (never buffering a whole file in memory), and rename only after the byte count matches the object's `Size` in the `ListObjectsV2` listing (archives too: each is listed with its own key as the prefix). Files that already have the right size are skipped, so fetch can be re-run. A `read(n)` loop gets an empty chunk at an early end of stream without any exception (checked), so when a stream ends short of the listed size, fetch closes and evicts the connection and retries, which resumes the `.part` file with `Range`. An existing `.part` file resumes with `Range: bytes=<part size>-`: a `206` response is appended; a `200` (range ignored) overwrites the file from the start; a `416`, or a `.part` larger than the listed size, restarts it from zero. Each socket read during fetch has a fixed 60 s timeout. Because fetch measures nothing, it may run `http.fetch_workers` downloads in parallel (default 512, see "Worker count" below), each worker with its own persistent connection; model calls in `index build` and `run` stay sequential.

Selection is split in two so that nothing needs a file before it is downloaded:

1. **Archives and metadata** (`abo-listings.tar`, `abo-images-small.tar`, `abo-mvr.csv.xz`, `images/metadata/images.csv.gz`, spin metadata) are downloaded whole, every bucket key at its relative path under `data/raw/` and archives as `data/raw/archives/<name>.tar`, and archives are **extracted by fetch** into `data/raw/`. After an archive is fully extracted, fetch writes `<archive>.extracted` next to it, holding the archive's size; a missing marker (an interrupted extraction) makes the next fetch extract again.
2. **Individual objects** are chosen by `select_candidates_for_fetch()` in `datasets/abo.py`, which uses only the metadata, the extracted listings and the extracted small images. A candidate listing passes the English rule and has at least one valid `small` image; a candidate group has at least one candidate listing; a candidate spin group is a group with at least one candidate listing that has a `spin_id`. Candidate listings are exactly the gallery listings of 3.2 (both use only the English rule and small-image validity), so fetch and prepare walk the same spin-group order. Fetch downloads: for every candidate listing with renders, the one render (environment map and view) picked from `seed` and the listing's `product_id` (3.3; about 1.5k to 2k images, so prepare can fall back to another listing of the group); for the spin set (skipped entirely when `dataset.spin.max_queries` is 0), the candidate spin groups in seeded order, **excluding every MVR validation-split group** (a superset of the reserved groups, which prepare draws later), cut at `ceil(fetch_oversample × dataset.spin.max_queries)` groups (3.4), and for every spin product in those groups every frame inside the yaw window (so the pHash fallback has frames to try); and original images **only for galleries configured with `original`** (3.2; by default none): for `small-mvr`, every listing in its candidate groups; for `small-spin`, every listing in the oversampled candidate spin groups and in every candidate validation-split MVR group (its warm-up groups are drawn later, 3.3, from that set); for `full`, every listing, which means all of `abo-images-original` (about 110 GB), so fetch requires `--allow-large-fetch` for that.

**Renders come out of the archive.** The renders exist only as members of `archives/abo-benchmark-material.tar` (about 290 GB, uncompressed POSIX tar, section 2 item 3), so fetch reads them with `Range` requests and never downloads the archive. A render named `<train|test>/<3dmodel_id>/render/<env>/render_<n>.jpg` in `abo-mvr.csv` (the root does not follow the split label); the member name keeps the rest of the path exactly as written, and if one (environment, view) appears under two spellings, the lexicographically smaller path is used is the member `abo-benchmark-material/<3dmodel_id>/render/<env>/render_<n>.jpg`. Members are in no computable order, so fetch first builds a **member index**, `data/raw/s3_listings/abo-benchmark-material.members.jsonl` (one object per regular-file member: `name`, `data_offset`, `size`; sorted by `name`):

- **Worker count.** The walk is bound by round trips, not bandwidth: each worker makes one 512-byte read at a time, so the rate is workers × round trips per second of one connection until the network or the bucket stops scaling. `http.fetch_workers` defaults to 512, the highest count that still scaled linearly without a failed read when measured on 2026-12-14 (`docs/data-notes.md`); 1024 was slower and lost connections. `bench data fetch-probe [--levels N...] [--duration S]` repeats the measurement: for each count (default 64, 128, 256, 512, 1024) it runs that many threads, each with its own persistent connection and **no retries** (a retry would hide the failure being counted), reading 512-byte blocks of the render archive for `S` seconds (default 15; every thread first makes one uncounted read at offset 0, which opens its connection; its counted reads then start at the start of walk segment `k` and move 1 MiB per read, so no seeded pick is involved), and logs reads per second and failed reads per level, then the level with the highest rate among those without a failed read. The rate counts only the reads that finished successfully inside the `S`-second window; a read that fails counts as failed even when it fails after the window (a late timeout is evidence against the level). It writes only its log. The worker count is not part of any result: the member index and every downloaded file are the same for any count. Changing it does restart an unfinished walk, because the progress files are named after the count.
- The archive's byte range is cut into `http.fetch_workers` equal segments. Segment 0 starts at offset 0; every other worker reads 1 MiB from its segment start and resynchronises on the first 512-byte-aligned block that is a valid header: `ustar` magic at byte 257, a checksum that matches, and a name that starts with `abo-benchmark-material/` (or the archive's top-level `LICENSE-CC-BY-4.0.txt`). No valid header in that window is an error.
- Each worker then hops header to header with one 512-byte `Range` read each, skipping `ceil(size / 512)` data blocks, and stops at the first header at or past the next segment's start. That offset must equal the next worker's resynchronisation point; a mismatch (a false header found inside file data) is an error, never a silent merge. Only typeflags `0` (file) and `5` (directory) are expected; any other, including pax and GNU long-name records, is an error. The end-of-archive marker (two zero blocks) ends the last segment.
- Each worker appends its members to its own progress file under `data/raw/s3_listings/`, so an interrupted walk resumes where each segment stopped; the index is written once every segment is complete and checked against the next. The walk measures nothing and runs once (about 5.6 million headers, roughly 4 hours and 3 GB of request traffic at 16 workers, `docs/data-notes.md` item 3).

Each selected render is then fetched with one `Range` read of `[data_offset, data_offset + size)` into `data/raw/renders/<3dmodel_id>/<env>/render_<n>.jpg`, accepted only when the byte count equals `size` (the same retry and resume rules as other downloads). Its `fetch_manifest.csv` row has `kind = render`, `key` = the member name and `listed_size` = the member's size; a render that `abo-mvr.csv` names but the index lacks gets `status = absent`.

`bench data prepare` first deletes `data/prepared/prepare_meta.json` and writes it again only as its last step, so a prepare that fails part-way leaves no `prepare_meta.json`, and every later command refuses to start without it; commands that load query images check each file's SHA-512 against the query CSV. Prepare then runs `select_final_for_prepare()`: image validity on small files and the original-to-small fallback (3.2), validity of query renders and spin frames (3.3, 3.4), the reserved-group draw (3.3), the spin pHash fallback (3.4), and the final galleries. Prepare never downloads; it fails if a needed object is missing.

**Fetch records what it saw.** Fetch saves every `ListObjectsV2` result it used under `data/raw/s3_listings/` (one JSON Lines file per prefix, named after the prefix with `/` replaced by `__`, one object per key: `key`, `size`, `etag`, `last_modified`, sorted by `key`) and writes `data/raw/fetch_manifest.csv`, one row per individual object it selected: `kind` (`render`, `spin_frame`, `original`), `key`, `product_id`, `image_id`, `env_map`, `view_id`, `frame_index`, `listed_size`, `status` (`ok`, or `absent` when the bucket listing had no such object). A listing's candidate renders come from `abo-mvr.csv.xz`, which names them (section 2 item 2); prepare reads only these saved files, so it rebuilds the same candidate list and the same seeded pick without contacting S3. Prepare fails if an object it needs has no manifest row (it was never selected, for example after a gallery was switched to `original` without re-running fetch); it falls back to the small file (3.2) only when the row says `absent` or the downloaded file fails the validity check. Re-running fetch after a config change merges new rows into `fetch_manifest.csv` (one row per `key`, sorted by `key`).

### 3.2 Catalog (gallery)

All systems search the **same set of products**.

- **Product identity:** a listing's `product_id` is `<item_id>@<domain_name>` (for example `B084LLQH9N@amazon.ca`); `item_id` alone is not unique, since one `item_id` can be listed in several marketplaces (section 2 item 4). A listing has renders for a group when its `3dmodel_id` field names a 3D model whose render rows in `abo-mvr.csv` carry that group's `group_id` and the listing's own images are in that group (3.5); a listing with renders but no MVR group, or one that joined the group only through a shared `spin_id`, never yields an MVR query (the latter is still relevant and in the group's small gallery).
- **Inclusion:** every listing that has at least one valid catalog image (validity rule below) and an English `item_name` (language rule below), and whose images do not span two MVR groups (3.5). Listings that fail any test are excluded for all systems, so the galleries stay identical.
- **Language rule.** For each text field that carries language tags, pick one tag per field: `en_US` if present, else the alphabetically first tag starting with `en_` (so `en_GB` before `en_IN`), else a bare `en`. A field with no English tag is left out of the document. For a field with several values under the winning tag (`bullet_point`, and any other multi-valued field), take all values under that tag in source order, clean each as below, and drop empty values and exact duplicates of the cleaned values. Fields without language tags are used as they are; `product_type` and `model_number` are lists of `{"value": ...}` without tags, whose values are used in source order. `products.jsonl` records the winning tag per field (3.7).
- **Two gallery sizes,** selected by config:
  - `full` (primary): all listings that pass the inclusion rule. This is the realistic case: many distractors.
  - `small`, **one per query set**: `small-mvr` holds the listings of every group in `queries_mvr.csv` (measured, warm-up and smoke); `small-spin` holds the listings of every group in `queries_spin.csv` plus the MVR warm-up groups (warm-up results are discarded, but the queries must run). Nearly no distractors; shows how much of each system's error comes from the distractors. Every query has its relevant products in `full` and in its own query set's `small` gallery. On the command line `--gallery small` resolves to `small-<query_set>`.
- **Text index (used by A, A+R and C):** one document per product, built from English fields in this order, skipping missing fields:
  ```
  {item_name}. Brand: {brand}. Type: {product_type}. Color: {color}. Material: {material}. Model: {model}. {bullets joined with ". "}
  ```
  **Variable contract:** Python prepares every value and passes exactly these variables to the template: `item_name` (string), `brand`, `product_type`, `color`, `material`, `model` (each a cleaned string or `None`; `model` is `model_name` and `model_number` joined by a space, or whichever exists), and `bullets` (a list of cleaned strings, possibly empty). The template only decides clause order and omits clauses whose value is `None` or empty; all cleaning below happens in Python.
  **Rendering rules** (the template lives in `config/doc_template.txt`, versioned, rendered with jinja2 and `StrictUndefined`): every field value is NFC-normalised (`unicodedata.normalize("NFC", ...)`), whitespace-normalised and stripped of trailing periods first; each bullet of `bullet_point` is treated the same way, and the bullets are joined with ". " like clauses (so separate bullets never run together); a clause is omitted entirely when its field is empty (no dangling "Brand:"); the "Model:" clause holds whichever of `model_name` and `model_number` exist, joined by a space, and is omitted when both are empty; clauses are joined with ". " and the document ends with a single period; multi-valued fields (`color`, `material`, `product_type` when several) are joined with ", ". Finally normalise whitespace (runs collapsed to one space, ends trimmed).
  **Length cap without a tokenizer:** cut each (already NFC-normalised) document locally to `doc_char_cap` Unicode code points (default 2,000); if its UTF-8 encoding is still longer than `doc_byte_cap` bytes (default 4,096), cut it further at the last code-point boundary within that many bytes; then trim trailing whitespace. `doc_capped` is true when either cut applied. Product documents are rarely longer, and 2,000 characters should stay well below the embedding and rerank limits (confirmed in section 2 items 7 and 8). The embedding API is called with `truncate: NONE`, so an input that is still too long fails loudly. Rerank has no such switch: Cohere's API reference says documents longer than `max_tokens_per_doc` (default 4,096) are truncated automatically, without an error. The rerank guard is therefore local: the byte cap above, plus a check in `bench run` and `bench verify rerank-pointwise`, which refuse to start when `prepare_meta.json -> max_doc_text_bytes` plus `models.rerank.query_budget_tokens` exceeds `models.rerank.max_tokens_per_doc`, or when the caps recorded in `prepare_meta.json` differ from `dataset.doc_char_cap` and `dataset.doc_byte_cap` (prepared data older than the config). The bound assumes at most one token per UTF-8 byte, which holds for byte-level BPE tokenizers. Because prepare enforces the cap itself, an unusual document (multi-byte symbols, stray CJK text) is cut there and never discovered after the index is built. Prepare records the largest byte length as `max_doc_text_bytes` in `prepare_meta.json`. The capped string is stored as `doc_text` in `products.jsonl`, and exactly this string is sent and hashed into the cache key (5.9). Record how many documents were capped.
  Embed with Embed 5 Pro, `input_type = search_document`.
- **Image index (used by B):** every valid catalog image of the product is embedded with Embed 5 Pro (document input type, if section 2 item 7 confirms it applies to images); a product's score for a query is the **maximum** cosine similarity over its images.
- **Catalog image validity.** An image is valid if its file exists, Pillow opens it and `img.load()` decodes it fully (not `img.verify()`, which does not decode the pixel data), and its shorter side is at least `min_image_side` px (default 32). **Validity and gallery membership are decided on `small` images only,** so which products enter `full` never depends on which originals happened to be fetched. When a gallery is prepared at `original` resolution and an image's original is absent from the bucket (`fetch_manifest.csv`, 3.1) or invalid, that gallery uses the image's `small` file instead and records the substitution in `prepare_meta.json`; the image's `resolution = original` row in `catalog_images.csv` then points to the small file (`catalog_small/<image_id>.jpg`) with that file's width, height, bytes and SHA-512, so an index filtered on `resolution = original` never loses the image; the gallery's product set stays the same at both resolutions. An invalid image (main or other) is dropped on its own, and its product stays if at least one valid image remains. A product with no valid image is dropped from both galleries and from the text index. Every drop is recorded in `exclusions.csv` with its reason. A group left with no gallery listing is dropped from the query pool (3.3).
- **Catalog image resolution,** `small` or `original`, set per gallery by `defaults.catalog_images` (9.7):
  - `small` (**default for every gallery**): `abo-images-small`, long side at most 256 px. With the same resolution everywhere, `full` vs `small` isolates the effect of distractors.
  - `original`: originals resized to a long side of 512 px at preparation time. An explicit **resolution sensitivity** run (for example `small-mvr` at `original`, compared with `small-mvr` at `small`), and recommended for `b-siglip2`, which expects 384 px input. Larger images cost more image tokens; the budget guard estimates it (9.6). Both `small-mvr` and `small-spin` read `defaults.catalog_images.small`.
- **Representation asymmetry (state it in the methodology):** B uses one vector per catalog image and takes the maximum; A, A+R and C use one text vector per product. This is deliberate: each system uses its catalog the way a typical implementation would. The benchmark compares systems, not embedding models under identical indexing.

### 3.3 Primary query set: MVR rendered views

- Queries are MVR background renders: 3D models rendered with cluttered indoor backgrounds and viewpoints not usually present in catalog photos. They stand in for a customer's phone photo.
- **Pool all splits.** No system in this benchmark is trained or tuned on ABO, so the MVR train/validation/test split has no role here. The query pool is every MVR group with renders across all three splits, except the reserved groups below. This is necessary for statistical power: the test split alone may hold only a few hundred groups (section 2, item 6).
- **Validation-split group:** any `group_id` with at least one row in the validation split of `abo-mvr.csv` (rows labelled `val-query` or `val-target`, section 2 item 2), even if it also has rows in other splits. Reserved-group sampling (below) and the spin skip (3.1, 3.4) use this one predicate.
- **Reserved groups:** 40 groups drawn with `derive_rng(seed, "reserved_groups")` (a permutation of the candidates sorted by `group_id`; the first 20 for warm-up, the next 20 for smoke) from the validation-split groups that remain usable after every filter (3.2), so warm-up and smoke always get 20 valid queries each: 20 for the latency warm-up, 20 for the smoke run. They never appear in the measured run. If fewer than 40 usable validation groups exist, prepare stops and reports.
- **One query per relevance group, from a gallery listing.** For each pooled group, order the group's listings that have renders and pass every gallery filter (3.2) by `derive_rng(seed, "mvr_listing_order", group_id)` (a permutation of their `product_id`s sorted ascending), and take the first; its render (environment map and view) is the one seeded from `seed` and its `product_id`, so fetch and prepare make the same pick (3.1). The query's `product_id` is therefore always in `products.jsonl`. The render file must pass the same validity check as catalog images (`img.load()` and `min_image_side`, 3.2); a corrupt, too small or absent render (`status = absent` in `fetch_manifest.csv`, 3.1) is recorded in `exclusions.csv` (`entity = render`, `id = <product_id>`, reason `invalid` or `absent`) and the next listing in the seeded order is tried. A group with no such listing is dropped. This keeps queries independent, so the paired tests in section 6 apply without clustering corrections.
- Drop groups with no listing that passes the inclusion rule (3.2), and record how many were dropped.
- `query_id` is `mvr-<16 hex>`: the first 16 hex characters of the SHA-256 of `canonical_json(["mvr", group_id])`, stable across re-runs and opaque, so a pipeline that sees only the `ImageQuery` learns nothing about the group or product (4.7).
- **Minimum size:** if fewer than 300 measured groups remain (usable groups minus the 40 reserved), stop and report before running. Below that, a Hit@1 difference of a few percentage points is unlikely to be detected (see 6.7).

### 3.4 Secondary query set: turntable frames (optional)

Real studio photos taken from angles where the catalog has no image. **At most one query per relevance group,** as in 3.3, so queries stay independent, and **at most `dataset.spin.max_queries` queries** (default 1,000): listings outside any MVR group form groups of their own (3.5), so without a cap the spin set could reach thousands of queries. Among the gallery products with a `spin_id`, group them by `group_id`, order the groups by one permutation from `derive_rng(seed, "spin_group_order")` over all candidate spin groups sorted by `group_id` (validation-split groups included in the draw), and walk that order, skipping every MVR validation-split group (the same superset of the reserved groups that fetch skips), until `max_queries` groups have yielded a query. Fetch downloaded frames only for the first `ceil(fetch_oversample × max_queries)` groups of that order (3.1); if prepare reaches the end of that fetched slice first, it stops there cleanly, records how many spin queries it got, and logs a warning suggesting a larger `fetch_oversample` (it never reads past the fetched slice). In each group, pick one product with `derive_rng(seed, "spin_product_order", group_id)` (a permutation of the eligible `product_id`s sorted ascending) among those eligible: a listing whose `spin_id` is shared by gallery listings of two different MVR groups is never a spin query product (it stays in the gallery; after the `two_mvr_groups` exclusion, section 2 item 6 leaves one such `spin_id`); then pick one frame with `derive_rng(seed, "spin_frame_order", product_id)` (a permutation of the in-window frames sorted by frame index; the same order gives the fallbacks) among that product's frames with `45 <= yaw_deg <= 135` (one side only, measured from frame 0); a frame must also pass the validity check of 3.2, and a corrupt or absent frame (`status = absent` in `fetch_manifest.csv`) is handled like a pHash rejection below, with reason `invalid` or `absent`. Setting `dataset.spin.max_queries: 0` skips the spin set in fetch and prepare (`queries_spin.csv` is then not written, no product lists `small-spin` in `products.jsonl`, and `index build --gallery small-spin` and `run --query-set spin` are rejected). Because reserved warm-up and smoke groups (3.3) are among the skipped groups, `queries_spin.csv` holds only `measured` rows; a spin run takes its 20 warm-up queries from `queries_mvr.csv` (`role = warmup`), so `bench run --query-set spin` requires that file too. Listings link to spins through `spin_id` (section 2 item 4).

**Yaw:** the spin metadata (`spins/metadata/spins.csv.gz`, section 2 item 5) gives `azimuth` as a frame index in 5° steps, with frame 0 at 0° in every sequence, so `yaw_deg = 5 × azimuth` (24-frame sequences use the indices 0, 3, ..., 69, also 5° each). The rotation direction is not documented, so which side of the product the 45° to 135° window shows is not known; the report states it. Record the yaw method in `prepare_meta.json` and the yaw of each selected frame in `queries_spin.csv`. `query_id` is `spin-<16 hex>`, the first 16 hex characters of the SHA-256 of `canonical_json(["spin", group_id])` (opaque, as in 3.3); the chosen product is in the `product_id` column.

**Leakage check:** compute `imagehash.phash(img, hash_size=8, highfreq_factor=4)` of a candidate spin frame and of every catalog image of the same product, each **after** the EXIF transpose and white alpha compositing of 3.6; reject the frame if any Hamming distance is at or below a threshold (default 8). On rejection, try the product's other eligible frames in the seeded order; if all are rejected, try the group's other spin products the same way; drop the group only when no frame passes. Every rejected frame goes to `exclusions.csv` with `entity = spin_frame` and `id = <product_id>:<frame_index>`; a dropped group is recorded as `entity = group`. Do not use the benchmarked embedding model for this check, because that would bias the query set.

Report results for this set separately. It is a sensitivity analysis, not the headline.

### 3.5 Relevance

A retrieved product is **relevant** if it is in the same MVR group as the query's product. A listing's MVR group is the group of its main and other images, looked up among the `image` rows of `abo-mvr.csv` (each catalog image is in exactly one group); a listing whose images span two MVR groups is excluded from the gallery (3.2, reason `two_mvr_groups` in `exclusions.csv`), so every gallery listing has at most one group. Groups merge listings of the same physical product (for example colour or size variants listed separately). Two or more listings outside any MVR group that share a `spin_id` show one physical product photographed in one turntable sequence, so they form one group, `group_id = turntable-<spin_id>`; a listing outside MVR groups that shares a `spin_id` with a listing of an MVR group joins that MVR group. Every other listing outside MVR groups is a singleton group, `group_id = single-<product_id>`, including a listing whose `spin_id` no other gallery listing has. Without this, one turntable sequence could yield two spin queries, and retrieving a sibling listing of the same sequence would count as a miss. `prepare_meta.json` records how many listings were merged each way. Merging runs over gallery listings only (after the English rule and image validity, 3.2), so an excluded listing never changes a group. A turntable group is never a validation-split group; a listing that joins an MVR group takes that group's split status. Two MVR groups are never merged: if one `spin_id` is shared by listings of two different MVR groups, those groups stay as published, and the listings outside MVR groups with that `spin_id` form a `turntable-<spin_id>` group if there are two or more of them (a lone one stays `single-<product_id>`). If `abo-mvr.csv` does not contain group IDs, stop and report (section 2).

### 3.6 Image preprocessing

- **Colour and orientation (all prepared images):** apply `ImageOps.exif_transpose`; composite any alpha channel (RGBA, LA, or palette with transparency) onto white before converting, since a plain `convert("RGB")` turns transparent pixels black; convert CMYK, greyscale (`L`) and every other mode to RGB. Every image prepare re-encodes (queries, `catalog_512`, normalised small images) is RGB; only hard-linked small images can be greyscale. If section 2 item 7 finds that Embed 5 Pro rejects 1-channel JPEGs, remove `"L"` from the hard-link predicate below so every greyscale image is converted.
- **Query images are materialised once,** by `bench data prepare`, as `data/prepared/queries/<query_set>/<query_id>.jpg`: decoded, colour-normalised as above, resized with Lanczos so the long side is `query_long_side` px (default 768, no upscaling), and encoded as baseline JPEG quality 90 without metadata. The run reads these bytes and sends them unchanged; it never re-encodes. **The same bytes go to every system,** and their SHA-512 (recorded in the query file) is the image part of the cache key (5.9). Byte size and pixel size are recorded per query.
- **Catalog images:** prepare hard-links every valid `small` image that satisfies exactly `img.format == "JPEG" and img.mode in ("RGB", "L") and not img.info.get("progressive") and img.getexif().get(274) in (None, 1)` (orientation tag 274) (falling back to a copy across file systems) into `data/prepared/catalog_small/<image_id>.jpg`, unchanged; any other `small` image (CMYK, palette, alpha, rotated) is colour-normalised as above and re-encoded as JPEG quality 90, and counted in `prepare_meta.json`. For `original`, prepare resizes each image once to `original_long_side` (512, no upscaling) with the same settings and writes it to `data/prepared/catalog_512/`; `resolution = original` rows appear in `catalog_images.csv` only for products of galleries configured with `original`, so unfetched originals elsewhere are never counted as fallbacks. All paths in `catalog_images.csv` point into `data/prepared/`, so index build and report never read `data/raw/`. Record the Pillow version in `prepare_meta.json`.
- Main systems send the whole image to the API, with no cropping or padding; the provider handles aspect ratio.
- **Open-weight variants only (4.6):** convert greyscale (`L`) images to RGB, then pad every image (queries and catalog alike) to a square with a white background, then resize the square in Pillow to the model's input size, 224 × 224 for `b-dinov2` and 384 × 384 for `b-siglip2` (`variants.<id>.image_size`), with the processor's own resampling filter, and call the Hugging Face processor with `do_resize=False` (and `do_center_crop=False` when the processor has that attribute), so it only rescales and normalises. Use the processor's Pillow backend: in transformers 5 the default backend needs torchvision and the library falls back to the `...ImageProcessorPil` class without it, so load that class explicitly, `BitImageProcessorPil` for DINOv2 and `SiglipImageProcessorPil` for SigLIP2 (in transformers 4, `AutoImageProcessor` with `use_fast=False`); never `AutoProcessor`, which for SigLIP2 returns a combined text and image processor. The checkpoints' processor configs resample bicubically for DINOv2 (3) and bilinearly for SigLIP2 (2), and pin the transformers version in the optional dependency group. Preprocessing is then the same whether or not torchvision is installed. Turning off the crop alone is not enough: the `facebook/dinov2-large` processor resizes the shortest edge to 256 and then centre-crops to 224, so a square would reach the model at 256 × 256. The default DINOv2 and SigLIP processors centre-crop, which clips wide or tall products. Implement this as one shared function used at index build and at query time.

### 3.7 Prepared-data contract

`bench data fetch` writes only to `data/raw/`. `bench data prepare` reads `data/raw/` and writes everything below to `data/prepared/`; no other command writes there except `bench data customer`, which owns only the files named in 3.8, and every later command reads data only from `data/prepared/`. Files are sorted as stated, so re-running prepare on the same inputs with the same seed produces byte-identical files.

| File | Content | Sorted by |
|---|---|---|
| `products.jsonl` | One line per gallery product: `product_id`, `group_id`, `small_galleries` (list, a subset of `["small-mvr", "small-spin"]`), `item_name` (English, uncapped), `product_type` (the **first** value of the field, or null; the document text joins all values, but grouping in 7.2 uses this single value), `doc_text` (capped, 3.2), `doc_capped` (bool), `lang_tags` (winning tag per tagged field; fields without language tags in ABO are omitted), `image_ids` (valid images, main image first, then source order) | `product_id` |
| `catalog_images.csv` | `image_id, product_id, resolution, path, width, height, bytes, sha512`; `resolution` is `small` or `original` | `product_id, image_id, resolution` |
| `groups.csv` | `group_id, product_id`, one row per gallery listing in a group (relevance, 3.5) | `group_id, product_id` |
| `queries_mvr.csv`, `queries_spin.csv` | `query_id, group_id, product_id, role, source_path, view_id, env_map, frame_index, yaw_deg, query_path, width, height, bytes, sha512`; `role` is `measured`, `warmup` or `smoke`; fields that do not apply are empty | `query_id` |
| `queries/<query_set>/<query_id>.jpg` | Materialised query images (3.6) | |
| `catalog_small/<image_id>.jpg` | Valid small images, hard-linked from `data/raw/` | |
| `catalog_512/<image_id>.jpg` | Resized originals, only if `original` resolution is prepared | |
| `exclusions.csv` | `entity, id, reason`; `entity` is `product`, `image`, `group`, `render` or `spin_frame`; product reasons are `no_english_item_name`, `two_mvr_groups` and `no_valid_image` (tested in that order, one per listing), the group reason is `no_query_listing` (MVR set) or `no_spin_query` (spin set), a spin frame rejected by the leakage check is `phash_match`, image, render and spin-frame reasons `invalid` or `absent` (spin frames also the pHash rejection, 3.4) | `entity, id, reason` |
| `prepare_meta.json` | Source file checksums, seed, counts per step, the group counts of section 2 item 6, the yaw method, the Pillow version, the number of capped documents, `max_doc_text_bytes` (3.2), the sample size check (6.7), the caps used and the merge counts; schema in 10.4 | |

### 3.8 Customer photo query set (optional, exploratory)

Photos that customers posted with their Amazon reviews, matched to our products. The set answers one question: does the order of the systems hold on photos that nobody staged?

**Source.** Amazon Reviews 2023, files `matches/*.jsonl` under `data/raw/customer_photos/`, one JSON object per review with photos: `asin`, `asin_match` and `urls` are used. They were made once by streaming six review files (`docs/data-notes.md`, "are there 1,000?") and hold no review text and no user ID. No command of this repository rebuilds them. Only `asin` matches count, because `asin` names the reviewed variant. An `asin` equals the `item_id` of a listing.

**Candidates.** One photo per relevance group, so queries stay independent (3.3):

- An `asin` whose gallery listings lie in more than one group is left out, and so is a photo link that belongs to more than one group: the right answer would be ambiguous. A link counts as shared also when one of its products is itself such an `asin`; this is decided before any group is left out. The 40 reserved groups (3.3) are left out.
- Groups are walked in the order of `derive_rng(seed, "customer_group_order")` (a permutation of the sorted `group_id`s that have a link left). In each group one photo is drawn with `derive_rng(seed, "customer_photo", group_id)` from its links sorted ascending. There is no second try in the same group: a rejected photo drops the group. The query's `product_id` is the first, in ascending order, of the gallery listings whose `item_id` is the photo's `asin` (the smallest `asin` if several products of the group share the link).

**Screening.** A reader looks at each photo next to the product's main catalog image, in the order of the walk, and stops at the 1,000th usable photo (`CUSTOMER_MAX_QUERIES`, the size of the spin set). The reader is `fable`, whose model is in none of the compared systems; a model that writes captions here may not select the photos. No search is run before the labels are final, and no label changes afterwards. Each photo gets one label:

| Label | Meaning |
|---|---|
| `usable` | The catalog product itself is in the photo, and a person who has not seen the catalog could tell what kind of product it is and make out its shape or its label. Clutter, poor light, blur, an odd angle, other objects, packaging with the product's name or picture, and a partly hidden product are all allowed. |
| `not_visible` | The product is missing, too small, or shown only as a detail (damage, a seam, a screw) from which its kind cannot be told. |
| `other_product` | The photo shows another product, or a clearly different variant than the catalog image (another design; a colour shifted by the lighting is fine). |
| `contents_only` | Only a result or leftover of the product: cooked food, a manual, a shipping box, a measurement. |
| `person` | A recognisable face, or personal details such as an address label. |
| `unreadable` | The file is missing or cannot be decoded. |

When two reasons apply, `person` wins; otherwise the first in the order of the table. In doubt between `usable` and a rejection the photo is `usable`, so the set is not made easier than it has to be. The reader also records `rotation` (0, 90, 180 or 270 degrees clockwise) that sets a photo upright, only when it plainly lies on its side or its head: the review site removed the orientation tag that a photo sent from a phone would carry from nearly all of them (3 of 2,582 still turn with it). The reader therefore sees each photo after its tag was applied (3.6), as the build does.

**Second reader.** `opus` labels a sample of 100 of the screened photos, drawn with `derive_rng(seed, "customer_second_reader")`, without seeing the first labels. The agreement is reported; it changes no label.

**Build.** `labels.csv` (`position, group_id, label, rotation`, under `data/raw/customer_photos/`) must cover an unbroken stretch of the walk from its start and end at the 1,000th usable photo at the latest. An `absent` photo must be labelled `unreadable`. The usable photos are rotated, normalised and encoded as every other query image (3.6). A photo is dropped as `phash_match` when it is as close to a catalog image of its product as 3.4 forbids (`dataset.spin.phash_max_distance`): some customers post the shop's own picture. Such drops come after the screening and are not replaced, so the set can end slightly below 1,000. `query_id` is `customer-<16 hex>` as in 3.3, `role` is always `measured`, and warm-up queries come from `queries_mvr.csv`, as for the spin set. The set has no `small` gallery: it runs on `full` only.

**Files.** `bench data customer --fetch N` writes `candidates.csv` (`position, group_id, product_id, asin, url, file, status`, the first N of the walk; `status` is `ok` or `absent`) and `photos/` under `data/raw/customer_photos/`. It continues where an earlier call stopped, and both steps refuse a `candidates.csv` that is not the start of the walk computed from the current inputs. Links must be https on the two image hosts of the dataset (`images-na.ssl-images-amazon.com`, `m.media-amazon.com`); 8 workers download; 403, 404 and 410 mean `absent`, other failures follow 5.6, and the fetch stops after 10 photos failed that way. `bench data customer --build` writes `queries_customer.csv` (the columns of 3.7), `queries/customer/` and `customer_meta.json` (seed, source checksums, number of candidate groups, number screened, counts per label and `phash_match`, number of rotated photos, number of queries) under `data/prepared/`. It needs a finished `prepare` and changes none of its files.

**Privacy and licence.** No photo, link or label file is committed. A published report may show a few photos as examples (decision of the owner, `docs/data-notes.md`); each one is looked at again before it is published.

**Reading the result.** The set is a different mix of products than the render set, so the two B − A differences are not a paired comparison. What can be compared is the order of the systems within each set.

---

## 4. Systems

All model choices live in `config.yaml`. Record the exact model ID or revision string returned by every API, and the Hugging Face revision hash for every open-weight model.

### 4.1 Shared embedding model

- **Cohere Embed 5 Pro** (`models.embed.model_id`, expected ID `embed-v5.0-pro`) for every text and image embedding in A, A+R, B and C.
- Output dimension: set `models.embed.output_dimension` to the value chosen in section 2 item 7 (the model default unless there is a reason to change it); `index build` and `run` refuse `null` (4.8). Float vectors, **L2-normalised client-side** before indexing and before every search, for catalog and query vectors alike (text and image). Do not rely on the API returning unit-norm vectors.
- **Exact search with deterministic cut-off (all systems).** FAISS `IndexFlatIP` returns the top k, and ties right at the cut-off would otherwise be broken arbitrarily. Request `k + search.overfetch` rows (default 64), sort by score descending then entry ID ascending (the house tie-break, 10.1), and keep the first k. If the index holds fewer than k entries, `k` means `min(k, index.ntotal)` throughout this section, so `scores[k - 1]` always exists. Indexing below is 0-based on the sorted scores: if `scores[-1] == scores[k - 1]` (a tie spanning the whole over-fetch), double the over-fetch and repeat. The requested count is always clamped to `index.ntotal`, and the loop stops as soon as it reaches `index.ntotal` (FAISS pads requests beyond the index size with index `-1` and score `-FLT_MAX`, which must never be read as results). Identical vectors give bitwise-identical scores, so exact float comparison is intended here; this is the one documented exception to the house rule against float equality. **For B, the image-level candidate set never splits a tie:** keep every image whose score is at least `scores[k - 1]` (extending the over-fetch until the tie group is complete or `index.ntotal` is reached), then aggregate to products (max per product) and sort products by score descending, then `product_id` ascending, and keep 100. Every product left out then scores strictly below the k-th image, so the product-level top 100, including its tie-break, is exact.
- Queries use `input_type = search_query`, catalog entries `search_document` (for images, as far as section 2 item 7 confirms).

### 4.2 System A: caption, then text search

1. **Caption.** Send the query image to a VLM with the fixed prompt below. `temperature = 0` and `max_tokens = 150` by default; section 2 item 9 may change them (for example `temperature: null`, or a larger `max_tokens` for a reasoning model that cannot fully disable thinking), and any change is recorded in `docs/data-notes.md` and in the run manifest. Model: `models.vlm` (9.7). **Message layout, every provider:** one user message, no system prompt, the image part first and the prompt text second; provider image-detail options inside message parts (OpenAI `detail`) are never sent, since `extra_params` merges only into objects and cannot reach a list element; options that live in an object, such as Gemini `generationConfig` fields, can be set through `models.vlm.extra_params`.
2. **Embed** the caption with Embed 5 Pro as a text query.
3. **Search** the text index: exact cosine (`faiss.IndexFlatIP`), top 100 products.

**Pinned VLM.** `models.vlm.provider`, `model_id` and `base_url` ship in `config.yaml` as the literal value `PIN_BEFORE_RUN`. The owner fills in the VLM that the target platform's deployments actually use (the point is to measure "what you are about to build"), or, without a target deployment, a mid-range model: here Claude Sonnet 5.5 (owner, 2026-12-14). `bench run` (including the smoke run) refuses to start while any of these is `PIN_BEFORE_RUN`. `bench index build` does not check it, because neither index uses the VLM; indexes can be built while the VLM choice is still open.

Caption prompt (`prompts/caption_v1.txt`, versioned; changing it creates a new version):

```
You are helping find this exact product in an online catalog.
Describe the product in the photo as a catalog listing would:
product type, brand if visible, colour, material, shape, and any
distinctive features or visible text. Ignore the background.
Answer with one paragraph of at most 80 words and nothing else.
```

### 4.3 Variant A+R: caption-then-search with reranking

1. Take A's caption and A's top 100 products.
2. Send the caption as the query and the 100 product documents (the same capped `doc_text` as in the text index, 3.2, with `max_tokens_per_doc` set explicitly, 9.7) to Cohere Rerank 5 (`models.rerank.model_id`, default Pro, expected ID `rerank-v5.0-pro`; Fast as an optional setting).
3. The reranked list is A+R's result.

A+R runs immediately after A within A's pipeline, on the same caption. If the variant `a+r-fast` is active, it also runs inside the caption pipeline on the same caption and top 100, and the order of the two rerank calls is randomised per query (`rerank_order`, 5.2). The reranker can only reorder A's top 100: if the relevant product is not there, A+R cannot find it. Report A's Hit@100 next to A+R so this ceiling is visible.

### 4.4 System B: visual search

1. **Embed** the query image with Embed 5 Pro as an image query. This call is shared with C (4.5).
2. **Search** the image index: exact cosine over all catalog image vectors, aggregated to products by max score, top 100 products.
   - **Adaptive k.** The two loops nest as follows. Outer loop over the nominal `k`, starting at 1,000 and clamped to `index.ntotal`. Inside it, the over-fetch loop of 4.1 runs until the score just after the kept set is strictly lower than `scores[k - 1]` (0-based, as in 4.1), or `index.ntotal` is reached, and the complete boundary tie group is kept. The kept images are then aggregated to unique products. Only if there are fewer than 100 unique products and `index.ntotal` was not yet reached (the kept set does not yet hold all `index.ntotal` images) is the nominal `k` doubled and the outer loop repeated. `k` is clamped to `index.ntotal`, and the loop stops once `k == index.ntotal` (a gallery with fewer than 100 products, as in test fixtures, then returns all of them). Record the final nominal `k` per query (`b_k_final`: 1,000, 2,000, ... clamped to `index.ntotal`) and the number of index rows actually kept after completing the boundary tie group (`b_n_images_kept`, at least `b_k_final` unless clamped; an image shared by several products has one row per product, 4.8). Ranked rows sort by score descending, then `image_id`, then `product_id` ascending. Time the whole loop as `b_ms_search`. Example: with `b_initial_k` = 1,000 and `index.ntotal` = 1,500, if the boundary tie group at the 1,000th score runs to the end of the index (so the over-fetch reaches 1,500 in the first pass and all 1,500 images are kept) and fewer than 100 products result, the loop ends with `b_k_final` = 1,000 and `b_n_images_kept` = 1,500.

### 4.5 System C: cross-modal search

1. Use the **same query-image embedding** as B (one API call per query serves both).
2. **Search** the text index (the one A uses): exact cosine, top 100 products.

C needs no VLM call and no image index. It relies on Embed 5 placing images and text in one vector space.

### 4.6 Optional variants (exploratory)

| Variant | Change | Notes |
|---|---|---|
| `a-large` | A larger VLM for A | Same prompt; settings inherit from `models.vlm` (9.7) |
| `a+r-fast` | Rerank 5 Fast instead of Pro | Latency and cost trade-off |
| `b-dinov2` | `facebook/dinov2-large` for B's query and image index; loaded with `AutoModel` (`Dinov2Model`); feature = `last_hidden_state[:, 0]` (the CLS token, already layer-normalised) | Open-weight reference; runs on a GPU; pad-to-square (3.6); cost range in 5.4 |
| `b-siglip2` | `google/siglip2-so400m-patch14-384`; the checkpoint's `model_type` is `siglip`; load only the vision tower, `SiglipVisionModel`, and take `pooler_output` (the attention-pooled vector). In transformers 5.27.1 `SiglipModel.get_image_features` returns this output object rather than a tensor, and loading `SiglipModel` would also put the unused text tower on the GPU | Expects 384 px; use `original` catalog images or state the upscaling handicap |

**Open-weight output:** the fp16 output is copied to the CPU and cast to float32 before the client-side L2 normalisation (4.1). The local embedder returns `(vector, ms_preprocess, ms_embed)` from inside the connector, so timings never include cache work (5.3). Index builds embed in batches of `variants.<id>.batch_size` (9.7); query embeddings use batch size 1.

**GPU timing for open-weight variants:** `_ms_preprocess` covers decoding, padding and the processor on the CPU; `_ms_embed` starts after a synchronise call of the device (below) and covers the host-to-device copy, the forward pass and the device-to-host copy of the vector, ending after another one. **GPU seconds**, wherever they appear (`local_embed` usage, index batch usage, cost), are this synchronised interval divided by 1,000 (for an index batch, the same interval around the batch); CPU preprocessing is never counted.

**IDs.** Main systems are `A`, `A+R`, `B`, `C`; variants are always lowercase as above, in CLI flags, config keys, `result_{ts}.csv` and contrasts; variability repeats are `A-rep0`, `A-rep1`, `A-rep2`.

**Device (v2.8.66).** `load_variant` picks the device once: `cuda` if `torch.cuda.is_available()`, otherwise `mps` if `torch.backends.mps.is_available()`, otherwise a config error naming both. Everything that touches the GPU uses that one value: loading, the copies and the synchronise call of the timer (`torch.cuda.synchronize()` or `torch.mps.synchronize()`). On `mps` the command refuses to start when `PYTORCH_ENABLE_MPS_FALLBACK` is set to anything but exactly `0` (torch 2.15.0 reads it when it is imported and takes every other value, the empty string included, as on), because PyTorch would then silently run unsupported operations on the CPU and the GPU seconds would be wrong. Before the first index build on `mps`, a free check compares vectors of a small sample with the same model in float32 on the CPU (cosine similarity, recorded in `docs/data-notes.md`). Latency and GPU seconds describe the machine they were measured on and are never compared across devices.

For open-weight variants, record the device (`cuda` or `mps`), GPU type, driver, CUDA version, torch version and dtype (default fp16). On `mps` the type is the chip name (`sysctl -n machdep.cpu.brand_string`), the driver is the macOS version (the GPU driver ships with it) and `cuda` is null.

### 4.7 Fairness rules

- All systems search the same product set and return product IDs.
- All systems receive the identical query bytes.
- No system sees the query's ground truth or any MVR metadata at query time. This is enforced by type: pipelines receive an `ImageQuery` holding only `query_id`, the image bytes and their SHA-512; `group_id` and `product_id` stay in the runner, which adds them to output rows.
- No prompt tuning or model selection on the measured queries. If a development set is needed, use only the reserved smoke groups (3.3).

### 4.8 Index integrity

- There are two indexes for the main systems: the **text index** (A, A+R, C) and the **image index** (B). Each open-weight variant has its own image index.
- **Index hash ingredients** (`<cfg8>`, 9.3): canonical JSON of model ID and resolved revision, for an open-weight index also `device` (`cuda` or `mps`; the key is absent for a Cohere index), output dimension, input type, `doc_char_cap`, `doc_byte_cap`, the SHA-256 of `config/doc_template.txt`, preprocessing settings, gallery name and resolution, and `gallery_data_sha256` (text indexes set `resolution` and `preprocess` to null and image indexes set `doc_char_cap`, `doc_byte_cap` and the template hash to null, in the hash and in `index_meta.json`, so a text index never changes with image settings): for a text index, the SHA-256 over the sorted `(product_id, sha256(doc_text))` pairs of the gallery; for an image index, over the sorted `(image_id, product_id, sha512)` rows of `catalog_images.csv` for that gallery and resolution. Re-running prepare with a different seed therefore changes the hash. **`preprocess`** is an object: `{"mode": "none"}` for the Cohere image index (whole image sent, 3.6), null for text indexes, and for open-weight variants `{"mode": "pad", "size": <variants.<id>.image_size>, "pad_rgb": [255, 255, 255], "resample": <the processor's resample value>}`; the resample value is read from the processor at load and stored as a plain integer (`int()` of Pillow's `Resampling` value; a torchvision `InterpolationMode` is never hashed), which happens before the hash anyway (the revision is resolved then). The input size comes from `image_size` in config, never from the processor's `size` field, whose shape differs between models. The hashed object has exactly these keys, named as in `index_meta.json`: `index`, `gallery`, `resolution`, `model_id`, `model_revision`, `dimension`, `input_type`, `preprocess`, `doc_char_cap`, `doc_byte_cap`, `doc_template_sha256`, `gallery_data_sha256`, and `device` for an open-weight index only (`input_type` is null for open-weight variants; a meta file with a `model_revision` but no valid `device`, or a `device` without a `model_revision`, is refused when read), so `index build` and `run` build identical hashes.
- **Model revisions** for open-weight variants are resolved to the exact Hugging Face commit SHA when the model is loaded (with `huggingface_hub.HfApi().resolve_revision`, v2.8.58) if `revision` is null in config, and that SHA, never null, goes into the hash and the cache namespace (5.9).
- **Failed batches.** If any embedding batch fails after all retries (or with a non-retryable error such as an over-long input under `truncate: NONE`), `index build` logs the attempt in `build_log.jsonl`, keeps the cache entries already committed, and aborts without writing `index.faiss`, `index_map.csv` or a final `index_meta.json`.
- `bench index build` writes, next to each FAISS index (as its last step, after every batch succeeded), an ID map (`index_map.csv` with the fixed header `row_idx, entry_id, product_id`; `entry_id` is the `image_id` for image indexes and the `product_id` for text indexes; an image index has one row per `(image_id, product_id)` row of `catalog_images.csv`, so a shared image repeats its `entry_id` and its vector, embedded once) and an `index_meta.json` with the row count, the SHA-256 of the index file and of the map, the model ID and revision, the dimension, the input type, the preprocessing settings and the gallery definition.
- `bench run` loads indexes only through one function that checks row count, both hashes, and that model, dimension, preprocessing and gallery match the run config. Any mismatch aborts the run.
- Row order is fixed at build time from a sorted product and image list, so a rebuild with the same inputs produces the same map.
- **Directory names** (9.3) include a hash of every index-relevant setting. On start, `index build` compares the existing `index_meta.json` (if any) with the current settings and aborts on any difference, so a changed `doc_char_cap` or `output_dimension` can never append to an incompatible `build_log.jsonl`.
- **Complete index.** If the directory already holds a complete index (`index_meta.json` present and matching the current settings, files passing the integrity check above), `index build`, with or without `--confirm-cost`, says so and exits 0 without writing anything, so `built_at` and `wall_s_total` stay as they are. To rebuild, delete the directory.
- **Output dimension.** `models.embed.output_dimension` is always an integer in the hash: `index build` and `run` refuse `null`, which only the verify commands accept (they then send no dimension parameter and record the returned vector length). The connector checks every returned vector's length against the configured dimension and reports `invalid_response` on a mismatch.

---

## 5. Measurements

### 5.1 Per-query flow

One live pass over the query set produces every measurement. Each query runs two pipelines:

- **Caption pipeline:** VLM caption → caption embedding → text search (A) → rerank (A+R).
- **Image pipeline:** query-image embedding → image search (B) and text search (C).

The order of the two pipelines is randomised per query with a seeded generator, so time-of-day and network drift affect both equally. Within the image pipeline, the order of B's and C's searches is also randomised.

Active variants (9.3) are scheduled as follows: `a-large` is its own caption pipeline (its own VLM call, caption embedding and text search); `a+r-fast` runs inside the main caption pipeline (4.3); `b-dinov2` and `b-siglip2` are their own image pipelines (local GPU embedding and their own image index). All pipelines of a query, main and variant, are ordered by one shuffle from `derive_rng(seed, "pipeline_order", query_id)` (3). The list shuffled is always in the same canonical order before shuffling, so the CLI flag order never matters: `caption`, `image`, then the active standalone variant pipelines (`a-large`, `b-dinov2`, `b-siglip2`) sorted alphabetically. `search_order` shuffles `[B, C]` with `derive_rng(seed, "search_order", query_id)`, and `rerank_order` shuffles `[pro, fast]` with `derive_rng(seed, "rerank_order", query_id)`.

### 5.2 Per-query record

The record below is the logical per-query record; during the run it is one line of `progress.jsonl` (5.7). On disk after materialisation (10.4):

- ranked lists (`*_top100`) go to `result_{ts}.csv` in the house schema, with `variant` set to the system ID (`A`, `A+R`, `B`, `C`) or a variant ID;
- fields marked **(calls)** live only in `calls_{ts}.jsonl`, one line per model call (API calls, and local query embeddings of open-weight variants as `local_embed` rows, 10.4);
- every other field is a scalar column of `per_query_{ts}.csv`. No CSV cell holds a list or JSON.

Shared fields:

| Field | Notes |
|---|---|
| `query_id`, `group_id`, `product_id`, `view_id`, `frame_index` | Identification; `view_id` is empty on spin runs, `frame_index` empty on MVR runs |
| `query_bytes`, `query_width`, `query_height` | Of the materialised query image (3.6) |
| `pipeline_order` | Pipeline IDs in execution order joined with `>`, for example `image>caption` or `caption>b-dinov2>image` |
| `search_order` | `B>C` or `C>B`; recorded even when the searches never ran (v2.8.43) |
| `rerank_order` | `pro>fast` or `fast>pro` when `a+r-fast` is active, even when the reranks never ran; empty otherwise |
| `session` | 0 for the first session, incremented on each resume (5.7) |
| `usage_raw` **(calls)** | Raw usage JSON of each API call |
| `failed_attempts` **(calls)** | List of failed attempts of a call (schema in 10.4); each attempt's `ms` is its whole wall time, including a connect that failed or timed out |
| `cache_status` **(calls)** | Proxy `X-Cache` header per call, if a proxy is used |

Caption pipeline (A and A+R):

| Field | Notes |
|---|---|
| `a_caption` | Raw caption text (CSV-quoted) |
| `a_caption_truncated` | True if the VLM stopped at `max_tokens` (5.6) |
| `a_ms_caption`, `a_ms_embed`, `a_ms_search`, `a_ms_total` | Wall clock, ms |
| `a_vlm_input_tokens`, `a_vlm_output_tokens` | From the VLM's usage object; `a_vlm_input_tokens` is the **total billed input** (text and image) and `a_vlm_output_tokens` the **total billed output**, reasoning included: OpenAI `completion_tokens` and Anthropic `output_tokens` already include it; for Gemini it is `candidatesTokenCount + thoughtsTokenCount` (a missing `thoughtsTokenCount` counts as 0), since Gemini bills thinking tokens as output but reports them separately |
| `a_vlm_image_tokens` | Informational only: the image share of `a_vlm_input_tokens` if the provider reports it (OpenAI and Gemini report it inside the input total). Never added to the input tokens. If a provider bills image tokens separately, its connector adds them into `a_vlm_input_tokens` and says so in its docstring. Empty if not reported (do not estimate silently) |
| `a_embed_tokens` | Embedding tokens for the caption |
| `r_ms_rerank` | Rerank call, ms |
| `r_ms_total` | `a_ms_total + r_ms_rerank` |
| `r_billed` | Rerank usage **as a full live call would bill it**, even on a partial cache hit: with token billing, the sum over all `n_items_total` document slots of each slot's per-item usage: its share of this call (`live usage ÷ n_items_sent`) if its key was sent now, otherwise the stored share of its key (5.5); a key that fills two slots counts twice, as a live call that sends every document (5.9) would bill it; with search-unit billing, the live usage if every slot was sent live, otherwise `ceil(n_items_total / 100)` search units (one per started block of 100 documents, section 2 item 8). Used for cost estimates |
| `r_billed_live` | Rerank usage actually reported by the API for this call: equal to `r_billed` in measured runs, which never read the cache; at most `r_billed` on a partial hit (under search-unit billing usually equal, since the smaller call still bills a search unit); 0.0 on a full local cache hit, where no call was made. In a replay it holds only that replay's live fill-in usage for the query, 0.0 for every other query, and stays empty where the source's stage failed or was refused (v2.8.52). `v_a_r_fast_billed_live` follows the same rule |
| `a_vlm_attempts`, `a_embed_attempts`, `r_attempts` | Attempts per API call (5.6): 1 means success on the first try; at most 1 + `max_retries` = 4; **0** means the call was never made because an earlier stage failed or was refused; **empty** means the result came from the local cache (smoke runs only) |
| `a_error`, `r_error` | Error code if all attempts failed (5.6), else empty |
| `a_ms_total_incl_retries`, `r_ms_total_incl_retries` | Wall time including failed attempts and backoff, ms (per call `CallRecord.ms_incl_retries`: from the start of the first attempt's timed region to the end of the call, including failed attempts with any connect they made, backoff and reconnects before retries; only the connect before the first attempt is excluded) |
| `a_refused` | True if the caption was empty or flagged as refused or filtered |

Image pipeline (B and C):

| Field | Notes |
|---|---|
| `q_ms_embed` | Query-image embedding call, ms (shared by B and C) |
| `q_embed_tokens` | Image tokens billed for the query image |
| `q_attempts`, `q_error`, `q_ms_embed_incl_retries` | As above |
| `b_ms_search`, `b_ms_total`, `b_ms_total_incl_retries` | `b_ms_total = q_ms_embed + b_ms_search`; the retry form uses `q_ms_embed_incl_retries` |
| `b_k_final`, `b_n_images_kept` | Nominal adaptive k and images actually kept (4.4) |
| `c_ms_search`, `c_ms_total`, `c_ms_total_incl_retries` | `c_ms_total = q_ms_embed + c_ms_search`; the retry form uses `q_ms_embed_incl_retries` |

Ranked lists of every system go to `result_{ts}.csv`. **Accuracy is not part of this record:** the runner never reads `groups.csv` (4.7). `bench analyze` computes ranks, Hit@k and reciprocal rank from `result_{ts}.csv` and `groups.csv` into `metrics_{ts}.csv`, the single source of accuracy numbers (10.4).

Costs (`a_cost_usd`, `r_cost_usd`, `b_cost_usd`, `c_cost_usd`) are computed in the analysis step (5.4), not stored by the run.

**Variant columns.** Each active variant adds columns with the prefix `v_<id>_`, where `<id>` is the variant ID with `-` and `+` replaced by `_` (`a-large` → `v_a_large_`, `a+r-fast` → `v_a_r_fast_`, `b-dinov2` → `v_b_dinov2_`, `b-siglip2` → `v_b_siglip2_`):

- `a-large`: the caption-pipeline fields of A with A's suffixes (`v_a_large_caption`, `_caption_truncated`, `_ms_caption`, `_ms_embed`, `_ms_search`, `_ms_total`, `_vlm_input_tokens`, `_vlm_output_tokens`, `_vlm_image_tokens`, `_embed_tokens`, `_vlm_attempts`, `_embed_attempts`, `_error`, `_ms_total_incl_retries`, `_refused`; the same order as A's columns);
- `a+r-fast`: the rerank fields (`v_a_r_fast_ms_rerank`, `_ms_total`, `_billed`, `_billed_live`, `_attempts`, `_error`, `_ms_total_incl_retries`);
- `b-dinov2`, `b-siglip2`: `_ms_preprocess`, `_ms_embed` (GPU, synchronised), `_ms_search`, `_ms_total`, `_gpu_seconds` (usage: `_ms_embed` ÷ 1,000 when computed live, the stored `gpu_seconds` on a cache hit, so it stays filled when the timing cells are empty, like token columns), `_k_final`, `_n_images_kept`, `_error` (always empty in a completed row, because a local error aborts the run, 5.6; kept so every variant has an error column). Local models make no API calls and have no retry columns (their `local_embed` rows in `calls_{ts}.jsonl` have `attempts = 1`); the latency sensitivity pass uses their `_ms_total`.

Columns appear in this order: shared fields, caption pipeline, image pipeline, then variants in the fixed order `a-large`, `a+r-fast`, `b-dinov2`, `b-siglip2` (never the flag order).

**Composite timings.** `a_ms_total = a_ms_caption + a_ms_embed + a_ms_search`; `a_ms_total_incl_retries` = VLM call including retries + caption embedding including retries + `a_ms_search`; `r_ms_total = a_ms_total + r_ms_rerank`; `r_ms_total_incl_retries = a_ms_total_incl_retries` + rerank call including retries; `b_ms_total = q_ms_embed + b_ms_search` and `c_ms_total = q_ms_embed + c_ms_search` (the `_incl_retries` forms use `q_ms_embed_incl_retries`); for open-weight variants `v_b_<model>_ms_total = _ms_preprocess + _ms_embed + _ms_search`. The per-call values with retries come from `calls_{ts}.jsonl` (`ms_incl_retries`).

**Empty cells.** A timing cell, simple or composite, is written empty (`""`) when any call it includes failed, was refused, was never made, or was served from the local cache, wholly or in part (possible only in smoke runs). Token and usage cells stay filled on a cache hit (stored usage, 10.4) and are empty for calls never made and for calls that failed after all retries (no usage reported). Usage reconstructed from batch shares is fractional, so all usage fields are floats.

### 5.3 Latency protocol

- **Concurrency 1,** sequential requests, one query at a time. This is the online case of one user and one photo.
- **Warm-up:** the 20 reserved warm-up groups (3.3), run through every active pipeline (main and variant) before the measured queries, **only in measured runs** (and again on every `--resume` of a measured run), never in smoke, variability or replay runs; results discarded. Warm-up calls are live and paid: they are written to `progress.jsonl` as they finish (5.7) and materialised into `calls_{ts}.jsonl` with `phase = warmup`, their usage is summed into the run diagnostics, and the budget guard counts them (9.6). Warm-up queries run in `query_id` order and measured queries in the seeded order `derive_rng(seed, "query_order", query_set)` over the measured rows sorted by `query_id`; a run without exactly `dataset.reserved_groups.warmup` warm-up rows stops before any call (v2.8.45).
- **No cache reads** during the live pass: the local cache runs in `write_only` mode (5.9). If the model proxy is used (`proxy.layer` set, 9.7), send `Cache-Control: no-cache` and record `X-Cache`; a proxy cache hit (`is_proxy_cache_hit`: the first token of `X-Cache`, upper-cased, ends in `HIT` or is `STALE`) during a measured run aborts the run at once, since the proxy is then not honouring `no-cache` (a setup problem; progress is kept, and `--resume` continues after the fix). Without the proxy, no `no-cache` header is sent and `X-Cache` headers from CDNs in front of a provider are ignored.
- **One host** for the whole run. Record host type, region and the providers' API regions where known.
- Timings are client-side wall clock with `time.perf_counter_ns()`, measured around each stage. Every `*_ms_*` and `*_ms_incl_retries` value comes from the inner connector (`CallRecord.ms` for API calls, synchronised GPU timers for local models), never from a timer around the `Caching*` decorators, so zlib compression and SQLite commits in `write_only` mode are never counted as latency.
- Report latency as the **median and p95** per system and per stage.
- B and C share the embedding call, so their latencies differ only in the search step; their comparison is about accuracy and index cost.
- **Persistent connections.** Every API host gets one kept-alive HTTPS connection for the whole run (10.3), so a call does not pay a TCP and TLS handshake. Without this, A (two calls) and A+R (three calls) would pay two or three handshakes per query against one for B and C, which no pooled production client does. The warm-up opens and warms these connections. Each call records `connection_reused`; the report shows the share of fresh connections per system.
- **Idle connections expire.** While the VLM call runs (possibly tens of seconds), the Cohere connection sits idle, and load balancers often close idle connections after 15 to 30 seconds. Treating that as a failed attempt would remove precisely the queries with the slowest VLM calls from the latency set. So, **before the timer starts**, the client checks a pooled connection for a server-side close (a zero-timeout check with `selectors.DefaultSelector`, not `select.select`, which fails for file descriptors at or above 1024). A socket that is not readable is healthy. A readable socket is not necessarily closed: a TLS 1.3 server can send post-handshake records, such as session tickets or key updates, that make a healthy idle socket readable without any application data, and treating that as a close could replace the connection before nearly every call. So a readable socket gets one non-blocking read **through the TLS layer**: set the socket timeout to 0, call `recv(1)` on the `SSLSocket`, then set the timeout of the call about to be made. Catch both before `OSError`: they are subclasses of `OSError` (through `ssl.SSLError`). `ssl.SSLWantReadError` (or `ssl.SSLWantWriteError`, if processing a key update needs a write) means only TLS records were waiting: the connection is healthy and kept. `b""` (Python returns it both after a close notification and after a bare TCP close), `ssl.SSLZeroReturnError`, `ssl.SSLEOFError` or any `OSError` means it is closed; an application byte means the connection is out of step with the protocol; in both cases it is replaced. Never peek at raw bytes under the TLS layer. The client also honours any `Keep-Alive: timeout=` and `max=` the server sent, replacing a connection once the time since its last response finished (`time.monotonic()`) is within 1 s of `timeout=`, a margin against the server closing just as the request goes out, or once `max=` requests have been used; a closed or expired connection is replaced with a fresh one, still before the timer (`connection_reused = false`, no failed attempt). `http.client` connects lazily inside `request()`, so every new connection (the first call to a host, a replacement, and the reconnect of a transparent resend) is opened with an explicit `conn.connect()` before `perf_counter_ns()` starts; otherwise the TCP and TLS handshake would land inside `CallRecord.ms`. If a **reused** connection (`connection_reused = true`) still fails before any response bytes arrive, the client reopens it (explicit `connect()` before the timer restarts) and resends at once, at most once per attempt, without backoff and without counting a failed attempt, restarts the timer, and increments `stale_reconnects` in the call record. If the fresh replacement fails too, that is an ordinary failed attempt with `connection`. The timed region is therefore always one request and response on an open connection; handshakes are never timed, for any system.
- **FAISS threads.** Exact search time depends on the number of CPU threads. Set `search.faiss_threads` (default 1, so search time scales only with index size and does not depend on the host's core count), apply it with `faiss.omp_set_num_threads` **after** any torch or Hugging Face model has been loaded (loading them can change the process-wide OpenMP setting), assert `faiss.omp_get_max_threads() == search.faiss_threads` immediately before every warm-up and measured query (outside every timer), and record it in `run_config_{ts}.json`. A mismatch aborts the run. Loading an open-weight model also calls `torch.set_num_threads(search.faiss_threads)`, because torch otherwise resets the shared OpenMP count in its first parallel CPU operation, after the model is loaded (v2.8.72). Exact flat search over hundreds of thousands of vectors is slower than the approximate search a production engine would use, so the report shows search time as its own stage next to the API stages.

### 5.4 Tokens and cost

- Tokens come from the providers' usage objects; store the raw objects too. Input token counts are total billed input; image-token details reported inside them are informational and never added on top (5.2).
- Prices live in `prices.yaml`, with the date they were looked up and the source URL for each price. Cost is computed in the analysis step, so prices can be updated without re-running.
- **Per query:**
  - **A:** VLM input tokens × input price + VLM output tokens × output price + caption embedding tokens × Embed 5 Pro text price (`input`).
  - **A+R:** A's cost + rerank usage × Rerank 5 price. `r_billed` is a bare number, so `analyze` checks that the run's `rerank_billing_unit` matches the `unit` in `prices.yaml` of every rerank model the run used (Pro, and Fast when `a+r-fast` was active; one `billing_unit` covers both, confirmed in section 2 item 8) (`tokens` with `per_1m_tokens`, `search_units` with `per_1k_search_units`) and stops on a mismatch, which would otherwise misprice by a factor of 1,000.
  - **B and C:** query-image tokens × Embed 5 Pro image price (`image_input`). B and C cost the same per query; they differ in index cost (5.5).
- **`b-dinov2` and `b-siglip2` only (GPU):** report a range, because a GPU has idle cost and tokens do not:
  - Lower bound at 100% utilisation: GPU seconds per query (the variant's `_gpu_seconds` column, which is `_ms_embed` ÷ 1,000 as defined in 4.6; preprocessing and search run on the CPU and can overlap with other queries' GPU work) × GPU price per second (labelled as a lower bound).
  - Dedicated GPU at assumed traffic: GPU price per hour ÷ queries per hour, for 1,000 and 10,000 queries per day (`traffic_scenarios` in `prices.yaml`).
- Headline cost metric: **cost per 1,000 queries.** Show A's token breakdown (VLM input, VLM output, embedding, rerank) so readers can see where A's cost comes from.
- **Which queries.** Steady-state cost per 1,000 queries is computed per system over the queries whose pipeline completed for that system (no failure, no refusal), from the usage columns of `per_query_{ts}.csv` (`r_billed` for rerank). Paired cost differences and their bootstrap CIs use the intersection of the two systems' completed queries. **Actual spend** is reported separately: the sum of live usage over every call in `calls_{ts}.jsonl` with `local_cache_hit = false` (`phase` = `warmup`, `measured`, `smoke` or `replay_fill`; for a replay, only its own fill-in calls, v2.8.56), including calls that were paid and then failed downstream; it reconciles with what the providers bill. `per_query_{ts}.csv` is the source for steady-state cost, `calls_{ts}.jsonl` for actual spend.

### 5.5 One-time indexing cost (reported separately)

- **Text index** (shared by A, A+R and C): total embedding tokens and cost for all product documents; wall time.
- **Image index** (B): total image tokens and cost (at the image price, `image_input`) for all catalog images; wall time. Rough estimate before the probe, assuming Embed v4's billing applies (about 334 tokens per 256 px catalog image; Cohere documents no formula for Embed 5): about 110M tokens for the `full` gallery, about $44 at $0.40 per 1M image tokens. The build embeds each distinct image once (unique cache keys, below): the 583,194 rows of `catalog_images.csv` are about 330,000 distinct images. The cost probe below replaces it with a measured figure.
- Indexing uses batched calls (batch size per section 2 item 7) through the local cache (5.9), so an interrupted or repeated build only pays for what is missing.
- **Rate limit.** Cohere limits embedding by inputs per minute, separately for texts and images (2,000 and 400 on a production key, `docs/data-notes.md`), so one request rate cannot serve both indexes. `http.index_rate_limit_per_min` holds one value per index kind, `text` and `image`, in **inputs per minute** (null = no limiting); the build of that kind spaces its requests at `limit ÷ 60 ÷ batch size` requests per second, with the configured batch size of the kind (`batch_size_text`, `batch_size_image`), so a short last batch is paced like a full one. The defaults, 1,800 and 360, are 90% of the documented production limits. The cost probe is limited the same way. An open-weight variant index makes no API call and is never limited. At 360 images per minute the `full` image index (about 330,000 distinct images) takes about 15 hours; the build is resumable (cache), and the limit is the provider's, so a higher account limit is the only way to shorten it. The setting is operational: it is in no cache key, index hash or `<cfg8>`.
- **Build log:** one append-only file per index, `indexes/<index>/build_log.jsonl`, kept across restarts until the index is complete. Each line is one API call: build session, start and finish time, attempt, item keys in the batch, raw usage, status. A resumed build appends to the same file; starting a build for a different gallery, model or preprocessing setting starts a new log (and a new index directory).
- **Two indexing cost figures,** written to `index_meta.json` and the report:
  - **Paid:** the sum of usage over every successful call in the build log, across all restarts. This is what the benchmark actually spent.
  - **From scratch:** what a customer building this index once would pay. Paid usage plus, for items served from cache entries created outside this build's logs (for example by an earlier gallery or a deleted index), their cached usage: the item's share of its batch, `batch usage ÷ batch size` (the cache stores usage per batch, never per item), taken from the `batch` record stored with every cached item (5.9). `batch_size` there is the number of **items actually sent** in that API call, never the size of the chunk passed in: in `read_write` mode the unique misses (after cache hits and duplicates were removed), so the shares add up to the batch's usage; in `write_only` mode all `n_items_total` items, duplicates included (5.9), so a duplicated input's single key carries one share and the stored shares can sum to slightly less than the batch usage. For open-weight variants the batch usage is `{"gpu_seconds": ...}`, so their from-scratch figure works the same way. This needs no call in the current build, so a fully cached build (zero API calls) still has a measured figure. Report how many items were counted by batch share. The sum runs over **unique cache keys** of the index, not over rows of `index_map.csv`: products with identical `doc_text` share one key and are embedded once (as `_serve_cached` does), so a fresh build and a fully cached rebuild give the same figure; report the number of duplicate rows.
- **Cost probe.** `index build` without `--confirm-cost` embeds a seeded sample of 100 items (`derive_rng(seed, "index_probe_sample", index_id)` over the index's unique cache keys in row order) through the cache (`read_write`), logs those calls to `probe_log.jsonl` in the index directory (same schema as `build_log.jsonl`), logs the token and dollar estimate for the whole index (console and log file), and exits. With `--confirm-cost` the build runs and the probe items are cache hits. Paid cost is the sum over `probe_log.jsonl` and `build_log.jsonl`; probe items are not counted again under "from scratch". If all probe items are already cached (a second probe), the estimate uses their stored usage, so no new call is made. For an open-weight variant index there is no token usage: the probe times GPU embedding of the 100 items and estimates GPU hours for the whole index × `prices.yaml -> gpu.price_per_hour`.
- **Wall time.** `index_meta.json -> wall_s_total` is the sum of the wall time of every build session that made calls (probe and build): per `session`, the latest `finished_at` minus the earliest `started_at`, so a session with a single call counts that call's full duration; `has_cache_hits` tells the reader whether some items came from the cache, in which case the figure understates a from-scratch build.
- The report's headline indexing cost is the from-scratch figure. Indexing cost must never be mixed into per-query cost.
- In the report, state plainly that **C reuses A's index** and B needs an additional one.

### 5.6 Errors, retries, timeouts and refusals

- **Timeouts:** 60 s for a VLM call, 30 s for an embedding or rerank call (configurable).
- **Retries:** on HTTP 429, 5xx, connection errors and timeouts, retry up to `max_retries` = 3 times (so at most 4 attempts) with exponential backoff and jitter (1 s, 2 s, 4 s base). No retry on other 4xx errors or `invalid_response`. A server `Retry-After` header (integer seconds or an RFC 9110 HTTP date) is honoured when it is at most the call type's timeout (`http.timeout_s`); if it asks for longer (for example an hourly quota), retries stop at once and the call fails with its HTTP error code. `backoff_cap_s` caps only the computed exponential backoff, never a server-requested wait. `http.index_rate_limit_per_min` throttles `index build` only (inputs per minute per index kind, 5.5); no other command rate-limits, whatever the config says, so the same `config.yaml` serves every step.
- **Error codes** (scalar, used in `*_error` and in `calls_{ts}.jsonl`): `timeout`, `connection`, `http_<status>` (for example `http_503`), `invalid_response` (unparseable body or missing fields), `empty_output` (the VLM stopped at `max_tokens` without visible text).
- **Upstream failures.** When the VLM call or the caption embedding fails or the caption is refused, the later calls of the caption pipeline are not made: their attempts are 0 and their error fields stay empty (they did not fail themselves). `analyze` and `replay` count A, A+R and `a+r-fast` as misses whenever `a_error` is set or `a_refused` is true; the same holds for B and C when `q_error` is set. The two rerank calls are independent: when A succeeded and both A+R and `a+r-fast` are active, a failure of one rerank call (`r_error` or `v_a_r_fast_error`) never skips the other, so `rerank_order` cannot move failures from one to the other.
- **Recorded:** attempts **per API call** (`a_vlm_attempts`, `a_embed_attempts`, `r_attempts`, `q_attempts`; 1 means success on the first try, 0 means never called), the list of failed attempts in `calls_{ts}.jsonl` (schema in 10.4), and the final error code per stage group (`a`, `r`, `q`). Latency fields hold the **successful attempt only**; the `*_incl_retries` fields hold the wall time including failed attempts and backoff.
- **Latency eligibility, per system.** A query is latency-eligible for a system when every call in **that system's own chain** succeeded on the first attempt (`attempts == 1`, no error code), with no refusal and no local cache hit: A needs `a_vlm` and `a_embed` and a caption that was not refused; A+R needs everything A needs plus `r`; B and C need `q`; a variant needs its own calls plus the main calls it builds on (`a+r-fast`: A's chain; `a-large`, `b-dinov2`, `b-siglip2`: only their own). `compare_latency()` uses the intersection of the two systems' eligible sets and reports it as `n_common`. So a rerank retry, which only touches A+R, does not remove a query from A vs B or A vs C. Report each system's eligible count and the reasons for exclusion.
- **Latency sensitivity row:** queries whose calls all succeeded eventually (retries allowed, no failure, no refusal), using the `*_incl_retries` fields (built from each call's `CallRecord.ms_incl_retries`, defined in 5.2). Queries with a failure or a refusal have no complete pipeline to time and are left out of every latency analysis; they appear only in the accuracy analysis, as misses.
- **Accuracy statistics:** retried queries count normally. A failure after all retries counts as a **miss** for every system that depends on the failed call (a caption-pipeline failure: A and A+R; a rerank failure: A+R only; a query-embedding failure: B and C). Report the counts, and a sensitivity row that excludes these queries from all systems.
- **Refusal rule.** The VLM connector sets `refused = true` if the caption is empty after stripping whitespace, or if the provider signals a refusal or safety stop. The mapping is fixed per provider in the connector and confirmed against the pinned provider's documentation (section 2 item 9):
  - OpenAI-compatible chat APIs: `finish_reason == "content_filter"`, or `bool(message.get("refusal"))` (some compatible servers return an empty string rather than null);
  - Anthropic Messages API: `stop_reason == "refusal"`;
  - Google Gemini API: `finishReason` in {`SAFETY`, `IMAGE_SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`}, or any `promptFeedback.blockReason`.

  The connector also maps the **token-limit stop**, which decides between `a_caption_truncated` and `empty_output`: OpenAI-compatible `finish_reason == "length"`; Anthropic `stop_reason == "max_tokens"`; Gemini `finishReason == "MAX_TOKENS"`.

  A provider without both mappings cannot be pinned. Text that only sounds like a refusal ("I can't identify this product") is not detected; it is embedded like any caption and normally ends as a miss. A caption cut off by `max_tokens` with visible text is not a refusal: it is used as is and flagged `a_caption_truncated`.

  **An empty caption is never sent to embedding**, whatever the stop reason (the embedding API rejects empty input). If the provider signalled a refusal or stopped normally, it is a refusal (`a_refused = true`). If it stopped at `max_tokens` with no visible text, typical of a reasoning model that spent its budget on hidden reasoning, it is the error `empty_output` (not retried: the same settings give the same result). A smoke run stops right after the first query with `empty_output`, materialises what it has, exits with a non-zero status, and asks for the VLM settings to be fixed (section 2 item 9).
- **How the connector reports it.** `Captioner.caption()` returns a `Caption` result: the caption text, `truncated`, `refused`, the raw stop reason, input, output and image tokens, and the call's `CallRecord`. A refusal is such a result (with `refused = true`), never an exception, and the caching decorator never stores it; a stored caption entry holds the text, `truncated`, the raw stop reason and the three token counts, and a cache hit returns them; the stop reason is the provider's raw value only (the refusal source, for example OpenAI `message.refusal`, goes to `refusal_reason` in `calls_{ts}.jsonl`); `empty_output`, HTTP failures and `invalid_response` raise `ProviderError` with their error code. A stop reason outside the connector's fixed mapping, or a missing one, is `invalid_response`.
- **Refusals are not retried** (temperature 0 would return the same answer). Record `a_refused = true` and the raw provider reason in `calls_{ts}.jsonl`; A and A+R return no result for that query, which counts as a miss. Report the count and list these query IDs in the appendix.
- **Open-weight variant errors** (for example GPU out of memory) abort the run; they indicate a setup problem.
- **Failure limit.** If more than `max_failure_rate` (2%) of measured queries fail or are refused for any **main** system (A, A+R, B, C; variant failure rates are reported but do not trigger the limit), `bench run` still finishes the pass and materialises every artifact (5.7), so paid results are never left only in `progress.jsonl`; it then logs the rates per system and exits with a non-zero status. `bench analyze` refuses such a run unless `--allow-high-failure-rate` is given; the flag is recorded in `analysis_{ts}.json` and stated in the report.

### 5.7 Persistence, resume and re-analysis

- **Run directory.** `bench run` creates `runs/<run_id>/`, where `run_id` is the UTC start timestamp `YYYYMMDDTHHMMSSZ` (also used as `{ts}` in file names), and immediately writes `run_config_{ts}.json` with the house `write_run_config`: resolved config (secrets redacted; an open-weight `revision: null` stays null there), the resolved revisions and processor classes under a separate `resolved_models` key, prompt version, model IDs, embedding dimension, dataset file checksums, the `index_id` and directory of every index the run uses (main and variant, open-weight revisions resolved) with its `index_meta.json` hash, the query-set file hash, git commit, host, GPU (if used), library versions, seed, cache file path and cache mode, `rerank_billing_unit` (copied from `models.rerank.billing_unit`, 9.7; `CohereReranker` checks on each response, Pro and Fast alike, that `meta.billed_units` reports that unit and fails with `invalid_response` otherwise), `run_mode` (`measured`, `smoke`, `variability` or `replay`), `is_smoke` (true for a smoke run and for a replay of one), and `materialized: false` (schema in 10.4). This part never changes afterwards, except that a resume sets `materialized: false` when it starts (v2.8.47) and materialisation sets `materialized: true` (9.6 looks for smoke runs by these two fields).
- **Progress log.** When a query has finished all pipelines and all calls, the runner appends one JSON line to `progress.jsonl` holding the full per-query record (5.2), its ranked lists with scores, its call records, and the L2-normalised query vectors it used (caption vector, query-image vector, and variant vectors, as base64 float32), then flushes and fsyncs. A query counts as done only once its line is written; a crash loses at most the query in flight. If the process dies mid-write, the last line may be incomplete: `--resume` and `--materialize` discard an unparseable **final** line with a warning (on resume, that query runs again), but fail at once if any earlier line is unparseable. **Warm-up queries are logged too:** each appends a line with `phase = warmup` that holds only its call records (`record`, `rankings` and `vectors` are null), so warm-up spend survives a crash, `--resume` and `--materialize`. Materialisation copies the calls of warm-up lines into `calls_{ts}.jsonl` and ignores those lines everywhere else; resume builds its skip set from non-warm-up lines only.
- **Materialisation.** After the last query, the runner writes `per_query_{ts}.csv`, `result_{ts}.csv`, `calls_{ts}.jsonl` and `query_vectors_{ts}.npz` from `progress.jsonl` (each to a temporary name, then renamed), and adds the run diagnostics to `run_config_{ts}.json`: counts of queries, failures, refusals and retries, cache hits and misses per namespace, fresh and reused connections per host, sessions, start and end times. `n_queries` counts completed non-warm-up queries; `failures` and `refusals` count queries with a failure or a refusal in any main system; `retries` sums `attempts − 1` over non-warm-up API calls; warm-up calls are counted separately as `warmup_calls`. A replay writes its own diagnostics over its fill-in calls (`n_queries` equals the source's) and records its cache mode (`read_only`, or `read_write` with `--fill-missing-rerank`). Until then no CSV exists, so a crash never leaves a half-written CSV. `bench run --materialize <run_id>` repeats this step from an existing `progress.jsonl`.
- **Resume.** `bench run --resume <run_id>` aborts unless the resolved config (resolved with the source run's query set, gallery and variants, as the typed config's snapshot, which holds secrets as their `${VAR}` names, as `run_config_{ts}.json` does), the `index_meta.json` hashes and the query-set file hash equal those in `run_config_{ts}.json`, and, once the open-weight models are loaded, unless their resolved revisions and device equal `resolved_models`. It skips query IDs already in `progress.jsonl` ((query, repeat) pairs for a variability run, 10.4), runs the latency warm-up again (measured runs only; a resumed smoke or variability run has none), and continues. Pipeline and search order are derived from `seed` and `query_id` (not from a query's position), so they do not change on resume. Each record carries `session`, which the run diagnostics summarise (`diagnostics.sessions`).
- **Re-analysis.** `analyze` and `report` read only persisted files and never call a model.

### 5.8 Caption variability (optional)

Run with `bench run --variability <run_id>` (the source is a measured run or a replay of one, never a smoke run): a seeded random subset of `run.variability.n_queries` measured queries from that run (clamped to its size), each captioned `run.variability.repeats` times with the run's VLM settings (normally temperature 0) and searched as in A, written to its own run directory (with `variability_of` recorded in its `run_config_{ts}.json`). Its `result_{ts}.csv` uses the variant IDs `A-rep0`, `A-rep1`, `A-rep2`, so `(variant, query_id, position)` stays unique, and `variability_{ts}.csv` holds `query_id, repeat, caption, caption_truncated, refused, error`. `bench analyze --run <run_id> --variability-run <variability_run_id>` computes three shares over the sampled queries and adds them to `analysis_{ts}.json`: **top-1 instability**, the share of queries where the set of top-1 product IDs across repeats has more than one element (a refusal or error counts as its own outcome, `None`), **hit@1 instability**, the share where `hit@1` is not the same in every repeat, and **caption-text instability**, the share where the raw captions of the repeats are not all identical (a refusal or error counts as its own outcome). The last needs no extra calls and shows whether instability starts in the caption itself or only downstream (embedding or search ties). All three get bootstrap CIs; the report shows it if present. Keep these calls out of the latency and cost tables. Variability runs use `write_only` (never read the cache); `repeat_index` is part of the cache key material (5.9) so that `INSERT OR REPLACE` keeps every repeat instead of overwriting the earlier ones. A variability run writes `run_config_{ts}.json`, `progress.jsonl`, `variability_{ts}.csv`, `result_{ts}.csv` and `calls_{ts}.jsonl`; it writes no `per_query_{ts}.csv` and no `query_vectors_{ts}.npz` (it has no image pipeline and no single pass).

### 5.9 Local cache

Every model call goes through one local cache, so repeated work (index rebuilds, smoke runs, replays, re-analysis) costs nothing and needs no network.

**Storage:** one SQLite file, `cache/cache.sqlite` (gitignored; the image index alone can reach a few GB).

```sql
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 30000;   -- per connection, set on open

CREATE TABLE IF NOT EXISTS cache (
  namespace TEXT NOT NULL,
  key       TEXT NOT NULL,   -- lowercase hex SHA-512 of the canonical request (128 chars)
  value     BLOB NOT NULL,
  PRIMARY KEY (namespace, key)
) WITHOUT ROWID;
```

**Namespace:** `<call type>/<model ID>`, for example `vlm/<pinned model>`, `embed_text/embed-v5.0-pro`, `embed_image/embed-v5.0-pro`, `rerank/rerank-v5.0-pro`, `local_embed/facebook/dinov2-large@<revision>`. Dropping everything for one model or call type is a single `DELETE ... WHERE namespace = ?`. If the model proxy is used, append its layer ID and epoch (`.../<layer>@<epoch>`) to the namespaces of HTTP API calls only, never to `local_embed/...`, following the proxy's rules for client caches. They come from `proxy.layer` and `proxy.epoch` in `config.yaml` (9.7), because the namespace must be known before any call; both null means no proxy, and setting only one is a `ConfigError`.

**Key:** SHA-512 over the canonical request: UTF-8 JSON with sorted keys and no whitespace, containing
- `cache_format` (an integer, starting at 1; bump it to invalidate everything),
- provider, API path, the resolved base URL (direct API, proxy or regional endpoint; as in the house cache) and the requested model ID,
- every parameter that can change the output (for example `input_type`, `dimensions`, `embedding_types`, truncation, `temperature`, `max_tokens`, `extra_params`); **not** `top_n` for pointwise rerank keys, because a partial hit sends fewer documents with a smaller `top_n` (it is included only under the whole-request fallback, section 2 item 8),
- the full prompt text (not only its version label) for VLM calls,
- inputs: text exactly as sent over the wire (for product documents, the capped `doc_text`, 3.2); images as the SHA-512 of the exact bytes sent (the materialised file, 3.6), never a file path,
- for rerank, the query, **one document text** and `max_tokens_per_doc` (one entry per pair, as in the house cache; section 2 item 8 confirms this is valid),
- for local models, the revision hash, dtype and preprocessing settings,
- `repeat_index` only for the caption variability calls (5.8).

The key builder is one function shared by all clients; nothing else computes keys.

**Value:** zlib-compressed UTF-8 JSON:

```json
{
  "cache_format": 1,
  "created_at": "2026-12-14T10:22:31Z",
  "request": { "...": "canonical request, image bytes replaced by their hash" },
  "response": { "...": "normalised response: caption text, ranked indices and scores, or vectors" },
  "model_id_returned": "...",
  "usage": { "...": "raw provider usage for this item, or null if only batch-level usage exists" },
  "batch": { "batch_id": "...", "batch_size": 96, "usage": { "...": "raw usage of the whole batch call" } },
  "proxy_expires": null
}
```

`batch.batch_size` is the number of items actually sent in that call (the unique misses in `read_write`, all `n_items_total` in `write_only`); a whole-request rerank entry stores the number of documents sent and the whole call's usage as both `usage` and `batch.usage`. Embedding vectors are stored as base64 of little-endian float32 arrays. The stored canonical request lets `bench cache verify` re-hash entries.

**Granularity:** one entry per item, not per API request. A batched embedding call is split into per-text or per-image keys, and a rerank call into per-(query, document) keys; on a partial hit, only the misses are sent (for rerank, only the unscored documents), and results are reassembled in input order. Batch composition therefore never affects hits. Under the rerank whole-request fallback (section 2 item 8), a rerank call is one entry and is never split. **Deduplication of identical inputs within one request** (for example two products with the same `doc_text` in A's top 100) is allowed only in `read_write` mode (index builds, smoke runs); in `write_only` mode the request is sent exactly as a real client would send it, all `n_items_total` items, and the cache simply stores one entry per key.

**What is cached:** successful responses only. HTTP errors, `invalid_response` and refused captions (`a_refused`) are **never** written to the cache. A caption truncated by `max_tokens` is a valid response and is cached.

**Modes** (set by the command, not freely by config):

| Mode | Reads | Writes | Used by |
|---|---|---|---|
| `read_write` | yes | yes | `index build` (main and open-weight variant indexes), the smoke run |
| `write_only` | no | yes | the measured live pass and its warm-up, for every call including open-weight variant query embeddings, and the caption variability run (latency, usage and repeated captions must come from real calls, and a cached vector must never turn a measured GPU embedding into a SQLite read) |
| `read_only` | yes | no; a miss is an error | `bench replay` |
| `off` | no | no | debugging |

`bench run` always uses `write_only` for measured queries; there is no flag to change this. Writes use `INSERT OR REPLACE`, so the latest response for a key wins; the run's own JSONL files remain the record of what a run used.

**Replay:** `bench replay --run <run_id>` recomputes rankings for an existing run (for example after a fix in search or aggregation code), with the cache in `read_only` mode. The replay's config must equal the source's snapshot in `models`, `defaults`, `dataset`, the `variants` blocks of the source run's active variants, `seed` and the prompt hash; inactive variants and every other section, `search` among them, may differ (v2.8.57, v2.8.60, v2.8.70). It loads indexes from the directories recorded in the source run's `run_config_{ts}.json`, through the integrity check of 4.8, and never recomputes `<cfg8>` (which would need the open-weight models loaded to resolve their revisions). **Replay takes query-side inputs from the source run, not from the cache:** the recorded `a_caption`, the recorded query vectors (`query_vectors_{ts}.npz` or `progress.jsonl`) and the recorded rerank scores (`result_{ts}.csv`). **Rerank scores in replay, per query** (with `pointwise_cache: true`): if A's top 100 holds the same set of products as in the source run, A+R and `a+r-fast` keep their recorded rankings and scores (`result_{ts}.csv`) and `r_billed` (`per_query_{ts}.csv`), and the cache is not read, so a cache purge cannot break a replay that changed only B or C. If the set changed, products still in it keep their recorded scores, and only products new to the top 100 need scores, from the cache or, with `--fill-missing-rerank`, from live calls; under token billing `r_billed` is rebuilt per slot (kept slots at the source call's `r_billed ÷ n_items_total`, new slots at their stored or live share), under search-unit billing by the billing rule over all 100 documents. This matters because a later live run with the same settings overwrites cache entries (`INSERT OR REPLACE`), and a slightly different caption or vector would otherwise leak into the replay. **Scope.** Offline replay covers changes in search, aggregation and anything else downstream of the recorded vectors, for B, C and A's retrieval. If a change alters A's top 100, A+R needs scores for (caption, document) pairs the source run never scored, and those are almost never in the cache; replay then aborts with the missing keys, unless `--fill-missing-rerank` is given, which scores the missing pairs live (cache `read_write`, prices and `--confirm-cost` required, 9.6), keyed from the recorded caption. Fill-in calls are logged in the new run's `calls_{ts}.jsonl` but never contribute latency. `r_billed` is reconstructed as a full live call (as in 5.2), and `r_billed_live` holds only the fill-in usage. When the source run had `a+r-fast`, fill-in covers both rerank models (missing pairs, or whole requests, for Pro and for Fast), and the estimate prices both. Under `pointwise_cache: false` (section 2 item 8) any change to A's top 100 misses the whole-request key, so fill-in counts, estimates and sends whole 100-document rerank requests instead of single pairs. `b_k_final`, `b_n_images_kept`, the variant `_k_final` and `_n_images_kept` columns and all rankings are recomputed; every `*_ms_*` column is copied unchanged from the source run. Scores can differ from the source run in the last bit when `search.faiss_threads` differs from the source run's: keep it equal to compare byte for byte. It writes a new run directory with the same artifact set, records `replay_of` in `run_config_{ts}.json`, and copies timings and usage unchanged (except `r_billed_live` and `v_a_r_fast_billed_live`, 5.2); replayed rankings never come with fresh latency numbers, and the report states that the run is a replay.

**Replay and failures.** Replay carries over the source run's failures. A stage that failed (`a_error`, `r_error`, `q_error`, and the variant columns `v_a_large_error`, `v_a_r_fast_error`) or was refused (`a_refused`, `v_a_large_refused`) in the source run keeps its original outcome, a miss for the systems that depend on it, and is not looked up in the cache. A needed rerank pair missing from the cache aborts the replay and lists the missing keys (for example after a cache purge). Replay writes into a temporary directory and renames it to `runs/<ts>/` only on success; if a fill-in call fails after all retries, replay aborts and leaves no run directory, while the cache keeps the pairs already scored, so a re-run continues from there. A replay's `calls_{ts}.jsonl` holds the source run's calls copied unchanged, followed by the fill-in calls with `phase = replay_fill`; `analyze` excludes `replay_fill` rows from connection and latency statistics and counts them in actual spend.

**Concurrency:** one writer process at a time; writes are committed per batch in one transaction. Readers can run alongside thanks to WAL. The rule is not enforced by a lock file; the 30 s `busy_timeout` makes a second process (a cache check during a build, say) wait for the lock instead of failing after Python's default 5 s.

**Not cached:** latency. Timings live only in the run files.

---

## 6. Statistics

Unit of analysis: the query. Every query is run through every system, so all comparisons are **paired**.

### 6.1 Metrics

| Metric | Per-query value | Aggregate |
|---|---|---|
| Hit@1 ("found it first") | 0/1 | Mean |
| Hit@5 ("found it in the first five") | 0/1 | Mean |
| Hit@10 ("found it in the first ten"; added after the runs, exploratory only, 6.5) | 0/1 | Mean |
| MRR@100 | Reciprocal rank | Mean |
| Hit@100 (A only, as A+R's ceiling) | 0/1 | Mean |
| Latency (total and per stage) | ms | Median, p95 |
| Cost | USD | Mean, reported per 1,000 queries |

Per query, a metric takes the system's ranking (at most 100 unique product IDs, best first) and the query's relevant set (the products of its group in the gallery, 3.5, never empty). A longer ranking, a duplicate product ID or an empty relevant set is an error, not a score. The first relevant rank is the 1-based position of the first relevant product within the top 100, empty on a miss; the reciprocal rank is its inverse, 0.0 on a miss. A failed or refused query is scored on an empty ranking, a miss in every metric.

**Metrics left out** (written down on 2026-12-16, after the runs). The customer needs one right product, not every matching listing, and most queries have few right answers: in the confirmatory run 508 of the 1,164 queries (44%) have exactly one relevant product and 1,069 (92%) have at most five.

- **Recall@k:** with one relevant product it equals Hit@k. With several it lowers the score of a system that found the product but not all its other listings, which is not the task. It would fit a shop that wants to show every version of a product.
- **Precision@k:** with one relevant product it cannot exceed 1/k (20% at k = 5), so it mostly reflects the size of the relevance group instead of the quality of the search.
- **nDCG@k:** its strength is graded relevance, and the relevance here is yes or no (3.5). With one relevant product it depends only on that product's rank, as the reciprocal rank does, with a discount that is harder to explain. It would become useful with graded labels, for example the exact version above another colour of the same product.

### 6.2 Confidence intervals: bootstrap

- **Percentile bootstrap,** 95%, `B = 10,000` resamples, seeded.
- Resample **query indices with replacement** and recompute the aggregate.
- For each system: CI for every metric in 6.1.
- For each **paired difference** reported (6.5): resample query indices once per replicate and apply the same indices to both systems, then compute the difference of aggregates. This keeps the pairing.
- For latency, bootstrap the median and p95 per system and the **median of the per-query paired differences**: in each replicate, `np.median(deltas[idx])` where `deltas = ms_a − ms_b` per query, never `np.median(a[idx]) − np.median(b[idx])` (the two are different estimands). Latency results go to `latency_comparison_{ts}.csv` (6.3), not to the house comparison file.
- **p95 caveat:** percentile bootstrap intervals for a tail quantile are unstable on skewed API latencies, more so with a few hundred queries. Report them, mark them in the appendix as approximate, and base no conclusion on a p95 interval alone.
- If an analysis uses more than one query per group (not the default), switch to a **cluster bootstrap** that resamples groups.

### 6.3 Paired significance tests

| Metric | Test |
|---|---|
| Hit@1, Hit@5 (and Hit@10, outside the families) | **Paired sign-flip permutation test** on the per-query 0/1 differences (the house test, section 10.2). For 0/1 outcomes, flipping signs only moves the discordant pairs, so this is the exact McNemar test up to Monte-Carlo error. Report the discordant counts in both directions. |
| MRR@100 | **Paired sign-flip permutation test** on per-query differences, statistic = mean difference, 10,000 random sign flips, two-sided, seeded. |
| Total latency | **Wilcoxon signed-rank test** on per-query paired differences, two-sided, over latency-eligible queries (5.6). Written to `latency_comparison_{ts}.csv`. |
| Cost per query | No test. Report the means and the bootstrap CI of the difference. |

**Rows outside a family** (exploratory, sensitivity) follow the house rule in both files: `in_family = false`, and `p_value_adjusted` and `significant` are empty.

**Two comparison files.** `comparison_{ts}.csv` keeps the house 14-column schema and its invariant `delta = value_a − value_b` (means), and holds only the accuracy metrics (`hit@1`, `hit@5`, `hit@10`, `mrr@100`). Latency has a different estimand, so it gets its own file, `latency_comparison_{ts}.csv` (schema in 10.4), where `median_a` and `median_b` are descriptive per-system medians and `delta` is the median of the paired differences. Holm is applied across rows of both files by one function (6.5). Wilcoxon runs with `zero_method`, `correction` **and** `method` pinned from config (`method = "asymptotic"`), so small test fixtures and large runs use the same normal approximation and no scipy default decides. The exploratory C vs B latency contrast is a row with `metric = search_ms`: `median_a = median(c_ms_search)`, `median_b = median(b_ms_search)`, `delta = median(c_ms_search − b_ms_search)` (the shared embedding time is not involved at all), and no `total_ms` or `_incl_retries` row for this pair, since local search never retries; its `n_common` is every query whose shared query-image embedding succeeded (`q_error` empty), retries included, because the embedding time does not enter `search_ms`; the report states that it compares local index scan time only. Like the house `Comparator`, `compare_latency()` short-circuits when every paired difference is zero (`p_value = 1.0`, no scipy call), since `wilcoxon` with `zero_method = "wilcox"` raises on all-zero input.

### 6.4 Wording for the Wilcoxon result

The signed-rank test checks whether the per-query differences are symmetric around zero (its estimand is the pseudomedian of the differences); it does not test whether median(A) equals median(B). The report must not say "the medians differ significantly". Use: "per query, B was faster than A in X% of queries; the median per-query difference was Y ms (95% CI ...); Wilcoxon signed-rank p = ..." X is shown with one decimal, and as "more than 99.9%" or "less than 0.1%" when one decimal would round a share that is not exactly 1 or 0 to 100.0% or 0.0%; only an exact 1 or 0 is shown as 100% or 0%. This holds wherever the report shows such a share (main section, appendix tables, sensitivity tables). The effect shown next to the p-value is the bootstrap CI of the median per-query difference.

### 6.5 Comparisons and multiple testing

All hypotheses are fixed before the run, on the primary query set with the `full` gallery. **Only that setting is confirmatory:** a measured run, or a replay of one, with `query_set = mvr`, `gallery = full` and the default `small` catalog resolution. **And only one run of it:** repeating the tests on a second run would be another chance to find a difference. `stats.confirmatory_run` holds the run ID of the first completed measured run of that setting; it is `null` until that run exists, and then any run of the setting qualifies. Once set, only that run and its direct replays (`replay_of` is its ID; a replay of a replay is exploratory) are confirmatory. On every other run (`small` gallery, spin or customer set, `original` resolution, smoke runs, a later run of the same setting, for example one with a variant) `analyze` builds no families: every contrast is exploratory (`in_family = false`, `p_value_adjusted` and `significant` empty), `--allow-degenerate` has nothing to act on, and the report shows effects and CIs only. `analysis_{ts}.json -> confirmatory` records which case applies.

The two families are controlled **independently**, each at family-wise alpha 0.05, not gated one after the other, so the chance of at least one false positive across both families together is at most 0.10; the report says so.

**Untestable family members.** Every member of a pre-registered family must have a real p-value. If a member has an empty paired set (`n_common = 0`, for example after heavy failures), `analyze` stops with an error naming the test, unless `--allow-degenerate` is given, in which case that member gets `p = 1.0` and the family size `m` stays unchanged. An all-zero-delta member gets `p = 1.0` (6.3) and also keeps `m` unchanged. Unlike the house FDR regime, degenerate rows are therefore never removed from a Holm family, since that would quietly change a pre-registered test. NaN never reaches the Holm function.

- **Primary family** (Holm-Bonferroni across 2 tests, family-wise alpha 0.05):
  1. Hit@1, A vs B.
  2. Hit@1, A vs C.
- **Secondary family** (Holm-Bonferroni across 6 tests): Hit@5, MRR@100 and total latency, each for A vs B and A vs C.
- **Hit@10 is never in a family.** It was added after the confirmatory run, so every Hit@10 contrast is exploratory, on that run too, and the loader refuses `hit@10` in `stats.families`.
- **Exploratory** (CIs only; no p-values anywhere in `report.md`, appendix included; the raw p-values stay in the CSV files with `in_family = false` for completeness): B vs C; A+R vs A, B and C; all optional variants; the `small` gallery; the spin and customer query sets; per-category breakdowns. For every active variant, `analyze` appends two contrasts automatically: the variant against the system it modifies (`a-large` vs A, `a+r-fast` vs A+R, `b-dinov2` and `b-siglip2` vs B) and the variant against A (skipped when that is the same contrast).

Report raw and adjusted p-values for both families; the secondary family spans rows of both comparison files (6.3). Implementation: the house `Comparator` produces raw p-values and CIs with an empty FDR family; Holm-adjusted p-values are applied afterwards per family by one function (section 10.2).

### 6.6 Reporting rules

- Always report the effect (difference with its CI) next to any p-value. A p-value alone never appears.
- Report the number of queries, the number of discordant pairs for each tested comparison, and any excluded queries with the reason.

### 6.7 Sample size check

`bench data prepare` prints and records in `prepare_meta.json` the number of usable measured query groups `N` and, for each assumed discordance rate `d` in `power.discordance_rates` (10%, 20%, 30%), the minimum detectable Hit@1 difference at 80% power and alpha 0.025 (the Holm threshold for the first primary test, conservative for both).

**Model.** For paired 0/1 outcomes, let `p10` be the share of queries where only the alternative is right and `p01` the share where only A is right. Then `d = p10 + p01` and the true difference is `delta = p10 − p01`, so `|delta| ≤ d`: a difference larger than the discordance rate is impossible.

**Exact power, no simulation.** The number of discordant queries is `M ~ Binomial(N, d)`, and given `M = m`, `n10 ~ Binomial(m, (1 + delta/d) / 2)`. The two-sided exact binomial (McNemar) test rejects for `n10 = x` when `min(1, 2 · BinomCDF(min(x, m − x); m, 0.5)) ≤ alpha`. So

`power(delta) = Σ_m P(M = m) · Σ_{x in reject(m)} P(n10 = x | m)`,

computed with `scipy.stats.binom`. The rejection region depends only on `m`, so precompute once, for `m = 0..N`, the largest `c_m` in `0 .. (m − 1) // 2` with `2 · BinomCDF(c_m; m, 0.5) ≤ alpha` (the range keeps the lower and upper tails disjoint). Where no `c_m ≥ 0` qualifies (every `m ≤ 6` at alpha 0.025, including `m = 0`), set the sentinel `c_m = -1`, for which the formula below gives exactly 0 (scipy returns 0 for both `binom.cdf(-1, m, θ)` and `binom.sf(m, m, θ)`) instead of failing on an empty maximum. Then `P(reject | m) = BinomCDF(c_m; m, θ) + BinomSF(m − c_m − 1; m, θ)` with `θ = (1 + delta/d) / 2`, and each grid point is one dot product over `m` (milliseconds for `N` in the thousands, no Monte-Carlo error, monotonic in `delta`). It stands in for the permutation test, which matches McNemar within Monte-Carlo error (6.3). For each `d`, scan `delta` from 0.5 percentage points to `d` in steps of 0.5 points, on an integer grid of basis points (`delta = j / 10000` for `j` = 50, 100, ..., `round(d × 10000)`, step `grid_step_pp × 100`), never by adding floats (repeated addition of 0.005 drifts past `d`, and `np.arange` drops the endpoint); use `θ = max(0.0, min(1.0, (1 + delta/d) / 2))`, because scipy returns NaN for a probability outside [0, 1] (for a `d` with more than four decimals the last point `round(d × 10000)` can lie up to half a basis point above `d`; it is evaluated with the clamp, and "no `delta` above `d`" in 9.4 means none beyond that rounding); `grid_step_pp × 100` must be a whole number, otherwise loading the config fails (9.7); the minimum detectable difference is the smallest `delta` with power ≥ 0.80. If none reaches 0.80, record `"unreachable"` for that `d`, which the JSON outputs store as `"mde": null, "reachable": false` (10.4); there is no other recorded form.

If the minimum detectable difference at `d` = 20% exceeds 8 percentage points, or is `"unreachable"`, state in the report that small differences could not be detected. `bench analyze` records the observed discordance rates in `analysis_{ts}.json`, and the report shows them.

---

## 7. Report

Generated by `bench report` into `runs/<run_id>/report/`.

### 7.1 `report.md`: main section (for a non-technical reader)

1. One paragraph: what was compared and why.
2. **Summary table** (numbers below are placeholders for layout only):

   | | Describe the photo, then search the text (A) | A plus reranking (A+R) | Search the catalog photos (B) | Match the photo to the catalog text (C) |
   |---|---|---|---|---|
   | Found the right product first | 41% (38–44%) | ... | ... | ... |
   | Found it in the first five | ... | ... | ... | ... |
   | Found it in the first ten | ... | ... | ... | ... |
   | Typical response time | 2.1 s | ... | ... | ... |
   | Slowest 5% of responses | ... | ... | ... | ... |
   | Cost per 1,000 searches | $... | ... | ... | ... |
   | Extra index needed | No | No | Yes (catalog images) | No (reuses A's) |

3. One sentence on each primary and secondary difference, in plain words, with whether it holds up statistically. "Holds up" means exactly the Holm-adjusted `significant` flag; the CI is shown as the size of the effect and does not override it (for latency, the Wilcoxon test and the median-difference CI measure slightly different things and can disagree near the edge). A+R is described as exploratory. On a run that is not confirmatory (6.5), every difference is described by its effect and CI only, without a verdict.
4. **Side-by-side examples:** for each example, the query photo, A's caption, the top 3 products (thumbnail of `image_ids[0]` at small resolution, `data/prepared/catalog_small/<image_id>.jpg`, which exists for every gallery product even when the main image was dropped; and `item_name` from `products.jsonl`) of A, B and C, and the correct product, shown as the query's own `product_id` from `queries_*.csv` (`mvr` and `spin`: "the listing the photo was made from"; `customer`: "the listing the photo was posted for"), with a note when its group has other listings.
   - **Selection rule (no cherry-picking):** queries with a transport failure (`a_error` or `q_error` set) are excluded from all buckets; they are reported in the appendix. Refused captions stay eligible and are shown as "[caption refused by the model]", since refusing is real behaviour of A; a system with no result for the query shows an empty "no result" slot instead of a top 3. `analyze` pre-joins everything the report shows into `summary.json -> examples` (10.4), since `report` reads no prepared data except image files. "Right" means `hit@1 = 1`, "wrong" means `hit@1 = 0`. Four buckets, processed in this order: B right and A wrong (3 examples), A right and B wrong (1), C right and A wrong (3), A right and C wrong (1). With a fixed seed, shuffle each bucket and take queries in order, skipping any query already chosen for an earlier bucket, until the bucket's quota is filled or the bucket is exhausted. This yields up to 8 distinct examples. Print the rule and the bucket sizes in the report.
5. **How each system maps onto a typical stack** (section 2 item 11): the search engine (Elasticsearch 9.5.x or 8.19.x behind Liferay) only stores vectors and runs the nearest-neighbour search; the application calls every model (VLM, embedding, rerank) itself.
   - A: the application captions the photo with the VLM and embeds the caption; one vector field holds the product documents' text embeddings.
   - A+R: as A, plus the application reranks A's top 100 with the reranker.
   - C: the same text vector field as A; the application embeds the query photo with the multimodal model and searches the existing text vectors.
   - B: as C, plus a second vector field holding the embedded catalog images.
6. A short "What this does not show" paragraph (section 8).

### 7.2 `report.md`: appendix (for technical readers)

- All metrics with 95% bootstrap CIs, per system and for every reported paired difference. A note says that Hit@10 was added after the runs and is exploratory. The main section (7.1) shows Hit@10 as a row of its table only ("Found it in the first ten"); its sentences on differences do not use it.
- Test results for the 8 pre-registered tests only (2 primary, 6 secondary; confirmatory runs only, 6.5): statistic, raw p, Holm-adjusted p, discordant counts. Exploratory rows show effects and CIs, never p-values (6.5).
- Latency per stage (median, p95, CIs, p95 marked approximate), ECDF plot of total latency per system.
- Token breakdown for A and A+R (`summary.json -> cost.token_means`, v2.8.50), cost table, one-time indexing cost table.
- A's Hit@100 next to A+R (the reranking ceiling).
- Results for variants. Runs on another gallery, query set or resolution, and later runs with a variant, are separate runs with their own `analyze` and `report`. The report introduces the links with one sentence that is true for every kind of run ("Related runs, each with its own analysis and report; none of their figures are used here:"); the main report lists them by run ID when `report --related-run <run_id>` is given (links only, no numbers copied: the ID is rendered as given, with a relative link to `runs/<run_id>/report/report.md`, and no file of the other run is read).
- Error, retry and refusal counts per system, with the sensitivity rows from 5.6.
- Sample size: usable groups, the exact minimum detectable difference per discordance rate (6.7), observed discordance rates.
- Per-`product_type` breakdown of Hit@1 for the 10 types most frequent among the run's measured queries (null types excluded; ties broken by type name ascending), exploratory, CIs only. A query's type is the `product_type` of its own `product_id` (from `queries_*.csv` and `products.jsonl`), not of other group members, whose metadata can differ.
- Caption variability (if run).
- The manifest summary (models, revisions, dimension, dates, host, prices date). `models.vlm` includes `extra_params` next to `temperature` and `max_tokens`; `models` also has one entry per variant of the run that calls an API, under the variant's ID, with its resolved settings: `a-large` the same fields as `vlm`, `a+r-fast` `provider` and `model_id`. Open-weight variants are in `resolved_models`; on a run with one, `prices` also has `gpu` (`type`, `price_per_hour`), and the cost section says which machine the GPU seconds were measured on (`gpu.type`, `gpu.device`) and which one they are priced as.

### 7.3 Other outputs

- `examples.html`: a self-contained page with the side-by-side examples (inline thumbnails), for use in slides.
- `summary.json` (written by `bench analyze`, 9.3; `report` only reads it): all numbers in the report, machine-readable.
- Plots as PNG and SVG: Hit@1, Hit@5 and Hit@10 with CI error bars, latency ECDF, cost per 1,000 queries.

---

## 8. Limitations (state them in the report)

- **Domain:** ABO is household products, not industrial parts. Real parts catalogs have more near-duplicates (sizes, thread pitches) that a caption cannot tell apart, so A's accuracy here is likely optimistic for parts.
- **Contamination:** Amazon listings are probably in VLM training data, which may favour A. Treat A's results as an upper bound.
- **Query photos** (the text depends on the run's query set, in the main section and in the appendix; an unknown query set is an error):
  - `mvr`: "The test photos are computer renders of the catalog products' 3D models, not photos taken by customers. A render shows the product sharp and fully visible, with the shape, colours and textures of its 3D model, and seldom a readable label or brand name. This probably flatters searching the catalog photos (B) and handicaps describing the photo (A), so B's lead over A may be smaller with real customer photos. The spin set (real studio photos) is a partial check, in a run of its own."
  - `spin`: "The test photos are studio photos of the products on a turntable, not photos taken by customers: evenly lit, sharp, without clutter, and close in style to the catalog images, but taken from a side angle (45 to 135 degrees from the start of the turntable sequence); which side of the product that shows is not documented. The similar style probably flatters searching the catalog photos (B), the unusual angle may work against it."
  - `customer`: "The test photos were posted by customers with their Amazon reviews. They were checked by an AI model before any search, and only photos in which the product can be recognised were kept, so the set is easier than everything customers would send. People who photograph a product for a review already own it and often show it in use or in its packaging; someone searching for a product may photograph it differently. The photos are public and may be in the training data of the models." The share of rejected photos is in `docs/data-notes.md` and in `results/README.md`.
- **Captions are not repeatable.** "Current vision-language models of the major providers no longer offer a temperature setting, so the same photo gets a differently worded caption on each call, and A and A+R can return a different first product. The caption variability section shows how much, when it was measured."
- **Re-listed copies count as wrong.** Another listing of the same product that is not in its relevance group (for example a "(Renewed)" listing) is scored as a miss for every system.
- **Catalog text is rich** (brand, model, bullet points). Many real catalogs have only part numbers and terse specs, which would hurt A, A+R and C.
- **One embedding model** for all main systems. Other models will give other numbers; the point of the benchmark is the method, not the leaderboard.
- **Latency depends on the host, region and provider load** on the day of the run.
- **Catalog images are small by default** (long side at most 256 px), which may limit B.
- **Small catalog images handicap `b-siglip2`** (only when `b-siglip2` is in `manifest.variants`, directly after the previous item): "The model expects 384 px images. At the default `small` resolution the catalog images (long side at most 256 px) are enlarged to that size, which adds no detail, while the query photos are reduced to it. Its accuracy may be higher with larger catalog images."
- **The systems index their catalog differently** (one vector per image with max-sim for B, one text vector per product for A, A+R and C), as each would in a typical implementation (3.2).
- **Query count is limited** (the text depends on the run's query set). `mvr` and `spin`: "by the number of ABO groups with 3D models. Small accuracy differences may be undetectable." `customer`: "to one photo per relevance group and about 1,000 photos in total. Small accuracy differences may be undetectable." (6.7)
- **Open-weight variant costs are a range** (5.4) and depend on traffic.

After the list, the report states the licence of the ABO data (2 item 1). With the query set `customer` a second paragraph follows: "The query photos come from the Amazon Reviews 2023 dataset (McAuley Lab, UC San Diego), which states no licence. The rights stay with the people who took the photos. They are used here for research only; the photo set is not redistributed, and only the few examples above are shown."

---

## 9. Implementation

### 9.1 Stack

Follow `TensorOpt/search-rag-evaluation` (section 10):

- Python 3.11 or later, **hatch** for environments and scripts (`eval` environment for commands, `dev` for `pytest`, `ruff`, `mypy`), the same CI jobs (unit tests, lint, type check), as a GitHub Actions workflow `.github/workflows/ci.yml`.
- Dependencies: `numpy`, `scipy>=1.13` (the `asymptotic` method name of `scipy.stats.wilcoxon`), `pyyaml`, `faiss-cpu`, `pillow` (pinned exactly, since prepare's byte-identical images depend on its JPEG encoder), `imagehash` (pinned exactly), `matplotlib`, `jinja2` (report HTML).
- **No provider SDKs.** All API calls go through `HttpClient.post_json`, the house `_post_json` with retries rebuilt as a class on stdlib `http.client` with persistent connections (one pool per instance) instead of `urllib` (10.3).
- Config as YAML with `${VAR}` secrets, resolved into frozen dataclasses, as in the house `config.py`, with one change: a secret-named key must still be a `${VAR}` placeholder (a literal is a `ConfigError` at load), but the dataclass keeps the variable name and the value is read from the environment only when a connector first uses it; a missing variable is then a `ConfigError` naming it. Commands that call no model therefore need no API keys. Commands use `argparse`.
- `torch` and `transformers` only as an optional dependency group for the open-weight variants, with both versions pinned (3.6, 4.6). On macOS the `gpu` environment must hold one OpenMP runtime: a post-install command of the environment replaces `faiss/.dylibs/libomp.dylib` with a link to `torch/lib/libomp.dylib`, and fails if either file is missing. The shared copy does not change results: at the same thread count, scores and rankings are byte-identical to the `eval` environment.
- Copy the house `CLAUDE.md` conventions section into this repo's `CLAUDE.md` (no float equality, exhaustive branching on enumerated values, declare the interface a class implements, move with certainty, logging not `print`, narrow exception handling).

### 9.2 Layout

Mirrors the house layout; "(house)" marks a module copied from `search-rag-evaluation` and adapted (section 10).

```
config.yaml             # models, seeds, gallery, query set, sizes, stats (house config style)
prices.yaml             # prices with date and source URL; traffic scenarios
config/doc_template.txt
prompts/caption_v1.txt
benchmark/
  common/
    models.py           # (house) ScoredDoc, RankedResult; plus ImageQuery, Product, CallRecord
    protocols.py        # (house) Searcher, Reranker, Embedder, RerankClient; plus ImageEmbedder (embed_image_queries, embed_image_documents), Captioner
    ranking.py          # (house) rerank_local, tie-break rule
    cache.py            # (house) DiskCache, _serve_cached, caching decorators; namespaced schema and modes (5.9)
    logging_setup.py    # (house) unchanged
  datasets/
    abo.py              # shared selection rules of fetch and prepare: listings, groups, gallery predicate, render and spin picks
    layout.py           # raw layout, bucket keys and manifest vocabulary (one home)
    fetch.py            # bench data fetch: listings, downloads, extraction, manifest (3.1)
    tar_index.py        # member index of the render archive (3.1)
    prepare.py          # bench data prepare: gallery, groups, queries, spin set (3.2 to 3.7)
    customer.py         # bench data customer: candidates, labels, query set (3.8)
    documents.py        # document text (3.2)
    images.py           # image normalisation and encoding (3.6)
  providers/
    inference.py        # (house) HttpClient.post_json, CohereEmbedder, CohereReranker; plus image embedding and the VLM connector
    local_image.py      # open-weight variants (optional dependency group)
  index.py              # FAISS build and load, integrity checks, build log (4.8, 5.5)
  search.py             # exact search with tie-safe cut-off, B's adaptive k, FAISS threads (4.1, 4.4, 5.3)
  pipelines.py          # caption pipeline (A, A+R), image pipeline (B, C)
  evaluation/
    metrics.py          # hit@k, reciprocal rank, first relevant rank (new)
    stats.py            # (house) Comparator; plus metric list, Holm, median CI, power check
  io_csv.py             # (house) writers and secret redaction; plus per_query and calls writers
  config.py             # (house) loader, ${VAR} secrets, ConfigError
  runner.py             # live pass, interleaving, timing, persistence, replay
  report/               # tables, plots, examples, templates
scripts/                # one module per command (9.3), exposed as hatch eval scripts
tests/
docs/
  data-notes.md         # findings from section 2
data/                   # gitignored; raw/ and prepared/ (3.7)
cache/                  # gitignored; cache.sqlite
logs/                   # gitignored; run_{ts}.log
indexes/                # gitignored; one directory per index: FAISS file, index_map.csv, index_meta.json, build_log.jsonl
runs/                   # gitignored
results/                # committed copies of the final reports, settings and statistics; README.md with the image credits
verify/                 # gitignored (paths.verify_dir); verify outputs, summarised in docs/data-notes.md
```

### 9.3 CLI and artifact ownership

Each command is a module under `scripts/`, exposed as a hatch script in the `eval` environment (as in the house repo); the names below are the logical commands. Variant IDs: `a-large`, `a+r-fast`, `b-dinov2`, `b-siglip2`.

```
bench data fetch [--allow-large-fetch]
bench data fetch-probe [--levels N...] [--duration S]   # 3.1; free; finds the best http.fetch_workers
bench data prepare
bench data customer --fetch N | --build             # 3.8; free; customer photo query set
bench index build --index text|image --gallery full|small-mvr|small-spin [--variant b-dinov2|b-siglip2] [--confirm-cost]
bench run [--query-set mvr|spin|customer] [--gallery full|small|small-mvr|small-spin] [--variant ID]... [--estimate-from <smoke_run_id>] [--confirm-cost]
bench verify cross-modal                         # section 2 item 7; standalone, before any index; cache off
bench verify rerank-pointwise [--model ID]...   # section 2 item 8; standalone, before any index; cache off
bench run --smoke [--gallery full|small|small-mvr] [--variant ID]...   # always the 20 MVR smoke groups; small = small-mvr; cache read_write
bench run --variability <run_id> [--confirm-cost]   # 5.8
bench run --resume <run_id>                # 5.7; inherits the run's cost approval (9.6)
bench run --materialize <run_id>           # rebuild CSVs from progress.jsonl
bench replay --run <run_id> [--fill-missing-rerank --confirm-cost]   # 5.9
bench analyze --run <run_id> [--variability-run <run_id>] [--allow-high-failure-rate] [--allow-degenerate]
bench report --run <run_id> [--related-run <run_id>]...
bench cache stats
bench cache purge --namespace <ns>
bench cache verify [--sample N]
```

- **Invalid combinations fail at once** with a config error: `--query-set`, `--gallery` or `--variant` with `--variability`, `--resume` or `--materialize` (they take all three from the source run; otherwise `--query-set` and `--gallery` default to `defaults.query_set` and `defaults.gallery`); `index build --index text` with any `--variant`; `index build` with `--variant a-large` or `a+r-fast` (they need no index); `--variant a-large` while `variants.a-large.model_id` is null; `--gallery small-spin` with `--query-set mvr` or the reverse; `--query-set customer` with any gallery but `full` (3.8); `--smoke` with `--query-set spin` or `customer`, or `--gallery small-spin`; `--confirm-cost` or `--estimate-from` with `--smoke` or `--materialize`; `replay --confirm-cost` without `--fill-missing-rerank`; `--variability` with `--estimate-from` or `--smoke`; `analyze` on a run with an untestable family member without `--allow-degenerate` (6.5); `analyze --run` given a run whose `run_mode` is `variability` (it belongs in `--variability-run`); `replay --run` given a variability run or a run with `materialized: false`.
- `--variant` (repeatable) adds that variant to every query in the same pass, so variants are paired with the main systems on the same queries; scheduling is in 5.1 (`a+r-fast` inside the caption pipeline, the others as their own pipelines). The latency warm-up (5.3) runs every active pipeline, variants included, so local GPU kernels are warm before the first measured query. Variant indexes must be built first (`index build --variant`).
- The verify commands exit non-zero when their check fails (`passed` or `pointwise_passed` false), after writing their JSON file and printing the summary. A proxy cache hit (`is_proxy_cache_hit`, 5.3) on any verify request aborts the command with exit 1 before any JSON file is written.
- Index directories are named `<index>-<gallery>-<resolution>-<model>-<cfg8>`, where `<model>` has every `/` replaced by `--` (`facebook--dinov2-large`) and `<cfg8>` is the first 8 hex characters of the SHA-256 of the canonical JSON of every index-relevant setting (model ID and revision, dimension, input type, `doc_char_cap`, `doc_byte_cap`, the template hash, preprocessing, gallery). Example: `image-full-small-embed-v5.0-pro-3fa2c19e`; text indexes omit the resolution.

**Who writes what.** No command writes another command's outputs; `analyze` never modifies run files, and `report` never computes statistics.

| Command | Reads | Writes |
|---|---|---|
| `data fetch` | S3 | `data/raw/`; `logs/data_fetch_{ts}.log` |
| `data fetch-probe` | S3 (512-byte `Range` reads of the render archive) | `logs/fetch_probe_{ts}.log` only |
| `data prepare` | `data/raw/` | `data/prepared/` (3.7); `logs/data_prepare_{ts}.log` |
| `index build` | `data/prepared/`, cache, `prices.yaml` (budget guard) | `indexes/<index_id>/`: `index.faiss`, `index_map.csv`, `index_meta.json`, `probe_log.jsonl`, `build_log.jsonl`; cache entries; `logs/index_build_{ts}.log` |
| `run` (all modes) | `data/prepared/` (never `groups.csv`), `indexes/`, cache, `prices.yaml` (budget guard) | `runs/<ts>/`: `run_config_{ts}.json`, `progress.jsonl`, then `per_query_{ts}.csv`, `result_{ts}.csv`, `calls_{ts}.jsonl`, `query_vectors_{ts}.npz` (variability runs: `variability_{ts}.csv` instead of the per-query and vector files, 5.8); `logs/run_{ts}.log`; cache entries |
| `verify cross-modal` | `data/prepared/products.jsonl`, `queries_mvr.csv` and its query images, `prices.yaml` if set; cache off | `verify/cross_modal_{ts}.json`; `logs/verify_cross_modal_{ts}.log`; a Markdown summary on stdout |
| `verify rerank-pointwise` | `data/prepared/products.jsonl` and `queries_mvr.csv`, `prices.yaml` if set; cache off | `verify/rerank_pointwise_{ts}.json`; `logs/verify_rerank_pointwise_{ts}.log`; a Markdown summary on stdout |
| `replay` | source run, `data/prepared/`, `indexes/`, cache (read only; read and write with `--fill-missing-rerank`, which also reads `prices.yaml`) | a new `runs/<ts>/` with the same files as `run`; cache entries only with `--fill-missing-rerank`; `logs/replay_{ts}.log` |
| `analyze` | materialised run files, `data/prepared/groups.csv`, `products.jsonl` and the run's `queries_<query_set>.csv` (query image paths for the examples), the `index_meta.json` files named in `run_config_{ts}.json`, `prices.yaml`, optional variability run | in the run directory: `metrics_{ts}.csv`, `comparison_{ts}.csv`, `latency_comparison_{ts}.csv`, `analysis_{ts}.json` (common subset sizes, degenerate rows, families, Holm results, cost tables, observed discordance, caption variability), `summary.json`; `logs/analyze_{ts}.log` |
| `report` | `summary.json` and the example images in `data/prepared/` | `runs/<ts>/report/` (rewritten whole): `report.md`, `examples.html`, `assets/` (copies of the example images), `plots/*.png`, `plots/*.svg`; `logs/report_{ts}.log` |
| `cache *` | cache | cache (purge only); `stats` and `verify` print a Markdown summary on stdout |

### 9.4 Tests (must pass before the first full run)

- `metrics`: hit@k, reciprocal rank and first-relevant rank on hand-made rankings, including no-hit cases and multiple relevant products per group.
- `stats`:
  - Copy the house `tests/unit/evaluation/test_stats.py` cases that still apply (determinism, degenerate rows, common subset, estimand consistency), adjusted to this repo's metric list.
  - For 0/1 per-query differences (N = 300 and N = 1,000, several discordance patterns), the permutation p-value with B = 10,000 agrees with the exact two-sided binomial (McNemar) p-value on the discordant pairs within `abs(p_perm − p_exact) ≤ 0.015` (about three Monte-Carlo standard errors).
  - The estimand-consistency test applies to `comparison_{ts}.csv` only. For `latency_comparison_{ts}.csv`: `delta` equals `np.median(ms_a − ms_b)` over eligible queries, the CI comes from `np.median(deltas[idx])`, and a constructed case where `median(a) − median(b) ≠ median(a − b)` confirms the latter is used.
  - Power check: the exact formula agrees with a 20,000-draw simulation within 0.01 for N = 500, d = 0.2, delta = 0.06; power is monotonic in `delta`; with `d` = 0.10 no `delta` above 0.10 is evaluated; a tiny `N` (for example 20) records `"unreachable"`; with `d = 0.30` the grid ends exactly at `delta = 0.30` and θ never exceeds 1; `c_m = -1` for every `m ≤ 6` at alpha 0.025, and `c_7 = 0`.
  - Wilcoxon is called with the pinned `method`; a fixture with N = 30 and one with N = 400 both use the asymptotic method.
  - Sign-flip permutation test: on a symmetric toy example p is about 1; on a strongly shifted example p < 0.01; identical results for the same seed.
  - Paired bootstrap: same seed gives identical CIs; a CI for a constant difference has zero width.
  - Holm adjustment matches a hand-computed example for both families.
  - A primary-family member with `n_common = 0` makes `analyze` fail; with `--allow-degenerate` it gets `p = 1.0` and `m` stays 2.
- `data` (prepare, on a small fixture of ABO-shaped files):
  - Language rule: tags `en_GB` and `en_IN` pick `en_GB`; `en_US` wins whenever present; bullets come only from the winning tag, in source order, without duplicates; a listing whose `item_name` has no English tag is excluded.
  - The character cap cuts at a code-point boundary (a multi-byte character at the cut is not split) and sets `doc_capped`; a document of 2,000 three-byte characters is cut to at most `doc_byte_cap` bytes, also at a code-point boundary.
  - A product with one unreadable and one valid image keeps the valid one; a product with no valid image is dropped from both galleries and the text index, and both drops appear in `exclusions.csv`.
  - Running prepare twice gives byte-identical files; the run sends a query image's bytes exactly as materialised (its SHA-512 matches `queries_*.csv`).
  - Yaw from frame index: frame 6 of 24 has yaw 90°.
  - `derive_rng` gives identical draws in two separate processes started with different `PYTHONHASHSEED` values; no module calls the built-in `hash()` for seeding (a lint test greps for it).
  - With `max_queries = 10` and a fetched slice of 13 groups of which 5 fail, prepare stops at the slice end with 8 spin queries and a warning, and reads no frame outside the slice.
  - Gallery membership of `full` is identical whether or not originals were fetched.
  - Every MVR query's `product_id` is in `products.jsonl`: in a group whose first seeded listing fails the gallery filters, the next listing with a render is used.
  - Template: a listing without brand and with only `model_number` renders no "Brand:" clause, "Model: <number>", and no double periods.
  - An RGBA image with a transparent background becomes white, not black; an EXIF-rotated original is upright after preparation; a CMYK small image is re-encoded, not hard-linked.
  - Latency eligibility: a rerank retry removes the query from A+R's latency set only; A vs B and A vs C keep it; `n_common` is the pairwise intersection.
  - Document text: two bullets "Oak frame." and "Easy assembly" render as "Oak frame. Easy assembly."; a decomposed accent at the cut position is not split after NFC normalisation.
  - `batch_size` stored on cached items equals the unique items sent in `read_write` mode (70 of a 96-item chunk with 26 hits), and the shares sum to the batch usage; a `write_only` rerank request of 100 documents with one duplicate stores 99 entries, each with `batch_size = 100`.
  - `Retry-After: 3600` with a 60 s timeout ends retries at once; an HTTP-date `Retry-After` is parsed.
  - Invalid CLI combinations of 9.3 fail before any work (including `replay` of a variability run); `search.overfetch: 0` and `stats.power.alpha: 1.0` are `ConfigError`s.
  - Spin set: two products of the same group with spin sequences yield one query; `small-mvr` contains every group of `queries_mvr.csv` and `small-spin` every group of `queries_spin.csv` plus the MVR warm-up groups; the spin set never exceeds `max_queries`, and fetch downloads frames only for the oversampled group selection.
  - Fetch selection: `select_candidates_for_fetch()` needs only metadata, listings and small images; originals are selected only for listings in candidate groups; a listing of 2,500 keys is read completely across three `ListObjectsV2` pages; an interrupted download leaves only a `.part` file and is resumed.
  - Reserved groups are drawn after filtering: with 5 unusable validation groups, warm-up and smoke still get 20 queries each.
  - The index hash changes when `products.jsonl` gallery content changes (for example after prepare with another seed), and `run` refuses the stale index.
  - An image valid in `small` but too narrow in `original` stays valid; a gallery prepared at `original` uses its small file instead and records the fallback, and its `original` row points to the small file.
  - Pipeline order does not depend on the order of `--variant` flags.
  - A measured run sends all 100 rerank documents even when two have identical `doc_text`.
  - pHash: when the first chosen frame is rejected, another eligible frame is used; the group is dropped only when every frame of every spin product in it is rejected, and rejected frames appear as `<product_id>:<frame_index>`.
  - Fetch manifest: a gallery switched to `original` without re-running fetch makes prepare fail; an original listed as `absent` falls back to its small file; prepare reproduces fetch's render picks from the saved listings with the network disabled.
  - An `absent` render makes prepare try the next listing and records reason `absent`; a bare `en` tag is used only when no `en_*` tag exists.
  - A lone listing outside MVR groups with an unshared `spin_id` is `single-<product_id>`; two listings outside MVR groups that share a `spin_id` form one `turntable-<spin_id>` group and yield at most one spin query; a `spin_id` shared by two MVR groups leaves both groups unchanged; an excluded (non-English) listing never changes a group.
- `data`: no query image appears in the gallery (pHash check for the spin set); every query has at least one relevant product in each gallery size; all systems' galleries contain the same product IDs; reserved warm-up and smoke groups never appear in the query set.
- `index`: loading fails on a changed map, a changed index file, a row-count mismatch, or a model/dimension/preprocessing/gallery mismatch with the run config; a rebuild from the same inputs gives an identical map.
- `pipelines`:
  - B's adaptive k returns 100 unique products when one product owns more than 1,000 of the top images (synthetic index).
  - B and C use the same query vector object (one embedding call per query).
  - A+R reorders only A's top 100 and never introduces a product outside it.
  - The SigLIP2 feature is a 2D float tensor taken from `pooler_output` (not the output object); a reconnect inside `HttpClient.post_json` keeps the call type's timeout on the new socket.
  - Pad-to-square (variants only) keeps the whole object for a 4:1 test image, and the tensor passed to DINOv2 is 224 × 224 (SigLIP2: 384 × 384).
  - Query vectors are L2-normalised client-side: a stubbed embedding returning a vector of norm 3 gives the same ranking as its unit-norm version.
  - B product boundary: images tied at the k-th score and belonging to a product with a smaller `product_id` than the 100th product are kept, and that product enters the top 100.
  - Cut-off ties: with 130 identical catalog vectors and k = 100, the kept entries are the 100 smallest entry IDs, and the over-fetch doubles until the tie is covered. With an index of 80 identical vectors and k = 100, the loop stops at `ntotal` and returns 80 results with no `-1` entries.
  - `a+r-fast` is always scheduled after A's search inside the caption pipeline; `rerank_order` alternates as the seed dictates; a failing Pro rerank call does not prevent the Fast call, and the reverse.
- `cache`:
  - The same request with dictionary keys in a different order gives the same key; changing any output-affecting parameter, the prompt text, the model ID or one byte of an image gives a different key.
  - `write_only` never reads: with a pre-filled entry, the stubbed client is still called and the entry is replaced.
  - `read_only` raises on a miss and never calls the client.
  - A batch of 10 texts with 4 cached sends exactly the 6 misses and returns all 10 vectors in input order.
  - A rerank call over 100 documents with 30 (query, document) pairs cached sends only the 70 unscored documents and returns 100 scores aligned to the input order.
  - Float32 vectors round-trip bit-exactly through the value encoding.
  - `cache verify` detects an entry whose stored request no longer matches its key.
  - Caption variability calls with different `repeat_index` values get different keys.
- `run`, with stubbed clients:
  - `bench run` cannot be started in any cache mode other than `write_only` for measured queries.
  - With 3 of 50 stubbed queries failing for B and C, the run materialises every artifact and exits non-zero; `analyze` refuses it without `--allow-high-failure-rate`; the failed rows in `query_vectors_{ts}.npz` are all NaN.
  - HTTP client: a 3 MB 200 response is read in full without evicting the connection; an `ssl.SSLEOFError` on a reused connection before any response bytes triggers the transparent resend.
  - A smoke run with one `http_500` failure is materialised with `estimate_eligible: false` and is never chosen by the budget guard; so is a smoke run with all 20 queries refused; a smoke run stopped by `empty_output` exits non-zero.
  - HTTP client: two consecutive calls to the same stub host use one TCP connection (`connection_reused` true on the second); a stub TLS server that delays its handshake by 500 ms adds nothing to the first call's `ms`; two call types with different timeouts on one stub host each run under their own socket timeout; a connection idle for `timeout=` minus 0.5 s is replaced before the timer; a connection the stub server closed while idle is detected before the timer and replaced (`connection_reused = false`, attempts 1, query stays latency-eligible); a connection that receives a post-handshake TLS record while idle (for example a key update sent by `openssl s_server` with its `k` command; the test is skipped if the `openssl` binary is missing) is kept and reused (`connection_reused` true); a close that is only noticed after sending triggers one immediate resend with `stale_reconnects = 1` and no failed attempt; a 500 response with a body is fully drained and the next request on the same connection succeeds; a 429 with `Retry-After: 6` waits about 6 s despite `backoff_cap_s = 4`.
  - Truncated `progress.jsonl`: a half-written final line is discarded with a warning on `--resume` and `--materialize`; a corrupt earlier line aborts.
  - A run killed after the warm-up and 5 measured queries, then materialised with `--materialize`, has all 20 warm-up queries' calls in `calls_{ts}.jsonl` with `phase = warmup`; a resume adds a second set with `session = 1`.
  - `query_vectors_{ts}.npz` loads with `allow_pickle=False` and has the variant array names of 10.4.
  - An empty caption with a normal stop gives `a_refused`; an empty caption stopped at `max_tokens` gives `a_error = empty_output`; neither calls the embedding API.
  - A first smoke-run rerank call over 100 documents with one duplicated `doc_text` sends 99 (`n_items_sent = 99`), and `r_billed` under token billing equals the live usage × 100/99.
  - Partial rerank hit with 30 of 100 pairs cached: `n_items_total = 100`, `n_items_cached = 30`, `r_billed` equals the full-call figure under both billing units, `r_billed_live` the 70-document call.
  - A refused caption gives `a_embed_attempts = 0` and `r_attempts = 0`, writes nothing to the cache, and makes the query ineligible for primary latency; a retry inside `a-large` alone leaves eligibility unchanged.
  - Resume: a run interrupted after 7 of 20 stubbed queries and resumed produces the same `result_{ts}.csv` and the same non-timing columns of `per_query_{ts}.csv` as an uninterrupted run, the same `pipeline_order` and `search_order` per query, and `session` 0 or 1 as appropriate; no CSV exists before materialisation; resume aborts if the config hash differs.
  - A variability run interrupted after 4 of 10 queries (12 repeats written) resumes from the next (query, repeat) pair; a verify command whose check fails exits non-zero after writing its JSON file; a Gemini fixture with `thoughtsTokenCount` gives `a_vlm_output_tokens` = candidates + thoughts.
  - `analyze` on a fully cached smoke run writes `summary.json` with null latency values and null `share_fresh`, and no NaN; `v_b_dinov2_gpu_seconds` stays filled on that run; a spin or smoke run has `confirmatory: false`, no families and power for its own query count.
  - HTTP client: a response cut short mid-body raises `IncompleteRead`, which is retried as `connection` after the connection is evicted; a download stream that ends short is retried and resumed with `Range`.
  - `run` refuses to start when `prepare_meta.json` records different caps from `config.yaml`.
  - VLM connectors: a Gemini fixture with a `"thought": true` part and an Anthropic fixture with a `thinking` block yield captions without the reasoning text; a Gemini prompt-level block without `candidates` gives `a_refused`; the Gemini request URL never contains the API key.
  - Refusal mapping: a fixture response per supported provider (content filter, refusal stop reason, safety finish reason, empty caption) sets `a_refused`; a `max_tokens` stop sets `a_caption_truncated` and not `a_refused`.
- `replay`: a change that alters A's top 100 aborts without `--fill-missing-rerank` and lists the missing pairs; with it, only the missing pairs are scored live and no latency changes. A source run with one failed query embedding and one refused caption replays without cache lookups for those stages and keeps them as misses; after a second live run overwrites the cached caption with a different text, replay of the first run still uses the first run's caption and vectors; a rerank pair needed by a changed top 100 and missing from the cache aborts the replay with the key listed; after a cache purge, a replay that changes only B's aggregation succeeds and reads no rerank pair, and has `r_billed_live = 0.0` on every row.
- `analyze`: `metrics_{ts}.csv` has exactly one row per (system, measured query), built from the full query list in `per_query_{ts}.csv`; a failed or refused query gets `hit@1 = 0`, `hit@5 = 0`, `hit@10 = 0`, `hit@100 = 0`, `mrr@100 = 0.0`, empty `first_relevant_rank`, `n_results = 0`, so the `Comparator` counts it as a miss instead of dropping it from the common subset.
  - A clean query has 1 attempt for every call and is included in the latency analysis.
  - A VLM call that returns 429 twice then succeeds gives `a_vlm_attempts = 3` and `a_embed_attempts = 1`, latency fields from the last attempt only, exclusion from the primary latency analysis and inclusion in accuracy.
  - A refusal gives `a_refused = true` and a miss for A and A+R.
  - A failed query-image embedding gives a miss for both B and C.
  - `PIN_BEFORE_RUN` blocks `run` (and the smoke run) but not `index build`; `output_dimension: null` blocks both.
  - `index build` on a complete, matching index exits 0 and leaves `index_meta.json` byte-identical.
- `index` build log, with a stubbed embedding client:
  - A build whose items are all cached already (zero API calls) reports a from-scratch cost equal to the sum of batch shares, with no division by zero.
  - A batch failing with a non-retryable error aborts the build: no `index.faiss`, no `index_map.csv`, no final `index_meta.json`; cache entries of earlier batches remain.
  - A build interrupted after half the batches and then resumed appends to the same `build_log.jsonl` with `session = 1`, and the paid cost equals the sum over both halves; a session with one 2.2 s call adds 2.2 s to `wall_s_total`, not 0.
  - Items pre-filled in the cache from outside the build are counted in the from-scratch cost (from stored per-item usage, or the per-item average when only batch usage exists) and not in the paid cost.

### 9.5 Run order

1. Section 2 checks, written up in `docs/data-notes.md`; `bench data fetch` and `bench data prepare`; `bench verify cross-modal` (section 2 item 7); `bench verify rerank-pointwise` (section 2 item 8: it uses product titles from `products.jsonl` as queries and `doc_text` as documents, so it needs no VLM and no index).
2. Build the `small-mvr` gallery indexes (cheap) and then the `full` ones; record indexing cost. This does not need the VLM.
3. Pin the VLM in `config.yaml` and its price in `prices.yaml`.
4. `bench run --smoke --gallery small` on the 20 reserved smoke groups; inspect captions and rankings by eye; any `empty_output` means fixing the VLM settings first. Check the fresh connections per host in the run diagnostics (5.7): without idle expiry they are about one per host (its first call); a count close to the number of calls means healthy connections are being replaced (5.3), which must be fixed before the measured run. Then run `analyze` and `report` on the smoke run as an end-to-end check; with `is_smoke` set, the report is headed as a smoke run (20 queries, no conclusions; nothing confirmatory, 6.5).
5. Full primary run (MVR queries, `full` gallery).
6. Optional: spin set, `small` gallery, variants, caption variability.
7. `analyze`, then `report`. If search or aggregation code changes after the run, use `replay` instead of a new live pass.

### 9.6 Budget guard

- **Prices first.** `index build` and every `run` mode check that `prices.yaml` has non-null entries for every model the command will call (the embedding model; for `run` also the pinned VLM, the reranker and API-based variant models, under their exact model IDs). Open-weight variants (`b-dinov2`, `b-siglip2`) are checked against `prices.yaml -> gpu` (`type` and `price_per_hour`), not under `models`. `type` names the machine the price is for, which need not be the machine that runs: for an owned machine the owner sets the rental price of a comparable one as a reference price. A missing or null entry stops the command before any paid call, with the missing keys listed; `image_input` of the embedding model is required by `index build --index image` and by every `run` (B and C embed the query image).
- **Verify commands** (`verify cross-modal`, `verify rerank-pointwise`) help confirm the settings of section 2 items 7 and 8, so they need no prices (cross-modal makes about 110 embeddings, rerank-pointwise about 6,200 document scorings per model; if prices are set, they print the cost) and accept `null` for `models.embed.output_dimension`, `models.embed.batch_size_image` and `models.rerank.billing_unit`: they send no dimension parameter, embed query images one per call, skip the billed-unit check, and record what the API reports (vector length, `meta.billed_units`) in their output. `index build --index image` refuses a null `batch_size_image`; `run` embeds query images one per call and never reads it.
- **Index build:** see the cost probe in 5.5. Without `--confirm-cost`: probe, log the estimate, exit. With it: build.
- **Smoke run:** needs neither `--confirm-cost` nor an earlier smoke run (20 queries; it is the source of estimates). It still needs prices. `max_failure_rate` does not apply to smoke runs (one failure would already be 5%); instead, a smoke run with **any** call error or `empty_output` is materialised but marked `estimate_eligible: false` in its `run_config_{ts}.json`. A smoke run is eligible only if every smoke query completed. Refusals do not affect eligibility; a refused caption leaves that query out of the caption-pipeline usage averages (image-pipeline averages use every query), and a smoke run in which every query was refused leaves nothing to average for the caption pipeline and is marked `estimate_eligible: false`.
- **Measured run:** the estimate uses the average usage per query of a smoke run, read from its `per_query_{ts}.csv` (`r_billed` for rerank), given by `--estimate-from <smoke_run_id>`, or by default the most recent materialised smoke run with `estimate_eligible: true` that matches the current config on the whole `models` block and the blocks of the active variants (editing an inactive variant does not invalidate a smoke run) (secrets redacted; this covers model IDs, revisions, `max_tokens`, `temperature`, `extra_params`, `output_dimension` and `max_tokens_per_doc`, any of which can change usage several-fold), the active variants, for open-weight variants the device (`resolved_models.<id>.device`), the prompt hash, the query-image preprocessing settings and `doc_char_cap` and `doc_byte_cap`. Query set and gallery are **not** compared (a smoke run always uses the MVR smoke queries and may use either gallery, and neither changes per-query cost). If no smoke run matches, the command stops and asks for `bench run --smoke` first. It prints the estimated cost of all calls × (number of measured queries + 20 warm-up queries) and requires `--confirm-cost`.
- **Resume:** `--resume` needs no `--confirm-cost`; it inherits the approval of the run it continues. It still checks prices and prints the estimated cost of the remaining measured queries plus the 20 warm-up queries before its first call.
- **Replay with `--fill-missing-rerank`:** searches all queries locally first (free), counts the exact (caption, document) pairs missing from the cache, prints their estimated rerank cost, and exits unless `--confirm-cost` is given.
- **Variability run:** estimates `run.variability.n_queries` (clamped to the source run's number of measured queries) × `run.variability.repeats` × the source run's average VLM and caption-embedding usage per query, and requires `--confirm-cost`.

---

### 9.7 Config file schemas

The loader (house style, frozen dataclasses, `${VAR}` secrets) reads exactly these keys; an unknown key is a `ConfigError`. Ranges are checked too: `stats.power.discordance_rates` must contain 0.20 (6.7); `search.top_k` is exactly 100 (the depth of Hit@100 and MRR@100, 6.1); `search.overfetch` and `search.b_initial_k` are at least 1 (an over-fetch of 0 would double forever, 4.1); `stats.alpha` and `stats.power.alpha` lie strictly between 0 and 1; `dataset.doc_byte_cap` is at least 4 (one code point). Values shown are the defaults of this document.

`config.yaml`:

```yaml
seed: 20261212

paths:
  data_dir: data
  index_dir: indexes
  runs_dir: runs
  cache_file: cache/cache.sqlite
  logs_dir: logs
  verify_dir: verify                 # outputs of the verify commands

dataset:
  s3_base_url: https://amazon-berkeley-objects.s3.amazonaws.com
  english_tag_preference: [en_US]      # then alphabetical en_* (3.2)
  doc_template: config/doc_template.txt
  doc_char_cap: 2000
  doc_byte_cap: 4096                  # UTF-8 bytes; rerank check in 3.2
  min_image_side: 32
  query_long_side: 768
  original_long_side: 512
  jpeg_quality: 90
  reserved_groups: {warmup: 20, smoke: 20}
  min_usable_groups: 300
  spin: {yaw_min_deg: 45, yaw_max_deg: 135, phash_max_distance: 8, max_queries: 1000, fetch_oversample: 1.25}

defaults:
  query_set: mvr          # mvr | spin | customer
  gallery: full           # full | small
  catalog_images:         # small | original, per gallery (3.2)
    full: small
    small: small                    # both small-mvr and small-spin; original = resolution sensitivity

models:
  embed:
    provider: cohere
    model_id: embed-v5.0-pro
    base_url: https://api.cohere.com
    api_key: ${COHERE_API_KEY}
    output_dimension: null            # set from section 2 item 7; index build and run refuse null
    embedding_type: float
    truncate: NONE
    batch_size_text: 96
    batch_size_image: null            # set from section 2 item 7
  rerank:
    provider: cohere
    model_id: rerank-v5.0-pro
    base_url: https://api.cohere.com
    api_key: ${COHERE_API_KEY}
    max_tokens_per_doc: 4096          # confirm in section 2 item 8
    query_budget_tokens: 0            # > 0 only if the limit covers query + document (section 2 item 8)
    billing_unit: null                # tokens | search_units, set from section 2 item 8; covers Pro and Fast; run refuses null
    pointwise_tolerance: 1.0e-3        # floor; actual tolerance max(this, 3 x noise floor), section 2 item 8
    pointwise_cache: true             # false after a failed pointwise check: whole-request rerank keys
  vlm:
    provider: PIN_BEFORE_RUN          # openai | anthropic | gemini (5.6 mappings)
    model_id: PIN_BEFORE_RUN
    base_url: PIN_BEFORE_RUN
    api_key: ${VLM_API_KEY}
    temperature: 0                    # null = omit (for models that reject it)
    max_tokens: 150
    max_tokens_field: max_tokens      # or max_completion_tokens (section 2 item 9)
    extra_params: {}                  # provider-specific, merged recursively into the request body (section 2 item 9, 10.3)
    prompt_file: prompts/caption_v1.txt

variants:
  a-large:   {model_id: null}       # set to use; every other field inherits from models.vlm, and
                                    # provider, base_url, api_key, temperature, max_tokens, max_tokens_field,
                                    # extra_params may be overridden
  a+r-fast:  {rerank_model_id: rerank-v5.0-fast}  # confirm ID in section 2 item 8
  b-dinov2:  {hf_model: facebook/dinov2-large, revision: null, dtype: fp16, preprocess: pad, image_size: 224, batch_size: 64}   # null: resolved to the commit SHA at load (4.8)
  b-siglip2: {hf_model: google/siglip2-so400m-patch14-384, revision: null, dtype: fp16, preprocess: pad, image_size: 384, batch_size: 64}

http:
  timeout_s: {vlm: 60, embed: 30, rerank: 30}
  fetch_workers: 512                  # bench data fetch only; model calls stay sequential; tuned with `bench data fetch-probe` (3.1)
  max_retries: 3
  backoff_base_s: 1
  backoff_cap_s: 4                    # caps computed backoff only; Retry-After honoured up to timeout_s
  index_rate_limit_per_min: {text: 1800, image: 360}   # inputs per minute per index kind, null = off; index build only (5.5)

proxy:
  layer: null                         # model proxy layer ID; null = no proxy (5.9)
  epoch: null                         # model proxy epoch; set together with layer

search:
  top_k: 100                          # must be 100: depth of Hit@100 and MRR@100 (6.1)
  b_initial_k: 1000
  overfetch: 64                       # 4.1
  faiss_threads: 1                    # 5.3

run:
  max_failure_rate: 0.02
  variability: {n_queries: 100, repeats: 3}

stats:
  bootstrap_B: 10000                  # also the permutation count (house convention)
  ci_level: 0.95
  alpha: 0.05
  wilcoxon_zero_method: wilcox
  wilcoxon_correction: true
  wilcoxon_method: asymptotic         # pinned; never "auto" (6.3)
  families:
    primary:   {correction: holm, metrics: [hit@1], contrasts: [[B, A], [C, A]]}
    secondary: {correction: holm, metrics: [hit@5, mrr@100, total_ms], contrasts: [[B, A], [C, A]]}
  confirmatory_run: "20261215T150512Z"   # the one run the families are tested on; null until it exists (6.5)
  exploratory_contrasts: [[C, B], [A+R, A], [A+R, B], [A+R, C]]
  power: {alpha: 0.025, power: 0.80, discordance_rates: [0.10, 0.20, 0.30], grid_step_pp: 0.5, mde_warn_pp: 8}   # grid_step_pp × 100 must be a whole number (6.7)

report:
  examples: {b_over_a: 3, a_over_b: 1, c_over_a: 3, a_over_c: 1}
  top_product_types: 10
```

The shipped `stats.families` encode the pre-registered hypotheses of 6.5. `analyze` copies them into `analysis_{ts}.json`; changing them after a run is a change to the pre-registration and must be stated in the report.

`prices.yaml` (every price carries its source and lookup date; the loader accepts `null` anywhere, and validation happens per command for the models that command uses; `null` means "fill in before use": `index build` and `run` refuse to start if a model they call has a `null` price (9.6), and `analyze` refuses to compute a cost that depends on one). When the VLM is pinned in `config.yaml`, rename the `PIN_BEFORE_RUN` key below to the exact model ID, and add a key for the `a-large` model if that variant is run:

```yaml
currency: USD
models:
  embed-v5.0-pro:
    unit: per_1m_tokens
    input: 0.12                       # text tokens; third-party listing; confirm on Cohere's pricing page
    image_input: null                 # image tokens (section 2 item 7); equal to input if one rate applies
    source: https://llm-stats.com/models/embed-v5.0-pro
    looked_up: 2026-12-11
  rerank-v5.0-pro:
    unit: null                        # per_1m_tokens | per_1k_search_units (section 2 item 8)
    input: null
    source: null
    looked_up: null
  rerank-v5.0-fast:
    unit: null
    input: null
    source: null
    looked_up: null
  PIN_BEFORE_RUN:                     # the pinned VLM's model ID
    unit: per_1m_tokens
    input: null
    output: null
    source: null
    looked_up: null
gpu:                                  # open-weight variants only (5.4)
  type: null                          # for example nvidia-l4
  price_per_hour: null
  source: null
  looked_up: null
traffic_scenarios:
  queries_per_day: [1000, 10000]
```

Allowed `unit` values: `per_1m_tokens` (with `input`; `image_input` for embedding models that embed images, set equal to `input` when one rate applies; and, for generative models, `output`), `per_1k_search_units` (with `input`).

---

## 10. Reuse from `TensorOpt/search-rag-evaluation`

Source: the public repository `TensorOpt/search-rag-evaluation`, commit `af05a46` (MIT, same owner). **Copy** the modules named below into this repo and adapt them; do not add that repo as a dependency. Record the source commit in this repo's README. Where a copied module's docstring cites that repo's `docs/architecture.md` or `docs/methodology.md`, re-point the reference to the matching section of this document.

### 10.1 Reuse as is

| Piece (source path) | What it gives this repo |
|---|---|
| `benchmark/common/logging_setup.py` | `setup_logging` and `get_logger`: console plus `logs/run_{ts}.log`, UTC timestamp format `YYYYMMDDTHHMMSSZ` (use the same value as the run ID). |
| `benchmark/common/models.py`: `ScoredDoc`, `RankedResult` | Ranked results; position derived at write time, never stored. |
| `benchmark/common/protocols.py`: `Searcher`, `Reranker`, `RerankClient`, `Embedder` | The seams. `Searcher.bulk_search` returns lists aligned to the input queries. |
| `benchmark/common/ranking.py`: `rerank_local` | A+R: window = 100 = `top_k`, `score_fn` = the caching rerank client; raises if the reranker returns a different number of scores. It already breaks equal scores by `doc_id` ascending (checked in the house code), so duplicate `doc_text` ties follow the house rule. |
| Tie-break rule (house architecture §9.1) | Every ranked list sorted by score descending, then product ID ascending. Apply it to FAISS output, where exact ties occur (duplicate texts or images). |
| `benchmark/providers/inference.py`: `ProviderError`, `_retry_delay`, `RateLimiter` | Error carrying provider, status, URL and raw body; backoff honouring `Retry-After`. |
| `benchmark/providers/inference.py`: `CohereReranker` | `/v2/rerank`, requests `top_n = len(documents)`, realigns scores to input order by index, raises on a missing index. The model ID changes, and 10.3 adds two more changes: `max_tokens_per_doc` in the request (4.3) and the `meta.billed_units` check on every response (5.7). |
| `benchmark/config.py`: `_SECRET_KEY_RE`, the whole-value `${VAR}` placeholder rule of `_substitute_env`, `ConfigError`, the `load_config` pattern | YAML config, `${VAR}` secrets (literal secrets rejected), fail-fast errors. Secrets are read from the environment at first use, not substituted at load (9.1). |
| `benchmark/io_csv.py`: `write_results_csv`, `write_comparison_csv`, `write_run_config`, `_redact_secrets`, `_float_cell`, `_bool_cell` | `result_{ts}.csv` and the 14-column `comparison_{ts}.csv` with schemas unchanged; manifest with secrets redacted to their `${VAR}` names (the config part is the typed config's snapshot, which never holds a secret value; `_redact_secrets` covers only the extra entries); `repr` float formatting and empty cells for NaN, so files are byte-stable. |
| Test patterns: `tests/unit/test_import_graph.py`, `test_reproducibility.py`, `test_schema_lint.py`, `tests/unit/providers/test_inference.py` (fake HTTP responses), `tests/unit/common/test_cache.py` | Layering check in a fresh interpreter (adapt the module lists); byte-identical repeat runs (here: `analyze` twice and `replay` give identical metrics and comparison files); artifact headers checked against this document; connector tests without network; cache tests (key sensitivity on every field, alignment with duplicate inputs, partial hits, corrupt entry raises, persistence across instances). |
| `pyproject.toml` hatch environments, the CI jobs (as `.github/workflows/ci.yml`), the conventions section of `CLAUDE.md` | Tooling and coding rules (9.1). |

### 10.2 Statistics: reuse the `Comparator` with five extensions

Reuse `benchmark/evaluation/stats.py` (`Comparator`, `Contrast`, `StatsCfg`, `ComparisonResult`) for: the paired percentile bootstrap over query indices with a fresh seeded generator per (contrast, metric) (`np.random.default_rng(seed)`, kept as is: the seeding exception of section 3); the sign-flip permutation test (exact enumeration when 2^n ≤ B, else Monte-Carlo, add-one p-value); Wilcoxon with pinned `zero_method` and `correction`; the shared common subset per metric; degenerate rows (empty paired set, all-zero deltas) that never call scipy; deterministic row order. Its tests in `tests/unit/evaluation/test_stats.py` come along (9.4).

Extensions:

1. **Metric list as a parameter.** Replace the hard-coded `CANONICAL_METRICS` with the metrics of this benchmark: `hit@1`, `hit@5`, `hit@10`, `mrr@100`, and `total_ms` for latency. `hit@100` for A is descriptive only.
2. **Latency.** The house `Comparator.compare()` sets `delta = mean_a − mean_b` on `ComparisonResult` itself, not only inside `_bootstrap_ci`, so latency gets a small wrapper, `compare_latency()`, that reuses the house pieces (seeded paired bootstrap loop, Wilcoxon with pinned parameters, common subset, degenerate handling) and fills: `median_a = np.median(ms_a)`, `median_b = np.median(ms_b)`, `delta = np.median(ms_a − ms_b)`, the CI from `np.median(deltas[idx])` per replicate (6.2), `share_first_faster = np.mean(ms_a < ms_b)`, and the Wilcoxon p-value. It is fed from `per_query_{ts}.csv` (latency-eligible queries only, 5.6), since `metrics_{ts}.csv` holds no latency, and writes `latency_comparison_{ts}.csv` (10.4), so the house file's invariant `delta = value_a − value_b` is untouched. Add a helper for the per-system p95 bootstrap (6.2).
3. **Holm.** Add `holm` to `_fdr_adjust`: sort the family's p-values ascending, adjusted `p(i) = max over j ≤ i of min(1, (m − j + 1) · p(j))`, with ranks `i` and `j` counted from 1 (with a 0-based Python index the factor is `m − j`), then restore input order. The house repo deliberately rejects `holm` and argues for Benjamini-Hochberg because its analysis is exploratory with many correlated contrasts. This benchmark has two pre-registered confirmatory hypotheses, where family-wise error control is the right guarantee. (Holm does define per-test adjusted p-values, contrary to a remark in the house methodology §8.3.)
4. **Two families.** Build all contrasts with `family = False`, collect the rows from both instances, then apply Holm per family in one function (primary: `hit@1` for B vs A and C vs A; secondary: `hit@5`, `mrr@100` and `total_ms` for the same two contrasts), filling `in_family`, `p_value_adjusted` and `significant` in the unchanged 14-column schema. Record both families and the Holm results in `analysis_{ts}.json`.
5. **Direction.** The house delta is `value(a) − value(b)`. Define contrasts as (B, A), (C, A), (A+R, A) and so on, so a positive delta means the alternative beats A. For latency, a negative delta means faster.

### 10.3 Cache and connectors: reuse with changes

**Cache** (`benchmark/common/cache.py`). Reuse `DiskCache` (WAL, `synchronous = NORMAL`, `IN` queries chunked at 500 keys, one transaction per batch, a corrupt stored value or database fails fast), `_serve_cached` (computes only the unique misses, stores them, returns results aligned to the input; this is exactly the per-item granularity of 5.9) and the `CachingEmbedder` and `CachingRerankClient` decorators, which delegate cost counters to the inner connector. Changes:

- Schema `(namespace, key, value)` with SHA-512 keys and zlib-compressed JSON values (house: `kv(k, v)`, SHA-256, JSON text).
- Key from the canonical JSON request (5.9) instead of the house unit-separator join; image hashes and ordered rerank document lists are simpler to express in JSON.
- Cache modes (5.9) implemented inside `_serve_cached`: `write_only` computes every input and stores the results; `read_only` raises on any miss (house: enabled or disabled only).
- `CachingSearcher` is not needed: FAISS search is local and cheap.
- The house rerank cache stores one score per (query, document) pair, which assumes a pointwise reranker. Keep it (5.9); section 2 item 8 checks the assumption and defines the fallback. Under the fallback, `CachingRerankClient` must bypass `_serve_cached`'s partial-hit splitting and treat the whole request as one entry.
- `_serve_cached` must not store failed or refused results (5.9).
- **Connector reader.** Each connector (Cohere, VLM) has `read_call() -> CallMeta | None`, describing its most recent API request: the request's `CallRecord` (attempts, failed attempts, `ms`, `ms_incl_retries`, connection reuse, stale reconnects, raw usage, proxy `cache_status`), and `model_id_returned`. The decorators take this reader from the inner connector at construction and store the usage and `model_id_returned` in each entry (5.9); without a reader both are `null`. Because the reader describes only the most recent API request, a decorator sends the misses in chunks of at most the inner connector's batch limit, one inner call per chunk, and stores each chunk's `CallMeta` with that chunk's entries. The limits are protocol properties: `Embedder.text_batch_limit` and `ImageEmbedder.image_batch_limit` (the largest number of inputs one API request takes; 1 while `batch_size_image` is null); the decorators read them from the inner connector.
- **Cache report.** After every public call, a decorator's `last_report()` returns a `CacheReport`: the namespace, the cache keys in input order, `n_items_total`, `n_items_cached`, `n_items_sent`, the `CallMeta` of every API request the call made (in order), and for every hit key the stored `model_id_returned`, `batch.batch_size` and `batch.usage`. The runner and the index build read latency only from the `CallRecord`s in it (5.3), fill `calls_{ts}.jsonl` and the build log from it (10.4), keep token cells filled on hits from the stored usage (5.2), and price pre-filled items from scratch (5.5). A call that raises still sets its report: the `CallMeta` of every API request completed before the failure (their entries stay stored) and the failure (error code and the failed request's `CallRecord` from `ProviderError.record`), so spend on completed chunks is logged; the exception still propagates. A failed request that got a response (for example `invalid_response` or `empty_output`) was paid for too: its usage is in `failure.record.usage`, and actual spend counts it. Before the first call `last_report()` raises.
- **One builder per connector.** A connector builds its request body and its cache-scope parameters from one function, so a parameter that changes the request always changes the key (5.9).

**HTTP** (`HttpClient.post_json`, the house `_post_json` rebuilt as a class). Extend it to return a `CallRecord`: number of attempts, the list of failed attempts (`failed_attempts`, schema in 10.4), milliseconds of the successful attempt (timed around sending the request and reading the response only), milliseconds including retries and backoff, and the raw usage block. The house version returns only the parsed JSON and logs retries. Also:

- Set the retry policy from 5.6 (3 retries, 1 s / 2 s / 4 s base, `Retry-After` honoured up to the timeout); the house defaults are 5 retries with a 30 s cap.
- **Always drain responses.** `http.client` refuses a new request on a connection whose previous response was not fully read (`CannotSendRequest`, `ResponseNotReady`). Read every response body to the end. Successful (2xx) bodies are read in full, however large (batched embedding responses easily exceed a few MB; downloads are streamed to disk, 3.1). Only **error** (non-2xx) bodies are bounded (for example 1 MB, the start kept for the error message); if that bound is exceeded, the read times out, or the server sent `Connection: close`, close and evict the connection. The next call then opens a fresh one before its timer starts (5.3).
- **Replace `urllib.request.urlopen` with a persistent `http.client.HTTPSConnection` per host** (still stdlib, no new dependency). `urllib` sends `Connection: close` on every request, so each call would pay a new TCP and TLS handshake (5.3). Keep one connection per `(scheme, host, port)` per client instance, for the life of that instance; the pool is never a process-global dictionary. The run is single-threaded and uses one client; each `data fetch` worker thread owns its own client (thread-local), so no connection is shared between threads. Stale connections follow 5.3 exactly: the idle check with `selectors`, the non-blocking TLS read that classifies a readable socket, and any replacement happen before the timer; if a **reused** connection still fails before any response bytes arrive (`http.client.RemoteDisconnected`, `ConnectionResetError`, `BrokenPipeError`, or `ssl.SSLError` such as `ssl.SSLEOFError`, which load balancers cause by dropping idle TLS connections without a close notification), close it, open a new one with an explicit `connect()` before restarting the timer, and resend once at once, without counting a failed attempt and with the timer restarted, and increment `stale_reconnects`; if the fresh connection fails as well, that is a failed attempt with `connection`. Record `connection_reused` per call. `_retry_delay` parses `Retry-After` as integer seconds or an HTTP date (5.6).
- Treat `TimeoutError` (`socket.timeout`) as retryable `timeout`; with `http.client` it is raised directly.
- `http.client.IncompleteRead` and `http.client.BadStatusLine` derive from `http.client.HTTPException`, not from `OSError` (checked: a body cut short raises `IncompleteRead` from `read()`, for `Content-Length` and chunked responses alike). `HttpClient.post_json` catches `HTTPException` during the request and the read, closes and evicts the connection on any exception before retrying, and treats both as the retryable `connection` error. (`RemoteDisconnected` is both a `ConnectionResetError` and a `BadStatusLine`.) (The house code also misses it under `urllib`, where a slow response raises it unwrapped from `getresponse()`.)
- Per-call-type timeouts (5.6). `http.client` applies its timeout only when it connects, and one pooled connection can serve several call types (VLM and embedding through the model proxy, for example), so `HttpClient.post_json` sets `conn.timeout` to this call type's timeout before every `connect()` (a new socket starts with `conn.timeout`, including after a replacement or a transparent resend) and calls `conn.sock.settimeout(<this call type's timeout>)` before every request on a reused socket.
- **VLM connector per provider** (no SDKs, 9.1). The caption is the concatenation of the response's text parts only; reasoning never reaches `a_caption` (Gemini marks thinking parts with `"thought": true` in `candidates[0].content.parts`; Anthropic returns `{"type": "thinking"}` blocks next to `{"type": "text"}` blocks). Token limit: OpenAI-compatible APIs use the field named by `models.vlm.max_tokens_field`; Anthropic always uses `max_tokens`; Gemini uses `generationConfig.maxOutputTokens` (`max_tokens_field` applies to OpenAI-compatible providers only). Authentication: bearer token for OpenAI-compatible APIs; `x-api-key` plus `anthropic-version: 2023-06-01` for Anthropic; `x-goog-api-key` for Gemini, always as a header and never as a `?key=` query parameter, because `ProviderError` and the run log record the URL. Gemini: check `promptFeedback.blockReason` before reading `candidates`, which is often absent on a prompt-level block (a refusal, 5.6). Even when `candidates` is present, `candidates[0]` can lack `content` or `parts` (on `SAFETY`, or on `MAX_TOKENS` when thinking used the whole budget): read them with empty defaults, so `SAFETY` becomes a refusal and `MAX_TOKENS` without text becomes `empty_output`, never `invalid_response`. **Paths:** an OpenAI-compatible `base_url` includes the version prefix (for example `https://api.openai.com/v1`) and the connector appends `/chat/completions`; Anthropic appends `/v1/messages` to `https://api.anthropic.com`; Gemini appends `/v1beta/models/<model_id>:generateContent` to `https://generativelanguage.googleapis.com` (confirm the version in section 2 item 9); Cohere appends `/v2/embed` and `/v2/rerank`. **`extra_params`** is merged recursively into the request body (for Gemini, `thinkingConfig` goes inside `generationConfig`), and a key that both `extra_params` and the connector set (`temperature`, the token limit) is a `ConfigError`. A field set on `variants.a-large` replaces the inherited `models.vlm` field whole, so `extra_params` is never merged across the two blocks (an `a-large` on another provider never receives the main VLM's parameters); recursive merging happens only between the resolved `extra_params` and the request body.
- Use the `RateLimiter` only in `index build` (`http.index_rate_limit_per_min`, 5.5); `run` never constructs one, so it never touches a timed region (concurrency is 1 anyway). The house profiling notes that wall-clock latency is contaminated by the limiter.

**Connectors.** Extend `CohereEmbedder`: image inputs (base64 data URLs, batch limit from section 2 item 7), the output dimension parameter, model `embed-v5.0-pro`, and token parsing for images (the house code reads `meta.billed_units.input_tokens`; image usage may be reported under a different field, confirm in section 2 item 7). Keep the house counters (`n_calls`, `n_docs`, `n_tokens`) as a cross-check; the build log (5.5) and `calls_{ts}.jsonl` are the source of truth for **actual spend**, `per_query_{ts}.csv` for steady-state per-query cost (5.4). Add a `Captioner` connector for the pinned VLM on the same `HttpClient.post_json`.

**Config and writers.** Reuse the loader; add frozen dataclasses for this benchmark's blocks (models, gallery, query set, cache, stats families, prices). Add writers for `metrics_{ts}.csv`, `per_query_{ts}.csv` and `calls_{ts}.jsonl` in the house style.

### 10.4 Artifacts

Everything for one run lives in `runs/<run_id>/`, where `run_id` is the house UTC timestamp. Writers per command are listed in 9.3.

| File | Written by | Schema |
|---|---|---|
| `run_config_{ts}.json` | `run` | House manifest (resolved config, secrets redacted) plus the items in 5.7; run diagnostics added at materialisation. |
| `progress.jsonl` | `run` | One line per completed query (5.7); the source for materialisation and resume. Keys below. |
| `result_{ts}.csv` | `run` | House schema unchanged: `variant, query_id, product_id, score, position`; `variant` = `A`, `A+R`, `B`, `C` or a variant ID. |
| `per_query_{ts}.csv` | `run` | The scalar fields of 5.2. |
| `calls_{ts}.jsonl` | `run` | One line per API call; exact keys below. |
| `query_vectors_{ts}.npz` | `run` | Arrays `query_ids` (fixed-width Unicode, `dtype=str`, so `np.load(..., allow_pickle=False)` works), `caption_vectors` (A), `image_vectors` (B and C), plus one array per variant that produces a vector, named `caption_vectors__a-large`, `image_vectors__b-dinov2`, `image_vectors__b-siglip2` (not `a+r-fast`, which only reranks); all vector arrays 2D float32, L2-normalised, rows aligned to `query_ids`. The same names, without `_vectors`, are the keys of `progress.jsonl -> vectors` (`caption`, `image`, `caption__a-large`, ...). A row is all NaN where the vector was not produced (refused caption, `a_error`, `q_error`, or a variant's error). Used by `replay`. |
| `variability_{ts}.csv` | `run --variability` | `query_id, repeat, caption, caption_truncated, refused, error`. |
| `metrics_{ts}.csv` | `analyze` | `variant, query_id, hit@1, hit@5, hit@10, hit@100, mrr@100, first_relevant_rank, n_results` (empty cell for a missing rank). Exactly one row per (system, measured query), built from the full query list; failed and refused queries appear as misses (9.4). The single source of accuracy numbers. |
| `comparison_{ts}.csv` | `analyze` | House schema unchanged: `system_a, system_b, metric, value_a, value_b, delta, delta_ci_lo, delta_ci_high, p_value, significant_raw, in_family, p_value_adjusted, significant, n_common`; accuracy metrics only; Holm values in `p_value_adjusted` and `significant`. |
| `latency_comparison_{ts}.csv` | `analyze` | `system_a, system_b, metric, median_a, median_b, delta, delta_ci_lo, delta_ci_high, share_first_faster, p_value, significant_raw, in_family, p_value_adjusted, significant, n_common`; `metric` is `total_ms`, `total_ms_incl_retries` (sensitivity, never in a family) or `search_ms` (the exploratory C vs B row, 6.3); `delta` = median of per-query `ms_a − ms_b`; `share_first_faster` is the share of queries where the system in the `system_a` column (the alternative, for example B) was faster than the one in `system_b` (for example A). The CI column names follow the house pair `delta_ci_lo`, `delta_ci_high`. |
| `analysis_{ts}.json` | `analyze` | Analysis diagnostics: common subset sizes, degenerate rows, families and Holm results, cost tables, observed discordance, stats settings. |
| `summary.json` | `analyze` | All numbers shown in the report. Keys below. |
| `report/` | `report` | `report.md`, `examples.html`, `assets/`, `plots/`. |
| `logs/run_{ts}.log` | `run` | House logging (in `paths.logs_dir`). |
| `logs/data_fetch_{ts}.log`, `logs/data_prepare_{ts}.log` | `data fetch`, `data prepare` | House logging (in `paths.logs_dir`); fetch logs the number of `absent` objects per kind. |
| `logs/verify_cross_modal_{ts}.log`, `logs/verify_rerank_pointwise_{ts}.log` | `verify cross-modal`, `verify rerank-pointwise` | House logging (in `paths.logs_dir`). |
| `logs/index_build_{ts}.log` | `index build` | House logging (in `paths.logs_dir`); includes the probe's cost estimate. |
| `logs/analyze_{ts}.log` | `analyze` | House logging (in `paths.logs_dir`). |
| `logs/report_{ts}.log` | `report` | House logging (in `paths.logs_dir`). |
| `logs/replay_{ts}.log` | `replay` | House logging (in `paths.logs_dir`). |

**`calls_{ts}.jsonl`**, one object per API call:

```json
{"query_id": "mvr-3f9a1c0e7b2d4a65", "session": 0, "phase": "measured", "pipeline": "caption", "system": "A",
 "call": "vlm", "model_id": "...", "model_id_returned": "...",
 "attempts": 2, "connection_reused": true, "stale_reconnects": 0,
 "n_items_total": 1, "n_items_cached": 0, "n_items_sent": 1,
 "failed_attempts": [{"attempt": 1, "error_code": "http_503", "status": 503, "ms": 812.4}],
 "error_code": null, "refused": false, "refusal_reason": null, "caption_truncated": false,
 "ms": 1530.2, "ms_incl_retries": 3391.0,
 "usage": {"...": "raw provider usage"},
 "cache_keys": ["<sha512 hex>"], "cache_namespace": "vlm/...", "cache_status": null, "local_cache_hit": false}
```

`phase` is `warmup`, `measured`, `smoke`, `variability` or `replay_fill`; `pipeline` is `caption`, `image` or a variant ID; `system` is the system the call belongs to (`A`, `A+R`, `B+C`, or a variant ID; the Fast rerank call has `pipeline = caption` and `system = a+r-fast`, since it runs inside the caption pipeline); `call` is one of `vlm`, `embed_text`, `embed_image`, `rerank`, `local_embed`. `refused`, `refusal_reason` and `caption_truncated` are `null` for calls other than `vlm`. A `local_embed` row (open-weight variant query embedding) has `attempts = 1`, `connection_reused`, `stale_reconnects` and `cache_status` `null`, `ms` and `ms_incl_retries` equal to the variant's `_ms_embed`, and `usage = {"gpu_seconds": ...}`; a local error is not retried (5.6) and aborts the run. `ms` is `null` if every attempt failed. `stale_reconnects` counts transparent reconnects before a response (5.3). `n_items_total` is the number of items the stage needed (for rerank, all documents) and `n_items_cached` how many input slots were served from the local cache (slots, not unique keys: a cached key that fills two slots counts twice); `n_items_sent` is how many the call actually sent: `n_items_total − n_items_cached` in `write_only` mode, fewer in `read_write` mode when identical inputs in the request were deduplicated (5.9). `local_cache_hit` is `true` when the local cache served the result (possible only in `read_write` mode, for example a repeated smoke run); then no API call was made, `attempts` and `ms` are `null`, and `usage` holds the **stored usage** of the cached entry (per item, or its batch share, 5.5), so per-query token counts and the budget guard's estimate (9.6) never treat a cached stage as free. The three cases in `read_write` mode: **no hit** (`n_items_cached = 0`): `local_cache_hit = false`, `usage` is the live usage, `cache_keys` lists every key computed; **partial hit**: `local_cache_hit = false`, `usage` is the live usage of the items sent (it matches `r_billed_live` for rerank), `cache_keys` lists only the newly computed keys; **full hit**: `local_cache_hit = true`, `attempts`, `ms`, `ms_incl_retries`, `connection_reused` and `stale_reconnects` are `null`, `usage` is the reconstructed stored usage, `cache_keys` is empty. For rerank, reconstructed usage follows the `r_billed` rule of 5.2 (per-slot shares under token billing; the billing rule over all `n_items_total` documents under search-unit billing), never a plain sum of batch shares, which would count 2 search units for 100 pairs cached from two earlier calls. `cache_keys` lists the keys of the items the call computed and stored, in request order: one key for a VLM call, one per text or image in a batched embedding call, one per (query, document) pair sent in a pointwise rerank call; empty for calls whose results are never cached (errors, refusals).

**`build_log.jsonl` and `probe_log.jsonl`** (index directory), one object per API call:

```json
{"session": 0, "started_at": "2026-12-14T10:22:29.112Z", "finished_at": "2026-12-14T10:22:31.322Z",
 "batch_index": 17, "attempt": 1,
 "namespace": "embed_image/embed-v5.0-pro", "n_items": 96,
 "item_keys": ["<sha512 hex>", "..."],
 "status": "ok", "error_code": null, "ms": 2210.5,
 "usage": {"...": "raw provider usage"}}
```

`session` starts at 0 and increases by 1 for each `index build` session on the same directory that made at least one call (probe and build share the counter; a fully cached session writes no line and uses no number); `started_at` and `finished_at` are UTC with milliseconds. `status` is `ok` or `error`; failed attempts are logged too (with `error_code`) and never count towards paid cost, which sums `usage` over lines with `status = ok`.

**`index_meta.json`** (index directory), written last by a successful build:

```json
{"index_id": "image-full-small-embed-v5.0-pro-3fa2c19e", "index": "image", "gallery": "full",
 "resolution": "small", "model_id": "embed-v5.0-pro", "model_revision": null,
 "dimension": 1536, "input_type": "search_document", "preprocess": {"mode": "none"},
 "doc_char_cap": null, "doc_byte_cap": null, "doc_template_sha256": null, "gallery_data_sha256": "...",
 "n_rows": 0, "n_unique_keys": 0, "n_duplicate_rows": 0,
 "index_sha256": "...", "map_sha256": "...", "built_at": "2026-12-14T10:22:31Z",
 "paid_usage": {"tokens": 0, "gpu_seconds": null, "n_calls": 0},
 "from_scratch_usage": {"tokens": 0.0, "gpu_seconds": null, "n_items_by_batch_share": 0},
 "wall_s_total": 0.0, "has_cache_hits": false}
```

Open-weight index builds log each GPU batch to `probe_log.jsonl` and `build_log.jsonl` like an API call, with `usage = {"gpu_seconds": ...}`; their `index_meta.json` has `tokens` null and `gpu_seconds` filled. Usage is stored raw (tokens, or GPU seconds for open-weight variants), never in currency; `analyze` prices it with `prices.yaml`, like per-query cost.

**`progress.jsonl`**, one object per completed query:

```json
{"query_id": "mvr-3f9a1c0e7b2d4a65", "phase": "measured", "session": 0, "completed_at": "2026-12-14T10:22:31Z",
 "record": {"...": "every per_query_{ts}.csv column of 5.2, including variant columns"},
 "rankings": {"A": [["<product_id>", 0.8123], "..."], "A+R": [], "B": [], "C": []},
 "calls": [{"...": "one calls_{ts}.jsonl object per call"}],
 "vectors": {"caption": "<base64 float32 or null>", "image": "<base64 float32 or null>"}}
```

`phase` is `measured`, `warmup`, `smoke` or `variability` (the phase of the line's calls); a `warmup` line has `record`, `rankings` and `vectors` set to null. A `variability` line is one per (query, repeat): it adds `repeat` (int), `record` is the query's `variability_{ts}.csv` row, `rankings` has the single key `A-rep<repeat>`, and `vectors` holds only `caption`; resuming a variability run skips the (query, repeat) pairs already present. `rankings` holds up to 100 `[product_id, score]` pairs per system and variant, in rank order (empty list for a failed or refused stage); `vectors` holds the L2-normalised query vectors per pipeline that produces one (variant keys added when active).

**`summary.json`**, written by `analyze` and read by `report` (which computes nothing):

```json
{"run_id": "...", "replay_of": null, "query_set": "mvr", "gallery": "full",
 "n_queries": 0,
 "systems": {"A": {"hit@1": {"mean": 0.0, "ci_lo": 0.0, "ci_high": 0.0},
                   "hit@5": {}, "hit@10": {}, "mrr@100": {}, "hit@100": {},
                   "latency_ms": {"n_latency_eligible": 0,
                                  "median": {"value": 0.0, "ci_lo": 0.0, "ci_high": 0.0},
                                  "p95": {"value": 0.0, "ci_lo": 0.0, "ci_high": 0.0, "approximate": true},
                                  "ecdf_ms": [0.0],
                                  "stages": {"caption": {"median": {}, "p95": {}}, "embed": {}, "search": {}}},
                   "connection_reuse": {"share_fresh": 0.0, "stale_reconnects": 0},
                   "cost_per_1000_usd": {"total": 0.0, "ci_lo": 0.0, "ci_high": 0.0,
                                         "breakdown": {"vlm_input": 0.0, "vlm_output": 0.0, "embed": 0.0},
                                         "n_completed": 0, "gpu_range": null},
                   "failures": 0, "refusals": 0, "retries": 0,
                   "latency_exclusions": {"retry": 0, "failure": 0, "refusal": 0, "cache_hit": 0},
                   "refused_query_ids": [], "failed_query_ids": [],
                   "token_means": {"a_vlm_input_tokens": 0.0, "a_vlm_output_tokens": 0.0, "a_embed_tokens": 0.0}}},
 "actual_spend_usd": {"total": 0.0, "by_phase": {"warmup": 0.0, "measured": 0.0}, "gpu_seconds_total": 0.0},
 "manifest": {"...": "the manifest summary of 7.2, copied from run_config_{ts}.json"},
 "contrasts": {"primary": [], "secondary": [], "exploratory": []},
 "cost_contrasts": [{"system_a": "B", "system_b": "A", "metric": "cost_per_1000_usd",
                     "value_a": 0.0, "value_b": 0.0, "delta": 0.0,
                     "delta_ci_lo": 0.0, "delta_ci_high": 0.0, "n_common": 0}],
 "indexing_cost": {"text": {"paid": {"tokens": 0, "gpu_seconds": null, "n_calls": 0, "cost_usd": 0.0},
                            "from_scratch": {"tokens": 0.0, "gpu_seconds": null,
                                             "n_items_by_batch_share": 0, "cost_usd": 0.0},
                            "wall_s_total": 0.0, "has_cache_hits": false,
                            "n_rows": 0, "n_duplicate_rows": 0},
                   "image": {}, "image__b-dinov2": {}},
 "example_bucket_sizes": {"b_over_a": 0, "a_over_b": 0, "c_over_a": 0, "a_over_c": 0},
 "examples": [{"query_id": "...", "bucket": "b_over_a", "query_image_path": "...",
               "a_caption": "...", "a_refused": false,
               "top3": {"A": [{"product_id": "...", "item_name": "...", "score": 0.0,
                               "is_relevant": false, "image_path": "..."}], "B": [], "C": []},
               "correct_product_id": "...", "correct_item_name": "...",
               "correct_image_path": "...", "group_size": 1}],
 "power": {"n_groups": 0, "alpha": 0.025,
           "mde_by_discordance": [{"d": 0.10, "mde": 0.0, "reachable": true}],
           "observed_discordance": [{"system_a": "B", "system_b": "A", "d": 0.0, "n_10": 0, "n_01": 0}]},
 "by_product_type": [{"product_type": "...", "n": 0,
                      "hit@1": {"A": {"mean": 0.0, "ci_lo": 0.0, "ci_high": 0.0}, "B": {}, "C": {}}}],
 "sensitivity": {"accuracy_excluding_failures": {"n_queries": 0, "contrasts": []},
                 "latency_including_retries": {"systems": {"A": {"n": 0, "median": {}, "p95": {}}},
                                               "contrasts": []}},
 "variability": {"variability_run_id": "...", "n_queries": 0, "repeats": 3,
                 "top1_instability": {"value": 0.0, "ci_lo": 0.0, "ci_high": 0.0},
                 "hit1_instability": {}, "caption_text_instability": {},
                 "actual_spend_usd": 0.0},
 "settings": {"alpha": 0.05, "combined_alpha_bound": 0.10, "ci_level": 0.95, "power_target": 0.80,
              "families": {"primary": {"correction": "holm", "metrics": ["hit@1"], "contrasts": [["B", "A"], ["C", "A"]]}, "secondary": {}},
              "exploratory_contrasts": [["C", "B"]], "mde_warn_pp": 8,
              "report": {"examples": {"b_over_a": 3, "a_over_b": 1, "c_over_a": 3, "a_over_c": 1}, "top_product_types": 10},
              "families_at_run": null},
 "flags": {"allow_high_failure_rate": false, "is_replay": false, "is_smoke": false, "confirmatory": true,
           "preregistration_changed": false}}
```

Empty objects and lists above stand for the same structure as their first sibling. Rules for the fields:

- **Accuracy and latency.** Each system's `n_latency_eligible` is its own eligible count (5.6); a latency contrast uses the intersection of the two systems' eligible sets, reported as its `n_common`, so its medians can differ slightly from the per-system headline medians. `stages` keys are the stage suffixes of 5.2 that the system has (`caption`, `embed`, `search` for A; the same plus `rerank` for A+R; `embed` and `search` for B and C; `preprocess`, `embed` and `search` for open-weight variants), each with `median` and `p95` in the structure shown, computed over the system's latency-eligible queries (`n_latency_eligible`); a stage has no eligible set of its own. `hit@100` is filled for every system (it is computed for all rows of `metrics_{ts}.csv`).
- **Calls per system.** `retries`, `connection_reuse` and `latency_exclusions` aggregate over the API calls with `phase = smoke` when `is_smoke` is true and `phase = measured` otherwise (a replay copies its source's calls with their phases and inherits `is_smoke`; `warmup` and `replay_fill` never count) in the system's own chain (5.6): A over its VLM and caption-embedding calls; A+R over those plus the Pro rerank call; B and C both over the shared `B+C` image-embedding call; `a-large` over its own two calls; `a+r-fast` over A's calls plus the Fast rerank call. `share_fresh` is the share of those calls with `connection_reused = false`. Open-weight variants make no HTTP calls: their `connection_reuse` is null and `retries` is 0. `retries` counts extra attempts, the sum of `attempts − 1` over those calls (transparent stale resends are not attempts). `latency_exclusions` gives each query that is not latency-eligible one reason, taken in the order failure, refusal, cache_hit, retry, so the four counts add up to the ineligible queries.
- **Cost per system.** `total` is the steady-state cost per 1,000 queries over the system's completed queries (5.4), with a percentile bootstrap CI (6.2) over those queries. `breakdown` holds the components the system uses (`vlm_input`, `vlm_output`, `embed`, `rerank`) in USD per 1,000 queries. For open-weight variants `total`, `ci_lo`, `ci_high` and `breakdown` are null and `gpu_range` is `{"lower_bound": {"value": 0.0, "ci_lo": 0.0, "ci_high": 0.0}, "dedicated": {"1000": 0.0, "10000": 0.0}}`: the lower bound is a mean over measured GPU seconds and gets a bootstrap CI; the dedicated-GPU figures, keyed by queries per day, are fixed arithmetic on the traffic scenarios (5.4) and get none.
- **Contrasts.** Entries copy the rows of the two comparison files and add `statistic` (the permutation test's mean difference, or the Wilcoxon statistic) and, for Hit@k, the discordant counts `n_10` (only the first system right) and `n_01` (only the second right). Any statistic whose count or denominator is 0 is null, with its CI: latency `value`, `ci_lo` and `ci_high` when `n_latency_eligible` is 0, as on a fully cached smoke run; `share_fresh` when the system made no live HTTP call; cost and accuracy figures when no query qualifies. `statistic` is null for a degenerate row with `n_common = 0` and 0.0 for an all-zero row (a sentinel, not a Wilcoxon W, which would mean the opposite; read `p_value`, which is 1.0). `summary.json` is strict JSON (`allow_nan=False`): any missing value is null, never NaN. `cost_contrasts` has one entry per distinct system pair in `contrasts` (primary, secondary and exploratory), skipping pairs that involve an open-weight variant, whose cost is not per token: `delta` is the mean paired difference of per-query cost × 1,000 over the intersection of the two systems' completed queries (5.4), with its bootstrap CI. Cost contrasts carry no p-value and belong to no family.
- **Actual spend.** `actual_spend_usd` prices the usage of the calls in this run's `calls_{ts}.jsonl` (for a replay, only its own calls after the `diagnostics.n_copied_calls` copied lines, v2.8.56) with `local_cache_hit = false` (a full cache hit made no API call); `local_embed` rows add 0.0, because a rented GPU bills by the hour, not per forward pass (the GPU range of 5.4 covers it), and `gpu_seconds_total` reports their GPU seconds. `by_phase` splits it by `phase`, with a key for every phase present (`warmup`, `measured`, `smoke`, `replay_fill`). A variability run's spend stays out of it and appears as `variability.actual_spend_usd`; `variability` is null when no `--variability-run` is given.
- **Indexing cost.** Keys are the index names, with variant image indexes as `image__<variant>`; each entry copies the usage, wall time and row counts of its `index_meta.json` and adds `cost_usd` priced with `prices.yaml`.
- **Power and sensitivity.** `power` is computed by `analyze` with the method of 6.7 for this run's own number of measured queries (`n_groups` = `n_queries`), so a spin or smoke run gets its own figures, not the MVR check in `prepare_meta.json` (`mde` is null and `reachable` false where 80% power is not reached) and adds the observed discordance of each primary contrast. `sensitivity.accuracy_excluding_failures.contrasts` holds rows in the `comparison_{ts}.csv` schema, recomputed without every query that has a transport failure in a main system (`a_error`, `r_error` or `q_error`); refusals stay in (refusing is A's behaviour, 7.1), and variant failures drop no query; `latency_including_retries.contrasts` holds the `total_ms_incl_retries` rows of `latency_comparison_{ts}.csv`.
- **Examples and images.** Each `top3` list holds up to 3 entries and is empty when that system returned nothing for the query (a refused caption or a failed stage); `report` renders an empty list as a "no result" slot and never indexes into it. `by_product_type` covers A, B and C only. Image paths in `summary.json` are relative to the repository root and point into `data/prepared/`; `report` copies every image the examples use into `runs/<ts>/report/assets/` and links the copies from `report.md` (`examples.html` inlines them), so the report directory works on its own, without `data/`. `latency_ms.ecdf_ms` holds the system's sorted total latencies over its latency-eligible queries (empty when there are none), so `report` can draw the ECDF plot without reading run files. `report` reads only `summary.json` and image files.

**`prepare_meta.json`** (`data/prepared/`), written by `prepare`:

```json
{"seed": 20261212, "pillow_version": "...",
 "source_checksums": {"abo-listings.tar": "<sha256>", "abo-images-small.tar": "<sha256>",
                      "abo-mvr.csv.xz": "<sha256>", "images.csv.gz": "<sha256>", "fetch_manifest.csv": "<sha256>",
                      "spins.csv.gz": "<sha256> (only if the spin set is on)"},
 "settings": {"doc_char_cap": 2000, "doc_byte_cap": 4096, "min_image_side": 32, "query_long_side": 768,
              "original_long_side": 512, "catalog_images": {"full": "small", "small": "small"}},
 "counts": {"gallery_products": 0, "catalog_images": 0, "re_encoded_small_images": 0, "original_fallbacks": 0,
            "capped_documents": 0, "excluded": {"product": 0, "image": 0, "group": 0, "render": 0, "spin_frame": 0},
            "turntable_groups": 0, "listings_joined_mvr_by_spin": 0, "spin_ids_shared_by_two_mvr_groups": 0},
 "mvr_groups": {"with_renders_by_split": {"train": 0, "val": 0, "test": 0}, "usable": 0, "reserved": 40, "measured": 0},
 "spin": {"queries": 0, "fetched_slice_exhausted": false, "yaw_method": "metadata"},
 "max_doc_text_bytes": 0,
 "power_check": {"n_groups": 0, "alpha": 0.025,
                 "mde_by_discordance": [{"d": 0.10, "mde": 0.0, "reachable": true}]}}
```

`spin` is `null` when `dataset.spin.max_queries` is 0; `spins.csv.gz` is in `source_checksums` only when the spin set is on.

**`run_config_{ts}.json`**, written by `run` at start; `diagnostics` (and `estimate_eligible` for smoke runs) are added at materialisation:

```json
{"run_id": "...", "run_mode": "measured", "is_smoke": false, "materialized": false,
 "query_set": "mvr", "gallery": "full", "variants": ["a+r-fast"],
 "config": {"...": "resolved config.yaml, secrets as ${VAR}, open-weight revision null kept as null"},
 "resolved_models": {"b-dinov2": {"hf_model": "facebook/dinov2-large", "revision": "<commit sha>",
                                  "processor_class": "BitImageProcessorPil", "dimension": 1024,
                                  "device": "cuda"}},
 "prompt": {"file": "prompts/caption_v1.txt", "sha256": "..."},
 "embedding_dimension": 1536, "rerank_billing_unit": "search_units",
 "indexes": [{"index_id": "...", "directory": "indexes/...", "index_meta_sha256": "..."}],
 "dataset_checksums": {"...": "..."}, "query_set_sha256": "...",
 "seed": 20261212, "faiss_threads": 1, "cache": {"file": "cache/cache.sqlite", "mode": "write_only"},
 "git_commit": "...", "host": {"...": "..."},
 "gpu": {"device": "cuda", "type": "...", "driver": "...", "cuda": "...", "torch": "2.15.0", "transformers": "5.27.1", "dtype": "fp16"}, "library_versions": {"...": "..."},
 "replay_of": null, "variability_of": null, "estimate_eligible": null,
 "diagnostics": {"n_queries": 0, "failures": 0, "refusals": 0, "retries": 0,
                 "cache": {"<namespace>": {"hits": 0, "misses": 0}},
                 "connections": {"<host>": {"fresh": 0, "reused": 0}},
                 "sessions": [{"session": 0, "started_at": "...", "ended_at": "..."}], "warmup_calls": 0}}
```

`diagnostics.sessions[].started_at` and `ended_at` are the earliest and latest `completed_at` of the session's `progress.jsonl` lines; `cache` and `connections` include warm-up calls, the other counts measured queries only (v2.8.44).

**`analysis_{ts}.json`**, written by `analyze`:

```json
{"run_id": "...", "confirmatory": true,
 "flags": {"allow_high_failure_rate": false, "allow_degenerate": false},
 "stats_settings": {"...": "every analyze setting from the current config.yaml: the stats block, power settings, report.examples, report.top_product_types, run.max_failure_rate"},
 "families": {"primary": {"m": 2, "rows": [{"system_a": "B", "system_b": "A", "metric": "hit@1",
                                             "p_value": 0.0, "p_value_adjusted": 0.0, "significant": false}]},
              "secondary": {"m": 6, "rows": []}},
 "common_subsets": [{"system_a": "B", "system_b": "A", "metric": "hit@1", "n_common": 0}],
 "degenerate_rows": [],
 "cost_tables": {"...": "the per-system cost and cost contrasts of summary.json"},
 "observed_discordance": [{"system_a": "B", "system_b": "A", "d": 0.0, "n_10": 0, "n_01": 0}],
 "caption_variability": null}
```

`families` is empty (`{}`) when `confirmatory` is false (6.5).

**`verify/rerank_pointwise_{ts}.json`**, one file per invocation, one entry per checked model:

```json
{"checked_at": "2026-12-14T10:22:31Z", "seed": 20261212,
 "models": [{"model_id": "rerank-v5.0-pro", "n_queries": 20, "n_docs": 100, "noise_floor_max_diff": 0.0,
             "permutation_max_diff": 0.0, "subset_max_diff": 0.0, "tolerance": 0.001, "pointwise_passed": true,
             "billed_units": {"...": "meta.billed_units as reported by the last request"}}]}
```

**`verify/cross_modal_{ts}.json`**, one file per invocation (section 2 item 7):

```json
{"checked_at": "2026-12-14T10:22:31Z", "seed": 20261212, "model_id": "embed-v5.0-pro",
 "output_dimension_sent": null, "vector_length": 1536,
 "query_input_type": "search_query", "document_input_type": "search_document",
 "cases": [{"query_id": "mvr-3f9a1c0e7b2d4a65", "product_id": "...", "own_similarity": 0.0,
            "max_other_similarity": 0.0, "n_others": 20, "passed": true}],
 "n_passed": 0, "required": 4, "passed": false}
```

### 10.5 Write new

- `datasets/abo.py` and an `ImageQuery` model. The house `Query` holds text only and its `Dataset` base assumes text queries; follow its pattern, not the class.
- `evaluation/metrics.py` for Hit@k, reciprocal rank and first relevant rank. **Do not reuse the house `Evaluator`.** It computes graded nDCG and recall with an unjudged-document policy, and its default `condensed` policy drops every returned product that has no judgement. Here that is every product outside the query's group, so every system would score perfectly.
- `index.py` (FAISS; the house indexing writes to Elasticsearch), `pipelines.py`, `runner.py` (interleaving, cache modes, replay), the report, the power check (6.7) and the budget guard (9.6).

### 10.6 Do not reuse

`benchmark/providers/elasticsearch.py`, `benchmark/indexing.py`, `benchmark/search.py` (`RRFFuser`, `HybridSearch`, `SearchPipeline`: no fusion here), `docker-compose.yml`, `scripts/wait_for_es.py`, `scripts/sweep.py`, `benchmark/datasets/wands.py`, `Evaluator` and `QrelIndex`, `CachingSearcher`, and the `TimingSearcher` and `TimingReranker` decorators in `profiling.py` (they time whole calls including rate limiting and batching; per-call timing lives in the `CallRecord` instead).
