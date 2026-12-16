# photo-to-catalog-bench

A customer takes a photo of a product and wants the matching catalog entry. A common plan on LLM platforms is to ask a vision-language model (VLM) to describe the photo, embed the description, and run a text search over the catalog. This benchmark measures that plan against two alternatives that need no VLM, all built on the same multimodal embedding model, and reports which one finds the right product more often, how fast, and at what cost.

The point is the method: which approach is better is only known because it was measured, under identical conditions, with confidence intervals and paired significance tests. The benchmark compares a typical implementation of each approach; it does not try to build the best possible system.

## Results

The main run of 2026-12-15: 1,164 rendered product photos searched in the whole catalog (122,573 listings). It is the only confirmatory run.

| | A: caption, then text search | A+R: A with reranking | B: image search | C: photo against the text index |
|---|---:|---:|---:|---:|
| Right product first (Hit@1) | 18.0% | 17.7% | **36.8%** | 13.2% |
| Right product in the first five (Hit@5) | 37.1% | 36.9% | **57.2%** | 30.8% |
| Right product in the first ten (Hit@10), exploratory | 46.5% | 45.4% | 62.5% | 38.4% |
| Median response time | 2.50 s | 2.97 s | 0.38 s | 0.29 s |
| Cost per 1,000 searches | $2.61 | $3.83 | $0.10 | $0.10 |

Searching the catalog photos (B) finds the right product first twice as often as captioning the photo (A): +18.7 points (95% CI 15.5 to 21.8). It also answers faster and costs less per search, but needs an image index of its own. Captioning does better than matching the photo to the text index directly (C), by 4.8 points (2.6 to 7.0). The differences of B and C against A in Hit@1, Hit@5, MRR@100 and response time hold up in the pre-registered tests (Holm-adjusted). Reranking (A+R) is an exploratory comparison: its Hit@1 differs from A by -0.3 points (95% CI -2.4 to +1.8).

**On 999 real customer photos, B had no lead over A.** The photos of the main run are computer renders. An exploratory run of 2026-12-16 searched photos that customers posted with Amazon reviews, in the same catalog:

| | A | A+R | B | C |
|---|---:|---:|---:|---:|
| Hit@1 | 28.4% | 31.2% | 28.3% | 20.5% |
| Hit@5 | 53.1% | 56.5% | 50.3% | 41.6% |
| Hit@10 | 60.8% | 65.0% | 58.5% | 51.5% |
| Median response time | 2.61 s | 3.07 s | 0.38 s | 0.30 s |
| Cost per 1,000 searches | $3.12 | $4.29 | $0.16 | $0.16 |

B and A find the right product first about equally often (-0.1 points, 95% CI -3.4 to +3.2), and reranking adds 2.8 points to A (0.3 to 5.2). B keeps its advantage in speed and cost. The two runs are not a paired comparison: most customer photos show other products than the renders do, so this run cannot tell whether the photos or the products are the cause. An AI model screened the photos before any search and kept 1,000 of 1,257 (80%); most of the rejected ones did not show the product recognisably.

Checked after the results were known: for 47% of these photos, the right product shares an identical catalog picture with a listing that counts as a different product (another size or a re-listing), against 11% in the main run. This makes every system's score too low, but it does not explain why B has no lead: among the products without such a twin, A finds 30.8% first and B 31.4%. Details are in `docs/data-notes.md`.

In the other exploratory runs B had the higher Hit@1, with turntable photos (studio photos close in style to the catalog), on a smaller catalog and next to a larger caption model; on the smaller catalog, image search with two open-weight models was above A too, and below B. All reports are in [`results/`](results/README.md), the figures of every run in `docs/data-notes.md`.

## Systems

| | System | Query | Searches |
|---|---|---|---|
| A | Caption, then text search | VLM caption, embedded as text | Text index (one vector per product) |
| A+R | A with reranking | A's caption, reranked over A's top 100 | Text index |
| B | Visual search | Photo, embedded as an image | Image index (one vector per catalog image) |
| C | Cross-modal search | Photo, embedded as an image | The same text index as A |

A vs C isolates the captioning step: same model, same index, and the only difference is whether a VLM first turns the photo into text. A vs B shows what a separate image index adds. Every system uses Cohere Embed 5 Pro; A+R uses Cohere Rerank 5. The VLM is Claude Sonnet 5.5, pinned by the owner as the middle of Anthropic's range. Optional exploratory variants: a larger VLM (`a-large`), Rerank 5 Fast (`a+r-fast`), and open-weight image models on a GPU (`b-dinov2`, `b-siglip2`).

## What is measured

- **Accuracy:** Hit@1, Hit@5 and MRR@100 per system, plus A's Hit@100 as the ceiling for A+R. Hit@10 was added after the runs, at the owner's request, and is exploratory: it is in no pre-registered family and comes with CIs only. `DESIGN.md` section 6.1 explains why recall, precision and nDCG are not used.
- **Latency:** median and p95 per system and per stage, client-side, at concurrency 1 over persistent connections.
- **Cost:** per 1,000 queries from provider-reported usage, with A's token breakdown; one-time indexing cost reported separately.
- **Statistics:** percentile bootstrap CIs, paired sign-flip permutation tests for accuracy, Wilcoxon signed-rank for latency, and Holm correction within two pre-registered families. Primary: Hit@1 for A vs B and A vs C. Secondary: Hit@5, MRR@100 and total latency for the same pairs. Everything else is exploratory and reported with CIs only.

`DESIGN.md` section 6 defines each test; section 8 lists the limitations the report must state.

## Data

[Amazon Berkeley Objects (ABO)](https://amazon-berkeley-objects.s3.amazonaws.com/index.html): product listings with English metadata form the catalog, and catalog images form the image index. Queries are the background renders of the ABO multi-view retrieval (MVR) benchmark, one per relevance group, standing in for customer photos; frames from 360° turntable sequences and customer photos from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) form two optional query sets. Relevance is membership in the same MVR group. Selection, filtering and preprocessing rules are in `DESIGN.md` section 3.

The sources disagree on the license: every file in the dataset bucket (license file, READMEs, `index.html`) says CC BY 4.0, while the AWS Open Data registry says CC BY-NC 4.0 (`docs/data-notes.md` item 1). By the owner's decision (`DESIGN.md` v2.8.21) the data is used under the CC BY-NC 4.0 terms, so it is treated as non-commercial. Amazon Reviews 2023 states no licence; its photos are used for research only, and only the few examples in the report are published.

## Development

```bash
hatch run dev:test
```

```bash
hatch run dev:lint .
```

```bash
hatch run dev:typecheck
```

CI (`.github/workflows/ci.yml`) runs the same three checks.

## Requirements

- Python 3.11 or later and [hatch](https://hatch.pypa.io/) (`pipx install hatch`).
- A Cohere API key (`COHERE_API_KEY`) and an API key for the pinned VLM (`VLM_API_KEY`).
- Disk space for the data commands: about 15 GB under `data/raw/` (archives 3.2 GB, extracted small images 3.6 GB, the render archive's member index and walk progress 1.3 GB, the spin frames 6.5 GB, renders 0.3 GB), plus `data/prepared/`. The `original` resolution of the `full` gallery would add about 110 GB and needs `--allow-large-fetch`.
- Time for the first fetch: dominated by the walk over the render archive's tar headers (about 3 GB of request traffic), which takes about half an hour at the default `http.fetch_workers: 512` on a connection that sustains it and many hours at 16 workers (4 to 5 from a cloud session close to the bucket, about 15 from the owner's network); `hatch run eval:fetch-probe` finds the best worker count for a network; later fetches resume and make no requests for what is already there.
- For the open-weight variants only: a CUDA GPU or an Apple GPU (MPS) and the optional `torch`/`transformers` dependency group.

## Running the benchmark

Each command below is a logical name from `DESIGN.md` section 9.3; it runs as `hatch run eval:<script>`. The order follows section 9.5.

1. Run the section 2 checks and write them up in `docs/data-notes.md`.
2. Fetch and prepare the data: `bench data fetch` (needs the owner's go-ahead; logs to `logs/data_fetch_{ts}.log`), then `bench data prepare` (no network; logs to `logs/data_prepare_{ts}.log`). A prepare that fails part-way leaves no `prepare_meta.json`, so later commands refuse to start on its output.
3. Sanity-check the models: `bench verify cross-modal` (images and texts share one vector space) and `bench verify rerank-pointwise` (rerank scores do not depend on the other documents in the request).
4. Build the indexes, `small-mvr` first, then `full`: `bench index build --index text|image --gallery <gallery>`. Without `--confirm-cost` this embeds a 100-item sample and prints an estimate.
5. Pin the VLM in `config.yaml` and fill in its price in `prices.yaml`.
6. Smoke run on 20 reserved queries: `bench run --smoke --gallery small`, then `analyze` and `report` on it as an end-to-end check.
7. Measured run: `bench run --confirm-cost` (MVR queries, `full` gallery). It needs a smoke run as the source of its cost estimate.
8. `bench analyze --run <run_id>`, then `bench report --run <run_id>`.

Optional runs: the turntable query set (`--query-set spin`), the customer photo query set (`--query-set customer`, full gallery only, exploratory; build it with `bench data customer --fetch N` and `--build`, `DESIGN.md` section 3.8), the `small` gallery, variants (`--variant <id>`), and caption variability (`bench run --variability <run_id>`). If search or aggregation code changes after a run, `bench replay --run <run_id>` recomputes rankings from the run's recorded captions, vectors and rerank scores, without a new live pass.

### Cost safety

- `index build` and every `run` refuse to start while a model they call has no price in `prices.yaml`.
- A full index build or measured run prints an estimate and needs `--confirm-cost`.
- Every model call goes through a local SQLite cache (`cache/cache.sqlite`), so rebuilds, smoke runs, replays and re-analysis do not pay twice. The measured pass writes to the cache but never reads from it, so its latency and usage come from real calls.
- An interrupted run continues with `bench run --resume <run_id>`; at most the query in flight is lost.

## Outputs

Each run lives in `runs/<run_id>/`, where `run_id` is the UTC start time (`YYYYMMDDTHHMMSSZ`):

- `run_config_{ts}.json`: resolved config with secrets redacted, model IDs and revisions, index hashes, host and library versions.
- `per_query_{ts}.csv`, `result_{ts}.csv`, `calls_{ts}.jsonl`, `query_vectors_{ts}.npz`: per-query measurements, ranked lists, one line per API call, query vectors.
- From `analyze`: `metrics_{ts}.csv`, `comparison_{ts}.csv`, `latency_comparison_{ts}.csv`, `analysis_{ts}.json`, `summary.json`.
- From `report`: `report/report.md` (a plain-language summary followed by a technical appendix), `report/examples.html` with side-by-side examples, and plots as PNG and SVG.

Schemas are in `DESIGN.md` section 10.4.

## Repository

| Path | Content |
|---|---|
| `DESIGN.md` | Architecture, methodology and decisions; the source of truth |
| `PLAN.md` | Tasks, dependencies, acceptance criteria and status |
| `docs/data-notes.md` | Findings of the section 2 checks, and the figures of every run |
| `CLAUDE.md` | Working rules for Claude Code agents |
| `config.yaml`, `prices.yaml` | Models, seeds, sizes and statistics; prices with source and date |
| `benchmark/` | The package (layout in `DESIGN.md` section 9.2) |
| `scripts/` | One module per command |
| `tests/` | Unit tests; no test touches the network |
| `results/` | Final reports with their settings and statistics, and the image credits |

`data/`, `cache/`, `logs/`, `indexes/`, `runs/` and `verify/` hold local state and are not committed. Copies of the final reports are in [`results/`](results/README.md).

## Provenance and license

Parts of the code are adapted from [`TensorOpt/search-rag-evaluation`](https://github.com/TensorOpt/search-rag-evaluation) at commit `af05a46` (MIT License). `DESIGN.md` section 10 lists what is reused and how it changes.

This repository is licensed under the Apache License 2.0; see `LICENSE`. `NOTICE` carries the MIT notice of the adapted house code. The images and product data in `results/` are under the Amazon Berkeley Objects licence, not Apache 2.0, as `NOTICE` says.
