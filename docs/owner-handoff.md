# Owner handoff: the local, paid and manual steps

This guide is for Claude Code running on the owner's machine. It lists the steps that followed the code, kept as the reference for a rerun (Jira TO-232 and TO-245 to TO-249), in order, with the exact commands, what to record and where. `CLAUDE.md` (Guardrails, Commands) and `DESIGN.md` stay the source of truth; this file only orders the steps.

Where things stand (2026-12-16, from `docs/data-notes.md`): steps 0 to 5 have run (data, API checks, VLM pin, the four Cohere indexes, smoke runs, the confirmatory measured run), and from step 6 the spin run, the `small` gallery run, the `a-large` run, the caption variability run and the open-weight run (`b-dinov2`, `b-siglip2`, `small` gallery, `20261216T071351Z`). `replay` of the main run ran (`20261215T233545Z`, same results). The reports are in `results/`. The steps below stay as the reference for a rerun.

## Rules for Claude in this phase

- **Every paid command needs the owner's explicit go-ahead in the current session**, per command. Paid: `verify-cross-modal`, `verify-rerank-pointwise`, `index-build` (also without `--confirm-cost`: its probe embeds 100 items), `run --smoke`, `run --resume`, `run` with `--confirm-cost`, `run --variability`, `replay --fill-missing-rerank`. Never add `--confirm-cost` or `--fill-missing-rerank` on your own.
- Free commands Claude may run without asking: tests, lint, typecheck, `data-prepare` (after an approved fetch), `run` without `--confirm-cost` and without `--smoke`/`--resume` (it stops at the estimate), `run --materialize`, `replay` without `--fill-missing-rerank`, `analyze`, `report`, `cache-stats`, `cache-verify`. `data-fetch` needs the owner's go-ahead (several GB, hours).
- Pinning the VLM and the variant revisions, and every value in `prices.yaml`, are the owner's decisions. Claude may look up and propose values with their source; the owner confirms before they are written.
- Never modify `data/raw/`, `data/prepared/`, `runs/<id>/`, `indexes/<dir>/` by hand, never run `cache-purge`, never delete `cache/cache.sqlite`.

## Secrets: `.env`

API keys live in `.env` in the repository root. It is gitignored (`.env`, `.env.*`), and `.claude/settings.json` denies Claude reading or editing it with the file tools and denies the obvious shell reads (`cat`, `head`, `tail`, `less`, `more`, `grep`, `source`/`.` of `.env*`, bare `env`, `printenv`).

Claude must not read, source, print or copy `.env`, and must not echo a key variable. If a command fails because a key is unset, say which variable is missing and let the owner fix it.

Contents (the owner writes it):

```bash
COHERE_API_KEY=...
VLM_API_KEY=...
# optional: higher Hugging Face rate limits for the open-weight variants
HF_TOKEN=...
```

The code reads keys only from the process environment (`benchmark/config.py`, `Secret.value()`, at call time); it never reads `.env`. Two ways to get the keys into a paid command:

1. **Recommended: the owner runs paid commands in their own terminal.** Claude never has the keys in its environment. Claude prepares the command, checks the preconditions with free commands, and afterwards reads the log and outputs.

   ```bash
   set -a; . ./.env; set +a
   ```

2. **Claude runs paid commands on the owner's go-ahead.** The owner loads `.env` as above in the shell and starts `claude` from it. Claude's shell then inherits the keys. The deny rules stop the obvious reads, but they are not airtight against every shell command (for example `echo "$COHERE_API_KEY"`). For enforcement of the file rules on shell commands as well, the owner can turn on the sandbox (`/sandbox`); it does not hide environment variables.

## Prerequisites on the local machine

- Python 3.11 or later, `hatch` (`pipx install hatch`).
- About 15 GB free for `data/raw/` plus 3.3 GB for `data/prepared/`, plus room for indexes, cache and runs.
- `hatch run dev:test`, `hatch run dev:lint .`, `hatch run dev:typecheck` pass before anything paid.
- Optional, for `b-dinov2` and `b-siglip2` only: a CUDA GPU or an Apple GPU (MPS; set no `PYTORCH_ENABLE_MPS_FALLBACK`); the `gpu` hatch environment installs `torch==2.15.0` and `transformers==5.27.1`.

## Step 0: data (free, long)

The data from the cloud session is not in git. Fetch and prepare locally; prepare is byte-reproducible, so the local `data/prepared/` must match the counts in `docs/data-notes.md` ("Results of the first real fetch and prepare").

```bash
hatch run eval:data-fetch
```

```bash
hatch run eval:data-prepare
```

Fetch time is dominated by the render archive's header walk: about half an hour at `http.fetch_workers: 512`, hours at lower counts (`hatch run eval:fetch-probe` finds the best count for the network; `docs/data-notes.md`, "Fetch worker count"). It resumes from its progress files if interrupted. Compare the prepare log with the results section in `docs/data-notes.md`: gallery 122,573, usable groups 1,204, measured 1,164, spin queries 1,000. Record any difference there with the date.

## Step 1: API checks, `DESIGN.md` section 2 items 7 to 10 (TO-232, paid)

```bash
hatch run eval:verify-cross-modal
```

```bash
hatch run eval:verify-rerank-pointwise --model rerank-v5.0-fast
```

About 110 embeddings and about 6,200 document scorings per rerank model. They need `COHERE_API_KEY`, no prices. Each prints a Markdown summary: paste it into `docs/data-notes.md` under a new dated section for items 7 and 8. Exit 1 means the check failed (or a proxy cache hit): no JSON is written; read the log before rerunning.

From the results and Cohere's documentation, fill in `config.yaml` (owner confirms):

| Key | From |
|---|---|
| `models.embed.output_dimension` | item 7 |
| `models.embed.batch_size_image` | item 7 |
| `models.rerank.max_tokens_per_doc`, `query_budget_tokens` | item 8 |
| `models.rerank.billing_unit` (`tokens` or `search_units`) | item 8 |
| `models.rerank.pointwise_cache` | `false` only if the pointwise check failed |
| `variants.a+r-fast.rerank_model_id` | item 8, confirm the ID |

And in `prices.yaml`, with `source` and `looked_up` on every entry: `embed-v5.0-pro.image_input` (and confirm `input`), `rerank-v5.0-pro` and `rerank-v5.0-fast` (`unit`, `input`). Item 10 (the proxy) is optional; leave `proxy.layer` and `proxy.epoch` null unless the owner uses one.

## Step 2: pin the VLM (TO-246)

The owner chooses the VLM the target platform deploys or, without a target deployment, a mid-range model (`DESIGN.md` §4.2). Fill `models.vlm.provider` (`openai`, `anthropic` or `gemini`), `model_id`, `base_url`, and check item 9: the token-limit field (`max_tokens_field`), whether `temperature: 0` is accepted (else `null`), reasoning settings in `extra_params`. Rename the `PIN_BEFORE_RUN` entry in `prices.yaml` to the model ID and fill `input` and `output`. Optional: `variants.a-large.model_id`, and its price.

There is no separate VLM check command: the 20 test captions of item 9 are the smoke run's captions (step 4), which stops with exit 1 on an empty caption. Record the item 9 findings in `docs/data-notes.md`. No `PIN_BEFORE_RUN` may remain.

For the open-weight variants, the owner may pin `variants.b-dinov2.revision` and `variants.b-siglip2.revision` to a commit SHA (null resolves to the current SHA at load and is recorded), and fills `prices.yaml -> gpu`.

## Step 3: indexes (TO-245, paid)

`small-mvr` first (cheap), then `full`. Each build without `--confirm-cost` is the probe: it embeds 100 items, logs the token and dollar estimate, and exits. Show the estimate to the owner; only with their go-ahead rerun with `--confirm-cost`.

```bash
hatch run eval:index-build --index text --gallery small-mvr
```

```bash
hatch run eval:index-build --index image --gallery small-mvr
```

Then the same two with `--confirm-cost`, then both again with `--gallery full`. A rerun resumes from the cache; a complete matching index is left alone (exit 0). Open-weight variants, on a GPU: `hatch run gpu:index-build --index image --gallery full --variant b-dinov2` (and `b-siglip2`). Record the indexing cost from `index_meta.json` in TO-245.

## Step 4: smoke run (TO-247, paid)

```bash
hatch run eval:run --smoke --gallery small
```

```bash
hatch run eval:analyze --run <run_id>
```

```bash
hatch run eval:report --run <run_id>
```

20 reserved queries, cache `read_write`. Check: exit 0, no `empty_output`, `estimate_eligible: true` in the run config. These captions are the item 9 test captions. Prompt or setting changes are allowed only on these smoke queries (`DESIGN.md` section 4.7), never on measured ones.

## Step 5: measured run (TO-248, paid)

```bash
hatch run eval:run
```

This stops at the estimate (from the latest eligible smoke run). Show the estimate to the owner; with their go-ahead:

```bash
hatch run eval:run --confirm-cost
```

Then `analyze` and `report` on the run ID. The confirmatory run is MVR on the `full` gallery at `small` resolution (the defaults); `summary.json` must show `confirmatory: true`. Do not change `stats.families` after the run without saying so in the report.

## Step 6: optional runs (TO-249, paid)

Spin set (`--query-set spin`), `small` gallery, variants (`--variant a-large|a+r-fast`, `hatch run gpu:run --variant b-dinov2|b-siglip2`), caption variability (`run --variability <run_id> --confirm-cost`, then `analyze --run <id> --variability-run <var_id>`). Each needs its own estimate and go-ahead. Link them from the main report with `report --run <main_id> --related-run <id>`. After a report is final, copy it with its settings and statistics files into `results/<run_id>/` by hand and add the run to `results/README.md` (`DESIGN.md` §9.2).

## When something fails

| Exit | Meaning | Next |
|---|---|---|
| 2 | config, price, data, index or progress-log problem found before any paid call | fix what the log names and rerun |
| 1 (run) | failure rate above `run.max_failure_rate`, `empty_output` in a smoke run, proxy cache hit, the FAISS thread count no longer equal to `search.faiss_threads` before a query, or a local model error | read the log; continue with `run --resume <run_id>` (paid, ask first) |
| 1 (index build) | a batch failed or an existing directory failed its integrity check | rerun; the cache keeps what was paid for |
| killed run | no CSVs | `run --materialize <run_id>` (free) |

After each step, record findings in `docs/data-notes.md`, update the Jira ticket, and commit the config and notes changes on the working branch (`CLAUDE.md`, Commits).
