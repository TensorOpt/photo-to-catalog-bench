"""``bench run``: the measured live pass, a smoke run, a caption variability run, a resume or a materialisation (DESIGN.md §5.3, §5.7, §5.8, §9.3, §9.6).

PAID: every mode but ``--materialize`` calls the VLM, the embedding model and the reranker. The owner runs it; agents
never do (CLAUDE.md, Guardrails).

Modes:

- ``bench run [--query-set mvr|spin|customer] [--gallery full|small|small-mvr|small-spin] [--variant ID]...``: the measured
  pass (cache ``write_only``, warm-up first). The budget guard comes first: ``prices.yaml`` must price every model,
  a matching estimate-eligible smoke run (the latest, or ``--estimate-from <smoke_run_id>``) gives the average usage
  per query, and the command logs the estimated cost of all calls x (measured queries + warm-up queries) and stops
  unless ``--confirm-cost`` is given. The ``customer`` set (DESIGN.md §3.8) runs on ``--gallery full`` only, takes its
  20 warm-up queries from the MVR set and is exploratory, like the spin set; ``--smoke`` is always the MVR smoke queries.
- ``--variant b-dinov2|b-siglip2`` runs that open-weight model on the local GPU next to the main systems: the run needs the
  optional dependency group, a CUDA or Apple (MPS) GPU, the variant's image index (``bench index build --variant``) and
  ``prices.yaml -> gpu``; the model is loaded while the run is planned, before any paid call.
- ``--smoke [--gallery full|small|small-mvr] [--variant ID]...``: the 20 MVR smoke queries, cache ``read_write``, no
  warm-up, no ``--confirm-cost``; it still needs prices. It is the source of estimates.
- ``--variability <run_id>``: PAID, needs ``--confirm-cost``. Captions a seeded subset of ``run.variability.n_queries``
  measured queries of that run ``run.variability.repeats`` times with its VLM settings and searches each caption as in A
  (cache ``write_only``, no warm-up) into a run directory of its own. It takes query set, gallery and variants from the
  source run, so ``--query-set``, ``--gallery``, ``--variant`` and ``--estimate-from`` are refused with it. The budget guard
  prices the pairs at the source run's average VLM and caption-embedding usage per query and stops unless
  ``--confirm-cost`` is given. Needs ``COHERE_API_KEY`` and ``VLM_API_KEY``. ``bench analyze --variability-run`` reads it.
- ``--resume <run_id>``: continues an interrupted run (a variability run from its next (query, repeat) pair) from its
  ``progress.jsonl``; inherits the approval of the run (no ``--confirm-cost``), still checks prices and logs the estimate
  of what is left before its first call, or that no estimate is available when no matching smoke run is left. Open-weight
  variants are loaded at the revision the run recorded in ``resolved_models``, never at the current ``main``, on the device they ran on (a resume on the other device is refused).
- ``--materialize <run_id>``: rebuilds the CSVs of a killed run from its ``progress.jsonl``; makes no call.

Exit codes: 0 success (or the estimate, when ``--confirm-cost`` is missing), 1 when a main system is above
``run.max_failure_rate``, a smoke run was stopped by ``empty_output``, the proxy answered from its cache or an open-weight
model failed (``LocalEmbeddingError``: ``progress.jsonl`` keeps the finished queries, ``--resume`` continues), 2 for a
config, price, prepared-data, index or progress-log problem found before a paid call, ``--materialize`` of a replay, or a run
ID (the start second) that names an existing run directory. Logs to ``logs/run_{ts}.log``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from benchmark.budget import (
    estimate_cost,
    estimate_variability_cost,
    find_smoke_run,
    require_run_prices,
    require_variability_prices,
)
from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.common.timestamps import timestamp_of
from benchmark.config import (
    A_LARGE,
    CUSTOMER_QUERY_SET,
    QUERY_SETS,
    VARIANT_IDS,
    Config,
    ConfigError,
    load_config,
    load_prices,
)
from benchmark.datasets.prepared import GALLERIES, GALLERY_FULL
from benchmark.index import IndexIntegrityError
from benchmark.io_csv import RUN_MODE_MEASURED, RUN_MODE_REPLAY, RUN_MODE_VARIABILITY
from benchmark.providers.local_image import LocalEmbeddingError, load_variant
from benchmark.runner import (
    SMOKE_QUERY_SET,
    ProgressLogError,
    ProxyCacheHitError,
    RunPlan,
    check_variants,
    execute,
    finish,
    make_client_factory,
    plan_resume,
    plan_run,
    require_free_run_dir,
    stored_run_config,
)
from benchmark.search import FaissThreadsError
from benchmark.variability_run import (
    VariabilityPlan,
    execute_variability,
    finish_variability,
    plan_variability,
    plan_variability_resume,
)
from scripts._cli import (
    DEFAULT_CONFIG,
    DEFAULT_PRICES,
    EXIT_FAILED,
    EXIT_OK,
    EXIT_REFUSED,
    make_http_client,
    starting_clock,
    utc_now,
)

logger = get_logger(__name__)

#: The request kinds that start a run directory of their own (a resume and a materialisation reopen one).
NEW_RUN_KINDS = ("run", "smoke", "variability")
_GALLERY_CHOICES = (GALLERY_FULL, "small", *(g for g in GALLERIES if g != GALLERY_FULL))


@dataclass(frozen=True)
class Request:
    """A checked command line: what to do and, for a new run, its resolved query set, gallery and variants.

    ``kind`` is ``run``, ``smoke``, ``variability``, ``resume`` or ``materialize``; ``run_id`` is the source run of the
    last three (the run a variability run repeats).
    """

    kind: str
    query_set: str | None = None
    gallery: str | None = None
    variants: tuple[str, ...] = ()
    run_id: str | None = None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query-set", choices=QUERY_SETS, help="the query set (default: defaults.query_set)")
    parser.add_argument(
        "--gallery",
        choices=_GALLERY_CHOICES,
        help="the gallery; small is small-mvr or small-spin by the query set (default: defaults.gallery)",
    )
    parser.add_argument("--variant", action="append", choices=VARIANT_IDS, default=[], help="add a variant (repeatable)")
    parser.add_argument("--smoke", action="store_true", help="run the 20 MVR smoke queries (cache read_write, no warm-up)")
    parser.add_argument(
        "--variability", metavar="RUN_ID", help="PAID: caption a seeded subset of this run's queries again and again (needs --confirm-cost)"
    )
    parser.add_argument("--resume", metavar="RUN_ID", help="continue an interrupted run")
    parser.add_argument("--materialize", metavar="RUN_ID", help="rebuild the CSVs of a run from its progress.jsonl")
    parser.add_argument("--estimate-from", metavar="SMOKE_RUN_ID", help="the smoke run to estimate the cost from")
    parser.add_argument("--confirm-cost", action="store_true", help="run after the estimate (a measured run needs it)")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    parser.add_argument("--prices", default=DEFAULT_PRICES, help="path of prices.yaml (required: the budget guard needs prices)")
    return parser


def resolve_request(args: argparse.Namespace, config: Config) -> Request:
    """The invalid combinations of DESIGN.md §9.3 fail here, as a ``ConfigError``, before any work is done."""
    modes = [
        name
        for name, given in (("--smoke", args.smoke), ("--variability", args.variability), ("--resume", args.resume), ("--materialize", args.materialize))
        if given
    ]
    if len(modes) > 1:
        raise ConfigError(f"{' and '.join(modes)} cannot be combined: each is its own mode")
    if (args.smoke or args.materialize) and (args.confirm_cost or args.estimate_from):
        flags = [f for f, v in (("--confirm-cost", args.confirm_cost), ("--estimate-from", args.estimate_from)) if v]
        raise ConfigError(f"{', '.join(flags)} cannot be combined with {modes[0]}: it needs no estimate approval")
    if args.variability and args.estimate_from:
        raise ConfigError("--estimate-from cannot be combined with --variability: its estimate comes from the run it repeats")
    if args.variability or args.resume or args.materialize:
        given = [flag for flag, value in (("--query-set", args.query_set), ("--gallery", args.gallery), ("--variant", args.variant)) if value]
        if given:
            raise ConfigError(
                f"{', '.join(given)} cannot be combined with {modes[0]}: query set, gallery and variants come from the source run"
            )
        kind = "variability" if args.variability else "resume" if args.resume else "materialize"
        return Request(kind, run_id=args.variability or args.resume or args.materialize)
    if args.smoke:
        if args.query_set not in (None, SMOKE_QUERY_SET):
            raise ConfigError(f"--smoke always runs the {SMOKE_QUERY_SET} smoke queries, not --query-set {args.query_set}")
        query_set = SMOKE_QUERY_SET
    else:
        query_set = args.query_set or config.defaults.query_set
    gallery = args.gallery or config.defaults.gallery
    if args.smoke and gallery == "small-spin":
        raise ConfigError("--smoke cannot use --gallery small-spin: its queries are the MVR smoke queries")
    if query_set == CUSTOMER_QUERY_SET and gallery != GALLERY_FULL:
        raise ConfigError(f"the {CUSTOMER_QUERY_SET} query set runs on the full gallery only (DESIGN.md §3.8), not --gallery {gallery}")
    gallery = f"small-{query_set}" if gallery == "small" else gallery
    if gallery in GALLERIES and gallery != GALLERY_FULL and gallery != f"small-{query_set}":
        raise ConfigError(f"--gallery {gallery} does not go with the {query_set} query set")
    variants = check_variants(config, args.variant)
    return Request("smoke" if args.smoke else "run", query_set, gallery, variants)


def _require_api_keys(config: Config, variants: tuple[str, ...], *, rerank: bool = True) -> None:
    """``ConfigError`` for a missing API key, before the cache file or any run directory is created.

    A caption variability run reranks nothing (``rerank`` false), so it needs no rerank key.
    """
    secrets = [config.models.embed.api_key, config.models.vlm.api_key]
    if rerank:
        secrets.append(config.models.rerank.api_key)
    large = config.variants.a_large.vlm
    if A_LARGE in variants and large is not None:
        secrets.append(large.api_key)
    for secret in secrets:
        secret.value()


def _prepare_variability(config: Config, request: Request, args: argparse.Namespace) -> VariabilityPlan | None:
    """The checked plan of a variability run (or its resume), the prices and the estimate (DESIGN.md §9.6).

    The estimate is the pairs to run x the source run's average VLM and caption-embedding usage; a new run stops
    after it unless ``--confirm-cost`` is given. ``None`` when the command must stop without running.
    """
    assert request.run_id is not None
    plan = plan_variability_resume(config, request.run_id) if request.kind == "resume" else plan_variability(config, request.run_id)
    prices = load_prices(args.prices)
    require_variability_prices(config, prices)
    if not plan.pairs:
        return plan  # a finished run has nothing left to price
    estimate = estimate_variability_cost(config, prices, plan.source_dir, n_calls=len(plan.pairs))
    logger.info("%s", estimate.describe())
    if plan.resume is None and not args.confirm_cost:
        logger.info("nothing was run: pass --confirm-cost to run for this estimate")
        return None
    return plan


def _prepare(config: Config, request: Request, args: argparse.Namespace) -> RunPlan | VariabilityPlan | None:
    """Everything before the first paid call: the checked plan, the prices and the estimate (DESIGN.md §9.6).

    ``None`` when the command must stop without running (a measured or variability run without ``--confirm-cost``).
    """
    if request.kind == "variability" or (
        request.kind == "resume"
        and request.run_id is not None
        and stored_run_config(config, request.run_id)["run_mode"] == RUN_MODE_VARIABILITY
    ):
        return _prepare_variability(config, request, args)
    # Prices first, before an open-weight model is put on the GPU (DESIGN.md §9.6).
    prices = load_prices(args.prices)
    if request.kind == "resume":
        assert request.run_id is not None
        require_run_prices(config, prices, stored_run_config(config, request.run_id)["variants"])
        plan = plan_resume(config, request.run_id, load=load_variant)
    else:
        assert request.query_set is not None and request.gallery is not None
        require_run_prices(config, prices, request.variants)
        plan = plan_run(
            config, smoke=request.kind == "smoke", query_set=request.query_set, gallery=request.gallery,
            variants=request.variants, load=load_variant,
        )  # fmt: skip
    if plan.run_mode != RUN_MODE_MEASURED or not plan.queries:
        return plan  # a smoke run is the source of estimates and needs none; a finished run has nothing left to price
    try:
        smoke_run = find_smoke_run(
            config,
            plan.variants,
            plan.prompt_sha256,
            devices={variant: loaded.resolved.device for variant, loaded in plan.variant_models.items()},
            estimate_from=args.estimate_from,
        )
    except ConfigError:
        if plan.resume is None or args.estimate_from is not None:
            raise
        # A resume inherits the approval of its run, so a smoke run that is gone only costs the estimate (DESIGN.md §9.6).
        logger.info("no estimate is available for the rest of the run, continuing on the run's own approval (no matching smoke run)")
        return plan
    estimate = estimate_cost(
        config, prices, plan.variants, smoke_run, n_queries=len(plan.queries), n_warmup=len(plan.warmup)
    )
    logger.info("%s", estimate.describe())
    if plan.resume is None and not args.confirm_cost:
        logger.info("nothing was run: pass --confirm-cost to run for this estimate")
        return None
    return plan


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    started = utc_now()
    try:
        config = load_config(args.config)
        request = resolve_request(args, config)
        if request.kind in NEW_RUN_KINDS:
            # Before a model is loaded or the log file is opened: a refused run touches nothing of the first run's.
            require_free_run_dir(config, started)
    except FileNotFoundError as exc:  # raised by the loaders for a missing file; any other one is a bug
        logger.error("file not found: %s", exc.filename)
        return EXIT_REFUSED
    except ConfigError as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    setup_logging(log_dir=config.paths.logs_dir, timestamp=timestamp_of(started), name="run")
    try:
        if request.kind == "materialize":
            assert request.run_id is not None
            run_dir = config.paths.runs_dir / request.run_id
            run_mode = stored_run_config(config, request.run_id)["run_mode"]
            if run_mode == RUN_MODE_REPLAY:
                raise ConfigError(f"run {request.run_id} is a replay: a replay is materialised when it finishes, there is nothing to rebuild")
            if run_mode == RUN_MODE_VARIABILITY:
                return finish_variability(run_dir).exit_code
            return finish(config, run_dir).exit_code
        plan = _prepare(config, request, args)
        if plan is None:
            return EXIT_OK
        if isinstance(plan, VariabilityPlan):
            _require_api_keys(config, (), rerank=False)
        else:
            _require_api_keys(config, plan.variants)
    except FileNotFoundError as exc:
        logger.error("file not found: %s", exc.filename)
        return EXIT_REFUSED
    except (ConfigError, IndexIntegrityError, ProgressLogError) as exc:  # includes PreparedDataError and a missing API key
        logger.error("%s", exc)
        return EXIT_REFUSED
    http = make_http_client(config)
    try:
        if isinstance(plan, VariabilityPlan):
            result = execute_variability(plan, make_clients=make_client_factory(config, http), now=starting_clock(started, utc_now))
        else:
            result = execute(plan, make_clients=make_client_factory(config, http), now=starting_clock(started, utc_now))
    except (ProxyCacheHitError, FaissThreadsError) as exc:  # progress.jsonl keeps the finished queries
        logger.error("%s", exc)
        return EXIT_FAILED
    except LocalEmbeddingError as exc:  # an open-weight model or its preprocessing raised, or returned an unusable output: progress.jsonl keeps the finished queries
        logger.error("a local model failed, the run stopped (continue it with --resume): %s", exc)
        return EXIT_FAILED
    finally:
        http.close()
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
