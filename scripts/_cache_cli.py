"""Shared plumbing of the ``bench cache`` commands (DESIGN.md §9.3)."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.common.cache import DiskCache
from benchmark.config import Config, ConfigError, load_config

DEFAULT_CONFIG = "config.yaml"


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    """Add the shared ``--config`` option to ``parser`` and parse ``argv``."""
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    return parser.parse_args(argv)


def load_existing_cache(config_path: str) -> tuple[Config, DiskCache]:
    """Load the config and open the cache file it names; never creates a missing cache."""
    config = load_config(config_path)
    cache_file: Path = config.paths.cache_file
    if not cache_file.is_file():
        raise ConfigError(f"cache file {cache_file} does not exist")
    return config, DiskCache(cache_file)
