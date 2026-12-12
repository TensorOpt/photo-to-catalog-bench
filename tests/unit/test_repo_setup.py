"""Repository setup checks (DESIGN.md §4.2, §9.2)."""

import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PACKAGES = [
    "benchmark",
    "benchmark.common",
    "benchmark.datasets",
    "benchmark.providers",
    "benchmark.evaluation",
    "benchmark.report",
    "scripts",
]

LOCAL_STATE_DIRS = ["data/", "cache/", "logs/", "indexes/", "runs/", "verify/", "scratch/"]


def test_packages_import() -> None:
    for name in PACKAGES:
        importlib.import_module(name)


def test_caption_prompt_matches_design() -> None:
    design = (ROOT / "DESIGN.md").read_text(encoding="utf-8")
    match = re.search(
        r"Caption prompt \(`prompts/caption_v1\.txt`.*?\n\n```\n(.*?)```", design, re.DOTALL
    )
    assert match is not None, "caption prompt block not found in DESIGN.md §4.2"
    prompt = (ROOT / "prompts" / "caption_v1.txt").read_text(encoding="utf-8")
    assert prompt == match.group(1)


def test_local_state_directories_are_ignored() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for directory in LOCAL_STATE_DIRS:
        assert directory in ignored


def test_agent_definitions_match_workflow_roles() -> None:
    for role in ("fable", "opus", "sonnet"):
        text = (ROOT / ".claude" / "agents" / f"{role}.md").read_text(encoding="utf-8")
        frontmatter = text.split("---\n")[1]
        fields = dict(line.split(": ", 1) for line in frontmatter.strip().splitlines())
        assert fields["name"] == role
        assert fields["description"]
