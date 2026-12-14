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


def test_the_open_weight_group_pins_what_the_connector_imports() -> None:
    """``huggingface_hub`` is imported directly by the connector, so it is declared and pinned (DESIGN.md §4.8, §9.1)."""
    import tomllib

    group = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]["open-weight"]
    pins = {requirement.split("==")[0]: requirement.split("==")[1] for requirement in group if "==" in requirement}
    assert pins["transformers"] == "5.27.1" and pins["huggingface_hub"] == "2.7.0"
    major, minor, *_ = (int(part) for part in pins["huggingface_hub"].split("."))
    assert (2, 4) <= (major, minor) < (3, 0)  # transformers 5.27.1 requires huggingface-hub>=2.4.0,<3.0
