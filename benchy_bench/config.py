"""Paths and settings shared by every module.

benchy-bench is run from a clone of its repository (`uv sync` installs it
in place), so the files that ship beside the code, such as the reference
mesh, the sandbox definition and the lineup, are found relative to this
file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
# What each run leaves behind: transcripts, meshes, renders. Large, and
# not part of this repository; published editions are kept in
# RUNS_REPOSITORY.
RUNS_DIR = ROOT / 'runs'
# Each edition's leaderboard, combined results and gallery. Small, and
# committed here.
RESULTS_DIR = ROOT / 'results'
RUNS_REPOSITORY = 'https://github.com/samkorn/benchy-bench-runs'
REFERENCE_DIR = ROOT / 'reference'
SANDBOX_DIR = ROOT / 'sandbox'
COMPOSE_PATH = SANDBOX_DIR / 'compose.yaml'
DEFAULT_LINEUP_PATH = ROOT / 'lineup.toml'
ENV_PATH = ROOT / '.env'

API_KEY_NAME = 'OPENROUTER_API_KEY'
SANDBOX_TYPES = ('modal', 'docker')
# The sandbox plug-in needs the 1.5 Modal client, which predates the
# newest image builder. A Dockerfile image builds the same on either, so
# the older builder is asked for by name.
MODAL_IMAGE_BUILDER = '2025.06'


def prepare_environment() -> None:
    """Load `.env` and set what the Modal sandbox needs.

    Values already set in the environment win over the ones in `.env`.
    """
    load_dotenv(ENV_PATH)
    os.environ.setdefault('MODAL_IMAGE_BUILDER_VERSION', MODAL_IMAGE_BUILDER)


def require_api_key() -> None:
    """Stop with a clear message if the OpenRouter key is missing."""
    if not os.environ.get(API_KEY_NAME):
        message = (
            f"{API_KEY_NAME} is not set. Copy .env.example to .env and "
            "put your OpenRouter key in it (see the README)."
        )
        raise SystemExit(message)


def edition_dir(edition: str) -> Path:
    """The folder that holds one edition's runs."""
    return RUNS_DIR / edition


def results_dir(edition: str) -> Path:
    """The folder that holds one edition's leaderboard and summaries."""
    return RESULTS_DIR / edition


def require_runs(folder: Path, found: list) -> None:
    """Stop with directions if an edition's run files are not here.

    The summaries in `results/` are built from the run files, so a
    command that rebuilds them must not go ahead with none: it would
    replace a real leaderboard with an empty one.
    """
    if found:
        return
    message = (
        f"No runs found in {relative_to_root(folder)}. Run files are not "
        f"part of this repository. To work with a published edition, "
        f"clone {RUNS_REPOSITORY} into runs/ (see the README)."
    )
    raise SystemExit(message)


def from_root(path: str | Path) -> Path:
    """Resolve a path that was stored relative to the repository."""
    return ROOT / path


def relative_to_root(path: str | Path) -> str:
    """Store a path relative to the repository where that is possible.

    Results are meant to be shared, so they should not carry the layout
    of the machine that produced them.
    """
    resolved = Path(path).resolve()
    if resolved.is_relative_to(ROOT):
        return resolved.relative_to(ROOT).as_posix()
    return str(path)
