"""Day 17 paths, environment loading and the agent configurations compared in the optimisation experiments.

Secrets: GROQ_API_KEY comes from .env in this project, or from the file named by DAY17_ENV_FILE (used to read the
learner's existing Day 14 .env in place, so the key is never copied). Nothing here prints a key.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"
INDEX_DIR = PROJECT_ROOT / ".chroma-index"  # local, git-ignored; rebuilt from the vendored policies when missing
DATA = PROJECT_ROOT / "data"


def load_env() -> None:
    explicit = os.getenv("DAY17_ENV_FILE")
    load_dotenv(Path(explicit) if explicit else PROJECT_ROOT / ".env", override=False)


def require_groq_key() -> None:
    load_env()
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set: create .env from .env.example or set DAY17_ENV_FILE")


@dataclass(frozen=True)
class AgentConfig:
    """One agent configuration. `baseline` = the Day 15 agent exactly as it ran on Day 15."""

    name: str
    model: str = "openai/gpt-oss-120b"
    reasoning_effort: str | None = None  # None = provider default (Day 15 behaviour)
    max_completion_tokens: int = 1024
    compact_tool_output: bool = False  # trim search_kb observations to what the model needs
    kb_result_cache: bool = False  # reuse search_kb results for an identical (normalised) query
    response_cache: bool = False  # reuse a final answer for an identical KB-only question
    max_steps: int = 6

    def as_dict(self) -> dict:
        return asdict(self)


BASELINE = AgentConfig(name="baseline")
OPTIMIZED = AgentConfig(
    name="optimized", reasoning_effort="low", compact_tool_output=True, kb_result_cache=True, response_cache=True
)
CONFIGS = {c.name: c for c in (BASELINE, OPTIMIZED)}
