"""Shared Day 15 configuration: project paths, .env loading and the Groq model name.

Secrets: the Groq key is read from ``.env`` in the project root, or from the file named by ``DAY15_ENV_FILE``
(used to read the learner's existing Day 14 ``.env`` in place, so the key is never copied). Keys are never printed.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"
LLM_MODEL = "openai/gpt-oss-120b"


def load_env() -> None:
    """Load GROQ_API_KEY (never overriding variables already set). Prints nothing."""
    explicit = os.getenv("DAY15_ENV_FILE")
    load_dotenv(Path(explicit) if explicit else PROJECT_ROOT / ".env", override=False)


def require_groq_key() -> None:
    load_env()
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set: create .env from .env.example or set DAY15_ENV_FILE")
