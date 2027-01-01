"""Settings for the AI Brain. Importing this module loads `.env`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

# `.env` is the single source of truth for this project, so it wins over keys
# that are already exported in your shell. That keeps traces from landing in
# whichever LangSmith workspace your shell happens to point at.
if not load_dotenv(ROOT / ".env", override=True):
    print("No .env file found. Run `cp .env.example .env` and add your keys.", file=sys.stderr)

NOTES_DIR = ROOT / "notes"
MEMORY_FILE = ROOT / "data" / "memories.json"

MODEL = os.getenv("AI_BRAIN_MODEL", "claude-opus-5-6")
EFFORT = os.getenv("AI_BRAIN_EFFORT", "low")  # low | medium | high | xhigh | max
JUDGE_MODEL = os.getenv("AI_BRAIN_JUDGE_MODEL", "claude-sonnet-5-6")
MAX_TOKENS = 16000

# If Claude declines a request, let the API retry it on a fallback model
# instead of handing back a refusal. Needs the beta messages endpoint.
FALLBACKS = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
