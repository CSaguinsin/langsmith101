"""Talk to the AI Brain from your terminal.

    uv run python -m ai_brain.chat                                  # interactive chat
    uv run python -m ai_brain.chat "How long is the battery warranty?"   # one question
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator

import anthropic
from langsmith import uuid7

from ai_brain.agent import AIBrain, langsmith_client


def _read_questions() -> Iterator[str]:
    print("AI Brain - ask about Sparrow Cycles, or tell it to remember something. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if question.lower() in {"exit", "quit"}:
            return
        if question:
            yield question


def main() -> None:
    brain = AIBrain()
    thread_id = str(uuid7())  # one terminal session = one thread in LangSmith
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else _read_questions()

    try:
        for question in questions:
            result = brain.ask(question, thread_id=thread_id)
            print(f"\nbrain > {result['answer']}\n")
    except anthropic.AuthenticationError:
        sys.exit("Anthropic rejected the API key. Check ANTHROPIC_API_KEY in .env.")
    except anthropic.APIStatusError as error:
        sys.exit(f"Anthropic API error {error.status_code}: {error.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the Anthropic API. Check your internet connection.")
    finally:
        # Traces are sent from a background thread. Wait for them before exiting.
        langsmith_client.flush()

    agent = os.getenv("LANGSMITH_AGENT_ID", "?")
    environment = os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "?")
    print(f"Traces: smith.langchain.com -> agent '{agent}' -> Tracing (environment: {environment})")


if __name__ == "__main__":
    main()
