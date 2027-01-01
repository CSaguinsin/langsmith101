"""The AI Brain agent: Claude plus two tools, traced end to end with LangSmith.

All of the tracing is three small things:

1. `wrap_anthropic(...)`          every Claude call becomes an LLM span (prompt, reply, tokens).
2. `@traceable` on `_ask`         one question becomes one trace, with every step nested inside it.
3. `@traceable` in knowledge.py   the search and remember steps get their own spans.

Where the traces land is set in `.env` (LANGSMITH_AGENT_ID / LANGSMITH_AGENT_ENVIRONMENT).
"""

from __future__ import annotations

import anthropic
from langsmith import Client, traceable
from langsmith.wrappers import wrap_anthropic

from ai_brain import config
from ai_brain.knowledge import KnowledgeBase
from ai_brain.prompts import PROMPTS
from ai_brain.tools import TOOLS, format_documents

langsmith_client = Client()
claude = wrap_anthropic(anthropic.Anthropic())

MAX_STEPS = 8  # model calls allowed per question, so a confused run cannot loop forever


class AIBrain:
    def __init__(
        self,
        *,
        model: str = config.MODEL,
        effort: str = config.EFFORT,
        prompt: str = "grounded",
        knowledge: KnowledgeBase | None = None,
    ):
        self.model = model
        self.effort = effort
        self.prompt = prompt
        self.knowledge = knowledge or KnowledgeBase(config.NOTES_DIR, config.MEMORY_FILE)
        self._threads: dict[str, list] = {}  # thread_id -> the conversation so far

    def ask(self, question: str, thread_id: str | None = None) -> dict:
        """Answer a question. Reuse a `thread_id` to continue a conversation."""
        # Traces that carry the same `thread_id` in their metadata are grouped
        # into one conversation on the agent's Threads tab in LangSmith.
        metadata = {"thread_id": thread_id} if thread_id else {}
        return self._ask(question, thread_id, langsmith_extra={"metadata": metadata})

    @traceable(name="AI Brain", client=langsmith_client)
    def _ask(self, question: str, thread_id: str | None = None) -> dict:
        messages = [*self._threads.get(thread_id, []), {"role": "user", "content": question}]
        tool_calls: list[dict] = []
        sources: list[str] = []

        for _ in range(MAX_STEPS):
            response = claude.beta.messages.create(
                model=self.model,
                max_tokens=config.MAX_TOKENS,
                system=PROMPTS[self.prompt],
                tools=TOOLS,
                messages=messages,
                output_config={"effort": self.effort},
                **config.FALLBACKS,
            )
            # Keep the whole reply, not just its text: the tool calls (and
            # Claude's thinking) have to go back unchanged on the next request.
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                break

            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                tool_calls.append({"name": block.name, "input": block.input})
                try:
                    output, notes_read = self._run_tool(block.name, block.input)
                    sources.extend(notes_read)
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
                except Exception as error:  # report the failure to Claude so it can recover
                    results.append(
                        {"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {error}", "is_error": True}
                    )
            messages.append({"role": "user", "content": results})

        answer = "".join(block.text for block in response.content if block.type == "text").strip()
        if response.stop_reason == "end_turn":
            if thread_id:
                self._threads[thread_id] = messages
        elif not answer:  # refusal, token limit, or out of steps
            answer = f"(No answer: the model stopped with stop_reason={response.stop_reason!r}.)"

        return {
            "answer": answer,
            "sources": sorted(set(sources)),  # every note the brain read on the way
            "tool_calls": tool_calls,
            "stop_reason": response.stop_reason,
        }

    def _run_tool(self, name: str, args: dict) -> tuple[str, list[str]]:
        """Run one tool call. Returns (text for Claude, notes that were read)."""
        if name == "search_brain":
            documents = self.knowledge.search(args["query"])
            return format_documents(documents), [doc["metadata"]["source"] for doc in documents]
        if name == "remember":
            return self.knowledge.remember(args["fact"]), []
        raise ValueError(f"Unknown tool: {name}")
