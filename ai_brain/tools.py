"""The tools Claude can call. The implementations live in `knowledge.py`."""

TOOLS = [
    {
        "name": "search_brain",
        "description": (
            "Search Sparrow Cycles' notes and saved memories by keyword. Returns the most "
            "relevant passages, each with the note it came from. Call this before answering "
            "any question about the company: its products, policies, people or plans."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords to look for, e.g. 'battery warranty length'."}
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "remember",
        "description": (
            "Save a new fact to the brain so it can be found by later searches. Call this only "
            "when the user explicitly asks you to remember, note or save something."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "fact": {"type": "string", "description": "The fact, as one self-contained sentence."}
            },
            "required": ["fact"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def format_documents(documents: list[dict]) -> str:
    """Turn retrieved documents into the text Claude reads as the tool result."""
    if not documents:
        return "No matching notes."
    return "\n\n".join(f"[{doc['metadata']['source']}]\n{doc['page_content']}" for doc in documents)
