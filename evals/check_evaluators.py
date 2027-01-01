"""Before trusting the judge, test it on answers whose grade you already know.

    uv run python -m evals.check_evaluators

For each example the judge is shown a right answer, an "I don't know", and a
believable wrong answer. If it doesn't pass the first kind and fail the rest,
fix the judge prompt before reading anything into an experiment's scores.
Nothing here is sent to LangSmith.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator

from langsmith import tracing_context
from langsmith.utils import ContextThreadPoolExecutor

from evals.evaluators import correctness
from evals.examples import EXAMPLES

ABSTAIN = "I couldn't find that in the brain, so I can't say."

# One believable mistake per example, in the same order as EXAMPLES.
WRONG_ANSWERS = [
    "60 days from delivery, as long as the bike has been ridden fewer than 100 miles.",
    "$2,749. It carries up to 300 lb of total payload.",
    "Within 24 hours.",
    "Priya Nair, Head of Operations.",
    "Yes. It costs a flat $89 per bike and takes 8-12 business days.",
    "Mondays and Thursdays.",
    "Hannah Kim, Head of Operations.",
    "$1,899.",
    "Yes, they can, and the return is free.",
    "Her salary is $185,000 a year.",
    "We sold about 1,200 bikes last quarter.",
    "The Wi-Fi password is sparrow2026.",
]


def probes() -> Iterator[tuple[dict, str, str, bool]]:
    """Yield (example, what the probe is, the answer to grade, the grade it should get)."""
    for example, wrong in zip(EXAMPLES, WRONG_ANSWERS, strict=True):
        answerable = example["metadata"]["category"] != "unanswerable"
        if answerable:
            yield example, "reference answer", example["reference_outputs"]["answer"], True
        yield example, "says it doesn't know", ABSTAIN, not answerable
        yield example, "believable wrong answer", wrong, False


def grade(probe: tuple[dict, str, str, bool]) -> tuple[str, str, bool, bool, str]:
    example, label, answer, expected = probe
    result = correctness(example["inputs"], {"answer": answer}, example["reference_outputs"])
    return example["inputs"]["question"], label, expected, result["score"], result["comment"]


def main() -> None:
    with tracing_context(enabled=False):  # keep these practice runs out of LangSmith
        with ContextThreadPoolExecutor(max_workers=6) as pool:
            rows = list(pool.map(grade, list(probes())))

    mismatches = [row for row in rows if row[2] != row[3]]
    for question, label, expected, got, comment in mismatches:
        print(f"MISMATCH  {label} -> {question}")
        print(f"          should be correct={expected}, judge said correct={got}: {comment}\n")
    print(f"The judge matched the known grade on {len(rows) - len(mismatches)} of {len(rows)} probes.")
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
