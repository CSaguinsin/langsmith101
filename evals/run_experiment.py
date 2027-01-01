"""Step 2: run the AI Brain over the golden dataset and score every answer.

    uv run python -m evals.run_experiment                     # the grounded prompt (default)
    uv run python -m evals.run_experiment --prompt baseline   # a second experiment to compare with
    uv run python -m evals.run_experiment --model claude-haiku-5-5

Each run creates one experiment on the dataset in LangSmith. Select two of them
there and click Compare to see, row by row, what changed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from ai_brain import config
from ai_brain.agent import AIBrain
from ai_brain.agent import langsmith_client as client
from ai_brain.knowledge import KnowledgeBase
from ai_brain.prompts import PROMPTS
from evals.evaluators import concise, correctness, retrieval_recall
from evals.examples import DATASET_NAME


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one experiment on the golden dataset.")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="grounded", help="system prompt version")
    parser.add_argument("--model", default=config.MODEL, help="model that answers the questions")
    parser.add_argument("--effort", default=config.EFFORT, help="low | medium | high | xhigh | max")
    parser.add_argument("--repetitions", type=int, default=1, help="times to run each example")
    args = parser.parse_args()

    def target(inputs: dict) -> dict:
        # A fresh brain for every example, with no memory file: each question
        # starts from the same clean notes, so one example can't leak into another.
        brain = AIBrain(
            model=args.model, effort=args.effort, prompt=args.prompt, knowledge=KnowledgeBase(config.NOTES_DIR)
        )
        return brain.ask(inputs["question"])

    results = client.evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[correctness, retrieval_recall, concise],
        experiment_prefix=f"{args.prompt}-{args.model}",
        description=f"prompt={args.prompt}, model={args.model}, effort={args.effort}",
        # Shown as columns on the experiment, so you can tell runs apart later.
        metadata={"prompt": args.prompt, "model": args.model, "effort": args.effort, "judge": config.JUDGE_MODEL},
        num_repetitions=args.repetitions,
        max_concurrency=4,
    )
    print_summary(results)


def print_summary(results) -> None:
    scores = defaultdict(list)
    wrong = []
    errors = 0
    for row in results:
        if row["run"].error:
            errors += 1
        for result in row["evaluation_results"]["results"]:
            if result.score is None:
                continue
            scores[result.key].append(float(result.score))
            if result.key == "correctness" and not result.score:
                wrong.append((row["example"].inputs["question"], result.comment))

    print(f"\nExperiment: {results.experiment_name}")
    for key, values in scores.items():
        print(f"  {key:<17} {sum(values) / len(values):.2f}   (n={len(values)})")
    if errors:
        print(f"  {errors} run(s) failed before producing an answer and were not scored.")
    for question, comment in wrong:
        print(f"\n  Wrong: {question}\n    Judge: {comment}")


if __name__ == "__main__":
    main()
