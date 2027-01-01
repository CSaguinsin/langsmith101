"""Step 1: upload the golden dataset to LangSmith.

    uv run python -m evals.create_dataset

Safe to re-run: each example gets a stable ID derived from its question, so new
questions are added, edited ones are updated, and nothing is duplicated.
"""

from __future__ import annotations

import uuid

from ai_brain.agent import langsmith_client as client
from evals.examples import DATASET_DESCRIPTION, DATASET_NAME, EXAMPLES


def main() -> None:
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        dataset = client.create_dataset(dataset_name=DATASET_NAME, description=DATASET_DESCRIPTION)

    examples = [
        {**example, "id": uuid.uuid5(uuid.NAMESPACE_URL, f"{DATASET_NAME}/{example['inputs']['question']}")}
        for example in EXAMPLES
    ]
    uploaded = {example.id: example for example in client.list_examples(dataset_id=dataset.id)}
    new = [example for example in examples if example["id"] not in uploaded]
    changed = [
        # (the SDK's update call names the reference answer `outputs`)
        {"id": example["id"], "inputs": example["inputs"], "outputs": example["reference_outputs"]}
        for example in examples
        if example["id"] in uploaded
        and (uploaded[example["id"]].inputs, uploaded[example["id"]].outputs)
        != (example["inputs"], example["reference_outputs"])
    ]

    if new:
        client.create_examples(dataset_id=dataset.id, examples=new)
    if changed:
        client.update_examples(dataset_id=dataset.id, updates=changed)

    print(f"Dataset '{DATASET_NAME}': {len(new)} added, {len(changed)} updated, {len(examples)} total.")
    print(f"Open it: {dataset.url}")


if __name__ == "__main__":
    main()
