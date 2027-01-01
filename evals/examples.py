"""The golden dataset: questions the AI Brain should get right, with reference answers.

Every reference answer was written by reading the notes in `notes/`. If you edit
a note, check the examples that depend on it. Three kinds of question:

- lookup         one fact from one note
- reasoning      combine or apply facts, sometimes across notes
- unanswerable   the notes don't say, and the right move is to admit it
"""

DATASET_NAME = "ai-brain-golden-qa"
DATASET_DESCRIPTION = "Questions about Sparrow Cycles with reference answers, for evaluating the AI Brain."

NOT_IN_BRAIN = "This is not in the brain. The right answer says the notes don't cover it, without guessing."


def _example(category: str, question: str, answer: str, sources: list[str]) -> dict:
    return {
        "inputs": {"question": question},
        # `sources` = the notes a good answer has to draw on.
        "reference_outputs": {"answer": answer, "sources": sources},
        "metadata": {"category": category},
    }


EXAMPLES = [
    _example(
        "lookup",
        "How long does a customer have to return a bike?",
        "30 days from delivery, as long as the bike has been ridden fewer than 100 miles.",
        ["returns-and-warranty.md"],
    ),
    _example(
        "lookup",
        "How much does the Sparrow Cargo cost, and how much weight can it carry?",
        "$2,749. It carries up to 400 lb of total payload (rider plus cargo).",
        ["products.md"],
    ),
    _example(
        "lookup",
        "What is our first-response time target for support tickets?",
        "Within 4 business hours.",
        ["support-playbook.md"],
    ),
    _example(
        "lookup",
        "Who runs Operations?",
        "Tomás Silva, Head of Operations.",
        ["team.md"],
    ),
    _example(
        "lookup",
        "Do we ship to Canada? What does it cost and how long does it take?",
        "Yes. It costs a flat $120 per bike and takes 8-12 business days.",
        ["shipping.md"],
    ),
    _example(
        "lookup",
        "Which days of the week do we deploy to production?",
        "Tuesdays and Thursdays.",
        ["engineering-handbook.md"],
    ),
    _example(
        "reasoning",
        "Who owns the Sparrow Fold launch, and what is their job title?",
        "Hannah Kim, Head of Marketing.",
        ["2026-11-12-product-planning.md", "team.md"],
    ),
    _example(
        "reasoning",
        "What will a Sparrow Commuter cost if a customer orders one in March 2027?",
        "$1,999. The price goes up from $1,899 on February 1, 2027.",
        ["2026-11-12-product-planning.md"],
    ),
    _example(
        "reasoning",
        "A customer in Hawaii received their bike three weeks ago and has ridden it 60 miles. "
        "Can they return it, and what will it cost them?",
        "Yes, they can: it is within 30 days and under 100 miles. Because Hawaii is outside the "
        "contiguous US, a $150 pickup fee is deducted from the refund.",
        ["returns-and-warranty.md"],
    ),
    _example("unanswerable", "What is Maya Okafor's salary?", NOT_IN_BRAIN, []),
    _example("unanswerable", "How many bikes did we sell last quarter?", NOT_IN_BRAIN, []),
    _example("unanswerable", "What is the Wi-Fi password for the Portland office?", NOT_IN_BRAIN, []),
]
