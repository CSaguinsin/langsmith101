# AI Brain: a LangSmith 101 sample app

Companion code for the article **"LangSmith 101: Building AI Evals"**.

The AI Brain is a small agent for a made-up e-bike company, Sparrow Cycles. It answers
questions from a folder of company notes and can remember new facts you tell it. The
agent is about 100 lines of Python on the Anthropic SDK. The rest of the repo shows the
two LangSmith features the article covers:

1. **Tracing**: see every step the agent took to answer a question.
2. **Datasets & Experiments**: score the agent on a fixed set of questions, then compare
   versions of it side by side.

Sparrow Cycles, its people and its policies are fictional.

## What's inside

```
ai_brain/
  agent.py        the agent loop, and where tracing is switched on
  knowledge.py    the notes, keyword search, and the "remember" tool
  tools.py        the tool definitions Claude sees
  prompts.py      two system prompts, so there is something to compare
  chat.py         terminal chat
  config.py       loads .env, model settings
notes/            the brain's knowledge: eight short markdown notes
evals/
  examples.py           12 questions with reference answers
  create_dataset.py     step 1: upload them to LangSmith as a dataset
  evaluators.py         three scorers: two in plain code, one LLM judge
  check_evaluators.py   test the judge on answers whose grade you already know
  run_experiment.py     step 2: run the agent over the dataset and score it
```

## Setup

You need Python 3.10+, a [LangSmith](https://smith.langchain.com) account and access to the Claude API.

**1. Install**

```bash
uv sync          # or: pip install anthropic langsmith python-dotenv
```

The commands below use `uv run`. If you installed with pip, drop that prefix.

**2. Create an agent in LangSmith**

Traces are filed under an *agent* and one of its *environments*. In LangSmith, click
**+ New agent**, choose **Connect an existing agent**, and give it the ID `langsmith-tutorial`.
([docs](https://docs.langchain.com/langsmith/create-an-agent))

**3. Add your keys**

```bash
cp .env.example .env
```

Open `.env` and fill in `LANGSMITH_API_KEY` and `ANTHROPIC_API_KEY`. The file is gitignored;
keep real keys out of everything else. For Claude you can sign in instead of pasting a key,
and leave `ANTHROPIC_API_KEY` out of `.env`:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Values in `.env` take priority over variables already exported in your shell, so traces
always go to the workspace this project names.

## Part 1: Tracing

```bash
uv run python -m ai_brain.chat
```

```
you > What will a Sparrow Commuter cost if a customer orders one in March 2027?

brain > $1,999. The Sparrow Commuter's price rises from $1,899 to $1,999 on February 1, 2027 ...
(source: 2026-11-12-product-planning.md)
```

Now open LangSmith, pick the `langsmith-tutorial` agent, go to **Tracing** and set the
environment to **Local**. Each question is one trace:

```
AI Brain                 the whole turn: question in, answer out
├─ ChatAnthropic         Claude decides to search
├─ search_brain          retriever step: the query and the notes it returned
├─ search_brain          a second search with different keywords
└─ ChatAnthropic         Claude writes the answer from what it found
```

Click any step to see its exact inputs and outputs, how long it took, and what it cost.
All of that comes from three small pieces of code:

| Code | Where | What it records |
|---|---|---|
| `wrap_anthropic(anthropic.Anthropic())` | `ai_brain/agent.py` | every Claude call: prompt, reply, tokens |
| `@traceable(name="AI Brain")` | `ai_brain/agent.py` | one question as one trace, with the steps nested inside |
| `@traceable(run_type="retriever")` and `run_type="tool"` | `ai_brain/knowledge.py` | the search and remember steps |

Two more things to try:

- **Threads.** Ask a follow-up ("what is their job title?"). One chat session shares a
  `thread_id`, so LangSmith groups its traces into a single conversation under **Threads**.
- **Tools.** Say "remember that the Q1 offsite is in Bend on March 3", then ask about it.
  The trace shows a `remember` tool step, and the fact is saved to `data/memories.json`.

## Part 2: Datasets & Experiments

A trace tells you what happened once. An experiment tells you how often the agent is
right, and whether a change made it better or worse.

**Step 1. Create the dataset**

```bash
uv run python -m evals.create_dataset
```

This uploads the 12 examples in `evals/examples.py` to a LangSmith dataset called
`ai-brain-golden-qa`. Each has a question, a reference answer, and the notes a good
answer depends on. Three of them have no answer in the notes on purpose: the right
response there is "that isn't in the brain", and an agent that makes something up fails.

**Step 2. Check the judge (optional, recommended)**

```bash
uv run python -m evals.check_evaluators
```

One of the evaluators is another model. Before trusting its scores, this script shows it
a right answer, an "I don't know" and a believable wrong answer for every example, and
checks it grades all of them the way you would.

**Step 3. Run experiments**

```bash
uv run python -m evals.run_experiment                          # grounded prompt (default)
uv run python -m evals.run_experiment --prompt baseline        # a one-line prompt
uv run python -m evals.run_experiment --model claude-haiku-5-5 # a smaller model
```

Every run answers all 12 questions and scores each answer three ways:

| Evaluator | Kind | Question it answers |
|---|---|---|
| `correctness` | LLM judge | Does the answer agree with the reference answer? |
| `retrieval_recall` | code | Did the agent read the notes the answer depends on? |
| `concise` | code | Is the answer under 80 words? |

The script prints a summary and a link. Example output (your numbers will differ):

```
Experiment: grounded-claude-haiku-5-5-a05154ec
  correctness       0.83   (n=12)
  retrieval_recall  0.94   (n=9)
  concise           0.92   (n=12)

  Wrong: Who owns the Sparrow Fold launch, and what is their job title?
    Judge: ... correctly names Hannah Kim but omits the title, Head of Marketing ...
```

**Step 4. Compare**

In LangSmith, open **Datasets & Experiments → ai-brain-golden-qa**, tick two experiments
and click **Compare**. You get one row per question with both answers and both sets of
scores, so you can see exactly which questions a change fixed or broke. Open any row to
jump into the full trace for that answer.

Twelve examples is enough to learn the workflow and too few to trust a small difference:
one question is eight points of correctness. Add `--repetitions 3` to run each example
several times, and grow the dataset with real questions your agent got wrong.

## Make it yours

- **Your own knowledge:** replace the files in `notes/`, then rewrite `evals/examples.py` to match.
- **A better prompt:** add a version to `ai_brain/prompts.py` and run it with `--prompt`.
- **A real retriever:** replace `KnowledgeBase.search` in `ai_brain/knowledge.py`. Keep the
  return shape and the traces and evals keep working.
- **Other settings:** `AI_BRAIN_MODEL`, `AI_BRAIN_EFFORT` and `AI_BRAIN_JUDGE_MODEL` in `.env`.

## Notes

- **Cost.** One 12-question experiment on the default model costs about 20 cents, judge included.
- **Models.** The agent defaults to `claude-opus-5-6` and the judge to `claude-sonnet-5-6`,
  so the model being graded is not grading itself. `claude-opus-5-6` is not available to
  organizations with zero data retention; set `AI_BRAIN_MODEL` to another model there.
- **Refusals.** Requests opt in to Anthropic's server-side fallback (`FALLBACKS` in
  `ai_brain/config.py`), so a declined request is retried on another model instead of
  coming back empty. Delete that setting if you don't want it.
