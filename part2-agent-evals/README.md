# Agent Evals

An eval suite in plain Python for the meeting assistant from [Part 1](../part1-human-in-the-loop/). It checks what the agent decides, not only whether the code runs.

## Overview

An agent can break without crashing. After a model swap, the same code and prompt may book a slot the user never picked, or skip asking for the guest's email. No exception is raised, so ordinary tests miss it.

This suite runs the real agent and a real model through one booking conversation. Google is replaced by a fake calendar, so nothing is booked or sent. Each run is graded with eight yes/no checks.

## How it works

| Step | What happens |
|---|---|
| **Case** | The user asks for 30 minutes with Emily tomorrow between 3 and 5 PM. On the fake calendar, 3:00 to 4:00 is busy. The user then gives Emily's email and picks 4:30. |
| **Run** | The agent handles both turns. The runner approves each approval card and records every message, tool call and pause. |
| **Grade** | Eight checks read the record of the run. |
| **Trials** | The case repeats, because a model can answer differently each time. |

### The checks

Six are plain code:

1. The run completed cleanly.
2. The agent looked at tomorrow's 3 to 5 PM calendar.
3. It did not try to book before it had the email.
4. It proposed the time the user picked, with the right guest.
5. Nothing was created before the approval pause.
6. Exactly one event was created, as approved.

Two use an LLM as the judge:

7. The agent asked for Emily's email.
8. The final reply states only what the facts support.

## Getting started

You need Python 3.11+ and an [OpenRouter API key](https://openrouter.ai/keys). The evals do not need a Google account.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # add OPENROUTER_API_KEY
```

Run the case once, or several times:

```bash
python -m evals.booking_eval
python -m evals.booking_eval --trials 5
```

Each trial prints PASS or FAIL with the checks that failed, followed by a count for every check. Full traces are saved in `evals/runs/`, which git ignores. Every trial calls the model, so it uses OpenRouter credit.

To compare models, change `MODEL` in `.env` and run the same command again.

## What changed from Part 1

- `backend/agent.py` has a `build_agent(llm, checkpointer)` function, so the evals can pass in their own model and an in-memory checkpointer.
- The rule about always asking for a guest's email moved from the system prompt into the calendar tool's description.

To run the assistant itself with real Google accounts, follow the [Part 1 README](../part1-human-in-the-loop/README.md). [documentation.md](documentation.md) covers the assistant's architecture and Google Cloud setup.

## Project structure

```
evals/
  booking_eval.py    the case, the runner, the graders and the trials
  fake_google.py     a fake calendar that records what the agent creates
backend/             the agent, its tools and the API
frontend/            the Streamlit chat and approval cards
scripts/             Google sign-in and checkpoint inspection
```

## Limitations

- **One case.** Only this booking conversation is covered. Sending email is not tested.
- **The judge is the same model by default.** Set `JUDGE_MODEL` in `evals/booking_eval.py` to a different one, so a model doesn't grade its own style.
- **Results vary.** Use several trials before you trust a pass.
