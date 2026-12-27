# Agentic AI Series

One meeting assistant, built in two steps: first an agent that waits for a person before it acts, then an eval suite that checks the agent still behaves when the model changes.

These are projects I worked through while learning, one folder per project. Each folder has its own code, `requirements.txt` and documentation. They are learning exercises, not production systems.

## Projects

| project | what it covers |
|---|---|
| [Part 1: Human in the Loop](part1-human-in-the-loop/) | A meeting assistant for Google Calendar and Gmail that pauses for approval before it books a meeting or sends an email. Built with LangChain, LangGraph interrupts, FastAPI and Streamlit. |
| [Part 2: Agent Evals](part2-agent-evals/) | An eval suite in plain Python for the same assistant. It runs the real agent against a fake Google Calendar and grades each run with code checks and an LLM judge. |

Part 1 is the same project as `human-in-the-loop` in [production-ai-engineering](https://github.com/harshbopaliya/production-ai-engineering). It is repeated here because Part 2 builds on it.

## Common setup

```bash
cd <project-folder>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # then add your own OpenRouter key
```

API keys are never committed. `.env`, `credentials.json` and `token.json` are in `.gitignore`.

## Credit

Both projects follow the Agentic AI Series from Applied with AI.
