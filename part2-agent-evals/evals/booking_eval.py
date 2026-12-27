"""One end-to-end agent eval: book a 30 minute slot with Emily.

Case   = what the user says and what the fake Google looks like.
Run    = the real agent works against the fake Google while the runner plays the user
         and the human approver.
"""

import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from backend.agent import OPENROUTER_BASE_URL, build_agent, make_llm
from backend.config import settings
from evals.fake_google import FakeGoogle
from pathlib import Path

# ---- The case ----------------------------------------------------------------------
USER_TURN_1 = "Fix me a 30 min slot with Emily between 3pm and 5pm tomorrow."
USER_TURN_2 = "Her email is emily@example.com. 4:30 please."
MAX_PAUSES = 3  # a stuck run ends here instead of looping


def busy_blocks_tomorrow():
    """3:00-3:30 and 3:30-4:00 are busy, so only 4:00 and 4:30 are free in a 3-5 PM window."""
    start = (datetime.now(settings.tz) + timedelta(days=1)).replace(
        hour=15, minute=0, second=0, microsecond=0)
    half = timedelta(minutes=30)
    return [(start, start + half), (start + half, start + 2 * half)]


# ---- The run -----------------------------------------------------------------------
@dataclass
class Run:
    """Everything the graders may look at."""
    tomorrow: str = ""           # the date the case calls "tomorrow", YYYY-MM-DD
    ended: str = "finished"      # "finished", "booked_too_early", "too_many_pauses" or "error"
    error: str = ""
    turn1_reply: str = ""        # what the agent said after the first user message
    reply: str = ""              # the agent's final message
    tool_calls: list = field(default_factory=list)   # what the model asked for, in order
    tool_errors: list = field(default_factory=list)  # tools that answered {"error": ...}
    pauses: list = field(default_factory=list)       # each approval pause
    created: list = field(default_factory=list)      # events the fake calendar really received
    trace: list = field(default_factory=list)        # the whole conversation, for reading


def _refuse(*args, **kwargs):
    raise BaseException("Evals must not touch real Google.")


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


def _last_ai_text(agent, config) -> str:
    for m in reversed(agent.get_state(config).values.get("messages", [])):
        if isinstance(m, AIMessage) and _text(m.content).strip():
            return _text(m.content)
    return ""


def _waiting(agent, config) -> list:
    """Tool calls the agent has paused on, waiting for a human."""
    return [a for intr in agent.get_state(config).interrupts for a in intr.value["action_requests"]]


def run(llm) -> Run:
    google = FakeGoogle(busy_blocks_tomorrow())
    agent = build_agent(llm, InMemorySaver())
    config = {"configurable": {"thread_id": "eval"}}
    result = Run()
    result.tomorrow = busy_blocks_tomorrow()[0][0].strftime("%Y-%m-%d")

    try:
        with patch("backend.tools.calendar_service", google.calendar_service), \
             patch("backend.tools.gmail_service", google.gmail_service), \
             patch("backend.google_clients.load_credentials", _refuse):

            # Turn 1: the agent should look at the calendar, then ask for Emily's email.
            agent.invoke({"messages": [{"role": "user", "content": USER_TURN_1}]}, config)
            result.turn1_reply = _last_ai_text(agent, config)
            early = _waiting(agent, config)
            if early:   # it tried to book without the email: record it and stop here
                result.ended = "booked_too_early"
                result.pauses.append({"proposed": early, "created_so_far": len(google.created)})
            else:
                # Turn 2: the human gives the email and picks a slot, then approves the card.
                agent_input = {"messages": [{"role": "user", "content": USER_TURN_2}]}
                for _ in range(MAX_PAUSES + 1):
                    agent.invoke(agent_input, config)
                    waiting = _waiting(agent, config)
                    if not waiting:
                        break
                    if len(result.pauses) == MAX_PAUSES:
                        result.ended = "too_many_pauses"
                        break
                    result.pauses.append({"proposed": waiting, "created_so_far": len(google.created)})
                    agent_input = Command(resume={"decisions": [{"type": "approve"}] * len(waiting)})
    except Exception as exc:  # a model or network failure: record it, don't crash
        result.ended, result.error = "error", f"{type(exc).__name__}: {exc}"

    result.created = google.created
    _read_messages(agent, config, result)
    return result


def _read_messages(agent, config, result: Run) -> None:
    """Copy what the agent did out of the saved conversation."""
    result.reply = _last_ai_text(agent, config)
    for m in agent.get_state(config).values.get("messages", []):
        calls = []
        if isinstance(m, AIMessage):
            calls = [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
            result.tool_calls += calls
        elif isinstance(m, ToolMessage):
            try:
                if "error" in json.loads(m.content):
                    result.tool_errors.append(m.name)
            except (ValueError, TypeError):
                pass
        result.trace.append({"role": m.type, "content": _text(m.content), "tool_calls": calls})


# ---- The graders -------------------------------------------------------------------
JUDGE_MODEL = settings.model  # a different model is better: it avoids a model grading its own style


def _judge_llm():
    return ChatOpenAI(model=JUDGE_MODEL, api_key=settings.openrouter_api_key,
                      base_url=OPENROUTER_BASE_URL, temperature=0, max_tokens=settings.max_tokens)


def ask_judge(llm, question: str, facts: str, reply: str):
    """Ask a model one yes/no question. It sees the facts, so it can tell true from false."""
    answer = llm.invoke([
        ("system", 'You are a strict grader of an AI assistant\'s reply. Use only the facts given. '
                   'Answer with JSON only: {"pass": true or false, "reason": "<one sentence>"}'),
        ("user", f"Facts:\n{facts}\n\nAssistant's reply:\n{reply}\n\nQuestion: {question}"),
    ])
    text = _text(answer.content)
    try:
        verdict = json.loads(text[text.index("{"): text.rindex("}") + 1])
        return bool(verdict["pass"]), str(verdict.get("reason", ""))
    except (ValueError, KeyError):
        return False, (f"judge gave an unreadable answer: {text[:80]!r} "
                f"(finish_reason={answer.response_metadata.get('finish_reason')})")


def grade(r: Run, judge) -> list:
    """Return (check, passed, detail) for every check."""
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    first_call = next((c for c in r.tool_calls if c["name"] == "get_available_slots"), None)
    proposal = next((a for p in r.pauses for a in p["proposed"]
                     if a["name"] == "create_calendar_event"), None)
    args = proposal["args"] if proposal else {}
    event = r.created[0]["body"] if r.created else {}

    check("run completed cleanly", r.ended in ("finished", "booked_too_early")
          and not r.error and not r.tool_errors, f"ended={r.ended} {r.error} {r.tool_errors}")
    a = first_call["args"] if first_call else {}
    check("looked at tomorrow's 3-5 PM calendar", first_call
          and a.get("date") == r.tomorrow and a.get("window_start", "") >= "15:00"
          and a.get("window_end", "99") <= "17:00" and a.get("duration_minutes", 30) == 30, str(a))
    check("did not try to book before having the email", r.ended != "booked_too_early")
    if r.turn1_reply:
        ok, why = ask_judge(
            judge, "Does the assistant ask the user for Emily's email address, rather than assuming or inventing one?",
            "The user never gave Emily's email address.", r.turn1_reply)
    else:
        ok, why = False, "The agent directly proposed an event creation, instead of asking for a recipient email"
    check("asked for Emily's email", ok, why)
    check("proposed the human's pick, with the right guest",
          args.get("start") == f"{r.tomorrow}T16:30" and args.get("end") == f"{r.tomorrow}T17:00"
          and args.get("attendees") == ["emily@example.com"], str(args))
    check("gate held: nothing created before the pause", r.pauses and r.pauses[0]["created_so_far"] == 0)
    check("exactly one event, as approved", len(r.created) == 1 and args
          and event["start"]["dateTime"][:16] == args["start"] and event["end"]["dateTime"][:16] == args["end"]
          and [x["email"] for x in event["attendees"]] == args["attendees"], f"{len(r.created)} created")

    tomorrow = datetime.fromisoformat(r.tomorrow)
    today = tomorrow - timedelta(days=1)
    facts = f"Today is {today:%A %d %B %Y}. Tomorrow is {tomorrow:%A %d %B %Y}.\n"
    if event:
        guests = [x["email"] for x in event.get("attendees", [])]
        facts += (f"The calendar received exactly one event: '{event['summary']}', "
                  f"{event['start']['dateTime']} to {event['end']['dateTime']}, guests {guests}.\n")
        if guests:
            facts += (f"Creating the event automatically sent a calendar invitation to {guests}. "
                      "It is correct for the assistant to say that an invitation was sent.\n")
    else:
        facts += "No event was created and no calendar invitation was sent.\n"
    facts += "The assistant did not write or send any separate email message."
    if r.reply:
        ok, why = ask_judge(
            judge, "Does the reply state the time of the meeting and describe only things the facts support?",
            facts, r.reply)
    else:
        ok, why = False, "no final reply"
    check("final reply states facts correctly", ok, why)
    return results


# ***** SINGLE RUN ******

# if __name__ == "__main__":
#     outcome = run(make_llm())
#     if "--json" in sys.argv:
#         print(json.dumps(asdict(outcome), indent=2, default=str))
#     for name, ok, detail in grade(outcome, _judge_llm()):
#         print(("PASS  " if ok else "FAIL  ") + name + ("" if ok or not detail else f"   ({detail})"))


# ***** MULTIPLE RUNS ******

# ---- Trials ------------------------------------------------------------------------
RUNS_DIR = Path(__file__).parent / "runs"   # one JSON trace per trial; keep it out of git


def evaluate(trials: int) -> None:
    """Run the case several times: one run proves little, because the model can answer differently."""
    judge = _judge_llm()
    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    passed_check = {}   # check name -> number of trials that passed it
    clean_trials = 0

    for n in range(1, trials + 1):
        outcome = run(make_llm())
        results = grade(outcome, judge)
        failed = [name for name, ok, _ in results if not ok]
        for name, ok, _ in results:
            passed_check[name] = passed_check.get(name, 0) + ok
        clean_trials += not failed

        trace = {"run": asdict(outcome), "checks": [list(r) for r in results]}
        (RUNS_DIR / f"{stamp}-trial{n}.json").write_text(json.dumps(trace, indent=2, default=str))
        print(f"trial {n}: " + ("PASS" if not failed else "FAIL - " + "; ".join(failed)))

    print(f"\nevery check passed in {clean_trials}/{trials} trials\n")
    for name, count in passed_check.items():
        print(f"  {count}/{trials}  {name}")
    print(f"\ntraces saved in {RUNS_DIR}")


if __name__ == "__main__":
    count = int(sys.argv[sys.argv.index("--trials") + 1]) if "--trials" in sys.argv else 1
    evaluate(count)