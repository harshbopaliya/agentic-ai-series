"""A pretend Google for evals: a calendar with fixed busy blocks that records what is created.

It copies only the call chains that backend/tools.py makes, for the two calendar tools.
"""

from datetime import datetime


class _Request:
    """Google's request objects do nothing until .execute() is called."""

    def __init__(self, result):
        self._result = result

    def execute(self):
        return self._result


class FakeGoogle:
    def __init__(self, busy=()):
        self.busy = list(busy)   # (start, end) pairs of timezone-aware datetimes
        self.created = []        # every event the agent really created

    def calendar_service(self):
        return self

    def freebusy(self):
        return self

    def events(self):
        return self

    def query(self, body):
        # Like Google, report only the busy blocks that overlap the requested window.
        lo = datetime.fromisoformat(body["timeMin"])
        hi = datetime.fromisoformat(body["timeMax"])
        busy = [{"start": s.isoformat(), "end": e.isoformat()}
                for s, e in self.busy if s < hi and lo < e]
        return _Request({"calendars": {"primary": {"busy": busy}}})

    def insert(self, calendarId, body, sendUpdates=None):
        self.created.append({"sendUpdates": sendUpdates, "body": body})
        return _Request({"id": "evt1", "htmlLink": "https://calendar.example.com/evt1"})

    def gmail_service(self):
        # Mail is not part of this eval. The tools catch this and report it to the agent.
        raise RuntimeError("Gmail is not available in this eval")