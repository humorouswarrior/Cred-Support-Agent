"""Public-demo mode: what changes when the API is served on an open URL.

Off by default. ``CRED_PUBLIC_DEMO=1`` turns it on (the hosted demo sets it):

- ``POST /add-document`` and ``GET /logs`` are refused (403): strangers must not
  write to the knowledge base or read each other's questions.
- Questions (``POST /ask`` and WebSocket turns) are rate limited per client and in
  total per day, so a public page cannot run up the language-model bill or exhaust
  a free-tier quota. Over a limit, the caller gets HTTP 429 with a plain reason.

Limits (env, integers): CRED_DEMO_PER_MINUTE (default 6), CRED_DEMO_PER_DAY (60,
per client) and CRED_DEMO_GLOBAL_PER_DAY (1500, everyone together).
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional, Tuple

ENABLED = os.environ.get("CRED_PUBLIC_DEMO", "").strip().lower() in {"1", "true", "yes"}


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


PER_MINUTE = _int_env("CRED_DEMO_PER_MINUTE", 6)
PER_DAY = _int_env("CRED_DEMO_PER_DAY", 60)
GLOBAL_PER_DAY = _int_env("CRED_DEMO_GLOBAL_PER_DAY", 1500)
DISABLED_DETAIL = "This endpoint is turned off in the public demo. Run the project locally to use it."


class RateLimiter:
    """Sliding one-minute window and fixed daily (UTC) counts, per client and global."""

    def __init__(self, per_minute: int, per_day: int, global_per_day: int, clock=time.time) -> None:
        self.per_minute, self.per_day, self.global_per_day = per_minute, per_day, global_per_day
        self.clock = clock
        self._lock = threading.Lock()
        self._recent: Dict[str, Deque[float]] = defaultdict(deque)
        self._day_counts: Dict[str, int] = defaultdict(int)
        self._day = self._today()
        self._global = 0

    def _today(self) -> int:
        return int(self.clock() // 86400)

    def check(self, client: str) -> Tuple[bool, Optional[str]]:
        """Count one question for ``client``; return (allowed, reason if refused)."""
        now = self.clock()
        with self._lock:
            if self._today() != self._day:
                self._day, self._global = self._today(), 0
                self._day_counts.clear()
                self._recent.clear()
            if self._global >= self.global_per_day:
                return False, "The demo has reached its daily question limit. Please try again tomorrow."
            if self._day_counts[client] >= self.per_day:
                return False, f"You've asked {self.per_day} questions today, the demo's daily limit. Please come back tomorrow."
            recent = self._recent[client]
            while recent and now - recent[0] >= 60:
                recent.popleft()
            if len(recent) >= self.per_minute:
                wait = int(60 - (now - recent[0])) + 1
                return False, f"Too many questions in a minute. Please wait {wait} s and try again."
            recent.append(now)
            self._day_counts[client] += 1
            self._global += 1
            return True, None


LIMITER = RateLimiter(PER_MINUTE, PER_DAY, GLOBAL_PER_DAY)


def client_key(headers, peer: Optional[str]) -> str:
    """The caller's address. Behind one proxy (Hugging Face Spaces) that is the last
    X-Forwarded-For entry, the one the proxy appended: earlier entries come from the
    client and can be forged. Without the header, the socket peer."""
    hops = [h.strip() for h in headers.get("x-forwarded-for", "").split(",") if h.strip()]
    return hops[-1] if hops else (peer or "unknown")
