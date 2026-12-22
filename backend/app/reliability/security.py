"""Small single-process admission controller; reverse proxy is the distributed boundary."""
from collections import OrderedDict, deque
from threading import Lock
import time

class AdmissionLimiter:
    def __init__(self, limit: int, max_clients: int = 4096):
        self.limit=limit
        self.max_clients=max_clients
        self._buckets=OrderedDict()
        self._lock=Lock()
    def allow(self, key: str, now: float | None=None) -> bool:
        if self.limit == 0: return True
        now = time.monotonic() if now is None else now
        with self._lock:
            q=self._buckets.setdefault(key, deque())
            self._buckets.move_to_end(key)
            while len(self._buckets)>self.max_clients: self._buckets.popitem(last=False)
            while q and now-q[0]>=60: q.popleft()
            if len(q)>=self.limit: return False
            q.append(now)
            return True
