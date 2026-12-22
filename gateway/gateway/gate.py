"""Who may generate now. The engine runs `lanes` generations at once; a member runs at most their own limit.
A request that cannot start waits its turn; when a lane frees, it goes to the waiting member who is running
the fewest generations, then to who has waited longest."""
import asyncio
import time
from collections import Counter


class Gate:
    def __init__(self, lanes):
        self.lanes = lanes
        self.active = Counter()
        self.total = 0
        self.waiting = []        # [sub, limit, future, since], oldest first

    def _free(self, sub, limit):
        return self.total < self.lanes and (limit == 0 or self.active[sub] < limit)

    def _take(self, sub):
        self.active[sub] += 1
        self.total += 1

    async def acquire(self, sub, limit, timeout):
        """True when the request may run (the caller must release), False if no slot came within `timeout`."""
        if self._free(sub, limit):
            self._take(sub)
            return True
        if timeout <= 0:
            return False
        entry = [sub, limit, asyncio.get_running_loop().create_future(), time.time()]
        self.waiting.append(entry)
        try:
            await asyncio.wait_for(entry[2], timeout)
            return True
        except BaseException as e:
            # The slot may have been granted in the same instant the wait ended: give it back.
            if entry[2].done() and not entry[2].cancelled() and entry[2].exception() is None:
                self.release(sub)
            if isinstance(e, TimeoutError):
                return False
            raise
        finally:
            if entry in self.waiting:
                self.waiting.remove(entry)

    def release(self, sub):
        self.active[sub] -= 1
        if not self.active[sub]:
            del self.active[sub]
        self.total -= 1
        while True:
            ready = [w for w in self.waiting if not w[2].done() and self._free(w[0], w[1])]
            if not ready:
                return
            chosen = min(ready, key=lambda w: self.active[w[0]])   # min keeps the oldest among equals
            self.waiting.remove(chosen)
            self._take(chosen[0])
            chosen[2].set_result(True)
