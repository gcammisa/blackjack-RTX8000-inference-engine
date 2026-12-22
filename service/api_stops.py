from api_protocol import check


def stops(v):
    if v is None:
        return []
    if isinstance(v, str):
        v = [v]
    check(
        isinstance(v, list) and 1 <= len(v) <= 4 and all(isinstance(s, str) and 0 < len(s) <= 512 for s in v),
        "stop must be one to four nonempty strings of at most 512 characters",
        "stop",
    )
    return v


class StopText:
    """Retain the shortest necessary suffix across token boundaries."""

    def __init__(self, markers):
        self.markers = markers
        self.pending = ""
        self.hit = False
        self.text = ""

    def feed(self, s, final=False):
        if self.hit:
            return ""
        buf = self.pending + s
        at = min((p for m in self.markers if (p := buf.find(m)) >= 0), default=None)
        if at is not None:
            out = buf[:at]
            self.pending = ""
            self.hit = True
        else:
            k = 0
            if not final:
                for m in self.markers:
                    for i in range(min(len(buf), len(m) - 1), k, -1):
                        if buf.endswith(m[:i]):
                            k = i
                            break
            out = buf[: len(buf) - k]
            self.pending = buf[len(buf) - k :]
        self.text += out
        return out
