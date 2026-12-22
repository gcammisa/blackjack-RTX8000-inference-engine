"""Private per-generation metrics from a validated native DONE, not HTTP/client timing."""

import json
import logging
import math
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

LOG_NAME = "request-speeds.jsonl"
MAX_BYTES = 4 * 1024 * 1024


def native_rates(prompt_tokens, output_tokens, first_s, total_s):
    """The first generated token belongs to TTFT, never to the decode numerator."""

    def seconds(raw):
        try:
            v = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        return v if math.isfinite(v) and v >= 0 else None

    first, total = seconds(first_s), seconds(total_s)
    if not output_tokens or not first or total is None or first > total:
        first = None
    span = total - first if first is not None and total > first and output_tokens > 1 else None
    return dict(
        native_ttft_s=first,
        native_total_s=total,
        native_decode_s=span,
        prefill_est_tps=round(prompt_tokens / first, 2) if first else None,
        decode_tps=round((output_tokens - 1) / span, 2) if span else None,
    )


class SpeedLog:
    """One writer (service GPU lock). Active file and one bounded backup, outside Git."""

    def __init__(self, path, max_bytes=MAX_BYTES):
        self.path = Path(path)
        self.max_bytes = max_bytes
        st = self.path.parent.stat()
        if self.path.parent.is_symlink() or st.st_uid != os.geteuid() or st.st_mode & 0o077:
            raise PermissionError("Private speed log directory required")
        with self._open():
            pass

    def _open(self):
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        f = os.fdopen(os.open(self.path, flags, 0o600), "ab", buffering=0)
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_nlink != 1 or st.st_mode & 0o077:
            f.close()
            raise PermissionError("Private regular speed log required")
        return f

    def record(self, *, response_id, endpoint, stream, vision, nin, nout, first, total, stop, worker="bjn-sm75"):
        # Fixed allowlist of fields. ID is minted by the service, never supplied by a client.
        row = dict(
            completed_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            response_id=response_id,
            endpoint=endpoint,
            stream=stream,
            worker=worker,
            input_kind="vision" if vision else "text",
            prompt_tokens=nin,
            output_tokens=nout,
            native_stop=stop,
            **native_rates(nin, nout, first, total)
        )
        data = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
        try:
            with self._open() as f:
                size = os.fstat(f.fileno()).st_size
                if not size or size + len(data) <= self.max_bytes:
                    if f.write(data) != len(data):
                        raise OSError("short metrics write")
                    return
            self.path.replace(str(self.path) + ".1")
            with self._open() as f:
                if f.write(data) != len(data):
                    raise OSError("short metrics write")
        except OSError:
            # Storage failure must not turn a valid generation into an API failure.
            logging.getLogger(__name__).warning("Local generation speed record could not be written")
