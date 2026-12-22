import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_speeds import native_rates, SpeedLog


class NativeRates(unittest.TestCase):
    def test_first_token_only_counts_in_prefill(self):
        r = native_rates(300, 11, b"0.25", b"0.75")
        self.assertEqual((r["prefill_est_tps"], r["decode_tps"]), (1200.0, 20.0))
        self.assertEqual((r["native_ttft_s"], r["native_decode_s"], r["native_total_s"]), (0.25, 0.5, 0.75))

    def test_undefined_rates_are_null(self):
        for n, first, total, pp in [
            (0, "0", "0.2", None),
            (1, "0.1", "0.2", 100.0),
            (2, "0.1", "0.1", 100.0),
            (2, "0.11", "0.1", None),
            (2, "nan", "0.2", None),
            (2, "0.1", "inf", None),
        ]:
            with self.subTest(n=n, first=first, total=total):
                r = native_rates(10, n, first, total)
                self.assertEqual(r["prefill_est_tps"], pp)
                self.assertIsNone(r["decode_tps"])


class SpeedRecords(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "timings.jsonl"
        self.log = SpeedLog(self.path)

    def test_rotation_and_reopen(self):
        self.log.max_bytes = 400
        for i in range(4):
            self.log.record(
                response_id=f"id_{i}",
                endpoint="/v1/chat/completions",
                stream=False,
                vision=False,
                nin=8,
                nout=2,
                first=0.02,
                total=0.04,
                stop="limit",
            )
        for name, i in [(self.path, 3), (Path(str(self.path) + ".1"), 2)]:
            self.assertEqual(json.loads(name.read_text())["response_id"], f"id_{i}")
            self.assertEqual(stat.S_IMODE(name.stat().st_mode), 0o600)
        SpeedLog(self.path)
        self.assertEqual(json.loads(self.path.read_text())["response_id"], "id_3")

    def test_unsafe_target_refused(self):
        symlink = self.path.parent / "link"
        symlink.symlink_to(self.path)
        with self.assertRaises(OSError):
            SpeedLog(symlink)
        self.path.chmod(0o644)
        with self.assertRaises(PermissionError):
            SpeedLog(self.path)
