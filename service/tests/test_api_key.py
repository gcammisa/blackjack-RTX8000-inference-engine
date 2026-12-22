from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_server


class CredentialProfiles(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.key = Path(t.name) / "api" / "endpoint.key"
        self.key.parent.mkdir(mode=0o700)
        self.shared = self.key.with_name("shared.key")
        pt = patch.object(api_server, "KEY", self.key)
        pt.start()
        self.addCleanup(pt.stop)

    def provision(self, path, value, mode=0o600):
        path.write_bytes(value)
        path.chmod(mode)

    def test_modes_disjoint_and_missing_fails_closed(self):
        plain = api_server.credential()
        self.assertGreaterEqual(len(plain), 32)
        with self.assertRaises(FileNotFoundError):
            api_server.credential(shared=True)
        self.provision(self.shared, b"demo\n")
        self.assertEqual(api_server.credential(shared=True), "demo")
        self.assertEqual(api_server.credential(), plain)
        self.provision(self.key, b"demo\n")
        with self.assertRaises(RuntimeError):
            api_server.credential()

    def test_unsafe_shared_credentials_refused(self):
        for raw, mode in [
            (b"abc", 0o600),
            (b"", 0o600),
            (b"a\nbcdef", 0o600),
            (b"hi there", 0o600),
            (b"z" * 192, 0o600),
            (b"demo", 0o644),
        ]:
            self.provision(self.shared, raw, mode)
            with self.subTest(length=len(raw), mode=mode), self.assertRaises(RuntimeError):
                api_server.credential(shared=True)
        self.shared.unlink()
        self.provision(self.key, b"x" * 40)
        self.shared.symlink_to(self.key)
        with self.assertRaises(OSError):
            api_server.credential(shared=True)
