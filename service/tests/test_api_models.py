"""Exercise both model-list routes through the real HTTP middleware, without a GPU."""

import sys
import unittest
from pathlib import Path
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_server import Service, MODEL


class NoEngine:
    async def start(self):
        pass

    async def close(self):
        pass


class ModelList(unittest.IsolatedAsyncioTestCase):
    async def test_alias_and_auth(self):
        async with TestClient(TestServer(Service(NoEngine(), "fixture-only").app())) as client:
            bodies = []
            for path in ("/models", "/v1/models"):
                for headers in ({}, {"Authorization": "Bearer invalid"}):
                    async with client.get(path, headers=headers, allow_redirects=False) as r:
                        self.assertEqual(r.status, 401)
                        self.assertEqual((await r.json())["error"]["code"], "invalid_api_key")
                async with client.get(
                    path, headers={"Authorization": "Bearer fixture-only"}, allow_redirects=False
                ) as r:
                    self.assertEqual(r.status, 200)
                    bodies.append(await r.json())
            self.assertEqual(bodies[0], bodies[1])
            self.assertEqual(bodies[0]["object"], "list")
            self.assertEqual([m["id"] for m in bodies[0]["data"]], [MODEL])


class ModelCard(unittest.IsolatedAsyncioTestCase):
    """/models announces the model the service runs, its limits and its thinking levels."""

    async def test_card(self):
        import api_protocol as P

        engine = NoEngine()
        engine.cap = 614400
        async with TestClient(TestServer(Service(engine, "fixture-only").app())) as client:
            auth = {"Authorization": "Bearer fixture-only"}
            async with client.get("/v1/models", headers=auth) as r:
                (m,) = (await r.json())["data"]
            self.assertEqual(m["id"], MODEL)
            self.assertEqual(m["context_length"], 614400)
            self.assertEqual(m["max_completion_tokens"], 393216)
            self.assertEqual(m["reasoning"]["efforts"], ["off", "low", "high", "xhigh"])
            self.assertEqual(m["reasoning"]["default"], "high")
            self.assertEqual(m["reasoning"]["aliases"], {"none": "off", "minimal": "low", "medium": "high"})
            self.assertEqual(m["sampling_defaults"]["thinking"]["temperature"], 1.0)
            for name, status in ((MODEL, 200), ("other", 404)):
                async with client.get("/v1/models/" + name, headers=auth) as r:
                    self.assertEqual(r.status, status)
        with self.assertRaises(P.APIError):
            P.normalize(dict(model="other", messages=[{"role": "user", "content": "x"}]))
