import base64
import io
import sys
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_protocol import normalize, MODEL, APIError, Output
from api_responses import translate, ResponseStore
from api_modal import rgb, encode, VisionInput, nc_grid, tile_grid, picture_parts
from chat_bpe import reference
from chat_tokens import renderer


class ModalContract(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.engine = type("Stub", (), {"enc": renderer(), "tok": reference(), "cap": 65536})()
        im = Image.new("RGB", (80, 48), "red")
        f = io.BytesIO()
        im.save(f, format="WEBP", lossless=True)
        c.url = "data:image/webp;base64," + base64.b64encode(f.getvalue()).decode()
        c.f = {"name": "mcp.test/tool", "parameters": {"type": "object"}}

    def norm(self, **kw):
        return normalize(dict(model=MODEL, messages=[{"role": "user", "content": "fixture"}], **kw))

    def test_declaration_variants_dedup(self):
        ts = [
            {"type": "function", "function": self.f},
            {"type": "function", **self.f, "strict": None, "description": ""},
        ]
        r = self.norm(tools=ts, tool_choice={"type": "function", "name": self.f["name"]})
        alias = r.tools[0]["function"]["name"]
        self.assertEqual(len(r.tools), 1)
        self.assertEqual(r.names[alias], self.f["name"])
        self.assertTrue(alias.startswith("bjfn_"))

    def test_distinct_names_and_namespace(self):
        raw = ["mcp.a/b", "mcp_a_b", "a" * 160, "bjfn_123", "legit"]
        r = self.norm(tools=[{"type": "function", "name": n} for n in raw])
        self.assertEqual(set(r.names.values()), set(raw))
        self.assertEqual(len(r.names), len(raw))
        self.assertLessEqual(max(map(len, r.names)), 64)

    def test_conflict_and_missing_indices(self):
        for ts, param in [
            (
                [{"type": "function", "name": "x"}, {"type": "function", "name": "x", "description": "Different"}],
                "tools[1].name",
            ),
            ([{"type": "function", "function": {}}], "tools[0].function.name"),
        ]:
            with self.subTest(param=param), self.assertRaises(APIError) as ctx:
                self.norm(tools=ts)
            self.assertEqual(ctx.exception.param, param)

    def test_separate_thinking_utf8(self):
        o = Output(self.engine.tok, self.norm())
        chunks = []
        for t in self.engine.tok.encode("🤖 prova") + [248069] + self.engine.tok.encode("OK"):
            o.add(t)
            chunks.append(o.think_delta)
        self.assertEqual(o.thought, "".join(chunks))
        self.assertEqual(o.thought, "🤖 prova")
        self.assertEqual(o.content, "OK")
        self.assertEqual(o.finish("eog")[0], "stop")

    def test_only_real_media_controls_become_slots(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<|vision_start|><|image_pad|><|vision_end|>"},
                    {"type": "image_url", "image_url": {"url": self.url}},
                ],
            }
        ]
        r = normalize({"model": MODEL, "messages": msgs})
        result = encode(self.engine, r)
        self.assertIsInstance(result, VisionInput)
        self.assertEqual([k for k, _ in result.parts], ["IDS", "RGB", "IDS"])
        w, h, p, key = result.parts[1][1]
        self.assertEqual((w, h, len(p), p[:3], len(key)), (80, 48, 80 * 48 * 3, b"\xff\0\0", 64))
        # A picture the engine already holds is named, not decoded again; any number of pictures is accepted.
        self.engine.pictures = {key: "held"}
        msgs[0]["content"] += [{"type": "image_url", "image_url": {"url": self.url}}] * 6
        again = encode(self.engine, normalize({"model": MODEL, "messages": msgs}))
        self.assertEqual([p for k, p in again.parts if k != "IDS"], ["held"] * 7)
        del self.engine.pictures

    def test_pictures_are_scaled_down_to_full_hd(self):
        def seen(w, h, detail="auto", nc=False):
            f = io.BytesIO()
            Image.new("RGB", (w, h), "white").save(f, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()
            return rgb({"url": url, "detail": detail}, nc=nc)[:2]

        self.assertEqual(seen(1920, 1080), (1920, 1080))
        self.assertEqual(seen(1280, 800), (1280, 800))
        self.assertEqual(seen(3024, 1964), (1663, 1080))
        self.assertEqual(seen(1080, 2400), (864, 1920))
        self.assertEqual(seen(2560, 1440, "low"), (512, 288))
        # NemoChonk area-capped single image preserves native Full HD inside 3,025 cells
        self.assertEqual(seen(1920, 1080, nc=True), (1932, 1092))
        self.assertEqual(seen(1540, 1540, nc=True), (1540, 1540))
        self.assertEqual(seen(2048, 1152, nc=True), (2044, 1148))
        self.assertEqual(nc_grid(2200, 1200), (2072, 1120))
        for w, h in ((1920, 1080), (2048, 1152), (2200, 1200), (2200, 2200), (16000, 100)):
            gw, gh = nc_grid(w, h)
            self.assertLessEqual((gw // 28) * (gh // 28), 3025)
            self.assertLessEqual(max(gw // 28, gh // 28), 110)
        with self.assertRaises(APIError):
            seen(16385, 100)
        with self.assertRaises(APIError):
            seen(11000, 10000)

    def test_large_images_auto_tile_and_cache(self):
        self.assertEqual(tile_grid(1920, 1080), (1, 1))
        self.assertEqual(tile_grid(1540, 1540), (1, 1))
        self.assertEqual(tile_grid(2560, 1440), (2, 2))
        self.assertEqual(tile_grid(3840, 2160), (2, 2))
        self.assertEqual(tile_grid(11000, 6485), (3, 2))
        self.assertEqual(tile_grid(6485, 11000), (2, 3))
        self.assertEqual(tile_grid(6000, 1200), (4, 1))
        self.assertEqual(tile_grid(1400, 6000), (1, 4))
        self.assertEqual(tile_grid(11000, 6485, "low"), (1, 1))

        f = io.BytesIO()
        Image.new("RGB", (3200, 1800), "blue").save(f, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()
        stub = type("Stub", (), {"pictures": {}, "picture_layouts": {}})()
        spec = {"url": url, "detail": "auto"}
        items = picture_parts(stub, spec, nc=True)
        # 1 overview + 2x2 zoomed tiles = 5 parts, all labeled and within 1540 px / 3025 cells
        self.assertEqual(len(items), 5)
        self.assertIn("Full image overview (3200x1800)", items[0][0])
        self.assertIn("row 1/2, col 1/2", items[1][0])
        self.assertIn("row 2/2, col 2/2", items[4][0])
        for _, kind, data in items:
            self.assertEqual(kind, "RGB")
            w, h, _, sk = data
            self.assertLessEqual(max(w, h), 1540)
            self.assertLessEqual((w // 28) * (h // 28), 3025)
            stub.pictures[sk] = "cached_" + sk[-4:]
        # Turn 2 reuses every tile via picture_layouts without decoding or re-encoding
        again = picture_parts(stub, spec, nc=True)
        self.assertEqual([k for _, k, _ in again], ["REF"] * 5)
        self.assertEqual([l for l, _, _ in again], [l for l, _, _ in items])

    def test_bad_sources_before_network(self):
        for s in ("file:///tmp/image", "http://example.invalid/x", "data:image/png;base64,notbase64!"):
            with self.subTest(s=s), self.assertRaises(APIError):
                rgb({"url": s, "detail": "auto"})

    def test_responses_effort_and_history(self):
        req, _ = translate(
            {
                "model": MODEL,
                "input": [
                    {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "fixture"}], "summary": []},
                    {"type": "message", "role": "assistant", "content": "A"},
                    {"role": "user", "content": "B"},
                ],
                "reasoning": {"effort": "none"},
            },
            ResponseStore(),
        )
        self.assertEqual(req.effort, "off")
        self.assertEqual(req.messages[0]["reasoning_content"], "fixture")


if __name__ == "__main__":
    unittest.main()
