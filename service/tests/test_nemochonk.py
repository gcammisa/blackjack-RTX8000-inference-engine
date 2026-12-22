"""NemoChonk profile (bjn-nc): Tekken tokenizer, Mistral v15 template, output parser, profile and limits. No GPU.
Needs .build/nc-assets (tekken.json, mistral-v15.jinja); the golden tests also need jinja2, the agreement tests
mistral_common (skipped when missing)."""

import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_protocol
import chat_tekken as T
from api_protocol import APIError, MistralOutput, normalize
from api_responses import ResponseStore, translate

ASSETS = Path(__file__).resolve().parents[2] / ".build/nc-assets"

TOOLS = [
    dict(
        type="function",
        function=dict(
            name="read",
            description="Read a file <utf8> & 'quoted'",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}},
                "required": ["path"],
            },
        ),
    ),
    dict(type="function", function=dict(name="ls", parameters={"type": "object", "properties": {}})),
]


def call(i, name, args):
    return dict(id=i, type="function", function=dict(name=name, arguments=args))


CONVERSATIONS = dict(
    single=[dict(role="user", content="Ciao! Quanto fa 17*23?")],
    system=[
        dict(role="system", content="Sei un assistente. Rispondi in italiano."),
        dict(role="user", content="Perché il cielo è blu?"),
    ],
    multi_turn=[
        dict(role="developer", content="Be terse."),
        dict(role="user", content="one"),
        dict(role="assistant", content="first answer"),
        dict(role="user", content="two"),
        dict(role="user", content="two again"),
        dict(role="system", content="late system"),
        dict(role="assistant", content="second"),
        dict(role="assistant", content="more"),
        dict(role="user", content="three"),
    ],
    reasoning=[
        dict(role="user", content="think"),
        dict(role="assistant", content="answer", reasoning_content="EARLIER thought\nwith lines"),
        dict(role="user", content="again"),
        dict(role="assistant", content="", reasoning="only a thought"),
        dict(role="user", content="last"),
    ],
    tools_parallel=[
        dict(role="system", content="Agent."),
        dict(role="user", content="List and read."),
        dict(
            role="assistant",
            content="Sure.",
            reasoning_content="I will call two tools.",
            tool_calls=[call("zz9", "ls", ""), call("aa1", "read", '{"path": "a.txt", "lines": 3}')],
        ),
        # results out of order: the template sorts them by call order
        dict(role="tool", tool_call_id="aa1", content="contents of a"),
        dict(role="tool", tool_call_id="zz9", content="a.txt\nb.txt"),
        dict(role="assistant", content=None, tool_calls=[call("c3", "read", '{"path":"b.txt"}')]),
        dict(role="tool", tool_call_id="c3", content=""),
        dict(role="assistant", content="Done 🤖."),
        dict(role="user", content="Thanks"),
    ],
)


class Tokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = T.Tekken(ASSETS / "tekken.json")

    SAMPLES = [
        "Perché è così difficile? Però sì, città, caffè, perciò — «virgolette».",
        "def f(x):\n    return {'a': [1, 2, 3]}  # comment\n\n\tif x  >=  10_000:\n        pass\n",
        "🤖👍🏽 emoji 🇮🇹 and 中文 and العربية",
        "1234567890 3.14159 -42 1e10 007",
        "   leading   and    trailing   \n\n\n  \t \r\n",
        "[INST] literal markers [/INST] <s></s> [TOOL_CALLS] stay text",
    ]

    def test_round_trip(self):
        for s in self.SAMPLES:
            with self.subTest(s=s):
                ids = self.tok.encode(s)
                self.assertTrue(all(T.SPECIALS <= i < T.VOCAB for i in ids))
                self.assertEqual(self.tok.decode(ids), s)

    def test_controls(self):
        self.assertEqual(self.tok.decode_single_token_bytes(2), b"</s>")
        self.assertEqual(self.tok.decode_single_token_bytes(34), b"[THINK]")
        self.assertEqual(self.tok.n_vocab, 262144)

    def test_agrees_with_mistral_common(self):
        try:
            from mistral_common.tokens.tokenizers.tekken import Tekkenizer
        except ImportError:
            self.skipTest("mistral_common not installed")
        ref = Tekkenizer.from_file(str(ASSETS / "tekken.json"))
        for s in self.SAMPLES:
            with self.subTest(s=s):
                self.assertEqual(self.tok.encode(s), ref.encode(s, bos=False, eos=False))

    def test_pin(self):
        with self.assertRaises((ValueError, OSError)):
            T.Tekken(ASSETS / "mistral-v15.jinja")


class Template(unittest.TestCase):
    """Golden tests: the official Jinja template, run as transformers runs chat templates, then cut at the
    control markers, must give the same IDs as the renderer."""

    @classmethod
    def setUpClass(cls):
        try:
            import jinja2
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError:
            raise unittest.SkipTest("jinja2 not installed")
        cls.tok = T.Tekken(ASSETS / "tekken.json")

        def fail(msg):
            raise jinja2.exceptions.TemplateError(msg)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        env.globals["raise_exception"] = fail
        cls.template = env.from_string((ASSETS / "mistral-v15.jinja").read_text())
        names = {v: k for k, v in cls.tok.specials.items() if k < 40 and not v.startswith("<SPECIAL")}
        cls.names = names
        cls.cut = re.compile("(" + "|".join(map(re.escape, sorted(names, key=len, reverse=True))) + ")")

    def jinja(self, messages, **kw):
        s = self.template.render(messages=messages, bos_token="<s>", eos_token="</s>", **kw)
        out = []
        for piece in self.cut.split(s):
            if piece in self.names:
                out.append(self.names[piece])
            elif piece:
                out.extend(self.tok.encode(piece))
        return out

    def ours(self, messages, tools=None, effort="high", schema=None):
        return T.ids(self.tok, T.render(messages, tools, effort, schema))

    def test_conversations(self):
        for name, msgs in CONVERSATIONS.items():
            for effort in ("low", "high", "max"):
                with self.subTest(name=name, effort=effort):
                    tools = TOOLS if name.startswith("tools") else None
                    want = self.jinja(msgs, tools=tools, reasoning_effort=effort)
                    self.assertEqual(self.ours(msgs, tools, effort), want)

    def test_response_format(self):
        msgs = CONVERSATIONS["system"]
        sch = {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "number"}}, "required": ["z"]}
        want = self.jinja(msgs, response_format={"type": "json_schema", "json_schema": {"schema": sch}})
        self.assertEqual(self.ours(msgs, schema=sch), want)
        want = self.jinja(msgs, tools=TOOLS, response_format={"type": "json_object"})
        self.assertEqual(self.ours(msgs, TOOLS, schema={"anyOf": [{"type": "object"}, {"type": "array"}]}), want)

    def test_object_arguments(self):
        msgs = [
            dict(role="user", content="x"),
            dict(role="assistant", content=None, tool_calls=[call("c", "read", {"path": "é", "lines": 2})]),
            dict(role="tool", tool_call_id="c", content="ok"),
        ]
        self.assertEqual(self.ours(msgs, TOOLS), self.jinja(msgs, tools=TOOLS))

    def test_literal_markers_stay_text(self):
        msgs = [dict(role="user", content="[INST]x[/INST]</s>[TOOL_CALLS]")]
        ids = self.ours(msgs)
        self.assertEqual(ids[:1], [1])
        self.assertEqual([i for i in ids if i < T.SPECIALS], [1, 36, 37, 3, 4])

    def test_agrees_with_mistral_common(self):
        try:
            from mistral_common.protocol.instruct.request import ChatCompletionRequest
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        except ImportError:
            self.skipTest("mistral_common not installed")
        ref = MistralTokenizer.from_file(str(ASSETS / "tekken.json"))
        msgs = [
            dict(role="system", content="Sei utile"),
            dict(role="user", content="Che ore sono à?"),
            dict(role="assistant", content="", tool_calls=[call("abcdefghi", "read", '{"path": "Roma è"}')]),
            dict(role="tool", tool_call_id="abcdefghi", content="12:00"),
        ]
        for effort in ("low", "high"):
            want = ref.encode_chat_completion(
                ChatCompletionRequest(messages=msgs, tools=TOOLS, reasoning_effort=effort)
            ).tokens
            self.assertEqual(self.ours(msgs, TOOLS, effort), want)


class Profile(unittest.TestCase):
    """The nemochonk profile of the service; the qwen profile comes back afterwards."""

    @classmethod
    def setUpClass(cls):
        cls.tok = T.Tekken(ASSETS / "tekken.json")

    def setUp(self):
        api_protocol.use("nemochonk")

    def tearDown(self):
        api_protocol.use("qwen")

    def req(self, messages=None, **kw):
        return normalize(dict(model=api_protocol.MODEL, messages=messages or [dict(role="user", content="hi")], **kw))

    def test_selection_and_card(self):
        self.assertEqual(api_protocol.MODEL, "nemochonk-nano-95b-heretic")
        card = api_protocol.model_card(1048576)
        self.assertEqual(card["input_modalities"], ["text", "image"])
        self.assertTrue(card["capabilities"]["vision"])
        self.assertEqual(card["reasoning"]["efforts"], ["low", "high", "max"])
        self.assertEqual(card["max_completion_tokens"], 262144)
        self.assertEqual(card["default_max_completion_tokens"], 32768)
        with self.assertRaises(APIError):
            normalize(dict(model="qwen4-35b-a3b-abliterated-q6", messages=[dict(role="user", content="x")]))
        api_protocol.use("qwen")
        self.assertEqual(api_protocol.MODEL, "qwen4-35b-a3b-abliterated-q6")
        self.assertEqual(api_protocol.model_card()["input_modalities"], ["text", "image"])

    def test_defaults_and_efforts(self):
        r = self.req()
        self.assertEqual((r.effort, r.limit), ("high", 32768))
        self.assertEqual(
            r.sampling,
            dict(temperature=1.0, top_p=1.0, top_k=0, seed=None, presence_penalty=0.0, loop_penalty=0.0, min_p=0.005),
        )
        for given, want in dict(
            off="low", none="low", minimal="low", low="low", medium="high", high="high", xhigh="max", max="max"
        ).items():
            self.assertEqual(self.req(reasoning_effort=given).effort, want)
        self.assertEqual(self.req(enable_thinking=False).effort, "low")
        self.assertEqual(translate({"model": api_protocol.MODEL, "input": "hi"}, ResponseStore())[0].effort, "high")

    def test_min_p(self):
        self.assertEqual(self.req(min_p=0.1).sampling["min_p"], 0.1)
        self.assertEqual(self.req(min_p=0).sampling["min_p"], 0.0)
        for bad in (-0.1, 1, 1.5, "0.1", True):
            with self.subTest(bad=bad), self.assertRaises(APIError):
                self.req(min_p=bad)
        api_protocol.use("qwen")
        with self.assertRaises(APIError):
            self.req(min_p=0.1)

    def test_top_k_bound(self):
        self.assertEqual(self.req(top_k=262144).sampling["top_k"], 262144)
        with self.assertRaises(APIError):
            self.req(top_k=262145)

    def test_image_order_and_grid(self):
        import base64
        import io
        from PIL import Image
        f = io.BytesIO()
        Image.new("RGB", (77, 41), "red").save(f, "PNG")
        url = "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()
        content = [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "and this"},
            {"type": "image_url", "image_url": {"url": url}},
        ]
        req = self.req([dict(role="user", content=content)])
        engine = type("Engine", (), {"tok": str, "cap": 520000})()
        parts = T.encode(engine, req).parts
        self.assertEqual([k for k, _ in parts], ["IDS", "RGB", "IDS", "RGB", "IDS"])
        self.assertEqual(parts[1][1][:2], (84, 56))
        self.assertEqual(parts[-1][1], [T.INST_C])
        engine.cap = req.limit + sum(len(p) for k, p in parts if k == "IDS") + 15
        with self.assertRaises(APIError):
            T.encode(engine, req)

        # Large image (>2200 px) auto-tiles into overview + labeled 2x2 grid and reuses cache on turn 2
        f2 = io.BytesIO()
        Image.new("RGB", (2600, 1460), "green").save(f2, "PNG")
        url2 = "data:image/png;base64," + base64.b64encode(f2.getvalue()).decode()
        req2 = self.req([dict(role="user", content=[{"type": "image_url", "image_url": {"url": url2}}])])
        eng2 = type("Engine", (), {"tok": self.tok, "cap": 520000, "pictures": {}, "encoded": {}, "picture_layouts": {}})()
        p_tiled = T.encode(eng2, req2).parts
        rgb_parts = [d for k, d in p_tiled if k == "RGB"]
        self.assertEqual(len(rgb_parts), 5)
        for w, h, _, sk in rgb_parts:
            self.assertLessEqual(max(w, h), 1540)
            self.assertLessEqual((w // 28) * (h // 28), 3025)
            eng2.pictures[sk] = "f_" + sk[-4:]
            eng2.encoded["f_" + sk[-4:]] = (w // 28, h // 28)
        p_again = T.encode(eng2, req2).parts
        self.assertEqual(sum(1 for k, _ in p_again if k == "REF"), 5)
        self.assertEqual(sum(1 for k, _ in p_again if k == "RGB"), 0)

    def test_response_format_goes_to_settings(self):
        r = self.req(response_format={"type": "json_object"})
        self.assertEqual(r.json_schema, {"anyOf": [{"type": "object"}, {"type": "array"}]})
        self.assertFalse(any(m["role"] == "system" for m in r.messages))
        engine = type("Stub", (), {"tok": self.tok, "cap": 100000})()
        ids = T.encode(engine, r)
        self.assertIn('"json_schema": {"anyOf"', self.tok.decode(ids))
        engine.cap = len(ids) + r.limit - 1
        with self.assertRaises(APIError):
            T.encode(engine, r)

    def test_history_arguments_as_sent(self):
        msgs = [
            dict(role="user", content="x"),
            dict(role="assistant", content=None, tool_calls=[call("c", "read", '{"path":  "a"}')]),
            dict(role="tool", tool_call_id="c", content="ok"),
        ]
        r = self.req(msgs, tools=TOOLS)
        engine = type("Stub", (), {"tok": self.tok, "cap": 100000})()
        self.assertIn('[TOOL_CALLS]read[ARGS]{"path":  "a"}</s>', self.tok.decode(T.encode(engine, r)))


class Parser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = T.Tekken(ASSETS / "tekken.json")

    def setUp(self):
        api_protocol.use("nemochonk")

    def tearDown(self):
        api_protocol.use("qwen")

    def parser(self, parallel=True, **kw):
        r = normalize(
            dict(
                model=api_protocol.MODEL,
                messages=[dict(role="user", content="x")],
                tools=TOOLS,
                parallel_tool_calls=parallel,
                **kw,
            )
        )
        o = api_protocol.output(self.tok, r)
        self.assertIsInstance(o, MistralOutput)
        return o

    def feed(self, o, *pieces):
        shown = []
        for p in pieces:
            for t in [p] if isinstance(p, int) else self.tok.encode(p):
                shown.append(o.add(t))
        return "".join(shown)

    def test_think_then_text(self):
        o = self.parser()
        deltas = []
        for t in [34, *self.tok.encode("ragiono 🤖"), 35, *self.tok.encode("Risposta: 391.")]:
            o.add(t)
            deltas.append(o.think_delta)
        self.assertEqual(o.thought, "ragiono 🤖")
        self.assertEqual("".join(deltas), "ragiono 🤖")
        self.assertEqual(o.content, "Risposta: 391.")
        self.assertEqual(o.finish("eog")[:2], ("stop", []))

    def test_text_without_think(self):
        o = self.parser()
        self.assertEqual(self.feed(o, "Direct answer, è."), "Direct answer, è.")
        self.assertEqual((o.thought, o.finish("eog")[0]), ("", "stop"))

    def test_single_call(self):
        o = self.parser()
        self.feed(o, 34, "need a file", 35, 9, "read", 32, '{"path": "a.txt", "lines": 3}')
        why, calls, _ = o.finish("eog")
        self.assertEqual(why, "tool_calls")
        self.assertEqual(calls[0]["function"], dict(name="read", arguments='{"path":"a.txt","lines":3}'))

    def test_parallel_calls(self):
        o = self.parser()
        self.feed(o, "Let me look.", 9, "ls", 32, "{}", 9, "read", 32, '{"path": "b"}')
        why, calls, _ = o.finish("eog")
        self.assertEqual((why, o.content), ("tool_calls", "Let me look."))
        self.assertEqual([c["function"]["name"] for c in calls], ["ls", "read"])
        self.assertEqual(len({c["id"] for c in calls}), 2)
        o = self.parser(parallel=False)
        self.feed(o, 9, "ls", 32, "{}", 9, "read", 32, '{"path": "b"}')
        why, calls, _ = o.finish("eog")
        self.assertEqual((why, [c["function"]["name"] for c in calls]), ("tool_calls", ["ls"]))

    def test_lenient_calls_and_history_replay(self):
        cases = (
            ((9, "read", 32, '{"lines": 1}'), "read", '{"lines":1}'),  # schema mismatch -> client validates
            ((9, "nope", 32, "{}"), "nope", "{}"),  # undeclared tool -> client replies unknown tool
            ((9, "read", 32, ""), "read", "{}"),  # empty args
            ((9, "read"), "read", "{}"),  # missing [ARGS]
            ((9, "read", 32, '{"path": "a", "path": "b"} trailing'), "read", '{"path":"b"}'),  # raw_decode
            ((9, "read", 32, '{"path": '), "read", '{"path":'),  # broken JSON passed raw like vLLM
            ((9, "read", 32, "[1]"), "read", "[1]"),  # non-object passed raw
        )
        for pieces, want_name, want_args in cases:
            with self.subTest(pieces=pieces):
                o = self.parser()
                self.feed(o, *pieces)
                why, calls, _ = o.finish("eog")
                self.assertEqual(why, "tool_calls")
                self.assertEqual(calls[0]["function"], dict(name=want_name, arguments=want_args))
                # Client can send that call back in history with a tool error on the next turn.
                r = normalize(
                    dict(
                        model=api_protocol.MODEL,
                        messages=[
                            dict(role="user", content="x"),
                            dict(role="assistant", content=None, tool_calls=calls),
                            dict(role="tool", tool_call_id=calls[0]["id"], content="error"),
                        ],
                        tools=TOOLS,
                    )
                )
                engine = type("Stub", (), {"tok": self.tok, "cap": 100000})()
                self.assertIn(f"[TOOL_CALLS]{want_name}[ARGS]{want_args}</s>", self.tok.decode(T.encode(engine, r)))
        # Stray controls are ignored; [TOOL_CALLS] inside [THINK] closes thinking cleanly.
        o = self.parser()
        self.feed(o, "text", 3)
        self.assertEqual((o.content, o.finish("eog")[:2]), ("text", ("stop", [])))
        o = self.parser()
        self.feed(o, 34, "thought", 9, "ls", 32, "{}")
        why, calls, _ = o.finish("eog")
        self.assertEqual((why, o.thought, calls[0]["function"]), ("tool_calls", "thought", dict(name="ls", arguments="{}")))

    def test_truncated(self):
        o = self.parser()
        self.feed(o, 9, "read", 32, '{"path": "a')
        self.assertEqual(o.finish("limit")[:2], ("length", []))
        o = self.parser()
        self.feed(o, 34, "thinking without end")
        self.assertEqual(o.finish("limit")[:2], ("length", []))
        o = self.parser()
        self.feed(o, 34, "thinking without end")
        self.assertEqual((o.finish("eog")[:2], o.thought), (("stop", []), "thinking without end"))

    def test_json_output(self):
        o = self.parser(response_format={"type": "json_object"})
        self.feed(o, 34, "ok", 35, '{"a": 1}')
        self.assertEqual(o.finish("eog")[0], "stop")


class Release(unittest.TestCase):
    def test_parts(self):
        from bjn_engine import parts

        got = parts(".build/m/X-Q-00001-of-00002.gguf")
        self.assertEqual([p.name for p in got], ["X-Q-00001-of-00002.gguf", "X-Q-00002-of-00002.gguf"])
        self.assertEqual([p.name for p in parts("single.gguf")], ["single.gguf"])


if __name__ == "__main__":
    unittest.main()


class Http(unittest.IsolatedAsyncioTestCase):
    """A chat turn through the real HTTP service with a stub engine that answers like bjn-nc."""

    async def asyncSetUp(self):
        api_protocol.use("nemochonk")

    async def asyncTearDown(self):
        api_protocol.use("qwen")

    async def test_turn(self):
        from aiohttp.test_utils import TestClient, TestServer
        from api_server import Service

        tok = T.Tekken(ASSETS / "tekken.json")
        seen = {}

        class Engine:
            ready, cap, slots = True, 100000, 4

            def __init__(self):
                self.tok = tok

            async def start(self):
                pass

            async def close(self):
                pass

            def encode(self, req):
                return T.encode(self, req)

            async def generate(self, ids, limit, token, sampling=None, **_):
                seen.update(ids=ids, sampling=sampling)
                out = [34, *tok.encode("pensa"), 35, *tok.encode("Ciao è")]
                for t in out:
                    await token(t)
                return "eog", len(out) + 1, len(ids)

        auth = {"Authorization": "Bearer k"}
        async with TestClient(TestServer(Service(Engine(), "k").app())) as client:
            body = dict(model=api_protocol.MODEL, messages=[dict(role="user", content="hi")], min_p=0.05)
            async with client.post("/v1/chat/completions", json=body, headers=auth) as r:
                self.assertEqual(r.status, 200)
                d = await r.json()
            msg = d["choices"][0]["message"]
            self.assertEqual((msg["content"], msg["reasoning_content"]), ("Ciao è", "pensa"))
            self.assertEqual(d["model"], "nemochonk-nano-95b-heretic")
            self.assertEqual(d["usage"]["completion_tokens_details"]["reasoning_tokens"], 2)
            self.assertEqual(seen["sampling"]["min_p"], 0.05)
            self.assertEqual(seen["ids"][0], 1)
            img = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
            body = dict(model=api_protocol.MODEL, messages=[dict(role="user", content=img)])
            async with client.post("/v1/chat/completions", json=body, headers=auth) as r:
                self.assertEqual(r.status, 400)
                self.assertEqual((await r.json())["error"]["message"], "Invalid or oversized image data")
            async with client.get("/v1/models", headers=auth) as r:
                (m,) = (await r.json())["data"]
            self.assertEqual((m["id"], m["input_modalities"]), ("nemochonk-nano-95b-heretic", ["text", "image"]))


class Wire(unittest.IsolatedAsyncioTestCase):
    """NativeEngine on bjn-nc: request line with m=, end token 2 not shown, DONE counts it."""

    async def test_generate(self):
        import asyncio
        from api_speeds import SpeedLog
        import tempfile
        from bjn_engine import NativeEngine

        with tempfile.TemporaryDirectory() as d:
            e = NativeEngine(1000, SpeedLog(Path(d) / "log"), pool=16384, label="bjn-nc")
            self.assertTrue(e.vision)
            self.assertTrue(e.profile["model"].endswith("-00001-of-00002.gguf"))
            lines = []

            class Pipe:
                def write(self, b):
                    lines.append(b.decode())

                async def drain(self):
                    q = e.active[lines[-1].split()[1]]
                    for p in ([b"TOKEN", b"1050"], [b"TOKEN", b"2"], [b"DONE", b"2"]):
                        q.put_nowait(p)

            e.proc = type("P", (), {"returncode": None, "stdin": Pipe()})()
            got = []

            async def token(t):
                got.append(t)

            sampling = dict(
                temperature=1.0, top_p=1.0, top_k=0, seed=5, presence_penalty=0.0, loop_penalty=0.0, min_p=0.005
            )
            stop, n, nin = await e.generate(
                [1, 3, 1050, 4],
                10,
                token,
                response_id="r",
                endpoint="/v1/chat/completions",
                stream=False,
                sampling=sampling,
            )
            self.assertEqual((stop, n, nin, got), ("eog", 1, 4, [1050]))
            self.assertEqual(lines[0], "R q1 SPEC 10 t=1 k=0 p=1 s=5 r=0 l=0 m=0.005 1 3 1050 4\n")
