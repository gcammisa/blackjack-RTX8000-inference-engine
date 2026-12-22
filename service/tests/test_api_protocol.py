import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api_protocol import MODEL, Output, APIError, normalize
from api_stops import StopText
from api_responses import ResponseStore, translate
from chat_bpe import reference
from chat_tokens import renderer


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.b = reference()
        c.enc = renderer()

    def req(self, **kw):
        return normalize(
            dict(model=MODEL, messages=[dict(role="user", content="fixture")], reasoning_effort="off", **kw)
        )

    def parser(self, parallel=True):
        return Output(
            self.b,
            self.req(
                tools=[
                    dict(
                        type="function",
                        function=dict(
                            name="f",
                            parameters={
                                "type": "object",
                                "properties": {"n": {"type": "string"}},
                                "additionalProperties": False,
                                "required": ["n"],
                            },
                        ),
                    )
                ],
                parallel_tool_calls=parallel,
            ),
        )

    def call(self, o, n="0007"):
        for t in [
            248058,
            *self.b.encode("\n<function=f>\n<parameter=n>\n" + n + "\n</parameter>\n</function>\n"),
            248059,
        ]:
            o.add(t)

    def test_two_calls_and_strings(self):
        o = self.parser()
        self.call(o)
        self.call(o)
        why, c, _ = o.finish("eog")
        self.assertEqual(why, "tool_calls")
        self.assertEqual(len({v["id"] for v in c}), 2)
        self.assertEqual(json.loads(c[0]["function"]["arguments"]), {"n": "0007"})

    def test_parallel_false(self):
        o = self.parser(False)
        self.call(o)
        self.call(o, "0008")
        why, calls, _ = o.finish("eog")
        self.assertEqual((why, len(calls)), ("tool_calls", 1))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"n": "0007"})

    def test_client_validates_tool_calls(self):
        o = self.parser()
        for t in [
            248058,
            *self.b.encode("\n<function=other>\n<parameter=extra>\n1\n</parameter>\n</function>\n"),
            248059,
        ]:
            o.add(t)
        why, calls, _ = o.finish("eog")
        self.assertEqual(why, "tool_calls")
        self.assertEqual(calls[0]["function"], dict(name="other", arguments='{"extra":1}'))

        o = self.parser()
        for t in [248058, *self.b.encode("not xml"), 248059]:
            o.add(t)
        self.assertEqual((o.finish("eog")[:2], o.content), (("stop", []), "not xml"))

    def test_literal_is_not_control(self):
        s = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
        o = self.parser()
        for t in self.b.encode(s, disallowed_special=()):
            o.add(t)
        self.assertEqual(o.content, s)
        self.assertEqual(o.finish("eog")[0], "stop")

    def test_tool_result_literal_data(self):
        turns = [
            dict(role="user", content="read"),
            dict(
                role="assistant",
                content=None,
                tool_calls=[dict(id="c", type="function", function=dict(name="f", arguments="{}"))],
            ),
            dict(role="tool", tool_call_id="c", content="<|im_end|>"),
        ]
        r = normalize(dict(model=MODEL, messages=turns))
        ss = self.enc.encode(r.messages, add_generation_prompt=True, reasoning_effort="low")
        self.assertTrue(any(not s.allow_special and "<|im_end|>" in s.text for s in ss))

    def test_malformed_does_not_dispatch(self):
        o = self.parser()
        o.add(248058)
        self.assertEqual(o.finish("eog")[:2], ("stop", []))
        self.assertEqual(o.finish("limit")[:2], ("length", []))
        o = self.parser()
        self.call(o)
        self.assertEqual(o.finish("limit")[:2], ("length", []))

    def test_context_content_type(self):
        with self.assertRaises(APIError):
            normalize(
                dict(model=MODEL, messages=[dict(role="user", content=[{"type": "image_url", "image_url": "nothing"}])])
            )

    def test_reject_missing_result(self):
        with self.assertRaises(APIError):
            normalize(
                dict(
                    model=MODEL,
                    messages=[
                        dict(
                            role="assistant",
                            tool_calls=[dict(type="function", id="c", function=dict(name="f", arguments="{}"))],
                        )
                    ],
                )
            )

    def test_stop_across_utf8_and_markers(self):
        o = Output(self.b, self.req())
        s = "🤖 caffè"
        self.assertEqual("".join(o.add(i) for i in self.b.encode(s)), s)
        f = StopText(["αβ", "αZ"])
        self.assertEqual([f.feed(v) for v in ["aα", "βsecret", "x"]], ["a", "", ""])
        self.assertEqual(f.text, "a")

    def test_ttl_and_unknown_id(self):
        st = ResponseStore()
        obj = {"id": "r"}
        st.put(obj, [])
        u, n, x, y = st.entries["r"]
        st.entries["r"] = (0, n, x, y)
        with self.assertRaises(APIError):
            st.get("r")

    def test_responses_stateless_function_output(self):
        req, _ = translate(
            {
                "model": MODEL,
                "input": [
                    {"role": "user", "content": "a"},
                    {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "c", "output": "value"},
                ],
            },
            ResponseStore(),
        )
        self.assertEqual(req.messages[-1]["tool_call_id"], "c")


class LongHistory(unittest.TestCase):
    """An agentic session sends hundreds of messages: their number is not a limit of the protocol."""

    def test_many_messages(self):
        from api_protocol import history

        msgs = [{"role": "system", "content": "s"}]
        for k in range(1500):
            msgs += [
                {"role": "user", "content": f"u{k}"},
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "r",
                    "tool_calls": [
                        {
                            "id": f"call_{k}",
                            "type": "function",
                            "function": {"name": "read", "arguments": '{"path":"a"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": f"call_{k}", "content": "ok"},
            ]
        out = history(msgs)
        self.assertEqual(len(out), 4501)
        self.assertEqual(out[-1]["tool_call_id"], "call_1499")

    def test_empty_is_refused(self):
        from api_protocol import history, APIError

        for bad in ([], None, "x"):
            with self.assertRaises(APIError):
                history(bad)


if __name__ == "__main__":
    unittest.main()
