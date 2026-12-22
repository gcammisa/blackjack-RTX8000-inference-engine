"""Thinking controls and sampling defaults of the native profile, as in the model card. No GPU."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_protocol
from api_protocol import APIError, MODEL, normalize
from api_responses import ResponseStore, translate
from api_modal import encode
from chat_bpe import reference
from chat_tokens import renderer


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.enc, cls.cap = reference(), renderer(), 100000

    def setUp(self):
        self.saved = (
            api_protocol.SAMPLING[0],
            api_protocol.DEFAULT_EFFORT[0],
            api_protocol.DEFAULT_LIMIT[0],
            api_protocol.MAX_OUTPUT[0],
        )
        api_protocol.SAMPLING[0] = dict(api_protocol.MODEL_CARD_SAMPLING)
        api_protocol.DEFAULT_EFFORT[0] = "high"
        api_protocol.DEFAULT_LIMIT[0] = 32768
        api_protocol.MAX_OUTPUT[0] = 393216

    def tearDown(self):
        (
            api_protocol.SAMPLING[0],
            api_protocol.DEFAULT_EFFORT[0],
            api_protocol.DEFAULT_LIMIT[0],
            api_protocol.MAX_OUTPUT[0],
        ) = self.saved

    def req(self, messages=None, **kw):
        return normalize(dict(model=MODEL, messages=messages or [dict(role="user", content="hi")], **kw))

    def text(self, r):
        return self.tok.decode(encode(self, r))

    def test_defaults_follow_the_model_card(self):
        r = self.req()
        self.assertEqual((r.effort, r.preserve, r.limit), ("high", True, 32768))
        self.assertEqual(
            r.sampling, dict(temperature=1.0, top_p=0.95, top_k=20, seed=None, presence_penalty=0.0, loop_penalty=1.5)
        )
        self.assertIn("Reasoning effort is set to high.", self.text(r))
        self.assertTrue(self.text(r).endswith("<|im_start|>assistant\n<think>"))

    def test_non_thinking_mode_has_its_own_sampling(self):
        for kw in (
            dict(reasoning_effort="off"),
            dict(enable_thinking=False),
            dict(reasoning_effort="none"),
            dict(chat_template_kwargs=dict(enable_thinking=False)),
        ):
            with self.subTest(kw=kw):
                r = self.req(**kw)
                self.assertEqual(r.effort, "off")
                self.assertEqual(
                    (
                        r.sampling["temperature"],
                        r.sampling["top_p"],
                        r.sampling["top_k"],
                        r.sampling["presence_penalty"],
                    ),
                    (0.7, 0.8, 20, 1.5),
                )
                self.assertTrue(self.text(r).endswith("<think></think>"))

    def test_request_values_win(self):
        r = self.req(reasoning_effort="off", temperature=0, presence_penalty=0.5, top_p=0.5, top_k=5, seed=7)
        self.assertEqual(
            r.sampling, dict(temperature=0.0, top_p=0.5, top_k=5, seed=7, presence_penalty=0.5, loop_penalty=1.5)
        )

    def test_effort_levels_and_aliases(self):
        for given, want in dict(xhigh="xhigh", high="high", medium="high", low="low", minimal="low", off="off").items():
            self.assertEqual(self.req(reasoning_effort=given).effort, want)
            self.assertEqual(self.req(chat_template_kwargs=dict(reasoning_effort=given)).effort, want)
        self.assertEqual(self.req(enable_thinking=True, reasoning_effort="low").effort, "low")
        self.assertEqual(self.req(enable_thinking=True).effort, "high")

    def test_conflicts_and_bad_values_are_refused(self):
        for kw in (
            dict(enable_thinking=False, reasoning_effort="high"),
            dict(enable_thinking=True, reasoning_effort="off"),
            dict(reasoning_effort="max"),
            dict(enable_thinking="yes"),
            dict(preserve_thinking=1),
            dict(presence_penalty=2.5),
            dict(presence_penalty=-1),
            dict(repetition_penalty=1.2),
            dict(min_p=0.1),
            dict(frequency_penalty=0.5),
            dict(reasoning_effort="low", chat_template_kwargs=dict(reasoning_effort="high")),
            dict(chat_template_kwargs=dict(other=1)),
        ):
            with self.subTest(kw=kw), self.assertRaises(APIError):
                self.req(**kw)
        self.assertEqual(self.req(repetition_penalty=1.0, min_p=0.0, frequency_penalty=0).effort, "high")

    def test_preserve_thinking(self):
        turns = [
            dict(role="user", content="one"),
            dict(role="assistant", content="first answer", reasoning_content="EARLIER-THOUGHT"),
            dict(role="user", content="two"),
            dict(role="assistant", content="second answer", reasoning_content="RECENT-THOUGHT"),
            dict(role="user", content="three"),
        ]
        kept = self.text(self.req(turns))
        self.assertIn("EARLIER-THOUGHT", kept)
        self.assertIn("RECENT-THOUGHT", kept)
        # The template keeps reasoning from the last user turn on; here every assistant turn is before it.
        dropped = self.text(self.req(turns, preserve_thinking=False))
        self.assertNotIn("EARLIER-THOUGHT", dropped)
        self.assertNotIn("RECENT-THOUGHT", dropped)
        self.assertIn("second answer", dropped)
        agentic = turns[:3] + [
            dict(
                role="assistant",
                content=None,
                reasoning_content="RECENT-THOUGHT",
                tool_calls=[dict(id="c", type="function", function=dict(name="f", arguments="{}"))],
            ),
            dict(role="tool", tool_call_id="c", content="result"),
        ]
        tool = [dict(type="function", function=dict(name="f", parameters={"type": "object", "properties": {}}))]
        mid = self.text(self.req(agentic, tools=tool, preserve_thinking=False))
        self.assertNotIn("EARLIER-THOUGHT", mid)
        self.assertIn("RECENT-THOUGHT", mid)

    def test_responses_api(self):
        r, _ = translate({"model": MODEL, "input": "hi"}, ResponseStore())
        self.assertEqual((r.effort, r.sampling["presence_penalty"]), ("high", 0.0))
        r, _ = translate(
            {"model": MODEL, "input": "hi", "reasoning": {"effort": "none"}, "presence_penalty": 1.0}, ResponseStore()
        )
        self.assertEqual((r.effort, r.sampling["temperature"], r.sampling["presence_penalty"]), ("off", 0.7, 1.0))
        r, _ = translate(
            {"model": MODEL, "input": "hi", "reasoning": {"effort": "xhigh"}, "preserve_thinking": False},
            ResponseStore(),
        )
        self.assertEqual((r.effort, r.preserve), ("xhigh", False))


if __name__ == "__main__":
    unittest.main()
