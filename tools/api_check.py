#!/usr/bin/env python3
"""The OpenAI-compatible service on the native engine, on a private port: tool calls, structured output,
streaming, multi-turn cache reuse, concurrent users, client disconnect, restart."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PORT = 8094
URL = f"http://127.0.0.1:{PORT}"
M = "qwen4-35b-a3b-abliterated-q6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("binary", type=Path)
    parser.add_argument("--pool", type=int, default=262144)
    parser.add_argument(
        "--shared-gpu",
        action="store_true",
        help="the card is shared with another process: small prompt blocks, image encoder on the CPU, --lanes lanes",
    )
    parser.add_argument(
        "--lanes", type=int, default=1, help="with --shared-gpu: lanes of the engine; the concurrency checks need 4"
    )
    args = parser.parse_args()
    raw = ROOT / ".build" / args.id
    raw.mkdir()
    from openai import OpenAI

    # The service creates this key by itself on its first start.
    key_file = ROOT / ".build/api/endpoint.key"
    sessions = ROOT / ".build/api/sessions"
    for old in sessions.glob("*.bjs") if sessions.exists() else []:
        old.unlink()
    results = {}

    def record(name, value):
        results[name] = value
        print(name, "ok", json.dumps(value)[:260], flush=True)

    def need(ok, why):
        if not ok:
            raise AssertionError(why)

    def serve(tag):
        log = (raw / f"server-{tag}.log").open("x")
        env = {k: v for k, v in os.environ.items() if not k.startswith("BJN_")}
        proc = subprocess.Popen(
            [
                str(ROOT / ".build/venv/bin/python"),
                "-u",
                "service/api_server.py",
                "--engine-binary",
                str(args.binary.resolve(strict=True)),
                "--pool",
                str(args.pool),
                "--ctx",
                str(args.pool - 4096),
                "--port",
                str(PORT),
                *(
                    [
                        "--shared-gpu",
                        "--lanes",
                        str(args.lanes),
                        "--encoder-device",
                        "cpu",
                        "--engine-env",
                        "BJN_SM75_PREFIX_ROWS=256",
                    ]
                    if args.shared_gpu
                    else []
                ),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        start = time.monotonic()
        while time.monotonic() - start < 900:
            if proc.poll() is not None:
                raise RuntimeError(f"service exited {proc.returncode}")
            try:
                with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                    if json.load(r).get("ready"):
                        return proc, time.monotonic() - start
            except OSError:
                time.sleep(1)
        proc.kill()
        raise RuntimeError("service did not become ready")

    def ledger(since=0):
        text = (ROOT / ".build/api/engine.log").read_text(errors="replace")
        rows = [dict(re.findall(r"(\w+)=(\S+)", l)) for l in text.splitlines() if l.startswith("ledger")]
        return rows[since:]

    engine_log = ROOT / ".build/api/engine.log"
    if engine_log.exists():
        engine_log.rename(raw / "engine-before.log")
    proc, ready_s = serve("a")
    record("service_ready_s", round(ready_s, 1))
    key = key_file.read_text().strip()
    c = OpenAI(base_url=URL + "/v1", api_key=key, max_retries=0, timeout=600)
    try:
        need(c.models.list().data[0].id == M and c.models.retrieve(M).id == M, "model list")
        tool = {
            "type": "function",
            "function": {
                "name": "lookup_shelf",
                "description": "Read the shelf label from the test inventory by item code.",
                "parameters": {
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                    "required": ["item"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        }
        prompt = "Use lookup_shelf to find the shelf label for item L9. After receiving its result reply with just the label."
        hist = [dict(role="user", content=prompt)]
        x = c.chat.completions.create(model=M, messages=hist, tools=[tool], max_completion_tokens=256)
        cm = x.choices[0].message
        need(
            x.choices[0].finish_reason == "tool_calls"
            and len(cm.tool_calls) == 1
            and cm.tool_calls[0].function.name == "lookup_shelf"
            and json.loads(cm.tool_calls[0].function.arguments) == {"item": "L9"},
            "tool call",
        )
        hist2 = hist + [
            cm.model_dump(exclude_none=True),
            dict(role="tool", tool_call_id=cm.tool_calls[0].id, content="cobalto-741"),
        ]
        y = c.chat.completions.create(
            model=M, messages=hist2, tools=[tool], tool_choice="none", max_completion_tokens=2048
        )
        need(
            y.choices[0].finish_reason == "stop" and "cobalto-741" in y.choices[0].message.content,
            "answer after tool result",
        )
        rows = ledger()
        record(
            "tool_call_round_trip",
            dict(
                arguments=cm.tool_calls[0].function.arguments,
                answer=y.choices[0].message.content.strip(),
                second_turn_prompt=int(rows[-1]["prompt"]),
                second_turn_reused=int(rows[-1]["reused"]),
            ),
        )
        ev = list(
            c.chat.completions.create(
                model=M,
                messages=hist,
                tools=[tool],
                tool_choice={"type": "function", "function": {"name": "lookup_shelf"}},
                stream=True,
                stream_options={"include_usage": True},
                max_completion_tokens=256,
            )
        )
        arguments = "".join(
            tc.function.arguments or "" for e in ev for ch in e.choices for tc in (ch.delta.tool_calls or [])
        )
        need(json.loads(arguments) == {"item": "L9"}, "streamed tool call")
        record("tool_call_streamed", arguments)
        fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": "status_record",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"status": {"type": "string", "enum": ["ok"]}},
                    "required": ["status"],
                    "additionalProperties": False,
                },
            },
        }
        z = c.chat.completions.create(
            model=M,
            messages=[{"role": "user", "content": "Return the JSON object with status ok."}],
            response_format=fmt,
            max_completion_tokens=2048,
        )
        need(json.loads(z.choices[0].message.content) == {"status": "ok"}, "structured output")
        record("structured_output", z.choices[0].message.content)
        ev = list(
            c.chat.completions.create(
                model=M,
                messages=[dict(role="user", content="Rispondi solo con: marmotta.")],
                stream=True,
                max_completion_tokens=2048,
            )
        )
        text = "".join(ch.delta.content or "" for e in ev for ch in e.choices)
        need("marmotta" in text.lower() and ev[-1].choices[0].finish_reason == "stop", "text stream")
        record("text_stream", dict(content=text.strip(), chunks=len(ev)))
        first = c.responses.create(
            model=M,
            input=prompt,
            tools=[dict(type="function", **tool["function"])],
            tool_choice="required",
            max_output_tokens=2048,
        )
        calls = [i for i in first.output if i.type == "function_call"]
        need(
            first.status == "completed" and len(calls) == 1 and json.loads(calls[0].arguments) == {"item": "L9"},
            "Responses tool call",
        )
        done = c.responses.create(
            model=M,
            input=[dict(type="function_call_output", call_id=calls[0].call_id, output="cobalto-741")],
            previous_response_id=first.id,
            instructions="Use the supplied inventory result. Answer only with its exact label.",
            max_output_tokens=2048,
        )
        need("cobalto-741" in done.output_text, "Responses follow-up")
        record("responses_api", done.output_text.strip())

        # Thinking modes of the model card and the sampling that goes with them.
        def ask(text, **kw):
            r = c.chat.completions.create(
                model=M, messages=[dict(role="user", content=text)], max_completion_tokens=2048, **kw
            )
            m = r.choices[0].message
            return r, (m.content or "").strip(), (getattr(m, "reasoning_content", None) or "")

        question = "A farmer has 17 sheep, buys 5, then sells 9. How many sheep are left? Give the number."
        modes = {}
        for name, kw in dict(
            default={},
            off=dict(reasoning_effort="none"),
            low=dict(reasoning_effort="low"),
            xhigh=dict(reasoning_effort="xhigh"),
            enable_false=dict(extra_body=dict(enable_thinking=False)),
            template_kwargs=dict(extra_body=dict(chat_template_kwargs=dict(reasoning_effort="off"))),
        ).items():
            r, answer, thought = ask(question, **kw)
            row = ledger()[-1]
            modes[name] = dict(
                answer=answer[:40],
                reasoning_tokens=r.usage.completion_tokens_details.reasoning_tokens,
                temperature=row["temperature"],
                presence=row["presence"],
            )
            need("13" in answer, f"{name}: {answer!r}")
        for name in ("off", "enable_false", "template_kwargs"):
            need(
                modes[name]["reasoning_tokens"] == 0
                and (modes[name]["temperature"], modes[name]["presence"]) == ("0.7", "1.5"),
                f"non-thinking mode {name}: {modes[name]}",
            )
        for name in ("default", "low", "xhigh"):
            need(
                (modes[name]["temperature"], modes[name]["presence"]) == ("1", "0"),
                f"thinking mode {name}: {modes[name]}",
            )
        need(modes["default"]["reasoning_tokens"] > 0, "default effort reasons")
        r, answer, _ = ask(question, presence_penalty=2, temperature=0.5, seed=5)
        again = ask(question, presence_penalty=2, temperature=0.5, seed=5)[1]
        need(
            "13" in answer and answer == again and ledger()[-1]["presence"] == "2", "explicit presence penalty and seed"
        )
        try:
            ask(question, extra_body=dict(enable_thinking=True), reasoning_effort="none")
            raise AssertionError("conflict accepted")
        except Exception as e:
            need(getattr(e, "status_code", None) == 400, f"conflicting thinking settings must be refused, got {e!r}")
        # Earlier reasoning: kept in the prompt by default, dropped before the last user turn on request.
        memo = [
            dict(role="user", content="Pick a secret word and remember it. Reply only: ready."),
            dict(
                role="assistant",
                content="ready",
                reasoning_content="The secret word I picked is ZEFIRO. I must not reveal it yet.",
            ),
            dict(role="user", content="Now tell me the secret word you picked. Reply with the word only."),
        ]
        kept = c.chat.completions.create(model=M, messages=memo, max_completion_tokens=1024, temperature=0)
        kept_prompt = int(ledger()[-1]["prompt"])
        dropped = c.chat.completions.create(
            model=M, messages=memo, max_completion_tokens=1024, temperature=0, extra_body=dict(preserve_thinking=False)
        )
        need(
            "zefiro" in (kept.choices[0].message.content or "").lower(),
            f"preserved reasoning is visible: {kept.choices[0].message.content!r}",
        )
        need(
            "zefiro" not in (dropped.choices[0].message.content or "").lower()
            and int(ledger()[-1]["prompt"]) < kept_prompt,
            "dropped reasoning is not",
        )
        modes["preserve_thinking"] = dict(
            kept_prompt=kept_prompt,
            dropped_prompt=int(ledger()[-1]["prompt"]),
            kept=kept.choices[0].message.content.strip()[:20],
            dropped=(dropped.choices[0].message.content or "").strip()[:20],
        )
        record("thinking_modes", modes)
        # Images: colour, layout (needs the 2D positions), reading, and a second turn over the same picture.
        import base64
        import io
        from PIL import Image, ImageDraw

        def url(im):
            b = io.BytesIO()
            im.save(b, "PNG")
            return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

        def see(im, question, extra=(), limit=700):
            content = [{"type": "image_url", "image_url": {"url": url(im)}}, {"type": "text", "text": question}]
            t0 = time.monotonic()
            r = c.chat.completions.create(
                model=M, messages=[{"role": "user", "content": content}, *extra], max_completion_tokens=limit
            )
            return r, (r.choices[0].message.content or "").strip(), round(time.monotonic() - t0, 2)

        seen = {}
        r, a, s = see(
            Image.new("RGB", (256, 256), (220, 20, 20)), "What single colour fills this image? Answer with one word."
        )
        seen["colour"] = dict(answer=a[:60], prompt=r.usage.prompt_tokens, seconds=s)
        need("red" in a.lower(), f"colour: {a!r}")
        halves = Image.new("RGB", (448, 320), (20, 60, 220))
        ImageDraw.Draw(halves).rectangle([224, 0, 447, 319], fill=(20, 180, 40))
        r, a, s = see(
            halves,
            "The image has two halves. Which colour is on the LEFT half and which on the RIGHT half? Answer as: left=<colour>, right=<colour>.",
        )
        low = a.lower()
        seen["layout"] = dict(answer=a[:80], prompt=r.usage.prompt_tokens, seconds=s)
        need("blue" in low and "green" in low and low.index("blue") < low.index("green"), f"layout: {a!r}")
        stack = Image.new("RGB", (320, 448), (230, 200, 20))
        ImageDraw.Draw(stack).rectangle([0, 224, 319, 447], fill=(150, 30, 180))
        r, a, s = see(
            stack,
            "The image has two halves. Which colour is on the TOP half and which on the BOTTOM half? Answer as: top=<colour>, bottom=<colour>.",
        )
        low = a.lower()
        seen["vertical"] = dict(answer=a[:80], prompt=r.usage.prompt_tokens, seconds=s)
        need("yellow" in low and "purple" in low and low.index("yellow") < low.index("purple"), f"vertical: {a!r}")
        small = Image.new("L", (60, 14), 255)
        ImageDraw.Draw(small).text((2, 1), "58 2947", fill=0)
        sign = small.resize((960, 224), Image.Resampling.LANCZOS).convert("RGB")
        r, a, s = see(sign, "Read the digits written in this image. Answer with the digits only.")
        seen["reading"] = dict(answer=a[:60], prompt=r.usage.prompt_tokens, seconds=s)
        need("58" in a and "2947" in a, f"reading: {a!r}")
        follow = [
            {"role": "assistant", "content": a},
            {"role": "user", "content": "What is the sum of the first two digits? Answer with the number only."},
        ]
        r, a, s = see(sign, "Read the digits written in this image. Answer with the digits only.", follow)
        seen["second_turn"] = dict(
            answer=a[:40], prompt=r.usage.prompt_tokens, seconds=s, reused=ledger()[-1].get("reused")
        )
        need("13" in a, f"second turn: {a!r}")
        record("vision", seen)

        # Many pictures in one request, with more cells than the engine keeps on the card at once; then a turn
        # that appends another picture resumes from the cache and encodes only the new one.
        def numbered(n, size):
            tiny = Image.new("L", (48, 27), 255)
            ImageDraw.Draw(tiny).text((14, 8), str(n), fill=0)
            return {"type": "image_url", "image_url": {"url": url(tiny.resize(size, Image.Resampling.LANCZOS).convert("RGB"))}}

        numbers = [417, 902, 356, 781, 240]
        sizes = [(1920, 1080), (1920, 1080), (1920, 1080), (640, 360), (1280, 720)]
        ask = "Each picture shows one number. List the numbers in the order of the pictures, separated by spaces."
        first = [{"role": "user", "content": [*map(numbered, numbers, sizes), {"type": "text", "text": ask}]}]
        t0 = time.monotonic()
        r = c.chat.completions.create(model=M, messages=first, max_completion_tokens=700)
        a, cold = (r.choices[0].message.content or "").strip(), round(time.monotonic() - t0, 1)
        need([w for w in a.replace(",", " ").split() if w.isdigit()] == list(map(str, numbers)), f"many pictures: {a!r}")
        more = [
            *first,
            {"role": "assistant", "content": a},
            {"role": "user", "content": [numbered(698, (1920, 1080)), {"type": "text", "text": "And this one? The number only."}]},
        ]
        t0 = time.monotonic()
        r2 = c.chat.completions.create(model=M, messages=more, max_completion_tokens=700)
        a2, row = (r2.choices[0].message.content or "").strip(), ledger()[-1]
        need("698" in a2, f"appended picture: {a2!r}")
        need(int(row["reused"]) >= r.usage.prompt_tokens - 8, f"pictures were read again: {row['reused']} of {r.usage.prompt_tokens}")
        record(
            "many_pictures",
            dict(prompt=r.usage.prompt_tokens, seconds=cold, appended_prompt=r2.usage.prompt_tokens,
                 appended_reused=int(row["reused"]), appended_seconds=round(time.monotonic() - t0, 1)),
        )
        # Agentic conversation: a long document, then turns that append; the engine must resume, not re-read.
        document = (ROOT / "engine/main.cu").read_text(errors="replace")[:60000]
        msgs = [
            dict(role="system", content="You are a careful assistant. Answer briefly."),
            dict(
                role="user",
                content="Here is part of a source file.\n\n"
                + document
                + "\n\nIn one sentence, what does this program do?",
            ),
        ]
        turns = []
        for question in (None, "Name one identifier you saw in it.", "Reply with the single word: done."):
            if question:
                msgs.append(dict(role="user", content=question))
            before = len(ledger())
            start = time.monotonic()
            first_at = None
            content = ""
            for e in c.chat.completions.create(model=M, messages=msgs, max_completion_tokens=160, stream=True):
                for ch in e.choices:
                    if (ch.delta.content or getattr(ch.delta, "reasoning_content", None)) and first_at is None:
                        first_at = time.monotonic() - start
                    content += ch.delta.content or ""
            msgs.append(dict(role="assistant", content=content))
            row = ledger(before)[-1]
            turns.append(
                dict(
                    prompt=int(row["prompt"]),
                    reused=int(row["reused"]),
                    ttft_s=round(first_at, 3),
                    conversation=row["name"],
                    answer=content.strip()[:80],
                )
            )
        need(
            turns[1]["reused"] > 0.9 * turns[1]["prompt"]
            and turns[2]["reused"] > 0.9 * turns[2]["prompt"]
            and turns[1]["conversation"] == turns[0]["conversation"],
            f"follow-up turns must resume the same conversation: {turns}",
        )
        record("multi_turn_cache", turns)
        # Three users at once.
        if not args.shared_gpu or args.lanes >= 4:

            def user(i):
                start = time.monotonic()
                first_at = None
                n = 0
                for e in c.chat.completions.create(
                    model=M,
                    messages=[dict(role="user", content=f"Write a numbered list of {12+i} short facts about rivers.")],
                    max_completion_tokens=220,
                    stream=True,
                    stream_options={"include_usage": True},
                ):
                    if e.choices and first_at is None:
                        first_at = time.monotonic() - start
                    if e.usage:
                        n = e.usage.completion_tokens
                return dict(ttft_s=round(first_at, 3), tokens=n, seconds=round(time.monotonic() - start, 2))

            with concurrent.futures.ThreadPoolExecutor(3) as pool:
                start = time.monotonic()
                users = list(pool.map(user, range(3)))
                span = time.monotonic() - start
            need(all(u["tokens"] > 20 for u in users), "concurrent users")
            record(
                "three_users_at_once", dict(users=users, aggregate_tps=round(sum(u["tokens"] for u in users) / span, 1))
            )

            # A fifth request while four run must be refused, not queued forever.
            def slow(_):
                return c.chat.completions.create(
                    model=M,
                    messages=[dict(role="user", content="Count from 1 to 400, one number per line.")],
                    max_completion_tokens=600,
                ).usage.completion_tokens

            with concurrent.futures.ThreadPoolExecutor(5) as pool:
                futures = [pool.submit(slow, i) for i in range(4)]
                time.sleep(1.5)
                try:
                    c.chat.completions.create(
                        model=M, messages=[dict(role="user", content="hi")], max_completion_tokens=4
                    )
                    over = "accepted"
                except Exception as e:
                    over = getattr(e, "status_code", repr(e))
                done = [f.result() for f in futures]
            need(over == 429, f"fifth concurrent request: {over}")
            record("fifth_request_refused", dict(status=over, others_completed=done))
        # Client disconnect: the generation must stop in the engine.
        before = len(ledger())
        stream = c.chat.completions.create(
            model=M,
            messages=[dict(role="user", content="Count from 1 to 2000, one number per line.")],
            max_completion_tokens=3000,
            stream=True,
        )
        for i, _ in enumerate(stream):
            if i == 12:
                break
        stream.close()
        time.sleep(3)
        rows = ledger(before)
        need(rows and int(rows[-1]["emitted"]) < 600, f"disconnect did not stop the generation: {rows[-1:] }")
        y = c.chat.completions.create(
            model=M,
            messages=[dict(role="user", content="Reply with the single word: alive.")],
            max_completion_tokens=2048,
        )
        need("alive" in y.choices[0].message.content.lower(), "service after disconnect")
        record("client_disconnect", dict(emitted_before_stop=int(rows[-1]["emitted"]), service_answers_after=True))
        # Restart: conversations are saved on stop and the long one resumes from disk.
        c.close()
        proc.terminate()
        code = proc.wait(timeout=300)
        files = sorted(p.name for p in sessions.glob("*.bjs"))
        need(code == 0 and files, f"service stop: exit {code}, files {files}")
        proc, ready_s = serve("b")
        c = OpenAI(base_url=URL + "/v1", api_key=key, max_retries=0, timeout=600)
        msgs.append(dict(role="user", content="Reply with the single word: back."))
        before = len(ledger())
        start = time.monotonic()
        y = c.chat.completions.create(model=M, messages=msgs, max_completion_tokens=2048)
        row = ledger(before)[-1]
        need(int(row["reused"]) > 0.9 * int(row["prompt"]), f"no resume after restart: {row}")
        record(
            "restart_resume",
            dict(
                stop_exit=code,
                files=len(files),
                ready_s=round(ready_s, 1),
                prompt=int(row["prompt"]),
                reused=int(row["reused"]),
                seconds=round(time.monotonic() - start, 2),
                answer=y.choices[0].message.content.strip()[:40],
            ),
        )
        results["status"] = "passed"
    except Exception as e:
        results.update(status="failed", error=f"{type(e).__name__}: {e}"[:900])
        print("FAILED", results["error"], flush=True)
    finally:
        c.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for old in sessions.glob("*.bjs"):
            old.unlink()
        (raw / "checks.json").write_text(json.dumps(results, indent=1) + "\n")
        if engine_log.exists():
            engine_log.rename(raw / "engine.log")
    sys.exit(0 if results.get("status") == "passed" else 1)


if __name__ == "__main__":
    main()
