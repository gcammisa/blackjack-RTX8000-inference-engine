"""Responses API translation for text and client-executed functions."""

import time
import json
from collections import OrderedDict
from api_modal import message_content
import api_protocol
from api_protocol import APIError, check, fields, normalize, text_value, uid


class ResponseStore:
    """Process-local bounded cache; service has one bearer credential / trust domain."""

    def __init__(self):
        self.entries = OrderedDict()
        self.size = 0

    def prune(self):
        while self.entries:
            k, (until, n, _, _) = next(iter(self.entries.items()))
            if until > time.monotonic() and len(self.entries) <= 64 and self.size <= 32 * 2**20:
                break
            self.remove(k)

    def remove(self, k):
        self.size -= self.entries.pop(k)[1]

    def get(self, k):
        self.prune()
        if not isinstance(k, str) or k not in self.entries:
            raise APIError("Response not found or expired", 404, "response_not_found")
        return self.entries[k][2:]

    def put(self, obj, msgs):
        n = len(json.dumps([obj, msgs]).encode())
        if n > 32 * 2**20:
            raise APIError("Response history is too large to store", 413, "history_too_large")
        self.entries[obj["id"]] = (time.monotonic() + 1800, n, obj, msgs)
        self.size += n
        self.prune()


def translate(d, store):
    fields(
        d,
        "model input instructions tools tool_choice parallel_tool_calls max_output_tokens stream temperature top_p top_k min_p seed presence_penalty repetition_penalty enable_thinking preserve_thinking chat_template_kwargs reasoning text previous_response_id store metadata truncation include background",
    )
    check(
        d.get("background", False) is False and d.get("truncation", "disabled") == "disabled",
        "Unsupported Responses option",
    )
    inc = d.get("include", [])
    check(
        isinstance(inc, list) and all(k == "reasoning.encrypted_content" for k in inc),
        "Unsupported Responses include",
        "include",
    )
    check(type(d.get("store", True)) is bool, "Invalid store option")
    meta = d.get("metadata", {})
    check(
        isinstance(meta, dict)
        and len(meta) <= 16
        and all(isinstance(v, str) and len(k) <= 64 and len(v) <= 512 for k, v in meta.items()),
        "Invalid metadata",
    )
    prev = d.get("previous_response_id")
    msgs = list(store.get(prev)[1]) if prev is not None else []
    items = d.get("input")
    items = [{"role": "user", "content": items}] if isinstance(items, str) else items
    check(isinstance(items, list) and items, "Expected input string or items")
    calls = []
    prior_reason = ""

    def flush():
        nonlocal prior_reason
        if calls:
            msgs.append(dict(role="assistant", content=None, tool_calls=calls.copy(), reasoning_content=prior_reason))
            calls.clear()
            prior_reason = ""

    for item in items:
        check(isinstance(item, dict), "Invalid input item")
        typ = item.get("type", "message")
        if typ == "reasoning":
            fields(item, "type id status summary content encrypted_content")
            check(not item.get("encrypted_content"), "Encrypted reasoning is not supported")
            parts = item.get("content") or item.get("summary") or []
            check(
                isinstance(parts, list)
                and all(
                    isinstance(p, dict)
                    and p.get("type") in ("reasoning_text", "summary_text")
                    and isinstance(p.get("text"), str)
                    for p in parts
                ),
                "Invalid reasoning history",
            )
            prior_reason = "".join(p["text"] for p in parts)
            continue
        if typ == "function_call":
            fields(item, "type id call_id name arguments status")
            calls.append(
                dict(
                    id=item.get("call_id"),
                    type="function",
                    function=dict(name=item.get("name"), arguments=item.get("arguments")),
                )
            )
            continue
        flush()
        if typ == "message":
            fields(item, "type role content id status")
            msg = dict(role=item.get("role"), content=message_content(item.get("content"), item.get("role")))
            if prior_reason and msg["role"] == "assistant":
                msg["reasoning_content"] = prior_reason
            prior_reason = ""
            msgs.append(msg)
        elif typ == "function_call_output":
            fields(item, "type call_id output id status")
            msgs.append(dict(role="tool", tool_call_id=item.get("call_id"), content=text_value(item.get("output"))))
        else:
            raise APIError("Unsupported input item: " + str(typ))
    flush()
    instructions = d.get("instructions")
    check(instructions is None or isinstance(instructions, str), "Invalid instructions")
    req = dict(
        model=d.get("model"), messages=([{"role": "system", "content": instructions}] if instructions else []) + msgs
    )
    for k in [
        "parallel_tool_calls",
        "stream",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "presence_penalty",
        "repetition_penalty",
        "enable_thinking",
        "preserve_thinking",
        "chat_template_kwargs",
    ]:
        if k in d:
            req[k] = d[k]
    if "max_output_tokens" in d:
        req["max_completion_tokens"] = d["max_output_tokens"]
    reason = d.get("reasoning", {})
    fields(reason, "effort summary")
    check(reason.get("summary") in (None, "auto", "concise", "detailed"), "Unsupported reasoning.summary")
    req.update({"reasoning_effort": reason["effort"]} if reason.get("effort") is not None else {})
    tools = d.get("tools", [])
    check(isinstance(tools, list), "Expected function tools")
    req["tools"] = []
    for t in tools:
        req["tools"].append(t)
    if "tool_choice" in d:
        ch = d["tool_choice"]
        if isinstance(ch, dict):
            fields(ch, "type name function")
            ch = {"type": ch.get("type"), "function": ch.get("function", {"name": ch.get("name")})}
        req["tool_choice"] = ch
    opts = d.get("text", {})
    fields(opts, "format")
    fmt = opts.get("format", {"type": "text"})
    check(isinstance(fmt, dict), "Invalid text.format")
    req["response_format"] = (
        {"type": "json_schema", "json_schema": {k: v for k, v in fmt.items() if k != "type"}}
        if fmt.get("type") == "json_schema"
        else fmt
    )
    return normalize(req), msgs


def base(d, r):
    return dict(
        id=uid("resp_"),
        object="response",
        created_at=int(time.time()),
        status="in_progress",
        model=api_protocol.MODEL,
        error=None,
        incomplete_details=None,
        instructions=d.get("instructions"),
        metadata=d.get("metadata", {}),
        output=[],
        parallel_tool_calls=r.parallel,
        temperature=r.sampling["temperature"] if r.sampling else 0,
        top_p=r.sampling["top_p"] if r.sampling else 1,
        max_output_tokens=r.limit,
        previous_response_id=d.get("previous_response_id"),
        tool_choice=d.get("tool_choice", "auto"),
        tools=d.get("tools", []),
        text=d.get("text", {"format": {"type": "text"}}),
        reasoning=d.get("reasoning", {"effort": r.effort}),
        truncation="disabled",
        store=d.get("store", True),
        usage=None,
    )


def textpart(s):
    return dict(type="output_text", text=s, annotations=[], logprobs=[])


class ResponseEmitter:
    def __init__(self, obj, send):
        self.obj = obj
        self.send = send
        self.seq = 0
        self.msg = None
        self.text = ""
        self.r_item = None
        self.thought = ""
        self.msg_idx = 0

    async def event(self, typ, **data):
        await self.send(dict(type=typ, sequence_number=self.seq, **data))
        self.seq += 1

    async def begin(self):
        await self.event("response.created", response=self.obj)
        await self.event("response.in_progress", response=self.obj)

    async def think(self, s):
        if self.r_item is None:
            self.r_item = dict(type="reasoning", id=uid("rs_"), status="in_progress", summary=[], content=[])
            await self.event("response.output_item.added", output_index=0, item=self.r_item.copy())
            if self.summary_requested:
                await self.event(
                    "response.reasoning_summary_part.added",
                    output_index=0,
                    item_id=self.r_item["id"],
                    summary_index=0,
                    part=dict(type="summary_text", text=""),
                )
        self.thought += s
        key = dict(output_index=0, item_id=self.r_item["id"])
        # Select one live channel per client to avoid displaying the same text twice.
        if self.summary_requested:
            await self.event("response.reasoning_summary_text.delta", **key, summary_index=0, delta=s)
        else:
            await self.event("response.reasoning_text.delta", **key, content_index=0, delta=s)

    @property
    def summary_requested(self):
        return bool((self.obj.get("reasoning") or {}).get("summary"))

    async def end_think(self, status="completed"):
        if self.r_item is None or self.r_item["status"] != "in_progress":
            return
        k = dict(output_index=0, item_id=self.r_item["id"])
        self.r_item.update(status=status, content=[dict(type="reasoning_text", text=self.thought)])
        if self.summary_requested:
            # Qwen has one explicit reasoning channel, not a second abstractive summarizer.
            self.r_item["summary"] = [dict(type="summary_text", text=self.thought)]
            await self.event("response.reasoning_summary_text.done", **k, summary_index=0, text=self.thought)
            await self.event(
                "response.reasoning_summary_part.done", **k, summary_index=0, part=self.r_item["summary"][0]
            )
        else:
            await self.event("response.reasoning_text.done", **k, content_index=0, text=self.thought)
        await self.event("response.output_item.done", output_index=0, item=self.r_item)
        self.obj["output"].append(self.r_item)
        self.msg_idx = 1

    async def delta(self, s):
        if self.msg is None:
            self.msg = dict(type="message", role="assistant", id=uid("msg_"), status="in_progress", content=[])
            await self.event("response.output_item.added", output_index=self.msg_idx, item=self.msg.copy())
            await self.event(
                "response.content_part.added",
                output_index=self.msg_idx,
                item_id=self.msg["id"],
                content_index=0,
                part=textpart(""),
            )
        if s:
            self.text += s
            await self.event(
                "response.output_text.delta",
                output_index=self.msg_idx,
                item_id=self.msg["id"],
                content_index=0,
                delta=s,
                logprobs=[],
            )

    async def complete(self, reason, calls, nin, nout):
        status = "incomplete" if reason == "length" else "completed"
        await self.end_think(status)
        if self.msg is not None or not calls:
            if self.msg is None:
                await self.delta("")
            part = textpart(self.text)
            self.msg.update(content=[part], status=status)
            k = dict(output_index=self.msg_idx, item_id=self.msg["id"], content_index=0)
            await self.event("response.output_text.done", **k, text=self.text, logprobs=[])
            await self.event("response.content_part.done", **k, part=part)
            await self.event("response.output_item.done", output_index=self.msg_idx, item=self.msg)
            self.obj["output"].append(self.msg)
        for c in calls:
            idx = len(self.obj["output"])
            f = c["function"]
            item = dict(
                id=uid("fc_"), type="function_call", call_id=c["id"], name=f["name"], arguments="", status="in_progress"
            )
            k = dict(item_id=item["id"], output_index=idx)
            await self.event("response.output_item.added", output_index=idx, item=item.copy())
            await self.event("response.function_call_arguments.delta", **k, delta=f["arguments"])
            await self.event("response.function_call_arguments.done", **k, name=f["name"], arguments=f["arguments"])
            item.update(arguments=f["arguments"], status="completed")
            self.obj["output"].append(item)
            await self.event("response.output_item.done", output_index=idx, item=item)
        self.obj.update(
            status=status,
            incomplete_details={"reason": "max_output_tokens"} if reason == "length" else None,
            usage=dict(
                input_tokens=nin,
                input_tokens_details={"cached_tokens": 0},
                output_tokens=nout,
                output_tokens_details={"reasoning_tokens": getattr(self, "reasoning_count", 0)},
                total_tokens=nin + nout,
            ),
        )
        await self.event("response." + status, response=self.obj)
