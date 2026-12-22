"""Tokenizer (Tekken v15) and chat template (Mistral v15) of NemoChonk-Nano-95B-A7B, for the bjn-nc engine.
The renderer follows the official template (mistral-v15.jinja) and yields token IDs directly: control markers
are their special IDs, everything between them is ordinary text, so no text can produce a control ID."""

import base64
import hashlib
import json
from pathlib import Path
from api_protocol import APIError, check
import site_config

ROOT = Path(__file__).resolve().parents[1]
# tekken.json of the model release, pinned by size and SHA-256.
TEKKEN = ("tekken.json", 33528416, "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c")
SPECIALS = 1000  # IDs 0..999 are controls; ordinary vocab entry r has ID 1000 + r
VOCAB = 262144
BOS, EOS = 1, 2
INST, INST_C = 3, 4
TOOLS, TOOLS_C = 5, 6
RESULTS, RESULTS_C = 7, 8
CALLS = 9
SYSTEM, SYSTEM_C = 17, 18
ARGS = 32
THINK, THINK_C = 34, 35
SETTINGS, SETTINGS_C = 36, 37
EFFORTS = ("low", "high", "max")


class Tekken:
    """Byte-level BPE over the vocab ranks of tekken.json. Same interface as the tiktoken encoding the Qwen
    path uses (encode, decode, decode_single_token_bytes), with IDs shifted past the controls."""

    def __init__(self, path=None):
        path = Path(path) if path else site_config.path("nc_assets") / TEKKEN[0]
        raw = path.read_bytes()
        if len(raw) != TEKKEN[1] or hashlib.sha256(raw).hexdigest() != TEKKEN[2]:
            raise ValueError("wrong pinned file " + TEKKEN[0])
        d = json.loads(raw)
        cfg = d["config"]
        if cfg["version"] != "v15" or cfg["num_vocab_tokens"] != VOCAB or cfg["default_num_special_tokens"] != SPECIALS:
            raise ValueError("unexpected tokenizer config")
        import tiktoken

        n = VOCAB - SPECIALS
        ranks = {base64.b64decode(v["token_bytes"], validate=True): v["rank"] for v in d["vocab"][:n]}
        if len(ranks) != n or set(ranks.values()) != set(range(n)):
            raise ValueError("unexpected BPE ranks")
        self.specials = {s["rank"]: s["token_str"] for s in d["special_tokens"]}
        if [self.specials[i] for i in (BOS, EOS, THINK, ARGS)] != ["<s>", "</s>", "[THINK]", "[ARGS]"]:
            raise ValueError("unexpected control tokens")
        self.bpe = tiktoken.Encoding(
            name="blackjack-tekken-v15", pat_str=cfg["pattern"], mergeable_ranks=ranks, special_tokens={}
        )
        self.n_vocab = VOCAB

    def encode(self, text, **_):
        # Ordinary text only: marker strings in it stay text.
        return [t + SPECIALS for t in self.bpe.encode_ordinary(text)]

    def decode_single_token_bytes(self, t):
        if t < SPECIALS:
            return self.specials.get(t, f"<SPECIAL_{t}>").encode()
        return self.bpe.decode_single_token_bytes(t - SPECIALS)

    def decode(self, ids):
        return b"".join(map(self.decode_single_token_bytes, ids)).decode("utf8", "replace")


def tojson(v):
    """|tojson as the template runs in transformers (and as mistral_common serializes): keys in their order,
    non-ASCII kept, nothing escaped. Plain Jinja2 would sort keys and escape; the model was not trained on that."""
    return json.dumps(v, ensure_ascii=False)


NEXT = dict(
    system=("user", "assistant", "system"),
    user=("assistant", "system", "user"),
    assistant=("assistant", "user", "tool"),
    tool=("assistant", "tool", "user"),
)


def group(messages):
    """The template's aggregation: consecutive user or assistant messages merge (text parts joined by a blank
    line, reasoning as thinking chunks), system messages stay apart, tool results follow the order of the
    preceding assistant's calls."""
    out, cur, role, pending = [], [], None, []
    for m in [*messages, {"role": None}]:
        r = m["role"]
        if r == "developer":
            m, r = {"role": "system", "content": m["content"]}, "system"
        if r == role and r != "system":
            cur.append(m)
            continue
        if role == "tool":
            where = {}
            for i, c in pending:
                where.setdefault(c, i)
            check(all(x.get("tool_call_id") in where for x in cur), "Tool result without a matching call")
            out += sorted(cur, key=lambda x: where[x["tool_call_id"]])
            pending = []
        elif role is not None:
            chunks, texts, calls, mixed = [], [], [], False
            for x in cur:
                thought = x.get("reasoning_content")
                if thought is None:
                    thought = x.get("reasoning")
                content = x.get("content") or ""
                if thought:
                    if texts:
                        chunks.append(("text", "\n\n".join(texts)))
                        texts = []
                    chunks.append(("think", thought))
                    mixed = True
                if isinstance(content, list):
                    mixed = True
                    for part in content:
                        if part["type"] == "text":
                            texts.append(part["text"])
                        else:
                            if texts:
                                chunks.append(("text", "\n\n".join(texts)))
                                texts = []
                            chunks.append(("image", part["image_url"]))
                elif content:
                    texts.append(content)
                calls += x.get("tool_calls") or []
            if mixed:
                if texts:
                    chunks.append(("text", "\n\n".join(texts)))
                content = chunks
            else:
                content = "\n\n".join(texts)
            out.append({"role": role, "content": content, "tool_calls": calls})
            if role == "assistant" and r == "tool":
                pending = [(i, c["id"]) for i, c in enumerate(calls) if c.get("id")]
        if r is not None:
            if role is None:
                check(
                    r in ("user", "system", "assistant"),
                    "Conversation must start with a user, system or assistant message",
                )
            else:
                check(r in NEXT[role], f"Unexpected role {r!r} after role {role!r}")
            cur, role = [m], r
    return out


def render(messages, tools=None, effort="high", json_schema=None, preserve=True):
    """Token IDs of the prompt: BOS, the conversation, nothing after the last message (the model writes next).
    Deviation from the template: empty contents are rendered empty instead of refused (agentic clients send
    empty tool results and aborted assistant turns)."""
    check(effort in EFFORTS, "reasoning_effort must be one of low, high, max", "reasoning_effort")
    check(bool(messages), "Expected at least one message", "messages")
    check(
        len(messages) > 1 or messages[0]["role"] in ("user", "system", "developer"),
        "Conversation must start with a user message or system message",
    )
    if not preserve:
        last = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        messages = [
            (
                {k: v for k, v in m.items() if k not in ("reasoning_content", "reasoning")}
                if i < last and m["role"] == "assistant"
                else m
            )
            for i, m in enumerate(messages)
        ]
    parts = [BOS]  # control IDs and text, adjacent texts joined

    def text(s):
        if not s:
            return
        if isinstance(parts[-1], str):
            parts[-1] += s
        else:
            parts.append(s)

    def body(content):
        for kind, s in content if isinstance(content, list) else [("text", content)]:
            if kind == "image":
                parts.append(s)
            elif kind == "think":
                parts.append(THINK)
                text(s)
                parts.append(THINK_C)
            else:
                text(s)

    head = []
    if tools:
        decl = [
            {
                "type": t.get("type", "function"),
                "function": {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description") or "",
                    "parameters": (
                        t["function"].get("parameters") if t["function"].get("parameters") is not None else {}
                    ),
                },
            }
            for t in tools
        ]
        head += [TOOLS, tojson(decl), TOOLS_C]
    settings = []
    if json_schema is not None:
        settings.append('"json_schema": ' + tojson(json_schema))
    settings.append('"reasoning_effort": "' + effort + '"')
    head += [SETTINGS, "{" + ", ".join(settings) + "}", SETTINGS_C]
    first = True
    for m in group(messages):
        r = m["role"]
        if r == "user":
            if first:
                for p in head:
                    text(p) if isinstance(p, str) else parts.append(p)
                first = False
            parts.append(INST)
            body(m["content"])
            parts.append(INST_C)
        elif r == "assistant":
            if m["content"]:
                body(m["content"])
            for c in m["tool_calls"]:
                f = c["function"]
                args = c.get("raw_arguments", f["arguments"])
                args = (args or "{}") if isinstance(args, str) else tojson(args)
                parts.append(CALLS)
                text(f["name"])
                parts.append(ARGS)
                text(args)
            parts.append(EOS)
        elif r == "tool":
            parts.append(RESULTS)
            body(m["content"])
            parts.append(RESULTS_C)
        else:
            parts.append(SYSTEM)
            body(m["content"])
            parts.append(SYSTEM_C)
    return parts


def ids(tok, parts):
    out = []
    for p in parts:
        out.extend(tok.encode(p) if isinstance(p, str) else [p])
    return out


def encode(engine, req):
    """Prompt token IDs of a normalized request (api_protocol.Request), bounded by the engine's context."""
    from api_modal import VisionInput, picture_parts

    parts, v = [], []
    length = req.limit
    for p in render(req.messages, req.tools or None, req.effort, req.json_schema, req.preserve):
        if isinstance(p, dict):
            for label, kind, data in picture_parts(engine, p, nc=True):
                if label:
                    v.extend(engine.tok.encode(label))
                if v:
                    parts.append(("IDS", v))
                    length += len(v)
                    v = []
                nx, ny = engine.encoded[data] if kind == "REF" else (data[0] // 28, data[1] // 28)
                length += (nx + 1) * ny
                parts.append((kind, data))
                if length > engine.cap:
                    raise APIError("Prompt including image tokens exceeds context", 400, "context_length_exceeded")
        else:
            v.extend(engine.tok.encode(p) if isinstance(p, str) else [p])
    if length + len(v) > engine.cap:
        raise APIError("Prompt and output exceed configured context", 400, "context_length_exceeded")
    return VisionInput(parts + [("IDS", v)]) if parts else v
