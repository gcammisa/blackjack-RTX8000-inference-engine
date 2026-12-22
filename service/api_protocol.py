"""Text/function API contract. Client-owned tools are never executed here."""

import codecs
import json
import re
import uuid
from dataclasses import dataclass
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry

# The model this service runs: the ID /models announces, requests name and responses carry.
MODEL = "qwen4-35b-a3b-abliterated-q6"
NAME = "Qwen4-35B-A3B abliterated, UD-Q6_K_XL (bjn-sm75)"
# Thinking levels a request may ask for with reasoning_effort, weakest first, and the OpenAI names mapped to them.
EFFORT_LEVELS = ("off", "low", "high", "xhigh")
# Largest completion a request may ask for (reasoning and answer together, as in the model card).
MAX_OUTPUT = [393216]
# Token sampling when a request does not say: per thinking mode, the values recommended in the model card
# (Qwen/Qwen4-35B-A3B).
MODEL_CARD_SAMPLING = dict(
    thinking=dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0),
    off=dict(temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    # Not a request option: the presence penalty the engine applies only while a turn's reasoning keeps
    # repeating itself (the card: presence_penalty between 0 and 2 "to reduce endless repetition").
    loop_penalty=1.5,
)
SAMPLING = [dict(MODEL_CARD_SAMPLING)]  # the service sets loop_penalty at start
# Reasoning effort and completion limit when a request does not say.
DEFAULT_EFFORT = ["high"]
DEFAULT_LIMIT = [32768]
EFFORTS = {
    "none": "off",
    "minimal": "low",
    "medium": "high",
    "off": "off",
    "low": "low",
    "high": "high",
    "xhigh": "xhigh",
}
# Whether the model reads images, and the size of its vocabulary (bound of top_k and of token-ID prompts).
VISION = [True]
VOCAB = [248320]
# Model profiles: what the service announces and accepts for each engine. use() selects one at start.
PROFILES = dict(
    qwen=dict(
        model=MODEL,
        name=NAME,
        efforts=EFFORT_LEVELS,
        aliases=EFFORTS,
        max_output=393216,
        default_limit=32768,
        sampling=MODEL_CARD_SAMPLING,
        vision=True,
        vocab=248320,
    ),
    # Mistral 5 Nano (NemoChonk-Nano-95B-A7B, heretic) on bjn-nc: no non-thinking mode.
    # Sampling as in the model card; min_p is a request option here.
    nemochonk=dict(
        model="nemochonk-nano-95b-heretic",
        name="NemoChonk Nano 95B-A7B heretic, Maya-M IQ3_S (bjn-nc)",
        efforts=("low", "high", "max"),
        aliases={
            "none": "low",
            "minimal": "low",
            "off": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "max",
            "max": "max",
        },
        max_output=262144,
        default_limit=32768,
        sampling=dict(
            thinking=dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, presence_penalty=0.0),
            off=dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, presence_penalty=0.0),
            loop_penalty=0.0,
        ),
        vision=True,
        vocab=262144,
    ),
)
PROFILE = ["qwen"]


def use(name, loop_penalty=None):
    """Select the model profile the service runs (at start, before any request)."""
    global MODEL, NAME, EFFORT_LEVELS, EFFORTS
    p = PROFILES[name]
    PROFILE[0] = name
    MODEL, NAME, EFFORT_LEVELS, EFFORTS = p["model"], p["name"], p["efforts"], dict(p["aliases"])
    MAX_OUTPUT[0] = p["max_output"]
    DEFAULT_LIMIT[0] = p["default_limit"]
    DEFAULT_EFFORT[0] = "high"
    VISION[0] = p["vision"]
    VOCAB[0] = p["vocab"]
    s = p["sampling"]
    SAMPLING[0] = dict(s, loop_penalty=s["loop_penalty"] if loop_penalty is None else loop_penalty)


def thinking(d):
    """Thinking controls of the model: reasoning_effort (xhigh/high/low/off), enable_thinking, preserve_thinking.
    Accepted at the top level or in chat_template_kwargs, as in the model card. Returns (effort, preserve)."""
    kw = d.get("chat_template_kwargs", {})
    fields(kw, "reasoning_effort enable_thinking preserve_thinking")

    def pick(k):
        check(not (k in d and k in kw and d[k] != kw[k]), "Conflicting " + k, k)
        return d[k] if k in d else kw.get(k)

    eff = pick("reasoning_effort")
    on = pick("enable_thinking")
    keep = pick("preserve_thinking")
    check(eff is None or (isinstance(eff, str) and eff in EFFORTS), "Unsupported reasoning_effort", "reasoning_effort")
    eff = EFFORTS.get(eff)
    check(on is None or type(on) is bool, "enable_thinking must be a boolean", "enable_thinking")
    check(keep is None or type(keep) is bool, "preserve_thinking must be a boolean", "preserve_thinking")
    if on is False:
        # A model without a non-thinking mode takes its lightest level.
        weakest = EFFORTS["off"]
        check(eff in (None, weakest), "enable_thinking=false conflicts with reasoning_effort", "enable_thinking")
        eff = weakest
    elif on is True:
        check(eff != "off", "enable_thinking=true conflicts with reasoning_effort=off", "enable_thinking")
        eff = eff or "high"
    return eff or DEFAULT_EFFORT[0], True if keep is None else keep


def model_card(context=None):
    """The entry of /models: the OpenAI fields plus what a client needs to configure itself (not part of the
    OpenAI schema; clients that do not know these fields ignore them)."""
    base = SAMPLING[0]
    card = dict(
        id=MODEL,
        object="model",
        owned_by="blackjack",
        name=NAME,
        max_completion_tokens=MAX_OUTPUT[0],
        default_max_completion_tokens=DEFAULT_LIMIT[0],
        input_modalities=["text", "image"] if VISION[0] else ["text"],
        output_modalities=["text"],
        capabilities=dict(
            tools=True,
            parallel_tool_calls=True,
            structured_output=True,
            streaming=True,
            vision=VISION[0],
            reasoning=True,
        ),
        reasoning=dict(
            parameter="reasoning_effort",
            efforts=list(EFFORT_LEVELS),
            default=DEFAULT_EFFORT[0],
            aliases={k: v for k, v in EFFORTS.items() if k != v},
            output_field="reasoning_content",
            options=["enable_thinking", "preserve_thinking"],
        ),
        sampling_defaults=dict(thinking=base["thinking"], off=base["off"]),
    )
    if context:
        card["context_length"] = context
    return card


FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")


def valid_call_name(value):
    return (
        isinstance(value, str)
        and 0 < len(value) <= 256
        and all(c.isprintable() and not c.isspace() and c not in '<>"' for c in value)
    )


def tool_name(value, param):
    # Plain OpenAI names remain byte-identical. Some MCP clients use dotted, slashed
    # or long qualified names. Never place those directly in the model's markup.
    import hashlib

    check(
        valid_call_name(value),
        "Missing or invalid function name (expected 1–256 non-whitespace printable characters)",
        param,
    )
    if FUNCTION_NAME.fullmatch(value) and not value.startswith("bjfn_"):
        return value
    hint = re.sub("[^A-Za-z0-9_-]+", "_", value)[-34:]
    return "bjfn_" + hint + "_" + hashlib.sha256(value.encode()).hexdigest()[:24]


def uid(prefix):
    return prefix + uuid.uuid4().hex


class APIError(Exception):
    def __init__(self, message, status=400, code="invalid_request", param=None):
        super().__init__(message)
        self.status, self.code, self.param = status, code, param

    def payload(self):
        kind = {
            401: "authentication_error",
            429: "rate_limit_error",
            502: "server_error",
            503: "server_error",
            504: "server_error",
        }.get(self.status, "invalid_request_error")
        return {"error": dict(message=str(self), type=kind, param=self.param, code=self.code)}


def check(ok, message, param=None):
    if not ok:
        raise APIError(message, param=param)


def fields(d, names):
    check(isinstance(d, dict), "Expected an object")
    extra = set(d) - set(names.split())
    check(not extra, "Unsupported field: " + ", ".join(sorted(extra)))


def _nonfinite(_v):
    raise ValueError("nonfinite JSON")


def unpack(s):
    def pairs(p):
        d = dict(p)
        if len(d) != len(p):
            raise ValueError("duplicate JSON key")
        return d

    return json.loads(s, object_pairs_hook=pairs, parse_constant=_nonfinite)


def text_value(v):
    if isinstance(v, str):
        return v
    check(isinstance(v, list), "Only text content is supported")
    result = []
    for part in v:
        fields(part, "type text annotations logprobs")
        check(
            part.get("type") in ("text", "input_text", "output_text") and isinstance(part.get("text"), str),
            "Only text content parts are supported",
        )
        result.append(part["text"])
    return "".join(result)


def schema(v):
    check(isinstance(v, dict), "Expected a JSON schema object")
    stack = [v]
    n = 0
    while stack:
        node = stack.pop()
        n += 1
        check(n <= 2048, "Schema too large")
        if isinstance(node, dict):
            for k, x in node.items():
                if k in ("$ref", "$dynamicRef"):
                    check(isinstance(x, str) and x.startswith("#"), "External schema references are not supported")
                if k == "$schema":
                    check(x == "https://json-schema.org/draft/2020-12/schema", "Only JSON Schema 2020-12 is supported")
                stack.append(x)
        elif isinstance(node, list):
            stack.extend(node)
    try:
        Draft202012Validator.check_schema(v)
    except (SchemaError, RecursionError) as e:
        raise APIError("Invalid JSON schema") from e
    return Draft202012Validator(v, registry=Registry())


def valid(validator, value):
    try:
        return validator.is_valid(value)
    except Exception as e:
        raise APIError("Unresolvable schema or invalid generated value", 502, "invalid_model_output") from e


def history(msgs):
    check(isinstance(msgs, list) and msgs, "Expected at least one message", "messages")
    res = []
    seen = set()
    pending = set()
    for msg in msgs:
        fields(
            msg,
            "role content tool_call_id tool_calls reasoning_content reasoning refusal annotations audio function_call",
        )
        role = msg.get("role")
        check(role in ("system", "developer", "user", "assistant", "tool"), "Unsupported message role")
        check(
            not any(msg.get(k) for k in ("refusal", "audio", "function_call", "annotations")),
            "Unsupported message payload",
        )
        v = msg.get("content")
        calls = msg.get("tool_calls")
        check(role == "assistant" or not calls, "tool_calls require assistant role")
        check(role == "tool" or not pending, "Missing tool result before next message")
        from api_modal import message_content

        x = {"role": role, "content": message_content(v, role) if v is not None else ""}
        check(v is not None or (role == "assistant" and calls), "Missing message content")
        if role == "tool":
            i = msg.get("tool_call_id")
            check(isinstance(i, str) and i in pending, "Unknown or duplicate tool_call_id")
            x["tool_call_id"] = i
            pending.remove(i)
        else:
            check(not msg.get("tool_call_id"), "Unexpected tool_call_id")
        if calls:
            check(isinstance(calls, list) and len(calls) <= 32, "Invalid tool call list")
            x["tool_calls"] = []
            for c in calls:
                fields(c, "id type function")
                f = c.get("function")
                fields(f, "name arguments")
                i = c.get("id")
                name = f.get("name")
                check(
                    c.get("type") == "function" and isinstance(i, str) and 0 < len(i) <= 256 and i not in seen,
                    "Invalid or duplicate historical function call",
                )
                check(isinstance(f.get("arguments"), str), "Function arguments must be a JSON string")
                raw = f["arguments"]
                if not raw.strip():
                    args = {}
                else:
                    try:
                        args = unpack(raw)
                    except (ValueError, RecursionError) as e:
                        if PROFILE[0] == "nemochonk":
                            args = {}
                        else:
                            raise APIError("Invalid historical function arguments") from e
                    if not isinstance(args, dict):
                        if PROFILE[0] == "nemochonk":
                            args = {}
                        else:
                            raise APIError("Historical function arguments must encode an object")
                seen.add(i)
                pending.add(i)
                x["tool_calls"].append(
                    {
                        "id": i,
                        "type": "function",
                        "function": {"name": tool_name(name, "messages.tool_calls.function.name"), "arguments": args},
                    }
                )
                if PROFILE[0] == "nemochonk":
                    # Mistral's template renders the arguments string as the client sent it.
                    x["tool_calls"][-1]["raw_arguments"] = raw
        thinking = msg.get("reasoning_content", msg.get("reasoning"))
        if thinking is not None:
            check(role == "assistant" and isinstance(thinking, str), "Invalid reasoning_content")
            x["reasoning_content"] = thinking
        res.append(x)
    check(not pending, "Missing results for assistant tool calls")
    return res


@dataclass
class Request:
    messages: list
    tools: list
    validators: dict
    choice: str
    parallel: bool
    limit: int
    effort: str
    stream: bool
    include_usage: bool
    output_validator: object
    stops: list
    names: dict
    sampling: dict = None
    preserve: bool = True
    json_schema: dict = None  # response_format as a schema (json_object: object or array)


def normalize(d):
    fields(
        d,
        "model messages tools tool_choice parallel_tool_calls stream stream_options max_tokens max_completion_tokens temperature top_p top_k min_p seed n frequency_penalty presence_penalty repetition_penalty reasoning_effort enable_thinking preserve_thinking chat_template_kwargs response_format user store stop",
    )
    if d.get("model") != MODEL:
        raise APIError("Model not found", 404, "model_not_found", "model")
    base = SAMPLING[0]
    sampling = None
    eff, preserve = thinking(d)
    number = lambda v: type(v) in (int, float)
    # min_p is a sampling option only where the model card sets it.
    minp = "min_p" in base.get("thinking", {}) if base else False
    for k, want in [("n", 1), ("frequency_penalty", 0), ("min_p", 0), ("repetition_penalty", 1)]:
        if k == "min_p" and minp:
            continue
        v = d.get(k, want)
        check(number(v) and v == want, f"{MODEL} supports {k}={want} only", k)
    if base:
        mode = base["off" if eff == "off" else "thinking"]
        t = d.get("temperature")
        tp = d.get("top_p")
        tk = d.get("top_k")
        seed = d.get("seed")
        pp = d.get("presence_penalty")
        check(t is None or (number(t) and 0 <= t <= 2), "temperature must be 0–2", "temperature")
        check(tp is None or (number(tp) and 0 < tp <= 1), "top_p must be in (0,1]", "top_p")
        check(tk is None or (type(tk) is int and 0 <= tk <= VOCAB[0]), "Invalid top_k", "top_k")
        check(seed is None or (type(seed) is int and 0 <= seed < 2**63), "Invalid seed", "seed")
        check(pp is None or (number(pp) and 0 <= pp <= 2), "presence_penalty must be 0–2", "presence_penalty")
        sampling = dict(
            temperature=float(mode["temperature"] if t is None else t),
            top_p=float(mode["top_p"] if tp is None else tp),
            top_k=mode["top_k"] if tk is None else tk,
            seed=seed,
            presence_penalty=float(mode["presence_penalty"] if pp is None else pp),
            loop_penalty=float(base["loop_penalty"]),
        )
        if minp:
            mp = d.get("min_p")
            check(mp is None or (number(mp) and 0 <= mp < 1), "min_p must be in [0,1)", "min_p")
            sampling["min_p"] = float(mode["min_p"] if mp is None else mp)
    check(d.get("store", False) is False, "Stored Chat Completions are unsupported")
    check(not ("max_tokens" in d and "max_completion_tokens" in d), "Specify only one completion token limit")
    limit = d.get("max_completion_tokens", d.get("max_tokens", DEFAULT_LIMIT[0]))
    check(type(limit) is int and 1 <= limit <= MAX_OUTPUT[0], f"Completion limit must be 1–{MAX_OUTPUT[0]}")
    parallel = d.get("parallel_tool_calls", True)
    stream = d.get("stream", False)
    check(type(parallel) is bool and type(stream) is bool, "Invalid boolean option")
    opts = d.get("stream_options", {})
    fields(opts, "include_usage")
    usage = opts.get("include_usage", False)
    check(type(usage) is bool and (not opts or stream), "Invalid stream_options")
    msgs = history(d.get("messages"))
    ts = d.get("tools", [])
    check(isinstance(ts, list) and len(ts) <= 128, "Expected ≤128 function tools", "tools")
    tools = []
    validators = {}
    names = {}
    seen = {}
    for idx, t in enumerate(ts):
        prefix = f"tools[{idx}]"
        check(
            isinstance(t, dict) and t.get("type") == "function",
            "Only client function tools are supported",
            prefix + ".type",
        )
        nested = "function" in t
        if nested:
            fields(t, "type function")
            f = t["function"]
        else:
            f = {k: v for k, v in t.items() if k != "type"}
        fields(f, "name description parameters strict")
        param = prefix + (".function.name" if nested else ".name")
        external = f.get("name")
        name = tool_name(external, param)
        desc = f.get("description")
        strict = f.get("strict")
        check(
            (desc is None or isinstance(desc, str)) and (strict is None or type(strict) is bool),
            "Invalid tool declaration",
            prefix,
        )
        v = f.get("parameters")
        v = {"type": "object", "properties": {}} if v is None else v
        decl = {"name": name, "parameters": v}
        if desc:
            decl["description"] = desc
        if strict:
            decl["strict"] = True
        sig = json.dumps(decl, sort_keys=True, ensure_ascii=False)
        if name in seen:
            check(
                names[name] == external and seen[name] == sig,
                f"Conflicting declarations of function {external!r}",
                param,
            )
            continue
        seen[name] = sig
        names[name] = external
        validators[name] = schema(v)
        tools.append({"type": "function", "function": decl})
    choice = d.get("tool_choice", "auto" if ts else "none")
    forced = isinstance(choice, dict)
    if forced:
        fields(choice, "type function name")
        f = choice.get("function", {"name": choice.get("name")})
        fields(f, "name")
        name = tool_name(f.get("name"), "tool_choice")
        check(choice.get("type") == "function" and name in validators, "Unknown forced function", "tool_choice")
        choice = "named:" + name
        tools = [t for t in tools if t["function"]["name"] == name]
    else:
        check(choice in ("none", "auto", "required") and (choice != "required" or tools), "Invalid tool_choice")
    if choice == "none":
        tools = []
    elif choice == "auto" and not tools:
        choice = "none"
    instructions = []
    if choice == "required" or forced:
        instructions.append(
            "Respond with a function call to "
            + (choice[6:] if forced else "one of the supplied functions")
            + ". Do not answer in ordinary text instead."
        )
    if not parallel and tools:
        instructions.append("Call at most one function in this turn.")
    fmt = d.get("response_format", {"type": "text"})
    fields(fmt, "type json_schema")
    kind = fmt.get("type")
    check(kind in ("text", "json_object", "json_schema"), "Unsupported response_format")
    out = None
    # Mistral's template carries the schema in its model settings instead of an instruction.
    native = PROFILE[0] == "nemochonk"
    shape = None
    if kind == "json_schema":
        f = fmt.get("json_schema")
        fields(f, "name schema strict description")
        check(isinstance(f.get("name"), str) and FUNCTION_NAME.fullmatch(f["name"]), "Invalid schema name")
        out = schema(f.get("schema"))
        shape = f["schema"]
        if not native:
            instructions.append("Return only JSON matching this schema: " + json.dumps(shape, ensure_ascii=False))
    elif kind == "json_object":
        out = schema({"type": "object"})
        shape = {"anyOf": [{"type": "object"}, {"type": "array"}]}
        if not native:
            instructions.append("Return only a JSON object, without markdown.")
    if instructions:
        msgs.insert(0, {"role": "system", "content": "\n".join(instructions)})
    from api_stops import stops

    return Request(
        msgs,
        tools,
        validators,
        choice,
        parallel,
        limit,
        eff,
        stream,
        usage,
        out,
        stops(d.get("stop")),
        names,
        sampling,
        preserve,
        shape,
    )


def output(tok, req):
    """The output parser of the model the service runs."""
    return MistralOutput(tok, req) if PROFILE[0] == "nemochonk" else Output(tok, req)


class Output:
    """Recognize control IDs, not literal marker text. Tool calls are forwarded without server-side
    schema validation so agent runtimes can return tool errors to the model and let it retry."""

    think_end = 248069  # closes the reasoning; not a reasoning token

    def __init__(self, tok, req):
        self.tok = tok
        self.req = req
        self.mode = "content" if req.effort == "off" else "think"
        self.utf = codecs.getincrementaldecoder("utf8")("replace")
        self.body = []
        self.content = ""
        self.calls = []
        self.thought = ""
        self.think_delta = ""
        self.think_utf = codecs.getincrementaldecoder("utf8")("replace")

    def add(self, t):
        self.think_delta = ""
        if self.mode == "think":
            if t == 248069:
                self.mode = "content"
                self.think_delta = self.think_utf.decode(b"", final=True)
            elif t >= 248044:
                return ""
            else:
                self.think_delta = self.think_utf.decode(self.tok.decode_single_token_bytes(t))
            self.thought += self.think_delta
            return ""
        if self.mode == "call":
            if t == 248059:
                raw = self.tok.decode(self.body)
                self.body = []
                self.mode = "after"
                parsed = self.parse_call(raw)
                if parsed is False:
                    self.content += raw
                    return raw
                if parsed is not None:
                    self.calls.append(parsed)
                return ""
            if t >= 248044:
                return ""
            self.body.append(t)
            return ""
        if t == 248058 and self.req.tools:
            self.mode = "call"
            return ""
        if t >= 248044:
            return ""
        text = self.utf.decode(self.tok.decode_single_token_bytes(t))
        if self.mode == "after" and not text.strip():
            return ""
        self.content += text
        return text

    def parse_call(self, body):
        m = re.fullmatch(r"\s*<function=([A-Za-z0-9_-]+)>\r?\n(.*?)</function>\s*", body, re.S)
        if not m:
            return False
        name, rest = m.groups()
        decl = {x["function"]["name"]: x["function"]["parameters"] for x in self.req.tools}
        props = decl.get(name, {}).get("properties", {}) if isinstance(decl.get(name), dict) else {}
        args = {}
        pat = re.compile(r"<parameter=([^<>\r\n]+)>\r?\n(.*?)\r?\n</parameter>\s*", re.S)
        rest = rest.lstrip()
        while rest:
            q = pat.match(rest)
            if not q:
                return False
            key, raw = q.groups()
            prop = props.get(key, {}) if isinstance(props, dict) else {}
            typ = prop.get("type") if isinstance(prop, dict) else None
            if typ == "string":
                val = raw
            else:
                try:
                    val = unpack(raw)
                except ValueError:
                    val = raw
            args[key] = val
            rest = rest[q.end() :]
        if (self.calls and not self.req.parallel) or len(self.calls) >= 32:
            return None
        return dict(
            id=uid("call_"),
            type="function",
            function=dict(
                name=self.req.names.get(name, name),
                arguments=json.dumps(args, ensure_ascii=False, separators=(",", ":")),
            ),
        )

    def finish(self, stop):
        extra = self.utf.decode(b"", final=True)
        if self.mode == "think":
            self.thought += self.think_utf.decode(b"", final=True)
        self.content += extra
        if stop == "limit":
            return "length", [], extra  # never dispatch a truncated call
        if self.mode == "call" and self.body:
            raw = self.tok.decode(self.body)
            self.body = []
            extra += raw
            self.content += raw
        if not self.calls and self.req.output_validator is not None:
            try:
                v = unpack(self.content)
            except ValueError as e:
                raise APIError("Model did not produce valid JSON", 502, "invalid_model_output") from e
            if not valid(self.req.output_validator, v):
                raise APIError("Model output does not match response_format", 502, "invalid_model_output")
        return "tool_calls" if self.calls else "stop", self.calls, extra


class MistralOutput(Output):
    """Mistral v15 output: optional [THINK] reasoning [/THINK], content, then [TOOL_CALLS]name[ARGS]{json}
    for each call; the engine's </s> never reaches the parser."""

    think_end = 35
    THINK, CALLS, ARGS = 34, 9, 32

    def __init__(self, tok, req):
        super().__init__(tok, req)
        self.mode = "start"  # the model may open with [THINK] or answer directly
        self.name = []

    def add(self, t):
        self.think_delta = ""
        if self.mode == "start":
            self.mode = "content"
            if t == self.THINK:
                self.mode = "think"
                return ""
        if self.mode == "think":
            if t == self.think_end:
                self.mode = "content"
                self.think_delta = self.think_utf.decode(b"", final=True)
            elif t == self.CALLS and self.req.tools:
                self.think_delta = self.think_utf.decode(b"", final=True)
                self.thought += self.think_delta
                self.mode, self.name, self.body = "name", [], []
                return ""
            elif t < 1000:
                return ""
            else:
                self.think_delta = self.think_utf.decode(self.tok.decode_single_token_bytes(t))
            self.thought += self.think_delta
            return ""
        if t == self.CALLS and self.req.tools:
            if self.mode in ("name", "args"):
                self.commit_call()
            self.mode, self.name, self.body = "name", [], []
            return ""
        if self.mode == "name":
            if t == self.ARGS:
                self.mode = "args"
            elif t < 1000:
                return ""
            else:
                self.name.append(t)
            return ""
        if self.mode == "args":
            if t < 1000:
                return ""
            self.body.append(t)
            return ""
        if t == self.THINK:
            self.mode = "think"
            return ""
        if t < 1000:
            return ""
        text = self.utf.decode(self.tok.decode_single_token_bytes(t))
        self.content += text
        return text

    def commit_call(self):
        call = self.parse_call(self.name, self.body)
        self.name, self.body = [], []
        if call is not None:
            self.calls.append(call)

    def parse_call(self, name, body):
        name = self.tok.decode(name).strip()
        if not valid_call_name(name):
            return None
        if (self.calls and not self.req.parallel) or len(self.calls) >= 32:
            return None
        raw = self.tok.decode(body).strip()
        if not raw:
            arguments = "{}"
        else:
            args = None
            try:
                args = unpack(raw)
            except (ValueError, RecursionError):
                try:
                    val, _ = json.JSONDecoder(parse_constant=_nonfinite).raw_decode(raw)
                    if isinstance(val, dict):
                        args = val
                except (ValueError, RecursionError):
                    args = None
            if isinstance(args, dict):
                arguments = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
            else:
                arguments = raw
        return dict(
            id=uid("call_"),
            type="function",
            function=dict(name=self.req.names.get(name, name), arguments=arguments),
        )

    def finish(self, stop):
        if stop != "limit" and self.mode in ("name", "args"):
            self.commit_call()
            self.mode = "after"
        if self.mode == "start":
            self.mode = "content"
        return super().finish(stop)
