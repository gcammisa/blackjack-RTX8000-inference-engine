#!/usr/bin/env python3
"""OpenAI-compatible HTTP service (Chat Completions, Responses, Completions) on the bjn-sm75 engine (Qwen4)
or the bjn-nc engine (NemoChonk, --model nemochonk)."""

import argparse
import asyncio
import codecs
import hmac
import json
import os
import secrets
import stat
import time
from aiohttp import web
from chat_tokens import ROOT
from api_protocol import MODEL, APIError, check, fields, normalize, uid, unpack
from api_stops import stops, StopText
from api_speeds import SpeedLog, LOG_NAME
import api_protocol
from api_responses import ResponseEmitter, ResponseStore, base, translate

KEY = ROOT / ".build/api/endpoint.key"


def credential(*, shared=False):
    """The bearer clients must present. Default: .build/api/endpoint.key, created with a random value on first use.
    shared: .build/api/shared.key, a key the administrator chose and wrote there (short ones are allowed)."""
    path = KEY.with_name("shared.key") if shared else KEY
    KEY.parent.mkdir(mode=0o700, exist_ok=True)
    st = KEY.parent.stat()
    if KEY.parent.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise RuntimeError("Private key directory required")
    if not shared:
        try:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "w") as f:
                f.write(secrets.token_urlsafe(32) + "\n")
        except FileExistsError:
            pass
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        st = os.fstat(f.fileno())
        minimum = 4 if shared else 32
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_mode & 0o077
            or st.st_uid != os.getuid()
            or st.st_nlink != 1
            or not 0 < st.st_size <= 128
        ):
            raise RuntimeError("Invalid private key file")
        raw = f.read(129).removesuffix(b"\n")
        if not minimum <= len(raw) <= 127 or any(b < 33 or b > 126 for b in raw):
            raise RuntimeError("Invalid bearer token")
        return raw.decode("ascii")


def left(http):
    """For generate(): has the client of this request closed its connection?"""
    return lambda: http.transport is None or http.transport.is_closing()


class Service:
    def __init__(self, engine, key):
        self.engine = engine
        self.key = key
        self.store = ResponseStore()
        self.created = int(time.time())

    @web.middleware
    async def guard(self, req, handler):
        try:
            if req.path != "/health" and not hmac.compare_digest(
                req.headers.get("Authorization", "").encode(), ("Bearer " + self.key).encode()
            ):
                raise APIError("Invalid API key", 401, "invalid_api_key")
            return await handler(req)
        except APIError as e:
            return web.json_response(
                e.payload(), status=e.status, headers={"WWW-Authenticate": "Bearer"} if e.status == 401 else {}
            )
        except ConnectionResetError:
            # A client closed its stream. generate() already let the engine finish or cancelled the request.
            return web.Response(status=499)
        except web.HTTPException as e:
            return web.json_response(APIError(e.reason, e.status, "http_error").payload(), status=e.status)

    async def models(self, req):
        m = dict(api_protocol.model_card(getattr(self.engine, "cap", None)), created=self.created)
        if "id" in req.match_info:
            if req.match_info["id"] != api_protocol.MODEL:
                raise APIError("Model not found", 404, "model_not_found")
            return web.json_response(m)
        return web.json_response(dict(object="list", data=[m]))

    async def health(self, req):
        return web.json_response({"ready": self.engine.ready}, status=200 if self.engine.ready else 503)

    async def stored(self, req):
        id_ = req.match_info["id"]
        obj, _ = self.store.get(id_)
        if req.method == "DELETE":
            self.store.remove(id_)
            return web.json_response(dict(id=id_, object="response.deleted", deleted=True))
        return web.json_response(obj)

    async def create(self, http):
        if http.content_type != "application/json":
            raise APIError("Expected application/json", 415, "invalid_content_type")
        try:
            d = unpack(await http.read())
            json.dumps(d, ensure_ascii=False, allow_nan=False).encode("utf8")
        except (ValueError, UnicodeError, RecursionError) as e:
            raise APIError("Invalid JSON") from e
        responses = http.path == "/v1/responses"
        legacy = http.path == "/v1/completions"
        e = self.engine
        if not legacy:
            r, msgs = translate(d, self.store) if responses else (normalize(d), None)
        if not e.ready:
            raise APIError("Engine unavailable", 503, "engine_unavailable")
        # The engine runs several conversations at once, up to its number of lanes.
        slots = getattr(e, "slots", 1)
        # A slot whose client just left is freed within a moment: wait for it before refusing.
        for _ in range(30):
            if getattr(e, "running", 0) < slots:
                break
            await asyncio.sleep(0.1)
        else:
            raise APIError("All generation slots are busy", 429, "engine_busy")
        e.running = getattr(e, "running", 0) + 1
        try:
            if legacy:
                return await self.completion(http, d)
            return await self.turn(http, d, r, msgs, responses)
        finally:
            e.running -= 1

    async def completion(self, http, d):
        fields(
            d,
            "model prompt max_tokens stream stream_options temperature top_p n best_of echo logprobs stop frequency_penalty presence_penalty user",
        )
        e = self.engine
        if d.get("model") != api_protocol.MODEL:
            raise APIError("Model not found", 404, "model_not_found")
        for k, w in [
            ("temperature", 0),
            ("top_p", 1),
            ("n", 1),
            ("best_of", 1),
            ("frequency_penalty", 0),
            ("presence_penalty", 0),
        ]:
            check(type(d.get(k, w)) in (float, int) and d.get(k, w) == w, "Unsupported " + k, k)
        check(d.get("logprobs") is None and d.get("echo", False) is False, "echo and logprobs are unsupported")
        p = d.get("prompt")
        lim = d.get("max_tokens", 16)
        check(type(lim) is int and 1 <= lim <= api_protocol.MAX_OUTPUT[0], "Invalid max_tokens")
        stream = d.get("stream", False)
        check(type(stream) is bool, "Invalid stream")
        o = d.get("stream_options", {})
        fields(o, "include_usage")
        iu = o.get("include_usage", False)
        check(type(iu) is bool and (not o or stream), "Invalid stream_options")
        out = StopText(stops(d.get("stop")))
        if isinstance(p, str):
            ids = e.tok.encode(p, disallowed_special=())
        else:
            check(
                isinstance(p, list) and all(type(i) is int and 0 <= i < api_protocol.VOCAB[0] for i in p),
                "Expected one text or token-ID prompt",
            )
            ids = p
        check(bool(ids), "Empty prompt")
        if len(ids) + lim > e.cap:
            raise APIError("Prompt and output exceed configured context", 400, "context_length_exceeded")
        wire = None
        id_ = uid("cmpl-")
        start = int(time.time())
        utf = codecs.getincrementaldecoder("utf8")("replace")
        if stream:
            wire = web.StreamResponse(
                headers={
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                }
            )
            await wire.prepare(http)

        def packet(text, reason=None, usage=None, only_usage=False):
            obj = dict(
                id=id_,
                object="text_completion",
                created=start,
                model=api_protocol.MODEL,
                choices=[] if only_usage else [dict(text=text, index=0, logprobs=None, finish_reason=reason)],
            )
            if not stream or iu:
                obj["usage"] = usage
            return obj

        async def send(obj):
            await wire.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode())

        async def token(t):
            part = out.feed(utf.decode(e.tok.decode_single_token_bytes(t)))
            if stream and part:
                await send(packet(part))

        try:
            stop, n, nin = await e.generate(
                ids, lim, token, response_id=id_, endpoint="/v1/completions", stream=stream, gone=left(http)
            )
            s = out.feed(utf.decode(b"", final=True), True)
            reason = "stop" if out.hit or stop == "eog" else "length"
            usage = dict(prompt_tokens=nin, completion_tokens=n, total_tokens=nin + n)
            if not stream:
                return web.json_response(packet(out.text, reason, usage))
            if s:
                await send(packet(s))
            await send(packet("", reason))
            if iu:
                await send(packet("", usage=usage, only_usage=True))
        except APIError as ex:
            if not stream:
                raise
            await send(ex.payload())
        await wire.write(b"data: [DONE]\n\n")
        await wire.write_eof()
        return wire

    async def turn(self, http, d, r, msgs, responses):
        e = self.engine
        ids = e.encode(r)
        parser = api_protocol.output(e.tok, r)
        visible = StopText(r.stops)
        cid = uid("chatcmpl-")
        now = int(time.time())
        wire = None
        reason_count = 0
        if r.stream:
            wire = web.StreamResponse(
                headers={
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                }
            )
            await wire.prepare(http)

        async def send(obj):
            if wire is not None:
                event = ("event: " + obj["type"] + "\n") if responses and "type" in obj else ""
                raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                await wire.write((event + "data: " + raw + "\n\n").encode())

        def chunk(choices, usage=None):
            result = dict(
                id=cid, object="chat.completion.chunk", created=now, model=api_protocol.MODEL, choices=choices
            )
            if r.include_usage:
                result["usage"] = usage
            return result

        async def delta(delta, finish=None):
            await send(chunk([dict(index=0, delta=delta, finish_reason=finish)]))

        ro = base(d, r) if responses else None
        em = ResponseEmitter(ro, send) if responses else None

        async def content(s):
            if responses:
                await em.delta(s)
            else:
                await delta({"content": s})

        async def on_token(t):
            nonlocal reason_count
            if visible.hit:
                return
            if parser.mode == "think" and t != parser.think_end:
                reason_count += 1
            was_thinking = parser.mode == "think"
            s = visible.feed(parser.add(t))
            if parser.think_delta:
                if responses:
                    await em.think(parser.think_delta)
                else:
                    await delta({"reasoning_content": parser.think_delta, "reasoning": parser.think_delta})
            if responses and was_thinking and parser.mode != "think":
                em.reasoning_count = reason_count
                await em.end_think()
            if s and r.output_validator is None:
                await content(s)

        try:
            if responses:
                await em.begin()
            else:
                await delta({"role": "assistant", "content": ""})
            stop, n, nin = await e.generate(
                ids,
                r.limit,
                on_token,
                response_id=ro["id"] if responses else cid,
                endpoint="/v1/responses" if responses else "/v1/chat/completions",
                stream=r.stream,
                gone=left(http),
                **({"sampling": r.sampling} if r.sampling else {})
            )
            if visible.hit:
                # The engine runs on to DONE; expose only the stopped prefix.
                parser.content = visible.text
                finish, calls, extra = parser.finish("eog")
            else:
                finish, calls, extra = parser.finish(stop)
                extra = visible.feed(extra, True)
                parser.content = visible.text
            if r.output_validator is not None:
                if parser.content:
                    await content(parser.content)
            elif extra:
                await content(extra)
            msg = dict(role="assistant", content=parser.content or (None if calls else ""))
            if parser.thought:
                msg.update(reasoning_content=parser.thought, reasoning=parser.thought)
            if calls:
                msg["tool_calls"] = calls
            usage = dict(
                prompt_tokens=nin,
                completion_tokens=n,
                total_tokens=nin + n,
                completion_tokens_details={"reasoning_tokens": reason_count},
            )
            if responses:
                em.reasoning_count = reason_count
                await em.complete(finish, calls, nin, n)
                if d.get("store", True):
                    self.store.put(ro, [*msgs, msg])
                    obj = ro
                else:
                    obj = ro
            else:
                for j, c in enumerate(calls):
                    await delta({"tool_calls": [dict(index=j, **c)]})
                await delta({}, finish)
                obj = dict(
                    id=cid,
                    object="chat.completion",
                    created=now,
                    model=api_protocol.MODEL,
                    choices=[dict(index=0, message=msg, finish_reason=finish)],
                    usage=usage,
                )
                if r.include_usage:
                    await send(chunk([], usage))
            if wire is None:
                return web.json_response(obj)
        except APIError as ex:
            if wire is None:
                raise
            if responses:
                ro.update(status="failed", error=dict(code=ex.code, message=str(ex)))
                await em.event("response.failed", response=ro)
            else:
                await send(ex.payload())
        await wire.write(b"data: [DONE]\n\n")
        await wire.write_eof()
        return wire

    def app(self):
        app = web.Application(middlewares=[self.guard], client_max_size=32 * 1024 * 1024)
        app.router.add_get("/health", self.health)
        app.router.add_get("/models", self.models)
        app.router.add_get("/v1/models", self.models)
        app.router.add_get("/v1/models/{id}", self.models)
        app.router.add_post("/v1/completions", self.create)
        app.router.add_post("/v1/chat/completions", self.create)
        app.router.add_post("/v1/responses", self.create)
        app.router.add_get("/v1/responses/{id}", self.stored)
        app.router.add_delete("/v1/responses/{id}", self.stored)

        async def life(app):
            await self.engine.start()
            try:
                yield
            finally:
                await self.engine.close()

        app.cleanup_ctx.append(life)
        return app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8094)
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on (default loopback; reaching it from outside is the network's job)",
    )
    p.add_argument("--pool", type=int, default=1605632, help="context IDs shared by all conversations")
    p.add_argument("--ctx", type=int, default=520000, help="largest single request, prompt plus completion")
    p.add_argument("--lanes", type=int, choices=range(1, 17), help="generations at once (default 4)")
    p.add_argument(
        "--encoder-device",
        choices=("gpu", "cpu"),
        help="where the image encoder runs (default gpu; cpu frees about 1 GiB of VRAM)",
    )
    p.add_argument(
        "--shared-key",
        action="store_true",
        help="use the key the administrator wrote in .build/api/shared.key instead of the generated endpoint.key",
    )
    p.add_argument(
        "--model",
        choices=sorted(api_protocol.PROFILES),
        default="qwen",
        help="model profile: qwen (bjn-sm75) or nemochonk (bjn-nc)",
    )
    p.add_argument(
        "--loop-penalty",
        type=float,
        help="presence penalty while a reasoning repeats itself (0 disables, at most 2; default of the profile)",
    )
    p.add_argument(
        "--engine-env",
        action="append",
        default=[],
        metavar="BJN_SM75_NAME=VALUE",  # BJN_NC_ for nemochonk
        help="setting passed to the engine process",
    )
    p.add_argument("--shared-gpu", action="store_true", help="start although another process holds part of the GPU")
    p.add_argument("--engine-binary", help="explicit engine binary instead of the release (qualification runs)")
    p.add_argument(
        "--engine-packs",
        nargs=3,
        metavar=("MATRICES", "EXPERTS", "INDEX"),
        help="explicit packs instead of the release (qualification runs)",
    )
    a = p.parse_args()
    nc = a.model == "nemochonk"
    max_pool = 4194304 if nc else 2097152
    if not 1 <= a.port < 65536 or not 1024 <= a.ctx <= 1048576:
        p.error("invalid port/context")
    if not 16384 <= a.pool <= max_pool or a.pool % 64 or a.ctx > a.pool:
        p.error("invalid pool")
    if a.loop_penalty is not None and not 0 <= a.loop_penalty <= 2:
        p.error("invalid loop penalty")
    if nc and (a.engine_packs or a.encoder_device):
        p.error("nemochonk uses GGUF weights and an integrated GPU image encoder")
    key = credential(shared=a.shared_key)
    from bjn_engine import NativeEngine

    api_protocol.use(a.model, a.loop_penalty)
    prefix = "BJN_NC_" if nc else "BJN_SM75_"
    env = {}
    for item in a.engine_env:
        k, sep, v = item.partition("=")
        if not sep or not k.startswith(prefix) or k in (prefix + "SESSION_DIR", prefix + "IMAGE_DIR", prefix + "PROJECTOR"):
            p.error("invalid --engine-env")
        env[k] = v
    engine = NativeEngine(
        a.ctx,
        SpeedLog(KEY.parent / LOG_NAME),
        pool=a.pool,
        label="bjn-nc" if nc else "bjn-sm75",
        binary=a.engine_binary,
        lanes=a.lanes,
        encoder_device=a.encoder_device,
        engine_env=env,
        packs=a.engine_packs,
        shared_gpu=a.shared_gpu,
    )
    web.run_app(
        Service(engine, key).app(),
        host=a.host,
        port=a.port,
        access_log=None,
        handler_cancellation=False,
        shutdown_timeout=200,
    )


if __name__ == "__main__":
    main()
