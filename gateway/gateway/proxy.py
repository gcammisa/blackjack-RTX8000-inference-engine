"""The API side: a member's key in, the engine's key out. Requests and responses pass through unchanged, except
that a streamed generation is always asked to report its token usage (and that report is removed again when the
client did not ask for it). Each request leaves one usage row: metadata only, never content."""
import asyncio
import contextlib
import hashlib
import json
import time

import aiohttp
from aiohttp import web

from .config import member_limits

GENERATE = ('/v1/chat/completions', '/v1/responses', '/v1/completions')
RESPONSE_EVENTS = (b'event: response.created', b'event: response.completed', b'event: response.incomplete', b'event: response.failed')


def error(status, message, code, kind='invalid_request_error', headers=None):
    return web.json_response({'error': {'message': message, 'type': kind, 'param': None, 'code': code}}, status=status, headers=headers)


class ClientGone(Exception):
    pass


class ModelSwitch(Exception):
    pass


class Wire:
    """The answer to a streaming client. It is opened early when the client would otherwise wait in silence, in
    the queue or while the engine reads a long prompt: from then on comment lines keep the connection alive, and
    an error can only be the last event of the stream instead of an HTTP status."""
    def __init__(self, request, path):
        self.request, self.path, self.out = request, path, None

    async def write(self, data):
        try:
            if self.out is None:
                out = web.StreamResponse(headers={'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
                await out.prepare(self.request)
                self.out = out
            await self.out.write(data)
        except ConnectionResetError as e:
            raise ClientGone from e

    async def alive(self):
        await self.write(b': keep-alive\n\n')      # a comment: every server-sent-events parser skips it

    async def fail(self, message, code, kind):
        if self.path == '/v1/responses':
            event = b'event: error\ndata: '+json.dumps(dict(type='error', code=code, message=message, param=None)).encode()
        else:
            event = b'data: '+json.dumps({'error': {'message': message, 'type': kind, 'param': None, 'code': code}}).encode()
        await self.write(event+b'\n\n')
        await self.out.write_eof()


def count(meter, usage):
    """Token counts of a Chat/Completions `usage` object or of a Responses one."""
    if not isinstance(usage, dict):
        return
    def number(*names, source=usage):
        value = next((source[n] for n in names if n in source), 0)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0
    meter['prompt'] = number('prompt_tokens', 'input_tokens')
    meter['completion'] = number('completion_tokens', 'output_tokens')
    details = usage.get('completion_tokens_details') or usage.get('output_tokens_details')
    meter['reasoning'] = number('reasoning_tokens', source=details) if isinstance(details, dict) else 0


class Proxy:
    def __init__(self, cfg, store, gate):
        self.cfg, self.store, self.gate = cfg, store, gate
        self.http = None      # set at startup
        self.engine = {'Authorization': 'Bearer '+cfg.engine_key}
        self.running = {}     # generations in flight: serial -> (sub, endpoint, since)
        self.forwards = {}
        self.serial = 0
        self.control = None   # set by the app: the engine pause
        self.card = (0.0, None)

    def routes(self, app):
        add = app.router
        add.add_get('/health', self.health)
        for path in ('/models', '/v1/models', '/v1/models/{id}'):
            add.add_get(path, self.read)
        for path in GENERATE:
            add.add_post(path, self.generate)
        add.add_route('GET', '/v1/responses/{id}', self.stored)
        add.add_route('DELETE', '/v1/responses/{id}', self.stored)

    def caller(self, request):
        scheme, _, token = request.headers.get('Authorization', '').partition(' ')
        found = self.store.key_owner(token.strip()) if scheme.lower() == 'bearer' else None
        return found if found and not found[1]['disabled'] else None

    async def relay(self, method, path, **kw):
        """A short request to the engine, answered whole."""
        try:
            async with self.http.request(method, self.cfg.engine_url+path, headers=self.engine, timeout=aiohttp.ClientTimeout(total=30), **kw) as up:
                return web.Response(body=await up.read(), status=up.status, headers={'Content-Type': up.headers.get('Content-Type', 'application/json')})
        except (aiohttp.ClientError, TimeoutError):
            return error(502, 'Engine unavailable', 'engine_unavailable', 'server_error')

    async def engine_ready(self):
        try:
            async with self.http.get(self.cfg.engine_url+'/health', timeout=aiohttp.ClientTimeout(total=5)) as up:
                return up.status == 200 and (await up.json(content_type=None)).get('ready') is True
        except (aiohttp.ClientError, TimeoutError, ValueError, AttributeError):
            return False

    def paused(self):
        """The answer to an API request while the engine is paused, or None."""
        p = self.control.pause_state
        if not p:
            return None
        who = p['name']+(f' <{p["email"]}>' if p.get('email') else '')
        return error(503, f'The service was paused by {who} at {time.strftime("%H:%M", time.localtime(p["at"]))} to free the GPU for other work. '
                     f'It restarts by itself once the GPU has been unused for {self.cfg.idle_minutes:g} minutes; ask them if you need it sooner.',
                     'engine_paused', 'server_error', headers={'Retry-After': '300'})

    def maintenance(self):
        """Who is testing the service, or None: {sub, name, at}. Read from the database at every request, so the
        command line can switch it without a restart."""
        try:
            return json.loads(self.store.state('maintenance') or 'null')
        except ValueError:
            return None

    def closed(self, member):
        """The answer to an API request the service does not take now (paused, or in maintenance for everyone but
        who is testing), or None."""
        if self.control.switching:
            return self.switch_refusal()
        m = self.maintenance()
        if m and m['sub'] != member['sub']:
            return error(503, f'The service is in maintenance since {time.strftime("%H:%M", time.localtime(m["at"]))} ({m["name"]} is testing '
                         'an update). It will be back shortly.', 'maintenance', 'server_error', headers={'Retry-After': '600'})
        return self.paused()

    def invalidate_card(self):
        self.card = (0.0, None)

    def switch_snapshot(self, model):
        work = [model, self.serial, self.running, [(w[0], w[3]) for w in self.gate.waiting],
                self.store.one('SELECT max(id) last FROM usage')['last']]
        return hashlib.sha256(json.dumps(work).encode()).hexdigest()

    def interrupt(self):
        for _, _, future, _ in self.gate.waiting:
            if not future.done():
                future.set_exception(ModelSwitch())
        for task in self.forwards.values():
            task.cancel()

    def switch_refusal(self):
        return error(503, 'Model change in progress. Check /v1/models before retrying.', 'model_switch',
                     'server_error', headers={'Retry-After': '60'})

    async def model_card(self, live=False):
        """The engine's entry of /v1/models (what it runs and its limits); the last one seen when the engine is down."""
        at, card = self.card
        if not live and self.control.switching:
            return {}
        if not live and time.monotonic()-at < 60 and card:
            return card
        try:
            async with self.http.get(self.cfg.engine_url+'/v1/models', headers=self.engine, timeout=aiohttp.ClientTimeout(total=5)) as up:
                card = (await up.json(content_type=None))['data'][0] if up.status == 200 else None
        except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, IndexError, TypeError):
            card = None
        if isinstance(card, dict):
            self.card = (time.monotonic(), card)
            self.store.set_state('model_card', json.dumps(card))
            return card
        if live:
            return {}
        try:
            return json.loads(self.store.state('model_card') or '{}')
        except ValueError:
            return {}

    async def health(self, request):
        if self.control.switching:
            return web.json_response({'ready': False, 'switching': True}, status=503)
        if self.control.paused:
            return web.json_response({'ready': False, 'paused': True}, status=503)
        if self.maintenance():
            return web.json_response({'ready': False, 'maintenance': True}, status=503)
        ready = await self.engine_ready()
        return web.json_response({'ready': ready}, status=200 if ready else 503)

    async def read(self, request):
        who = self.caller(request)
        if not who:
            return error(401, 'Invalid API key', 'invalid_api_key', 'authentication_error')
        return self.closed(who[1]) or await self.relay('GET', request.path)

    async def stored(self, request):
        who = self.caller(request)
        if not who:
            return error(401, 'Invalid API key', 'invalid_api_key', 'authentication_error')
        if self.store.response_owner(request.match_info['id']) != who[1]['sub']:
            return error(404, 'Response not found', 'response_not_found')
        return self.closed(who[1]) or await self.relay(request.method, request.path)

    async def generate(self, request):
        who = self.caller(request)
        if not who:
            return error(401, 'Invalid API key', 'invalid_api_key', 'authentication_error')
        key_id, member = who
        sub, path, cfg = member['sub'], request.path, self.cfg
        refusal = self.closed(member)
        if refusal:
            return refusal
        if request.content_type != 'application/json':
            return error(415, 'Expected application/json', 'invalid_content_type')
        raw = await request.read()
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeError, RecursionError):
            body = None
        if not isinstance(body, dict):
            return error(400, 'Invalid JSON', 'invalid_json')
        stream = body.get('stream') is True
        if self.control.switching:
            return self.switch_refusal()
        req_model = body.get('model')
        if not isinstance(req_model, str) or len(req_model) > 160 or not req_model.isprintable():
            req_model = ''
        if self.cfg.models and req_model not in {m['id'] for m in self.cfg.models.values()}:
            req_model = ''
        if not req_model and not body.get('model'):
            req_model = str((self.card[1] or await self.model_card()).get('id') or '')
            if self.control.switching:
                return self.switch_refusal()
        row = dict(sub=sub, key_id=key_id, endpoint=path, stream=stream, model=req_model)
        previous = body.get('previous_response_id')
        if path == '/v1/responses' and previous is not None and (not isinstance(previous, str) or self.store.response_owner(previous) != sub):
            return error(404, 'Previous response not found', 'response_not_found')
        wants_usage = True
        if stream and path != '/v1/responses':
            options = body.get('stream_options')
            wants_usage = isinstance(options, dict) and options.get('include_usage') is True
            if not wants_usage and (options is None or isinstance(options, dict)):
                body['stream_options'] = dict(options or {}, include_usage=True)
                raw = json.dumps(body).encode()

        parallel, quota = member_limits(cfg, member)
        if quota and self.store.generated_today(sub) >= quota:
            self.store.record(**row, status=429)
            return error(429, f'Daily quota of {quota} generated tokens reached; it resets at midnight', 'quota_exceeded', 'rate_limit_error')
        wire = Wire(request, path) if stream else None
        asked = time.monotonic()

        def ended_in_queue(status):
            # No engine time: keep both durations identical, including on disconnect.
            elapsed = time.monotonic()-asked
            self.store.record(**row, status=status, queued=elapsed, total=elapsed)

        try:
            granted = await self.turn(sub, parallel, wire)
            if granted and self.control.switching:
                self.gate.release(sub)
                raise ModelSwitch
        except ModelSwitch:
            ended_in_queue(503)
            return await self.switched(wire)
        except ClientGone:
            ended_in_queue(499)
            return wire.out
        except asyncio.CancelledError:
            ended_in_queue(499)
            raise
        if not granted:
            ended_in_queue(429)
            mine = parallel and self.gate.active[sub] >= parallel
            message = f'You already have {parallel} generation(s) in progress' if mine else 'All generation slots are busy'
            if wire is None or wire.out is None:
                return error(429, message, 'rate_limit_exceeded', 'rate_limit_error', headers={'Retry-After': '10'})
            with contextlib.suppress(ClientGone):
                await wire.fail(message, 'rate_limit_exceeded', 'rate_limit_error')
            return wire.out
        began = time.monotonic()
        meter = dict(status=0, prompt=0, completion=0, reasoning=0, first=None, model=req_model)
        self.serial += 1
        serial = self.serial
        self.running[serial] = (sub, path, time.time())
        try:
            task = self.forwards[serial] = asyncio.create_task(self.forward(path, raw, stream, wants_usage, meter, sub, began, wire))
            return await task
        except asyncio.CancelledError:
            if self.control.switching and not asyncio.current_task().cancelling():
                meter['status'] = 503
                return await self.switched(wire)
            meter['status'] = 499       # the client went away; closing the engine connection cancels the generation
            raise
        finally:
            del self.running[serial]
            self.forwards.pop(serial, None)
            self.gate.release(sub)
            self.store.record(**dict(row, model=meter['model'] or row['model']), status=meter['status'], prompt=meter['prompt'],
                              completion=meter['completion'], reasoning=meter['reasoning'], queued=began-asked, first=meter['first'],
                              total=time.monotonic()-began)

    async def switched(self, wire):
        if wire is None or wire.out is None:
            return self.switch_refusal()
        with contextlib.suppress(ClientGone, ConnectionResetError):
            await wire.fail('Model changed. Check /v1/models before retrying.', 'model_switch', 'server_error')
        return wire.out

    async def turn(self, sub, limit, wire):
        """Wait for a slot (True) or for the end of the queue time (False). A streaming client is kept alive meanwhile."""
        turn = asyncio.ensure_future(self.gate.acquire(sub, limit, self.cfg.queue_seconds))
        try:
            while wire is not None and self.cfg.keepalive:
                done, _ = await asyncio.wait({turn}, timeout=self.cfg.keepalive)
                if done:
                    break
                await wire.alive()
            return await turn
        except BaseException:
            if turn.done() and not turn.cancelled() and turn.exception() is None and turn.result():
                self.gate.release(sub)      # the slot came in the instant the client left
            else:
                turn.cancel()
            raise

    async def forward(self, path, raw, stream, wants_usage, meter, sub, began, wire):
        opened = lambda: wire is not None and wire.out is not None
        limits = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=self.cfg.read_timeout)
        try:
            async with self.http.post(self.cfg.engine_url+path, data=raw, timeout=limits,
                                      headers=dict(self.engine, **{'Content-Type': 'application/json'})) as up:
                meter['status'] = up.status
                if not (stream and up.status == 200 and up.content_type == 'text/event-stream'):
                    data = await up.read()
                    meter['first'] = time.monotonic()-began
                    if up.status == 200:
                        self.note(path, data, meter, sub)
                    if not opened():
                        return web.Response(body=data, status=up.status, headers={'Content-Type': up.headers.get('Content-Type', 'application/json')})
                    # The stream to the client is already open (it waited in the queue): the engine's refusal is its last event.
                    try:
                        refusal = json.loads(data).get('error')
                    except (ValueError, AttributeError):
                        refusal = None
                    refusal = refusal if isinstance(refusal, dict) else {}
                    await wire.fail(str(refusal.get('message') or 'The engine refused the request'), refusal.get('code') or 'engine_error',
                                    refusal.get('type') or 'invalid_request_error')
                    return wire.out
                pending = b''
                read = asyncio.ensure_future(up.content.readany())
                try:
                    while True:
                        # While the engine is silent (it is reading the prompt) the client gets a comment now and then.
                        done, _ = await asyncio.wait({read}, timeout=self.cfg.keepalive or None)
                        if not done:
                            await wire.alive()
                            continue
                        chunk = read.result()
                        if not chunk:
                            break
                        read = asyncio.ensure_future(up.content.readany())
                        if meter['first'] is None:
                            meter['first'] = time.monotonic()-began
                        *events, pending = (pending+chunk).split(b'\n\n')
                        kept = [e for e in (self.event(e, path, wants_usage, meter, sub) for e in events) if e is not None]
                        if kept:
                            await wire.write(b'\n\n'.join(kept)+b'\n\n')
                finally:
                    read.cancel()
                await wire.write(pending)
                await wire.out.write_eof()
                return wire.out
        except ClientGone:
            meter['status'] = 499
            return wire.out
        except (aiohttp.ClientError, TimeoutError):
            meter['status'] = 502
            if not opened():
                return error(502, 'Engine unavailable', 'engine_unavailable', 'server_error')
            return wire.out     # the stream already started: it ends here, without a [DONE]

    def note(self, path, data, meter, sub):
        """Usage and, for the Responses API, ownership, from a complete JSON answer."""
        try:
            obj = json.loads(data)
        except ValueError:
            return
        if isinstance(obj, dict):
            if isinstance(obj.get('model'), str) and obj['model']:
                meter['model'] = obj['model']
            count(meter, obj.get('usage'))
            if path == '/v1/responses' and isinstance(obj.get('id'), str):
                self.store.own_response(obj['id'], sub)

    def event(self, event, path, wants_usage, meter, sub):
        """One server-sent event on its way to the client: read the usage it carries; None drops it."""
        line = next((l for l in event.split(b'\n') if l.startswith(b'data: ')), None)
        if line is None or line == b'data: [DONE]':
            return event
        if path == '/v1/responses':
            if event.startswith(RESPONSE_EVENTS):
                try:
                    response = json.loads(line[6:]).get('response')
                except (ValueError, AttributeError):
                    return event
                if isinstance(response, dict):
                    if isinstance(response.get('model'), str) and response['model']:
                        meter['model'] = response['model']
                    count(meter, response.get('usage'))
                    if isinstance(response.get('id'), str):
                        self.store.own_response(response['id'], sub)
            return event
        if b'"usage"' not in line:
            if not meter.get('reported') and b'"model"' in line:
                try:
                    m = json.loads(line[6:]).get('model')
                    if isinstance(m, str) and m:
                        meter['model'] = m
                        meter['reported'] = True
                except (ValueError, AttributeError):
                    pass
            return event
        try:
            obj = json.loads(line[6:])
        except ValueError:
            return event
        if not isinstance(obj, dict):
            return event
        if isinstance(obj.get('model'), str) and obj['model']:
            meter['model'] = obj['model']
        count(meter, obj.get('usage'))
        if wants_usage:
            return event
        obj.pop('usage', None)
        if not obj.get('choices'):
            return None         # the usage-only chunk, which this client did not ask for
        return b'data: '+json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode()
