"""A stand-in engine and a stand-in identity provider, and a gateway wired to both."""
import asyncio
import base64
import hashlib
import json
import re
import secrets
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.app import CONTROL, GATE, STORE, build
from gateway.config import Config

ENGINE_KEY = 'engine-secret-key'


class Engine:
    """Answers like the real service, with fixed token counts; `hold` keeps generations in flight."""
    def __init__(self):
        self.model = 'the-model'
        self.seen = []            # (path, authorization, body)
        self.hold = None          # asyncio.Event: generations wait for it
        self.running = 0
        self.peak = 0
        self.dropped = 0          # streams whose client went away
        self.fail = None
        self.think = 0.0          # seconds of silence before the first chunk of a stream (a long prompt being read)

    def app(self):
        app = web.Application()
        app.router.add_get('/health', self.health)
        app.router.add_get('/v1/models', self.models)
        app.router.add_post('/v1/chat/completions', self.chat)
        app.router.add_post('/v1/responses', self.responses)
        app.router.add_get('/v1/responses/{id}', self.stored)
        return app

    async def health(self, request):
        return web.json_response({'ready': True})

    def check(self, request):
        return request.headers.get('Authorization') == 'Bearer '+ENGINE_KEY

    async def models(self, request):
        if not self.check(request):
            return web.json_response({'error': {'message': 'bad key'}}, status=401)
        return web.json_response({'object': 'list', 'data': [dict(
            id=self.model, object='model', name='The Model', context_length=1000, max_completion_tokens=500, input_modalities=['text', 'image'],
            sampling_defaults={'thinking': {'temperature': 1.0, 'min_p': 0.005}},
            capabilities={'tools': True, 'streaming': True},
            reasoning={'parameter': 'reasoning_effort', 'efforts': ['off', 'high'], 'default': 'high', 'output_field': 'reasoning_content'})]})

    async def stored(self, request):
        return web.json_response({'id': request.match_info['id'], 'object': 'response'})

    async def responses(self, request):
        body = await request.json()
        self.seen.append((request.path, request.headers.get('Authorization'), body))
        usage = dict(input_tokens=7, output_tokens=5, output_tokens_details={'reasoning_tokens': 2}, total_tokens=12)
        obj = dict(id='resp_'+secrets.token_hex(4), object='response', status='completed', usage=usage, model=self.model)
        if not body.get('stream'):
            return web.json_response(obj)
        out = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await out.prepare(request)
        started = dict(obj, status='in_progress', usage=None)
        for kind, response in (('response.created', started), ('response.completed', obj)):
            await out.write(f'event: {kind}\ndata: {json.dumps(dict(type=kind, response=response))}\n\n'.encode())
        await out.write(b'data: [DONE]\n\n')
        return out

    async def chat(self, request):
        body = await request.json()
        self.seen.append((request.path, request.headers.get('Authorization'), body))
        if not self.check(request):
            return web.json_response({'error': {'message': 'bad key'}}, status=401)
        if self.fail:
            return web.json_response({'error': {'message': 'nope', 'code': 'context_length_exceeded'}}, status=self.fail)
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            usage = dict(prompt_tokens=11, completion_tokens=4, total_tokens=15, completion_tokens_details={'reasoning_tokens': 1})
            if not body.get('stream'):
                if self.hold:
                    await self.hold.wait()
                return web.json_response(dict(id='chatcmpl-1', object='chat.completion', usage=usage,
                                              choices=[dict(index=0, message=dict(role='assistant', content='ciao'), finish_reason='stop')]))
            out = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
            await out.prepare(request)
            await asyncio.sleep(self.think)
            chunk = lambda **kw: ('data: '+json.dumps(dict(id='chatcmpl-1', object='chat.completion.chunk', **kw), ensure_ascii=False)+'\n\n').encode()
            await out.write(chunk(choices=[dict(index=0, delta=dict(role='assistant', content='ci'), finish_reason=None)]))
            if self.hold:
                try:
                    while not self.hold.is_set():
                        await asyncio.sleep(0.02)
                        await out.write(b': keep-alive\n\n')
                except (ConnectionResetError, asyncio.CancelledError):
                    self.dropped += 1
                    raise
            await out.write(chunk(choices=[dict(index=0, delta=dict(content='àò'), finish_reason='stop')]))
            if (body.get('stream_options') or {}).get('include_usage'):
                await out.write(chunk(choices=[], usage=usage))
            await out.write(b'data: [DONE]\n\n')
            return out
        finally:
            self.running -= 1


class Provider:
    """An OpenID provider that logs in whoever `self.user` says, checking PKCE and the client secret."""
    def __init__(self):
        self.user = dict(sub='u-1', email='ada@example.org', name='Ada', groups=['soci'])
        self.codes = {}
        self.url = None

    def app(self):
        app = web.Application()
        app.router.add_get('/realms/x/.well-known/openid-configuration', self.meta)
        app.router.add_get('/realms/x/auth', self.authorize)
        app.router.add_post('/realms/x/token', self.token)
        app.router.add_get('/realms/x/userinfo', self.userinfo)
        return app

    async def meta(self, request):
        b = self.url
        return web.json_response(dict(issuer=b, authorization_endpoint=b+'/auth', token_endpoint=b+'/token', userinfo_endpoint=b+'/userinfo'))

    async def authorize(self, request):
        q = request.query
        assert q['response_type'] == 'code' and q['client_id'] == 'blackjack' and q['code_challenge_method'] == 'S256'
        code = secrets.token_hex(8)
        self.codes[code] = (q['code_challenge'], q['redirect_uri'], dict(self.user))
        raise web.HTTPFound(f'{q["redirect_uri"]}?state={q["state"]}&code={code}')

    async def token(self, request):
        f = await request.post()
        challenge, redirect, user = self.codes.pop(f['code'], (None, None, None))
        made = base64.urlsafe_b64encode(hashlib.sha256(f['code_verifier'].encode()).digest()).rstrip(b'=').decode()
        if challenge != made or f['client_secret'] != 'oidc-secret' or f['redirect_uri'] != redirect:
            return web.json_response({'error': 'invalid_grant'}, status=400)
        token = secrets.token_hex(8)
        self.codes['at:'+token] = user
        answer = web.json_response({'access_token': token, 'token_type': 'Bearer', 'padding': 'x'*2000})
        answer.enable_compression(web.ContentCoding.gzip)      # as a proxy in front of a real provider does
        return answer

    async def userinfo(self, request):
        user = self.codes.get('at:'+request.headers['Authorization'].removeprefix('Bearer '))
        answer = web.json_response(user) if user else web.json_response({}, status=401)
        answer.enable_compression(web.ContentCoding.gzip)
        return answer


class World:
    """Engine, provider and gateway on loopback ports; `await World.start(...)`, then `await w.close()`."""
    @classmethod
    async def start(cls, **settings):
        w = cls()
        w.engine, w.provider = Engine(), Provider()
        w.engine_server, w.provider_server = TestServer(w.engine.app()), TestServer(w.provider.app())
        await w.engine_server.start_server()
        await w.provider_server.start_server()
        w.provider.url = str(w.provider_server.make_url('/realms/x'))
        w.dir = tempfile.TemporaryDirectory()
        values = dict(host='127.0.0.1', port=0, public_url='http://gw.test', engine_url=str(w.engine_server.make_url('')).rstrip('/'),
                      engine_key=ENGINE_KEY, lanes=4, read_timeout=5.0, issuer=w.provider.url, client_id='blackjack', client_secret='oidc-secret',
                      scopes='openid profile email', admins=frozenset(), group_claim='groups', admin_groups=frozenset(), group_limits={}, max_parallel=1, daily_tokens=0,
                      queue_seconds=0.0, keepalive=15.0, max_keys=3, database=Path(w.dir.name)/'gw.sqlite3', session_hours=1.0,
                      idp_hint='', title='Blackjack', about='', login_label='Accedi', stop_command=(), start_command=(), status_command=(),
                      gpu_command=(), idle_minutes=30.0, control_interval=0.0)
        if settings.pop('engine_control', False):
            # A stand-in for the engine's unit and for the GPU: two files, read and written by shell commands.
            w.unit, w.gpu = Path(w.dir.name)/'unit', Path(w.dir.name)/'gpu'
            w.unit.write_text('active\n')
            w.gpu.write_text('')
            values.update(stop_command=('sh', '-c', f'echo inactive > {w.unit}'), start_command=('sh', '-c', f'echo active > {w.unit}'),
                          status_command=('cat', str(w.unit)), gpu_command=('cat', str(w.gpu)))
        values.update(settings)
        w.cfg = Config(**values)
        w.app = build(w.cfg)
        w.store, w.gate, w.control = w.app[STORE], w.app[GATE], w.app[CONTROL]
        w.server = TestServer(w.app, handler_cancellation=True)
        await w.server.start_server()
        w.clients = []
        return w

    def browser(self):
        c = TestClient(self.server, cookie_jar=aiohttp.CookieJar(unsafe=True))
        self.clients.append(c)
        return c

    async def login(self, browser, **user):
        """Walk the browser through the provider; returns the home page."""
        self.provider.user = dict(self.provider.user, **user)
        r = await browser.get('/auth/login', allow_redirects=False)
        assert r.status == 302, r.status
        async with aiohttp.ClientSession() as plain:
            async with plain.get(r.headers['Location'], allow_redirects=False) as p:
                back = urlsplit(p.headers['Location'])
        assert back.path == '/auth/callback' and back.netloc == 'gw.test'
        r = await browser.get(back.path+'?'+back.query, allow_redirects=False)
        assert r.status == 303, (r.status, await r.text())
        return await (await browser.get('/')).text()

    async def key(self, browser, page=None, name='test'):
        page = page or await (await browser.get('/')).text()
        r = await browser.post('/keys', data=dict(csrf=csrf(page), name=name))
        text = await r.text()
        return re.search(r'class="key">(bjk-[\w-]+)<', text).group(1)

    async def member(self, **user):
        """A logged-in browser and an API key for a new member."""
        b = self.browser()
        page = await self.login(b, **user)
        return b, await self.key(b, page)

    async def close(self):
        for c in self.clients:
            await c.close()
        for s in (self.server, self.engine_server, self.provider_server):
            await s.close()
        self.dir.cleanup()


def csrf(page):
    return re.search(r'name="csrf" value="([^"]+)"', page).group(1)


def auth(key):
    return {'Authorization': 'Bearer '+key}


CHAT = dict(model='the-model', messages=[{'role': 'user', 'content': 'hi'}])
