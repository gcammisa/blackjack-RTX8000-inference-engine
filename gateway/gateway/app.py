"""Assemble the gateway: one process, one port, API under /v1 and pages for browsers under /."""
import asyncio

import aiohttp
from aiohttp import web

from .control import Control
from .gate import Gate
from .oidc import OIDC
from .proxy import Proxy, error
from .store import Store
from .web import Web


STORE, GATE, PROXY = web.AppKey('store', Store), web.AppKey('gate', Gate), web.AppKey('proxy', Proxy)
CONTROL = web.AppKey('control', Control)


@web.middleware
async def api_errors(request, handler):
    """Under /v1 every error is an OpenAI-style JSON object."""
    try:
        return await handler(request)
    except web.HTTPException as e:
        if not request.path.startswith('/v1/') and request.path != '/models':
            raise
        if e.status == 413:
            return error(413, 'Request body too large', 'request_too_large')
        return error(e.status, e.reason, 'not_found' if e.status == 404 else 'invalid_request')


def build(cfg, store=None):
    app = web.Application(client_max_size=32*2**20, middlewares=[api_errors])
    store = store or Store(cfg.database)
    gate = Gate(cfg.lanes)
    proxy = Proxy(cfg, store, gate)
    control = proxy.control = Control(cfg, store, proxy.engine_ready, proxy)
    watcher = []

    http_holder = {}   # the outgoing HTTP sessions live as long as the app

    async def start(app):
        # To the engine: bytes pass through as they are. To the identity provider: an ordinary client, which
        # decompresses what a proxy in front of the provider may compress.
        proxy.http = http_holder['engine'] = aiohttp.ClientSession(auto_decompress=False)
        oidc.http = http_holder['oidc'] = aiohttp.ClientSession()
        if cfg.control_interval:
            watcher.append(asyncio.create_task(control.loop()))

    async def stop(app):
        for task in watcher:
            task.cancel()
        for session in http_holder.values():
            await session.close()
        store.close()

    oidc = OIDC(cfg, None)
    proxy.routes(app)
    Web(cfg, store, oidc, gate, proxy, control).routes(app)
    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    app[STORE], app[GATE], app[PROXY], app[CONTROL] = store, gate, proxy, control
    return app
