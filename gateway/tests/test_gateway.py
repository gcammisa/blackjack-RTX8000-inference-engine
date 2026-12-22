import asyncio
import dataclasses
import json
import re
import os
import tempfile
import unittest
from pathlib import Path

from gateway.config import ConfigError, load, member_limits
from gateway.gate import Gate
from gateway.store import Store, digest

from gateway.app import PROXY
from gateway.control import Control

from .fakes import CHAT, ENGINE_KEY, World, auth, csrf


class GateRules(unittest.IsolatedAsyncioTestCase):
    async def test_member_limit_and_lanes(self):
        g = Gate(2)
        self.assertTrue(await g.acquire('a', 1, 0))
        self.assertFalse(await g.acquire('a', 1, 0))          # a is at their limit
        self.assertTrue(await g.acquire('b', 0, 0))
        self.assertFalse(await g.acquire('c', 0, 0))          # the engine is full
        g.release('a')
        self.assertTrue(await g.acquire('c', 0, 0))
        g.release('b'), g.release('c')
        self.assertEqual((g.total, dict(g.active)), (0, {}))

    async def test_freed_lane_goes_to_who_runs_least(self):
        g = Gate(2)
        await g.acquire('heavy', 0, 0), await g.acquire('heavy', 0, 0)
        first = asyncio.create_task(g.acquire('heavy', 0, 5))
        await asyncio.sleep(0)
        second = asyncio.create_task(g.acquire('light', 0, 5))
        await asyncio.sleep(0)
        g.release('heavy')
        await asyncio.sleep(0)
        self.assertTrue(second.done() and not first.done())   # light waited less, but runs nothing
        g.release('heavy')
        self.assertTrue(await first)

    async def test_timeout_and_cancel_leave_nothing_behind(self):
        g = Gate(1)
        await g.acquire('a', 0, 0)
        self.assertFalse(await g.acquire('b', 0, 0.01))
        waiter = asyncio.create_task(g.acquire('b', 0, 5))
        await asyncio.sleep(0)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        self.assertEqual(g.waiting, [])
        g.release('a')
        self.assertEqual(g.total, 0)


class Flow(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.w = await World.start()
        self.addAsyncCleanup(self.w.close)

    async def test_login_key_and_request(self):
        w = self.w
        b = w.browser()
        self.assertIn('Accedi', await (await b.get('/')).text())
        page = await w.login(b)
        self.assertIn('Ada', page)
        key = await w.key(b, page, name='portatile')
        # The key is stored as a hash and never shown again.
        again = await (await b.get('/')).text()
        self.assertNotIn(key, again)
        self.assertIn('portatile', again)
        self.assertEqual(w.store.one('SELECT hash FROM keys')['hash'], digest(key))
        self.assertNotIn(key.encode(), Path(w.cfg.database).read_bytes())

        r = await b.post('/v1/chat/completions', json=CHAT, headers=auth(key))
        self.assertEqual(r.status, 200)
        self.assertEqual((await r.json())['choices'][0]['message']['content'], 'ciao')
        path, sent_auth, body = w.engine.seen[-1]
        self.assertEqual(sent_auth, 'Bearer '+ENGINE_KEY)      # the member's key never reaches the engine
        self.assertEqual(body, CHAT)
        row = w.store.one('SELECT * FROM usage')
        self.assertEqual((row['sub'], row['status'], row['prompt_tokens'], row['completion_tokens'], row['reasoning_tokens']), ('u-1', 200, 11, 4, 1))
        self.assertEqual(json.loads((await (await b.get('/v1/models', headers=auth(key))).text()))['data'][0]['id'], 'the-model')
        self.assertEqual((await (await b.get('/health')).json()), {'ready': True})

    async def test_bad_keys(self):
        w = self.w
        b, key = await w.member()
        for headers in ({}, auth('bjk-nope'), auth(ENGINE_KEY), {'Authorization': 'Basic '+key}):
            r = await b.post('/v1/chat/completions', json=CHAT, headers=headers)
            self.assertEqual((r.status, (await r.json())['error']['code']), (401, 'invalid_api_key'))
        page = await (await b.get('/')).text()
        key_id = w.store.one('SELECT id FROM keys')['id']
        self.assertEqual((await b.post(f'/keys/{key_id}/revoke', data={'csrf': 'wrong'})).status, 403)
        self.assertEqual((await b.post('/v1/chat/completions', json=CHAT, headers=auth(key))).status, 200)
        await b.post(f'/keys/{key_id}/revoke', data={'csrf': csrf(page)})
        self.assertEqual((await b.post('/v1/chat/completions', json=CHAT, headers=auth(key))).status, 401)
        self.assertEqual(len(w.engine.seen), 1)

    async def test_stream_usage_is_metered_and_hidden_unless_asked(self):
        w = self.w
        b, key = await w.member()
        r = await b.post('/v1/chat/completions', json=dict(CHAT, stream=True), headers=auth(key))
        text = await r.text()
        self.assertEqual(r.headers['Content-Type'], 'text/event-stream')
        self.assertNotIn('usage', text)
        self.assertIn('àò', text)
        self.assertTrue(text.endswith('data: [DONE]\n\n'))
        self.assertEqual(text.count('data: '), 3)
        self.assertEqual(w.engine.seen[-1][2]['stream_options'], {'include_usage': True})
        r = await b.post('/v1/chat/completions', json=dict(CHAT, stream=True, stream_options={'include_usage': True}), headers=auth(key))
        text = await r.text()
        self.assertIn('"usage"', text)
        self.assertEqual(text.count('data: '), 4)
        rows = w.store.all('SELECT completion_tokens,prompt_tokens,stream,first_s FROM usage')
        self.assertEqual([tuple(r)[:3] for r in rows], [(4, 11, 1), (4, 11, 1)])
        self.assertIsNotNone(rows[0]['first_s'])

    async def test_engine_errors_pass_through(self):
        w = self.w
        b, key = await w.member()
        w.engine.fail = 400
        r = await b.post('/v1/chat/completions', json=CHAT, headers=auth(key))
        self.assertEqual((r.status, (await r.json())['error']['code']), (400, 'context_length_exceeded'))
        self.assertEqual(w.store.one('SELECT status FROM usage')['status'], 400)
        r = await b.post('/v1/chat/completions', data=b'{', headers=dict(auth(key), **{'Content-Type': 'application/json'}))
        self.assertEqual(r.status, 400)
        r = await b.post('/v1/embeddings', json={}, headers=auth(key))
        self.assertEqual((r.status, r.content_type), (404, 'application/json'))
        self.assertEqual(w.gate.total, 0)

    async def test_parallel_limits_per_member(self):
        w = self.w
        b, ada = await w.member()
        _, bob = await w.member(sub='u-2', email='bob@example.org', name='Bob')
        w.store.set_limits('u-2', 0, None, False, False)              # Bob: no limit
        w.engine.hold = asyncio.Event()
        post = lambda key: asyncio.create_task(b.post('/v1/chat/completions', json=CHAT, headers=auth(key)))
        running = [post(ada), post(bob), post(bob), post(bob)]
        for _ in range(100):
            if w.engine.running == 4:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(w.engine.running, 4)
        r = await b.post('/v1/chat/completions', json=CHAT, headers=auth(ada))
        self.assertEqual(r.status, 429)
        self.assertIn('already have 1', (await r.json())['error']['message'])
        r = await b.post('/v1/chat/completions', json=CHAT, headers=auth(bob))
        self.assertEqual(r.status, 429)
        self.assertIn('slots are busy', (await r.json())['error']['message'])
        w.engine.hold.set()
        self.assertEqual([(await t).status for t in running], [200]*4)
        self.assertEqual((w.gate.total, w.engine.peak), (0, 4))

    async def test_waiting_request_runs_when_a_slot_frees(self):
        w = await World.start(queue_seconds=5.0)
        self.addAsyncCleanup(w.close)
        b, key = await w.member()
        w.engine.hold = asyncio.Event()
        first = asyncio.create_task(b.post('/v1/chat/completions', json=CHAT, headers=auth(key)))
        second = asyncio.create_task(b.post('/v1/chat/completions', json=CHAT, headers=auth(key)))
        await asyncio.sleep(0.2)
        self.assertEqual((w.engine.running, len(w.gate.waiting)), (1, 1))
        w.engine.hold.set()
        self.assertEqual(((await first).status, (await second).status), (200, 200))
        self.assertEqual(w.engine.peak, 1)
        self.assertGreater(max(r['queued_s'] for r in w.store.all('SELECT queued_s FROM usage')), 0.1)

    async def test_streaming_client_is_kept_alive_in_the_queue_and_while_the_prompt_is_read(self):
        w = await World.start(queue_seconds=5.0, keepalive=0.05)
        self.addAsyncCleanup(w.close)
        b, key = await w.member()
        w.engine.hold = asyncio.Event()
        first = asyncio.create_task(b.post('/v1/chat/completions', json=CHAT, headers=auth(key)))
        for _ in range(100):
            if w.engine.running:
                break
            await asyncio.sleep(0.01)
        # In the queue: the stream opens at once and carries comments, which a client's parser skips.
        r = await b.post('/v1/chat/completions', json=dict(CHAT, stream=True), headers=auth(key))
        self.assertEqual((r.status, r.headers['Content-Type'], len(w.gate.waiting)), (200, 'text/event-stream', 1))
        self.assertEqual(await r.content.readexactly(14), b': keep-alive\n\n')
        w.engine.hold.set()
        text = (await r.content.read()).decode()
        self.assertEqual((await first).status, 200)
        self.assertTrue(text.endswith('data: [DONE]\n\n'))
        events = [e for e in text.split('\n\n') if e and not e.startswith(':')]
        self.assertEqual(len(events), 3)                        # two chunks and [DONE]: comments apart, nothing changed
        # The engine is silent while it reads a long prompt: comments again, then the answer.
        w.engine.hold, w.engine.think = None, 0.3
        text = await (await b.post('/v1/chat/completions', json=dict(CHAT, stream=True), headers=auth(key))).text()
        self.assertGreaterEqual(text.count(': keep-alive'), 3)
        self.assertTrue(text.startswith(': keep-alive') and text.endswith('data: [DONE]\n\n'))
        self.assertEqual(w.gate.total, 0)

    async def test_refusals_after_the_stream_opened_are_events(self):
        w = await World.start(queue_seconds=0.3, keepalive=0.05)
        self.addAsyncCleanup(w.close)
        b, key = await w.member()
        w.engine.hold = asyncio.Event()
        first = asyncio.create_task(b.post('/v1/chat/completions', json=CHAT, headers=auth(key)))
        for _ in range(100):
            if w.engine.running:
                break
            await asyncio.sleep(0.01)
        # The queue time ends with the stream already open: the 429 arrives as the last event.
        r = await b.post('/v1/chat/completions', json=dict(CHAT, stream=True), headers=auth(key))
        last = [e for e in (await r.text()).split('\n\n') if e and not e.startswith(':')]
        self.assertEqual((r.status, len(last), json.loads(last[0][6:])['error']['code']), (200, 1, 'rate_limit_exceeded'))
        r = await b.post('/v1/responses', json=dict(model='the-model', input='hi', stream=True), headers=auth(key))
        self.assertIn('event: error\ndata: {"type": "error", "code": "rate_limit_exceeded"', await r.text())
        # Without streaming there is nothing to keep alive: the plain status, after the wait.
        self.assertEqual((await b.post('/v1/chat/completions', json=CHAT, headers=auth(key))).status, 429)
        # A client that leaves the queue frees its place.
        r = await b.post('/v1/chat/completions', json=dict(CHAT, stream=True), headers=auth(key))
        await r.content.readexactly(14)
        r.close()
        for _ in range(100):
            if not w.gate.waiting:
                break
            await asyncio.sleep(0.01)
        self.assertEqual((w.gate.waiting, w.gate.total), ([], 1))
        self.assertIsNone(w.store.activity_summary()['last_ts'])
        # The engine refuses a request that waited in the queue: its error is the last event too.
        waiting = asyncio.create_task(b.post('/v1/chat/completions', json=dict(CHAT, stream=True), headers=auth(key)))
        await asyncio.sleep(0.1)
        w.engine.fail = 400
        w.engine.hold.set()
        await first
        r = await waiting
        last = [e for e in (await r.text()).split('\n\n') if e and not e.startswith(':')]
        self.assertEqual((r.status, json.loads(last[-1][6:])['error']['code']), (200, 'context_length_exceeded'))
        self.assertEqual(w.gate.total, 0)
        self.assertEqual(sorted(r['status'] for r in w.store.all('SELECT status FROM usage')), [200, 400, 429, 429, 429, 499])

    async def test_daily_quota(self):
        w = self.w
        b, key = await w.member()
        w.store.set_limits('u-1', None, 6, False, False)
        statuses = [(await b.post('/v1/chat/completions', json=CHAT, headers=auth(key))).status for _ in range(3)]
        self.assertEqual(statuses, [200, 200, 429])            # 4 + 4 generated tokens reach the quota of 6
        r = await b.post('/v1/chat/completions', json=CHAT, headers=auth(key))
        self.assertEqual((await r.json())['error']['code'], 'quota_exceeded')
        self.assertEqual(len(w.engine.seen), 2)

    async def test_client_disconnect_cancels_and_frees_the_slot(self):
        w = self.w
        b, key = await w.member()
        w.engine.hold = asyncio.Event()
        r = await b.post('/v1/chat/completions', json=dict(CHAT, stream=True), headers=auth(key))
        await r.content.readany()
        self.assertEqual(w.gate.total, 1)
        r.close()
        for _ in range(200):
            if w.gate.total == 0 and w.engine.dropped:
                break
            await asyncio.sleep(0.01)
        self.assertEqual((w.gate.total, w.engine.dropped, w.engine.running), (0, 1, 0))
        self.assertEqual(w.store.one('SELECT status FROM usage')['status'], 499)
        self.assertEqual(w.store.activity_summary()['windows'][5]['requests'], 1)

    async def test_stored_responses_belong_to_their_creator(self):
        w = self.w
        b, ada = await w.member()
        _, bob = await w.member(sub='u-2', email='bob@example.org', name='Bob')
        r = await b.post('/v1/responses', json=dict(model='the-model', input='hi'), headers=auth(ada))
        rid = (await r.json())['id']
        self.assertEqual((await b.get('/v1/responses/'+rid, headers=auth(ada))).status, 200)
        self.assertEqual((await b.get('/v1/responses/'+rid, headers=auth(bob))).status, 404)
        r = await b.post('/v1/responses', json=dict(model='the-model', input='more', previous_response_id=rid), headers=auth(bob))
        self.assertEqual(r.status, 404)
        r = await b.post('/v1/responses', json=dict(model='the-model', input='more', previous_response_id=rid, stream=True), headers=auth(ada))
        self.assertIn('response.completed', await r.text())
        rows = w.store.all('SELECT prompt_tokens,completion_tokens,reasoning_tokens FROM usage WHERE status=200')
        self.assertEqual([tuple(r) for r in rows], [(7, 5, 2), (7, 5, 2)])
        self.assertEqual(w.store.one('SELECT count(*) n FROM responses')['n'], 2)


class Admin(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.w = await World.start(admins=frozenset({'root@example.org'}), admin_groups=frozenset({'direttivo', 'webmaster'}),
                                    group_limits={'webmaster': {'max_parallel': 0}, 'social': {'max_parallel': 3, 'daily_tokens': 9}})
        self.addAsyncCleanup(self.w.close)

    async def test_admin_sees_everyone_and_sets_limits(self):
        w = self.w
        ada, ada_key = await w.member()
        await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))
        self.assertEqual((await ada.get('/admin')).status, 403)
        self.assertEqual((await ada.post('/admin/members/u-1', data={'csrf': csrf(await (await ada.get('/')).text()), 'max_parallel': '0'})).status, 403)
        root = w.browser()
        await w.login(root, sub='u-9', email='Root@example.org', name='Root')
        page = await (await root.get('/admin')).text()
        self.assertIn('ada@example.org', page)
        self.assertIn('chat/completions', page)
        r = await root.post('/admin/members/u-1', data=dict(csrf=csrf(page), max_parallel='0', daily_tokens='5000'))
        self.assertEqual(r.status, 200)
        m = w.store.member('u-1')
        self.assertEqual((m['max_parallel'], m['daily_tokens'], m['disabled']), (0, 5000, 0))
        # Suspending a member closes their browser session and stops their keys.
        await root.post('/admin/members/u-1', data=dict(csrf=csrf(page), disabled='on'))
        self.assertEqual((await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))).status, 401)
        self.assertIn('Accedi', await (await ada.get('/')).text())
        self.assertEqual(w.store.member('u-1')['max_parallel'], None)

    async def test_dashboard_shows_what_runs_and_member_detail(self):
        w = self.w
        ada, ada_key = await w.member()
        await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))
        root = w.browser()
        await w.login(root, sub='u-9', email='root@example.org', name='Root')
        w.engine.hold = asyncio.Event()
        running = asyncio.create_task(ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key)))
        for _ in range(100):
            if w.engine.running:
                break
            await asyncio.sleep(0.01)
        page = await (await root.get('/admin?auto=1')).text()
        for text in ('pronto', '1 / 4', 'in corso', 'http-equiv="refresh"', 'Soci attivi oggi', 'Per giorno'):
            self.assertIn(text, page)
        w.engine.hold.set()
        await running
        page = await (await root.get('/admin')).text()
        self.assertIn('Nessuna generazione in corso', page)
        self.assertNotIn('http-equiv', page)
        self.assertEqual(w.app[PROXY].running, {})
        # One member: limits saved from their page come back to it; an administrator can revoke their key.
        self.assertEqual((await ada.get('/admin/members/u-1')).status, 403)
        self.assertEqual((await root.get('/admin/members/nobody')).status, 404)
        detail = await (await root.get('/admin/members/u-1')).text()
        self.assertIn('ada@example.org', detail)
        self.assertIn('chat/completions', detail)
        r = await root.post('/admin/members/u-1', data=dict(csrf=csrf(detail), max_parallel='3', daily_tokens='', back='/admin/members/u-1'))
        self.assertEqual((r.status, r.url.path, w.store.member('u-1')['max_parallel']), (200, '/admin/members/u-1', 3))
        r = await root.post('/admin/members/u-1', data=dict(csrf=csrf(detail), max_parallel='3', back='https://elsewhere.example'))
        self.assertEqual(r.url.path, '/admin')
        key_id = w.store.one("SELECT id FROM keys WHERE sub='u-1'")['id']
        self.assertEqual((await ada.post(f'/admin/keys/{key_id}/revoke', data={'csrf': csrf(await (await ada.get('/')).text())})).status, 403)
        await root.post(f'/admin/keys/{key_id}/revoke', data={'csrf': csrf(detail)})
        self.assertEqual((await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))).status, 401)

    async def test_admin_by_claim_and_member_isolation(self):
        w = self.w
        boss = w.browser()
        await w.login(boss, sub='u-3', email='c@example.org', name='Cleo', groups=['soci', 'direttivo'])
        self.assertEqual((await boss.get('/admin')).status, 200)
        ada, ada_key = await w.member(sub='u-1', email='ada@example.org', name='Ada', groups=['soci'])
        await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))
        bob, _ = await w.member(sub='u-2', email='bob@example.org', name='Bob')
        page = await (await bob.get('/')).text()
        self.assertNotIn('ada@example.org', page)
        ada_key_id = w.store.one("SELECT id FROM keys WHERE sub='u-1'")['id']
        await bob.post(f'/keys/{ada_key_id}/revoke', data={'csrf': csrf(page)})
        self.assertEqual((await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))).status, 200)

    async def test_group_defaults(self):
        w = self.w
        b = w.browser()
        page = await w.login(b, sub='u-5', email='web@example.org', name='Web', groups=['/associati', '/webmaster'])
        self.assertIn('senza limite', page)                     # webmaster: no limit, and administrator
        self.assertEqual((await b.get('/admin')).status, 200)
        key = await w.key(b, page)
        w.engine.hold = asyncio.Event()
        running = [asyncio.create_task(b.post('/v1/chat/completions', json=CHAT, headers=auth(key))) for _ in range(4)]
        for _ in range(100):
            if w.engine.running == 4:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(w.engine.running, 4)
        w.engine.hold.set()
        self.assertEqual([(await t).status for t in running], [200]*4)
        m = lambda **kw: dict(dict(member_groups='[]', max_parallel=None, daily_tokens=None), **kw)
        self.assertEqual(member_limits(w.cfg, m()), (1, 0))
        self.assertEqual(member_limits(w.cfg, m(member_groups='["social"]')), (3, 9))
        self.assertEqual(member_limits(w.cfg, m(member_groups='["social", "webmaster"]')), (0, 9))
        self.assertEqual(member_limits(w.cfg, m(member_groups='["webmaster"]', max_parallel=1)), (1, 0))
        # Leaving the group in the identity provider takes effect at the next login.
        page = await w.login(w.browser(), sub='u-5', email='web@example.org', name='Web', groups=['associati'])
        self.assertEqual(member_limits(w.cfg, w.store.member('u-5')), (1, 0))
        admin_page = await (await w.browser().get('/admin')).text()
        self.assertIn('Accedi', admin_page)

    async def test_key_cap_and_logout(self):
        w = self.w
        b, _ = await w.member()
        page = await (await b.get('/')).text()
        for _ in range(4):
            await b.post('/keys', data=dict(csrf=csrf(page), name='k'))
        self.assertEqual(len(w.store.keys('u-1')), 3)
        await b.post('/auth/logout', data={'csrf': csrf(page)})
        self.assertIn('Accedi', await (await b.get('/')).text())
        self.assertEqual((await b.get('/auth/callback?state=x&code=y')).status, 400)


class Switching(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        models = {'old': dict(id='the-model', label='Old'), 'new': dict(id='next-model', label='Next')}
        self.w = w = await World.start(engine_control=True, admin_groups=frozenset({'admin'}), queue_seconds=10,
                                       switch_command=('echo', '{model}'), models=models)
        self.addAsyncCleanup(w.close)
        self.b, self.key = await w.member()
        self.admin = w.browser()
        await w.login(self.admin, sub='boss', name='Boss', email='boss@example.org', groups=['admin'])

    async def form(self):
        page = await (await self.admin.get('/admin')).text()
        snapshot = re.search(r'name="snapshot" value="([^"]+)"', page).group(1)
        return page, dict(csrf=csrf(page), snapshot=snapshot, target='new', confirm='on')

    async def test_switch_and_impact(self):
        w, path = self.w, '/service/switch'
        page, old = await self.form()
        self.assertIn('Inattivo da', page)
        self.assertIn('min_p=0.005', await (await self.b.get('/guida')).text())
        self.assertEqual((await self.b.post(path, data=dict(old, csrf=csrf(await (await self.b.get('/')).text())))).status, 403)
        for field, value, status in [('csrf', '', 403), ('target', '../bad', 400), ('confirm', '', 400), ('target', 'old', 409)]:
            self.assertEqual((await self.admin.post(path, data={**old, field: value})).status, status)
        w.engine.hold = asyncio.Event()
        async def send():
            return await self.b.post('/v1/chat/completions', json=CHAT, headers=auth(self.key))
        jobs = [asyncio.create_task(send()) for _ in range(2)]
        async with asyncio.timeout(3):
            while not w.gate.waiting or not w.engine.running:
                await asyncio.sleep(.01)
        self.assertEqual((await self.admin.post(path, data=old)).status, 409)
        page, form = await self.form()
        self.assertIn('1 in corso (Ada) e 1 in coda (Ada)', page)
        r = await self.admin.post(path, data=form)
        self.assertIn('Cambio modello in corso', await r.text())
        self.assertEqual([r.status for r in await asyncio.gather(*jobs)], [503, 503])
        w.engine.hold.set()
        self.assertEqual((w.gate.total, w.gate.waiting), (0, []))
        self.assertEqual((await send()).status, 503)
        self.assertEqual((await self.admin.post(path, data=form)).status, 409)
        await w.control.tick()
        self.assertEqual(w.control.state(), 'switching')   # outgoing service still healthy
        w.engine.model = 'next-model'
        await w.control.tick()
        self.assertEqual(w.control.state(), 'ready')
        self.assertIn('next-model', await (await self.b.get('/guida')).text())
        self.assertEqual([r['action'] for r in w.store.events(2)], ['switch-ok:new', 'switch:new'])

    async def test_failure_and_rollback(self):
        w = self.w
        _, data = await self.form()
        w.control.cfg = dataclasses.replace(w.cfg, switch_command=('false',))
        self.assertEqual((await self.admin.post('/service/switch', data=data)).status, 409)
        self.assertEqual(w.control.state(), 'ready')
        w.control.cfg = w.cfg
        await self.admin.post('/service/switch', data=data)
        w.unit.write_text('inactive')
        await w.control.tick()
        w.unit.write_text('active')
        await w.control.tick()
        self.assertIn('non riuscito', await (await self.admin.get('/admin')).text())
        self.assertEqual(w.store.events(1)[0]['action'], 'switch-failed:new')

    async def test_open_stream_gets_final_error(self):
        w = self.w
        w.engine.hold = asyncio.Event()
        r = await self.b.post('/v1/chat/completions', json=dict(CHAT, stream=True), headers=auth(self.key))
        self.assertIn(b'chat.completion.chunk', await r.content.readline())
        _, form = await self.form()
        await self.admin.post('/service/switch', data=form)
        async with asyncio.timeout(3):
            self.assertIn(b'model_switch', await r.read())
        w.engine.hold.set()
        self.assertEqual(w.gate.total, 0)

    async def test_activity_and_models(self):
        w = self.w
        for stream in (False, True):
            w.engine.model = 'next-model' if stream else 'the-model'
            r = await self.b.post('/v1/responses', headers=auth(self.key), json=dict(model='the-model', input='hi', stream=stream))
            await r.read()
        w.store.record(sub='u-1', key_id=None, endpoint='/v1/responses', status=429, stream=False)
        summary = w.store.activity_summary()
        self.assertEqual(summary['last_model'], 'next-model')
        self.assertEqual(summary['windows'][5]['requests'], 2)
        later = w.store.activity_summary(summary['last_ts'] + 600)
        self.assertEqual([x['requests'] for x in later['windows'].values()], [0, 2, 2])
        rows = {r['model']: r['completion'] for r in w.store.by_model(0, 'u-1')}
        self.assertEqual(rows, {'the-model': 5, 'next-model': 5, 'sconosciuto': 0})
        page = await (await self.admin.get('/admin')).text()
        self.assertIn('Attività recente', page)
        for page in [page, await (await self.b.get('/')).text(), await (await self.admin.get('/admin/members/u-1')).text()]:
            self.assertIn('Uso per modello', page)
            self.assertIn('next-model', page)


class Pause(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.w = await World.start(engine_control=True, admin_groups=frozenset({'direttivo'}), idle_minutes=30.0)
        self.addAsyncCleanup(self.w.close)

    async def test_who_may_pause_and_what_clients_see(self):
        w = self.w
        ada, ada_key = await w.member()
        page = await (await ada.get('/')).text()
        self.assertIn('Attivo.', page)
        self.assertNotIn('/service/pause', page)
        self.assertEqual((await ada.post('/service/pause', data=dict(csrf=csrf(page), confirm='on'))).status, 403)
        boss = w.browser()
        admin_page = await w.login(boss, sub='u-3', email='c@example.org', name='Cleo', groups=['direttivo'])
        self.assertIn('/service/pause', admin_page)
        self.assertEqual((await boss.post('/service/pause', data=dict(csrf=csrf(admin_page)))).status, 400)        # no confirmation
        self.assertEqual((await boss.post('/service/pause', data=dict(csrf='wrong', confirm='on'))).status, 403)
        self.assertFalse(w.control.paused)
        r = await boss.post('/service/pause', data=dict(csrf=csrf(admin_page), confirm='on'))
        self.assertEqual((r.status, w.control.paused, w.unit.read_text().strip()), (200, True, 'inactive'))
        # Clients: a clear 503, nothing reaches the engine, nothing is counted against the member.
        seen = len(w.engine.seen)
        r = await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))
        answer = await r.json()
        self.assertEqual((r.status, answer['error']['code'], r.headers['Retry-After']), (503, 'engine_paused', '300'))
        self.assertIn('paused by Cleo <c@example.org>', answer['error']['message'])
        self.assertEqual((await ada.get('/v1/models', headers=auth(ada_key))).status, 503)
        self.assertEqual(await (await ada.get('/health')).json(), {'ready': False, 'paused': True})
        self.assertEqual((len(w.engine.seen), w.gate.total), (seen, 0))
        self.assertEqual((await ada.post('/v1/chat/completions', json=CHAT, headers=auth('bjk-nope'))).status, 401)
        # Everyone sees it; a member without the permission cannot bring it back, with it they can.
        page = await (await ada.get('/')).text()
        self.assertIn('Spento da Cleo', page)
        self.assertIn('href="mailto:c@example.org"', page)
        self.assertNotIn('/service/resume', page)
        anonymous = await (await w.browser().get('/')).text()
        self.assertIn('Spento da Cleo alle', anonymous)        # the name for everyone, the address for members only
        self.assertNotIn('c@example.org', anonymous)
        self.assertNotIn('/service/resume', anonymous)
        self.assertEqual((await ada.post('/service/resume', data=dict(csrf=csrf(page)))).status, 403)
        detail = await (await boss.get('/admin/members/u-1')).text()
        await boss.post('/admin/members/u-1', data=dict(csrf=csrf(detail), can_pause='on', back='/admin/members/u-1'))
        self.assertEqual(w.store.member('u-1')['can_pause'], 1)
        page = await (await ada.get('/')).text()
        self.assertIn('/service/resume', page)
        r = await ada.post('/service/resume', data=dict(csrf=csrf(page)))
        self.assertEqual((r.status, w.control.paused, w.unit.read_text().strip()), (200, False, 'active'))
        self.assertEqual((await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))).status, 200)
        page = await (await ada.get('/')).text()
        self.assertIn('/service/pause', page)
        self.assertEqual([e['action'] for e in w.store.events(9)], ['resume', 'pause'])
        self.assertIn('riacceso', await (await boss.get('/admin')).text())

    async def test_maintenance_serves_only_who_is_testing(self):
        w = self.w
        ada, ada_key = await w.member()
        boss, boss_key = await w.member(sub='u-3', email='c@example.org', name='Cleo', groups=['direttivo'])
        page = await (await ada.get('/')).text()
        self.assertNotIn('maintenance-on', page)
        self.assertEqual((await ada.post('/service/maintenance-on', data=dict(csrf=csrf(page)))).status, 403)
        admin_page = await (await boss.get('/admin')).text()
        self.assertEqual((await boss.post('/service/maintenance-on', data=dict(csrf=csrf(admin_page), back='/admin'))).status, 200)
        seen = len(w.engine.seen)
        r = await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))
        self.assertEqual((r.status, (await r.json())['error']['code'], len(w.engine.seen)), (503, 'maintenance', seen))
        self.assertEqual((await ada.get('/v1/models', headers=auth(ada_key))).status, 503)
        self.assertEqual(await (await ada.get('/health')).json(), {'ready': False, 'maintenance': True})
        self.assertEqual((await boss.post('/v1/chat/completions', json=CHAT, headers=auth(boss_key))).status, 200)
        self.assertIn('In manutenzione dalle', await (await w.browser().get('/')).text())
        self.assertFalse(w.control.paused)                       # the engine keeps running
        admin_page = await (await boss.get('/admin')).text()
        await boss.post('/service/maintenance-off', data=dict(csrf=csrf(admin_page)))
        self.assertEqual((await ada.post('/v1/chat/completions', json=CHAT, headers=auth(ada_key))).status, 200)
        self.assertEqual([e['action'] for e in w.store.events(9)], ['maintenance-off', 'maintenance-on'])

    async def test_resume_while_still_stopping_reads_as_starting(self):
        w = self.w
        boss = w.browser()
        page = await w.login(boss, sub='u-3', email='c@example.org', name='Cleo', groups=['direttivo'])
        # A slow engine: the stop command only marks it as stopping, the start command does nothing yet.
        w.control.cfg = dataclasses.replace(w.cfg, stop_command=('sh', '-c', f'echo deactivating > {w.unit}'), start_command=('true',))
        page = await (await boss.post('/service/pause', data=dict(csrf=csrf(page), confirm='on'))).text()
        self.assertIn('Il motore si sta fermando', page)
        self.assertIn('http-equiv="refresh" content="5"', page)
        self.assertIn('alcuni minuti', page)
        page = await (await boss.post('/service/resume', data=dict(csrf=csrf(page)))).text()
        self.assertEqual(w.control.state(), 'starting')
        for text in ('In avvio', 'si aggiorna da sola', 'http-equiv="refresh" content="5"'):
            self.assertIn(text, page)
        self.assertNotIn('Non risponde', page)
        self.assertNotIn('/service/', page)                     # nothing to click while it starts
        # The unit stops, the pending start is asked again, the engine comes up: ready, and the pages stop reloading.
        w.unit.write_text('inactive\n')
        w.control.cfg = dataclasses.replace(w.cfg)
        w.control.looked = 0.0
        await w.control.tick()
        await w.control.tick()
        page = await (await boss.get('/')).text()
        self.assertEqual((w.control.state(), w.unit.read_text().strip(), w.control.start_until), ('ready', 'active', 0.0))
        self.assertIn('Attivo.', page)
        self.assertNotIn('http-equiv', page)

    async def test_restarts_by_itself_when_the_gpu_stays_unused(self):
        w = self.w
        c, clock = w.control, [1000.0]
        c.now = lambda: clock[0]
        await c.pause(dict(sub='u-1', name='Ada', email='ada@example.org'))
        self.assertEqual(c.state(), 'paused')
        w.gpu.write_text('4242\n')                 # another job takes the card
        clock[0] += 20*60
        await c.tick()
        self.assertEqual((c.gpu, c.paused), ('busy', True))
        clock[0] += 60*60                          # still busy an hour later: no restart
        await c.tick()
        self.assertTrue(c.paused)
        w.gpu.write_text('')                       # the job ends
        clock[0] += 60
        await c.tick()
        self.assertEqual((c.gpu, c.paused, c.restart_at), ('free', True, clock[0]-60+30*60))
        clock[0] += 29*60-30
        await c.tick()
        self.assertTrue(c.paused)                  # 29.5 minutes unused: not yet
        w.gpu.write_text('77\n')                   # used again: the count starts over
        await c.tick()
        w.gpu.write_text('')
        clock[0] += 60
        await c.tick()
        clock[0] += 28*60
        await c.tick()
        self.assertTrue(c.paused)                  # 29 minutes after the last use
        clock[0] += 61
        await c.tick()
        self.assertEqual((c.paused, w.unit.read_text().strip(), c.state()), (False, 'active', 'ready'))
        self.assertEqual([e['action'] for e in w.store.events(9)], ['auto-resume', 'pause'])

    async def test_pause_holds_and_survives_a_restart_of_the_gateway(self):
        w = self.w
        await w.control.pause(dict(sub='u-1', name='Ada', email='ada@example.org'))
        w.unit.write_text('active\n')              # someone starts the engine by hand
        await w.control.tick()
        self.assertEqual(w.unit.read_text().strip(), 'inactive')
        again = Control(w.cfg, w.store, w.app[PROXY].engine_ready)
        self.assertEqual((again.paused, again.pause_state['name'], again.pause_state['email']), (True, 'Ada', 'ada@example.org'))
        # An unreadable GPU state never counts as unused.
        again.now = lambda: 10**10
        again.cfg = dataclasses.replace(w.cfg, gpu_command=('false',))
        await again.tick()
        self.assertEqual((again.gpu, again.paused), ('unknown', True))
        # Without the commands the feature is off: no buttons, requests pass.
        off = await World.start()
        self.addAsyncCleanup(off.close)
        b, key = await off.member(groups=['direttivo'])
        self.assertNotIn('/service/', await (await b.get('/')).text())
        self.assertNotIn('Quando il servizio viene spento', await (await b.get('/guida')).text())
        self.assertEqual((await b.post('/v1/chat/completions', json=CHAT, headers=auth(key))).status, 200)


class Pages(unittest.IsolatedAsyncioTestCase):
    async def test_home_and_guide_describe_the_service(self):
        w = await World.start(engine_control=True, idp_hint='org_idp', login_label='Accedi con Example', about='Prima riga.\n\nSeconda <riga>.')
        self.addAsyncCleanup(w.close)
        b = w.browser()
        home = await (await b.get('/')).text()
        for text in ('Accedi con Example', 'Prima riga.', 'Seconda &lt;riga&gt;.', '<code>the-model</code>', '1.000 token', 'http://gw.test/v1',
                     'direct=1', 'Attivo.', 'href="/guida"'):
            self.assertIn(text, home)
        self.assertLess(len(re.sub(r'<style>.*?</style>|<[^>]+>', '', home, flags=re.S)), 500)       # the home page stays short
        guide = await (await b.get('/guida')).text()
        for text in ('reasoning_content', 'Quando il servizio viene spento', '30 minuti', 'A testa: 1 generazioni insieme'):
            self.assertIn(text, guide)
        # The login goes straight to the organisation's identity provider; the other door stays open.
        r = await b.get('/auth/login', allow_redirects=False)
        self.assertIn('kc_idp_hint=org_idp', r.headers['Location'])
        r = await b.get('/auth/login?direct=1', allow_redirects=False)
        self.assertNotIn('kc_idp_hint', r.headers['Location'])
        page = await w.login(b)
        self.assertIn('href="/guida"', page)
        guide = await (await b.get('/guida')).text()
        for text in ('Per te: 1 generazioni insieme', 'opencode', 'api_key=&#x27;LA-TUA-CHIAVE&#x27;', 'Le mie chiavi', '&quot;baseURL&quot;: &quot;http://gw.test/v1&quot;'):
            self.assertIn(text, guide)
        # The description outlives an engine that is down: the last model card seen is kept.
        await w.engine_server.close()
        w.app[PROXY].card = (0.0, None)
        self.assertIn('<code>the-model</code>', await (await b.get('/guida')).text())


class Files(unittest.TestCase):
    def test_usage_migration(self):
        import sqlite3
        from gateway.store import SCHEMA
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'before.db'
            db = sqlite3.connect(path)
            db.executescript(SCHEMA.replace(",\n    model TEXT NOT NULL DEFAULT ''", ""))
            db.execute("INSERT INTO usage(ts,sub,endpoint,status,stream,total_s) VALUES(1,'ada','chat',200,0,1)")
            db.commit()
            db.close()
            for _ in range(2):
                store = Store(path)
                self.assertEqual(store.by_model(0)[0]['model'], 'sconosciuto')
                self.assertEqual(store.recent(1)[0]['model'], '')
                store.close()

    def test_config_and_secret_permissions(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d).resolve()
            (d/'engine.key').write_text('k\n')
            (d/'oidc.secret').write_text('s\n')
            (d/'c.toml').write_text('[server]\npublic_url="http://gw.test/"\n[engine]\nurl="http://127.0.0.1:8094"\nkey_file="engine.key"\n'
                                    '[oidc]\nissuer="https://id.example.org/realms/x/"\nclient_id="blackjack"\nclient_secret_file="oidc.secret"\n'
                                    '[access]\nadmins=["A@example.org"]\nadmin_groups=["direttivo"]\n[groups.webmaster]\nmax_parallel=0\n')
            os.chmod(d/'engine.key', 0o644)
            os.chmod(d/'oidc.secret', 0o600)
            with self.assertRaises(ConfigError):
                load(d/'c.toml')
            os.chmod(d/'engine.key', 0o600)
            c = load(d/'c.toml')
            self.assertEqual((c.engine_key, c.public_url, c.issuer, c.max_parallel, c.admins, c.database),
                             ('k', 'http://gw.test', 'https://id.example.org/realms/x', 2, frozenset({'a@example.org'}), d/'gateway.sqlite3'))
            self.assertEqual((c.admin_groups, c.group_limits, c.group_claim), (frozenset({'direttivo'}), {'webmaster': {'max_parallel': 0}}, 'groups'))
            with (d/'c.toml').open('a') as f:
                f.write('[control]\nstart_command=["true"]\nstop_command=["true"]\nstatus_command=["true"]\n'
                        'switch_command=["echo","{model}"]\n[models.a]\nid="first"\nlabel="A"\n'
                        '[models.b]\nid="second"\nlabel="B"\n')
            self.assertEqual(load(d/'c.toml').models['b']['id'], 'second')
            (d/'c.toml').write_text((d/'c.toml').read_text()+'typo=1\n')
            with self.assertRaises(ConfigError):
                load(d/'c.toml')

    def test_store_keeps_hashes_only(self):
        with tempfile.TemporaryDirectory() as d:
            s = Store(Path(d)/'s.sqlite3')
            s.login('u', 'a@b.c', 'A')
            key, session = s.create_key('u', 'k'), s.open_session('u', False, 1)
            self.assertEqual(s.key_owner(key)[1]['sub'], 'u')
            self.assertIsNone(s.key_owner(key+'x'))
            self.assertEqual(s.session(session)['sub'], 'u')
            s.close()
            raw = b''.join(p.read_bytes() for p in Path(d).iterdir())
            self.assertNotIn(key.encode(), raw)
            self.assertNotIn(session.encode(), raw)


if __name__ == '__main__':
    unittest.main()
