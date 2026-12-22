"""Pausing the engine to lend the GPU to something else, and bringing it back.
A member who may do so stops the engine; while it is paused the gateway watches the GPU, and when nothing has
used it for `idle_minutes` it starts the engine again. The engine is stopped, started and observed with the
commands of the configuration, so this process needs no privilege of its own. The pause survives a restart of
the gateway."""
import asyncio
import json
import time


async def run(argv, timeout=20):
    """(exit status or None if it could not run, standard output)."""
    process = None
    try:
        process = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                                                       stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(process.communicate(), timeout)
        return process.returncode, out.decode(errors='replace').strip()
    except (OSError, TimeoutError):
        if process and process.returncode is None:
            process.kill()
        return None, ''


class Control:
    def __init__(self, cfg, store, ready, proxy=None):
        self.cfg, self.store, self.ready_check, self.proxy = cfg, store, ready, proxy
        self.enabled = bool(cfg.stop_command and cfg.start_command and cfg.status_command)
        self.can_switch = bool(self.enabled and cfg.switch_command and cfg.models and len(cfg.models) >= 2)
        self.pause_state = json.loads(store.state('pause') or 'null') if self.enabled else None   # {sub, name, email, at, last_busy}
        self.switching = json.loads(store.state('switching') or 'null') if self.can_switch else None
        self.switch_error = ''
        self.unit, self.ready, self.gpu = 'unknown', False, 'unknown'
        self.start_until = self.switching['at'] + 990 if self.switching else 0.0
        self.looked = 0.0
        self.now = time.time
        self.lock = asyncio.Lock()

    @property
    def paused(self):
        return self.pause_state is not None

    def _save(self):
        self.store.set_state('pause', json.dumps(self.pause_state))

    @property
    def restart_at(self):
        """When the engine comes back by itself if the GPU stays unused."""
        p = self.pause_state
        return max(p['at'], p['last_busy'])+self.cfg.idle_minutes*60 if p else None

    def state(self):
        """ready | starting | switching | paused | down."""
        if self.switching:
            return 'switching'
        if self.paused:
            return 'paused'
        if self.ready:
            return 'ready'
        return 'starting' if self.unit == 'running' or self.now() < self.start_until else 'down'

    @property
    def settling(self):
        """Something is changing by itself: pages showing the state should look again soon."""
        return self.enabled and (self.state() in ('starting', 'switching') or self.paused and self.unit != 'stopped')

    async def tick(self):
        """Look at the engine and at the GPU, and do what the current state asks for."""
        async with self.lock:
            await self._observe()
            self.looked = time.monotonic()
            p, now = self.pause_state, self.now()
            if p:
                if self.unit == 'running':
                    await run(self.cfg.stop_command)          # the pause holds, whoever started the engine
                    await self._observe()
                if self.unit != 'stopped':
                    self.gpu = 'unknown'
                    return
                if self.cfg.gpu_command:
                    status, out = await run(self.cfg.gpu_command)
                    self.gpu = 'unknown' if status != 0 else 'busy' if out else 'free'
                else:
                    self.gpu = 'free'
                if self.gpu != 'free':                       # in use, or not knowable: the count starts again
                    p['last_busy'] = now
                    self._save()
                elif now >= self.restart_at:
                    await self._resume(None)
            elif self.switching:
                sw = self.switching
                if not self.ready:
                    sw['offline'] = True
                current = (await self.proxy.model_card(live=True)).get('id') if self.ready else None
                if current == sw['id']:
                    self._finish_switch(True)
                elif (current and sw.get('offline')) or now >= self.start_until:
                    self._finish_switch(False)
            elif self.ready:
                self.start_until = 0.0
            elif self.enabled and self.unit == 'stopped' and now < self.start_until:
                await run(self.cfg.start_command)             # a start that was asked for and did not take yet

    async def refresh(self, age=3.0):
        """For a page: look again unless the last look is recent."""
        if time.monotonic()-self.looked > age:
            await self.tick()

    async def _observe(self):
        if self.enabled:
            word = (await run(self.cfg.status_command))[1].split('\n')[0].strip()
            self.unit = ('running' if word in ('active', 'activating', 'reloading') else 'stopping' if word == 'deactivating'
                         else 'stopped' if word else 'unknown')
        self.ready = (not self.enabled or self.unit == 'running') and await self.ready_check()
        if not self.enabled:
            self.unit = 'running' if self.ready else 'unknown'

    async def pause(self, member):
        async with self.lock:
            if not self.enabled or self.paused or self.switching:
                return
            now = self.now()
            self.pause_state = dict(sub=member['sub'], name=member['name'], email=member['email'], at=now, last_busy=now)
            self._save()
            self.store.event(member['sub'], 'pause')
            await run(self.cfg.stop_command)
            self.ready, self.gpu, self.unit = False, 'unknown', 'stopping'

    async def resume(self, member):
        async with self.lock:
            if self.enabled and self.paused:
                await self._resume(member)

    async def start(self, member):
        """Ask for a start of an engine that is down without being paused."""
        async with self.lock:
            if self.enabled and not self.paused and not self.switching:
                self.store.event(member['sub'], 'start')
                self.start_until = self.now()+180
                await run(self.cfg.start_command)

    def _finish_switch(self, ok):
        sw = self.switching
        self.switch_error = '' if ok else f'Passaggio a {sw["label"]} non riuscito. Verifica il modello attivo.'
        self.store.event(sw['sub'], ('switch-ok:' if ok else 'switch-failed:') + sw['target'])
        self.store.set_state('switching', 'null')
        self.switching = None
        self.start_until = 0.0
        self.proxy.invalidate_card()

    async def switch(self, member, target, snapshot):
        """Check the live source and the work the administrator actually confirmed under the same lock."""
        async with self.lock:
            if not self.can_switch or target not in self.cfg.models or self.state() != 'ready':
                return False
            current = (await self.proxy.model_card(live=True)).get('id')
            info = self.cfg.models[target]
            if (current not in {v['id'] for v in self.cfg.models.values()} or current == info['id']
                    or snapshot != self.proxy.switch_snapshot(current)
                    or self.proxy.maintenance() or self.proxy.gate.total != len(self.proxy.running)):
                return False
            now = self.now()
            self.switching = dict(target=target, id=info['id'], label=info['label'], sub=member['sub'], name=member['name'], at=now)
            self.store.set_state('switching', json.dumps(self.switching))
            # Both stopping and starting can take up to 240s, including a second round for rollback.
            self.start_until = now + 990
            self.switch_error = ''
            self.store.event(member['sub'], f'switch:{target}')
            self.proxy.invalidate_card()
            argv = [arg.replace('{model}', target) for arg in self.cfg.switch_command]
            code, _ = await run(argv)
            if code != 0:
                self._finish_switch(False)
                return False
            self.proxy.interrupt()
            self.ready, self.gpu, self.unit = False, 'unknown', 'stopping'
            return True

    async def _resume(self, member):
        self.pause_state = None
        self._save()
        self.store.event(member['sub'] if member else None, 'resume' if member else 'auto-resume')
        self.start_until = self.now()+180
        await run(self.cfg.start_command)
        await self._observe()

    async def loop(self):
        while True:
            try:
                await self.tick()
            except Exception as e:                            # the watcher must outlive a bad tick
                print(f'control: {type(e).__name__}: {e}', flush=True)
            await asyncio.sleep(min(3.0, self.cfg.control_interval) if self.settling else self.cfg.control_interval)
