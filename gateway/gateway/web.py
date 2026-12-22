"""The browser side: login with the association's account, personal keys, own usage; for administrators, every
member's usage and limits. Server-rendered pages, no scripts."""
import html
import json
import time
from urllib.parse import quote

from aiohttp import web

from .config import limits, member_limits
from .oidc import LoginError, groups_of, is_admin
from .store import day_start

COOKIE = 'bjgw'
STYLE = """
:root{color-scheme:light dark;--line:#8884;--soft:#8882;--accent:#2f6f4f}
body{font:15px/1.5 system-ui,sans-serif;max-width:1040px;margin:0 auto;padding:1rem 1.2rem 3rem}
header{display:flex;gap:1rem;align-items:baseline;flex-wrap:wrap;border-bottom:1px solid var(--line);padding-bottom:.6rem;margin-bottom:1.2rem}
header h1{font-size:1.15rem;margin:0 auto 0 0} header form{display:inline}
h2{font-size:1.05rem;margin:2rem 0 .5rem} table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:.3rem .6rem;border-bottom:1px solid var(--soft);vertical-align:middle}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums} th{font-weight:600;font-size:.85rem}
code,pre{font:13px ui-monospace,monospace;background:var(--soft);border-radius:4px} code{padding:.1rem .3rem}
pre{padding:.7rem;overflow-x:auto} .key{font-size:15px;padding:.6rem;display:block;word-break:break-all;user-select:all}
.box{border:1px solid var(--accent);border-radius:6px;padding:.8rem 1rem;margin:1rem 0}
.muted{opacity:.7;font-size:.9rem} .cards{display:flex;gap:1rem;flex-wrap:wrap}
.card{border:1px solid var(--line);border-radius:6px;padding:.6rem 1rem;min-width:9rem}
.card b{display:block;font-size:1.3rem;font-variant-numeric:tabular-nums}
input,button{font:inherit;padding:.25rem .5rem} input[type=number]{width:6.5rem} button{cursor:pointer}
.link{background:none;border:none;padding:0;color:inherit;text-decoration:underline}
.bad{color:#b93223} .warn{color:#935409} .ok{color:var(--accent)} .scroll{overflow-x:auto}
@media(prefers-color-scheme:dark){:root{--accent:#78d5a5}.bad{color:#ff978c}.warn{color:#ffcb83}}
.box code{overflow-wrap:anywhere}
.switch-row{margin:.6rem 0;padding-top:.5rem;border-top:1px solid var(--soft)}
.switch-row button{display:block;margin-top:.7rem}
@media(max-width:520px){.cards{gap:.5rem}.card{min-width:0;flex:1 1 7rem;padding:.5rem .7rem}.card code{overflow-wrap:anywhere}}
.status form{margin-top:.6rem} .lead{font-size:1.05rem} details{margin:.5rem 0} summary{cursor:pointer;font-weight:600}
.facts th{width:16rem;font-weight:400;opacity:.75;font-size:inherit} .cta button{font-size:1.05rem;padding:.45rem 1rem}
header a,header span{white-space:nowrap}
"""


def esc(value):
    return html.escape(str(value), quote=True)


def num(value):
    return f'{int(value or 0):,}'.replace(',', '.')


def when(ts):
    return time.strftime('%Y-%m-%d %H:%M', time.localtime(ts)) if ts else '—'


def duration(seconds):
    s = max(0, int(seconds))
    if s < 90:
        return f'{s} s'
    m = s // 60
    if m < 90:
        return f'{m} min'
    h, rm = divmod(m, 60)
    if h < 48:
        return f'{h} h {rm} min' if rm else f'{h} h'
    d, rh = divmod(h, 24)
    return f'{d} g {rh} h' if rh else f'{d} g'


def ago(since):
    return duration(time.time()-since)


def table(head, rows, numeric=()):
    cell = lambda tag, i, v: f'<{tag} class="n">{v}</{tag}>' if i in numeric else f'<{tag}>{v}</{tag}>'
    body = ''.join('<tr>'+''.join(cell('td', i, v) for i, v in enumerate(r))+'</tr>' for r in rows)
    if not rows:
        return '<p class="muted">Nessun dato.</p>'
    return '<div class="scroll"><table><tr>'+''.join(cell('th', i, h) for i, h in enumerate(head))+'</tr>'+body+'</table></div>'


class Web:
    def __init__(self, cfg, store, oidc, gate, proxy, control):
        self.cfg, self.store, self.oidc, self.gate, self.proxy, self.control = cfg, store, oidc, gate, proxy, control
        self.secure = cfg.public_url.startswith('https://')

    def routes(self, app):
        add = app.router
        add.add_get('/', self.home)
        add.add_get('/guida', self.guide)
        add.add_post('/service/{action:pause|resume|start|maintenance-on|maintenance-off}', self.service)
        add.add_post('/service/switch', self.switch_model)
        add.add_get('/auth/login', self.login)
        add.add_get('/auth/callback', self.callback)
        add.add_post('/auth/logout', self.logout)
        add.add_post('/keys', self.new_key)
        add.add_post('/keys/{id:\\d+}/revoke', self.revoke)
        add.add_get('/admin', self.admin)
        add.add_get('/admin/members/{sub}', self.member_page)
        add.add_post('/admin/members/{sub}', self.set_member)
        add.add_post('/admin/keys/{id:\\d+}/revoke', self.admin_revoke)

    # ---- helpers
    def settle(self):
        """Seconds after which a page showing the engine's state reloads itself; 0 when nothing is changing."""
        return 5 if self.control.settling else 0

    def page(self, title, body, session=None, status=200, refresh=0):
        if session:
            nav = (f'<span>{esc(session["name"])}</span><a href="/">Le mie chiavi</a><a href="/guida">Guida</a>'
                   + ('<a href="/admin">Amministrazione</a>' if session['admin'] else '')
                   + f'<form method="post" action="/auth/logout">{self.token(session)}<button class="link">Esci</button></form>')
        else:
            nav = '<a href="/">Home</a><a href="/guida">Guida</a><a href="/auth/login">Accedi</a>'
        name = esc(self.cfg.title)
        doc = (f'<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
               + (f'<meta http-equiv="refresh" content="{refresh}">' if refresh else '')
               + f'<title>{esc(title)} · {name}</title><style>{STYLE}</style><header><h1>{name}</h1>{nav}</header>{body}</html>')
        return web.Response(text=doc, content_type='text/html', status=status, headers={
            'Cache-Control': 'no-store', 'X-Frame-Options': 'DENY', 'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer',
            'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"})

    @staticmethod
    def token(session):
        return f'<input type="hidden" name="csrf" value="{esc(session["csrf"])}">'

    def session(self, request):
        token = request.cookies.get(COOKIE)
        return self.store.session(token) if token else None

    async def form(self, request, admin=False):
        """(session, posted fields) of a logged-in browser whose form carries the session's CSRF token."""
        session = self.session(request)
        if not session:
            raise web.HTTPSeeOther('/')
        data = await request.post()
        if data.get('csrf') != session['csrf'] or admin and not session['admin']:
            raise web.HTTPForbidden(text='Richiesta non valida: ricarica la pagina e riprova.')
        return session, data

    # ---- login
    async def login(self, request):
        try:
            raise web.HTTPFound(await self.oidc.begin(direct=request.query.get('direct') == '1'))
        except LoginError as e:
            return self.page('Accesso', f'<p>Accesso non riuscito: {esc(e)}.</p><p><a href="/">Riprova</a></p>', status=502)

    async def callback(self, request):
        q = request.query
        try:
            if 'error' in q:
                raise LoginError(q.get('error_description') or q['error'])
            claims = await self.oidc.finish(q.get('state', ''), q.get('code', ''))
        except LoginError as e:
            return self.page('Accesso', f'<p>Accesso non riuscito: {esc(e)}.</p><p><a href="/">Riprova</a></p>', status=400)
        email = str(claims.get('email') or '')
        name = str(claims.get('name') or claims.get('preferred_username') or email or claims['sub'])
        member = self.store.login(claims['sub'], email, name, groups_of(self.cfg, claims))
        if member['disabled']:
            return self.page('Accesso', '<p>Il tuo accesso a questo servizio è sospeso. Contatta un amministratore.</p>', status=403)
        token = self.store.open_session(member['sub'], is_admin(self.cfg, claims), self.cfg.session_hours)
        reply = web.HTTPSeeOther('/')
        reply.set_cookie(COOKIE, token, max_age=int(self.cfg.session_hours*3600), httponly=True, secure=self.secure, samesite='Lax', path='/')
        raise reply

    async def logout(self, request):
        await self.form(request)
        self.store.close_session(request.cookies[COOKIE])
        reply = web.HTTPSeeOther('/')
        reply.del_cookie(COOKIE, path='/')
        raise reply

    # ---- the service: state, pause, description
    def may_pause(self, session):
        return self.control.enabled and bool(session['admin'] or session['can_pause'])

    async def status_box(self, session=None, back='/'):
        """State of the engine for everyone, and the buttons for who may pause it."""
        c = self.control
        await c.refresh()
        state, hhmm = c.state(), lambda ts: time.strftime('%H:%M', time.localtime(ts))
        maintenance = self.proxy.maintenance()
        if maintenance and state not in ('paused', 'switching'):
            text = (f'<b class="bad">In manutenzione dalle {hhmm(maintenance["at"])}</b>: {esc(maintenance["name"])} sta provando un aggiornamento. '
                    'Torna a breve.')
        elif state == 'ready':
            text = '<b class="ok">Attivo.</b>'
        elif state == 'switching':
            sw = c.switching
            text = (f'<b>Cambio modello in corso</b> verso <b>{esc(sw["label"])}</b> '
                    f'(avviato da {esc(sw["name"])} alle {hhmm(sw["at"])}). Può richiedere alcuni minuti. La pagina si aggiorna da sola.')
        elif state == 'starting':
            text = ('<b>In avvio.</b> Il modello si sta caricando. Questa pagina si aggiorna da sola.'
                    if c.enabled else '<b>In avvio.</b> Il modello si sta caricando.')
        elif state == 'paused':
            p = c.pause_state
            gpu = {'busy': 'La GPU è in uso.', 'unknown': '',
                   'free': f'La GPU è libera: se resta così riparte da solo alle {hhmm(c.restart_at)}.'}[c.gpu]
            mail = p.get('email') if session else None      # the name for everyone, the address for members
            who = esc(p['name']) + (f' (<a href="mailto:{esc(mail)}">{esc(mail)}</a>)' if mail else '')
            text = f'<b class="bad">Spento da {who} alle {hhmm(p["at"])}</b> per usare la GPU. {gpu}'
            if c.unit != 'stopped':
                text += ' Il motore si sta fermando.'
        else:
            text = '<b class="bad">Non risponde.</b>'
        controls = ''
        if session and self.may_pause(session) and state not in ('starting', 'switching'):
            hidden = f'{self.token(session)}<input type="hidden" name="back" value="{esc(back)}">'
            if state == 'paused':
                controls = (f'<form method="post" action="/service/resume">{hidden}<button>Riaccendi adesso</button> '
                            '<span class="muted">Il caricamento può richiedere alcuni minuti.</span></form>')
            elif state == 'down':
                controls = f'<form method="post" action="/service/start">{hidden}<button>Avvia il motore</button></form>'
            else:
                running = self.gate.total
                if running:
                    warn = f' (<span class="bad">interrompe {running} generazion{"e" if running == 1 else "i"} in corso</span>)'
                else:
                    act = self.store.activity_summary()
                    w5 = act['windows'][5]['requests']
                    warn = (f' (<span class="warn">inattivo da {duration(time.time()-act["last_ts"])}, '
                            f'{w5} richieste negli ultimi 5 min</span>)' if act['last_ts'] and w5 else '')
                controls = (f'<form method="post" action="/service/pause">{hidden}<label><input type="checkbox" name="confirm" required> '
                            f'Mi serve la GPU{warn}</label> <button>Spegni</button></form>')
        if session and session['admin'] and state not in ('starting', 'switching'):
            hidden = f'{self.token(session)}<input type="hidden" name="back" value="{esc(back)}">'
            controls += (f'<form method="post" action="/service/maintenance-off">{hidden}<button>Fine manutenzione</button></form>' if maintenance else
                         f'<form method="post" action="/service/maintenance-on">{hidden}<button>Manutenzione</button> '
                         '<span class="muted">Il servizio risponde solo alle tue chiavi.</span></form>')
        return f'<div class="box status">{text}{controls}</div>'

    async def service(self, request):
        session, data = await self.form(request)
        action = request.match_info['action']
        if self.control.switching:
            raise web.HTTPConflict(text='Cambio modello in corso.')
        if action.startswith('maintenance'):
            if not session['admin']:
                raise web.HTTPForbidden(text='Solo gli admin mettono il servizio in manutenzione.')
            self.store.set_maintenance(session if action == 'maintenance-on' else None)
            raise web.HTTPSeeOther('/admin' if data.get('back') == '/admin' else '/')
        if not self.may_pause(session):
            raise web.HTTPForbidden(text='Non hai il permesso di spegnere o riaccendere il servizio.')
        if action == 'pause':
            if data.get('confirm') != 'on':
                raise web.HTTPBadRequest(text='Conferma mancante.')
            await self.control.pause(session)
        elif action == 'resume':
            await self.control.resume(session)
        else:
            await self.control.start(session)
        raise web.HTTPSeeOther('/admin' if data.get('back') == '/admin' else '/')

    async def switch_model(self, request):
        session, data = await self.form(request, admin=True)
        if not self.control.can_switch:
            raise web.HTTPBadRequest(text='Cambio modello non configurato.')
        target = str(data.get('target', '')).strip()
        if data.get('confirm') != 'on' or target not in self.cfg.models:
            raise web.HTTPBadRequest(text='Conferma o modello non valido.')
        if not await self.control.switch(session, target, data.get('snapshot')):
            raise web.HTTPConflict(text='Cambio non avviato. Aggiorna la pagina e ricontrolla le richieste e il modello attivo.')
        raise web.HTTPSeeOther('/admin')

    def about(self):
        text = self.cfg.about.strip() or 'Un servizio di inferenza con API compatibile OpenAI.'
        return ''.join(f'<p>{esc(" ".join(p.split()))}</p>' for p in text.split('\n\n') if p.strip())

    def model_label(self, card):
        for info in (self.cfg.models or {}).values():
            if card.get('id') == info['id']:
                return info['label']
        return card.get('name') or ''

    async def summary(self):
        """The three values a client needs, and the size of the context."""
        card = await self.proxy.model_card()
        fact = lambda label, value: f'<tr><th>{label}</th><td>{value}</td></tr>'
        rows = fact('Base URL', f'<code>{esc(self.cfg.public_url)}/v1</code>') + fact('Modello', f'<code>{esc(card.get("id") or "—")}</code>')
        if card.get('context_length'):
            rows += fact('Contesto', f'{num(card["context_length"])} token')
        return f'<div class="scroll"><table class="facts">{rows}</table></div>'

    async def info(self, session=None):
        """The guide: the model, the limits, how to set up a client, the pause."""
        cfg, base = self.cfg, self.cfg.public_url+'/v1'
        card = await self.proxy.model_card()
        if self.control.switching:
            return '<p>La configurazione del nuovo modello comparirà appena sarà pronto.</p>'
        model = str(card.get('id') or 'MODELLO')
        reasoning = card.get('reasoning') or {}
        fact = lambda label, value: f'<tr><th>{label}</th><td>{value}</td></tr>'
        label = self.model_label(card)
        rows = fact('Modello', f'<code>{esc(model)}</code>' + (f'<br><span class="muted">{esc(label)}</span>' if label else ''))
        if card.get('context_length'):
            rows += fact('Contesto', f'{num(card["context_length"])} token, prompt più risposta')
        if card.get('max_completion_tokens'):
            rows += fact('Risposta', f'fino a {num(card["max_completion_tokens"])} token'
                         + (f' ({num(card["default_max_completion_tokens"])} di default)' if card.get('default_max_completion_tokens') else ''))
        caps = card.get('capabilities') or {}
        does = ['testo'] + (['immagini in ingresso'] if 'image' in (card.get('input_modalities') or ()) else []) \
            + [label for key, label in (('tools', 'tool call'), ('structured_output', 'JSON Schema'), ('streaming', 'streaming')) if caps.get(key)]
        rows += fact('Supporta', esc(', '.join(does)))
        if reasoning.get('efforts'):
            rows += fact('Thinking', f'<code>{esc(reasoning.get("parameter", "reasoning_effort"))}</code> = '
                         + ' · '.join(f'<code>{esc(e)}</code>' for e in reasoning['efforts'])
                         + (f', default <code>{esc(reasoning["default"])}</code>' if reasoning.get('default') else ''))
        defaults = card.get('sampling_defaults') or {}
        for mode, sdef in defaults.items():
            if not isinstance(sdef, dict):
                continue
            if mode == 'off' and 'off' not in reasoning.get('efforts', []):
                continue
            parts = [f'<code>{esc(k)}={esc(sdef[k])}</code>' for k in ('temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty')
                     if k in sdef and (k != 'presence_penalty' or sdef[k])]
            if parts:
                rows += fact('Campionamento' + (' (off)' if mode == 'off' else ''), ' · '.join(parts))
        note = ('<p class="muted">Gli admin possono cambiare modello. Controlla l’ID qui o su <code>/v1/models</code>.</p>'
                if self.cfg.models and len(self.cfg.models) >= 2 else '')
        out = f'<h2>Modello</h2><div class="scroll"><table class="facts">{rows}</table></div>{note}'

        parallel, quota = member_limits(cfg, session) if session else limits(cfg, ())
        whose = 'Per te' if session else 'A testa'
        out += ('<h2>Limiti</h2><ul>'
                f'<li>{whose}: {f"{parallel} generazioni insieme" if parallel else "generazioni insieme senza limite"}'
                f'{f", {num(quota)} token generati al giorno" if quota else ""}. Il motore ne regge {cfg.lanes} in tutto; chi è di troppo '
                f'aspetta in coda fino a {cfg.queue_seconds/60:g} minuti, poi riceve un 429.</li>'
                f'<li>Fino a {cfg.max_keys} chiavi a testa. Dell\'uso si registrano i numeri (richieste, token, tempi), mai il contenuto.</li>'
                 '<li>Un modello alla volta. Solo testo in uscita, niente embedding.</li></ul>')

        key = 'LA-TUA-CHIAVE'
        curl = (f"curl {base}/chat/completions \\\n  -H 'Authorization: Bearer {key}' -H 'Content-Type: application/json' \\\n"
                f"  -d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Ciao!\"}}]}}'")
        python = (f"from openai import OpenAI\n\nclient = OpenAI(base_url='{base}', api_key='{key}')\n"
                  f"r = client.chat.completions.create(model='{model}',\n    messages=[{{'role': 'user', 'content': 'Ciao!'}}])\nprint(r.choices[0].message.content)")
        entry = {'name': label or model}
        if reasoning.get('efforts'):
            entry['variants'] = [{'id': e, 'body': {reasoning.get('parameter', 'reasoning_effort'): e}} for e in reasoning['efforts']]
        if card.get('context_length'):
            entry['limit'] = {'context': card['context_length'], 'output': min(card['context_length'], card.get('max_completion_tokens') or 65536)}
        entry['capabilities'] = {'tools': bool(caps.get('tools')), 'input': list(card.get('input_modalities') or ['text']), 'output': ['text'], 'reasoning': {'supported': bool(reasoning)}}
        if reasoning.get('output_field'):
            entry['compatibility'] = {'reasoningField': reasoning['output_field'], 'requireReasoning': False}
        opencode = json.dumps({'providers': {'blackjack': {'name': cfg.title, 'package': '@opencode/ai/providers/openai-compatible',
                                                           'settings': {'baseURL': base, 'apiKey': key}, 'models': {model: entry}}}}, indent=2)
        example = lambda title, text: f'<details><summary>{title}</summary><pre>{esc(text)}</pre></details>'
        out += ('<h2>Configurare un client</h2><p>Qualunque client «OpenAI-compatible»: base URL '
                f'<code>{esc(base)}</code>, la tua chiave' + (' (<a href="/">Le mie chiavi</a>)' if session else '') + f', modello <code>{esc(model)}</code>.</p>'
                + example('curl', curl) + example('Python', python) + example('opencode (<code>opencode.jsonc</code>)', opencode)
                + '<ul><li>La temperatura lasciala al default.</li>'
                + (f'<li>Il ragionamento arriva in <code>{esc(reasoning["output_field"])}</code>; negli usi agentici il client lo rimanda nei turni successivi.</li>'
                   if reasoning.get('output_field') else '')
                + ('<li>Le immagini vanno come data URL base64.</li>' if 'image' in (card.get('input_modalities') or ()) else '')
                 + '<li>401 chiave non valida · 429 limite raggiunto · 503 servizio spento, in avvio, in manutenzione o in cambio modello.</li></ul>')

        if self.control.enabled:
            out += ('<h2>Quando il servizio viene spento</h2>'
                    '<p>Il modello occupa tutta la scheda. Se la GPU serve per altro, gli admin e chi ha il permesso possono spegnere il servizio '
                    f'dalla home. Riparte da solo quando la scheda è libera da {cfg.idle_minutes:g} minuti, oppure lo riaccende a mano chi può spegnerlo. '
                    'Da spento le richieste ricevono un 503 che dice chi l\'ha spento; lo stesso nome è in cima alla home.</p>')
        return out

    async def guide(self, request):
        session = self.session(request)
        return self.page('Guida', await self.status_box(session) + await self.info(session), session, refresh=self.settle())

    # ---- member pages
    async def home(self, request, new_key=None):
        session = self.session(request)
        if not session:
            other = ('<p class="muted">Account locale? <a href="/auth/login?direct=1">Accedi da qui</a>.</p>'
                     if self.cfg.idp_hint else '')
            body = (await self.status_box() + self.about() + f'<p class="cta"><a href="/auth/login"><button>{esc(self.cfg.login_label)}</button></a></p>'
                    + await self.summary() + '<p>Modello, limiti e come configurare un client: <a href="/guida">Guida</a>.</p>' + other)
            return self.page('Home', body, refresh=self.settle())
        sub = session['sub']
        parallel, quota = member_limits(self.cfg, session)
        today = self.store.totals(day_start(), sub).get(sub)
        month = self.store.totals(time.time()-30*86400, sub).get(sub)
        card = lambda label, value: f'<div class="card"><span class="muted">{label}</span><b>{value}</b></div>'
        body = await self.status_box(session)
        if new_key:
            body += ('<div class="box"><b>La tua nuova chiave.</b> Copiala adesso: non verrà più mostrata.'
                     f'<code class="key">{esc(new_key)}</code></div>')
        body += '<div class="cards">' + card('Token generati oggi', num(today['completion'] if today else 0) + (f' / {num(quota)}' if quota else '')) \
            + card('Richieste oggi', num(today['requests'] if today else 0)) + card('Token generati, 30 giorni', num(month['completion'] if month else 0)) \
            + card('Generazioni insieme', parallel or 'senza limite') + '</div>'
        keys = self.store.keys(sub)
        rows = [(esc(k['name']), f'<code>{esc(k["hint"])}</code>', when(k['created']), when(k['last_used']),
                 f'<form method="post" action="/keys/{k["id"]}/revoke">{self.token(session)}<button>Revoca</button></form>') for k in keys]
        body += '<h2>Chiavi API</h2>' + table(('Nome', 'Chiave', 'Creata', 'Ultimo uso', ''), rows)
        if len(keys) < self.cfg.max_keys:
            body += (f'<form method="post" action="/keys" style="margin-top:.8rem">{self.token(session)}'
                     '<input name="name" maxlength="40" placeholder="Nome (es. portatile)"> <button>Crea una chiave</button></form>')
        else:
            body += f'<p class="muted">Hai raggiunto il massimo di {self.cfg.max_keys} chiavi: revocane una per crearne un\'altra.</p>'
        body += await self.summary() + '<p>Configurazione dei client: <a href="/guida">Guida</a>.</p>'
        since30 = time.time()-30*86400
        mrows = self.store.by_model(since30, sub)
        body += self.model_table(mrows)
        days = [(r['day'], num(r['requests']), num(r['prompt']), num(r['completion'])) for r in self.store.by_day(since30, sub)]
        body += '<h2>Il tuo uso, ultimi 30 giorni</h2>' + table(('Giorno', 'Richieste', 'Token letti', 'Token generati'), days, numeric=(1, 2, 3))
        # No reload on the page that shows a new key: it is the answer to a POST, and the key is shown once.
        return self.page('Le mie chiavi', body, session, refresh=0 if new_key else self.settle())

    async def new_key(self, request):
        session, data = await self.form(request)
        if len(self.store.keys(session['sub'])) >= self.cfg.max_keys:
            raise web.HTTPSeeOther('/')
        name = ' '.join(str(data.get('name', '')).split())[:40] or 'chiave'
        # Shown once, in the answer to this POST: the key is never stored in clear and never put in a URL.
        return await self.home(request, new_key=self.store.create_key(session['sub'], name))

    async def revoke(self, request):
        session, _ = await self.form(request)
        self.store.revoke_key(session['sub'], int(request.match_info['id']))
        raise web.HTTPSeeOther('/')

    # ---- administrators
    def guard(self, request):
        session = self.session(request)
        if not session:
            raise web.HTTPSeeOther('/')
        if not session['admin']:
            raise web.HTTPForbidden(text='Questa pagina è riservata agli amministratori.')
        return session

    def limit_cells(self, session, m, back):
        """The cells that edit one member's limits: both limits, suspension, and the form with its button."""
        form = 'm-'+esc(m['sub'])
        parallel, quota = limits(self.cfg, json.loads(m['member_groups']))     # what applies with both fields empty
        field = lambda name, value, default: (f'<input type="number" min="0" name="{name}" value="{"" if value is None else value}" '
                                              f'placeholder="{default or "∞"}" form="{form}">')
        return (field('max_parallel', m['max_parallel'], parallel), field('daily_tokens', m['daily_tokens'], quota),
                f'<input type="checkbox" name="can_pause" {"checked" if m["can_pause"] else ""} form="{form}">',
                f'<input type="checkbox" name="disabled" {"checked" if m["disabled"] else ""} form="{form}">',
                f'<form method="post" id="{form}" action="/admin/members/{quote(m["sub"], safe="")}">{self.token(session)}'
                f'<input type="hidden" name="back" value="{esc(back)}"><button>Salva</button></form>')

    LIMITS_HELP = ('<p class="muted">«Insieme»: generazioni contemporanee. «Token al giorno»: tetto di token generati, si azzera a mezzanotte. '
                   'Campo vuoto: vale il default del socio, cioè quello dei suoi gruppi o quello generale (mostrato in grigio; ∞ = nessun limite). '
                   '0: nessun limite per questo socio. «Può spegnere»: può spegnere e riaccendere il servizio per usare la GPU '
                   '(gli amministratori possono sempre).</p>')

    def requests_table(self, rows, names=None):
        mcell = lambda m: f'<code>{esc(m)}</code>' if m else '<span class="muted">—</span>'
        line = lambda r: ((when(r['ts']),) + ((f'<a href="/admin/members/{quote(r["sub"], safe="")}">{esc(names.get(r["sub"], r["sub"]))}</a>',) if names else ())
                          + (mcell(r['model']), esc(r['endpoint'].removeprefix('/v1/')),
                             f'<span class="{"" if r["status"] == 200 else "bad"}">{r["status"]}</span>',
                             num(r['prompt_tokens']), num(r['completion_tokens']), f'{r["queued_s"]:.1f}',
                             '—' if r['first_s'] is None else f'{r["first_s"]:.2f}', f'{r["total_s"]:.1f}'))
        head = ('Quando',) + (('Socio',) if names else ()) + ('Modello', 'API', 'Esito', 'Letti', 'Generati', 'Coda s', 'Primo byte s', 'Totale s')
        first = 4 if names else 3
        return table(head, [line(r) for r in rows], numeric=tuple(range(first, first+6)))

    def model_table(self, rows, today=None):
        if not rows:
            return ''
        head = ['Modello']
        if today is not None:
            head += ['Richieste oggi', 'Generati oggi']
        head += ['Richieste 30 g', 'Letti 30 g', 'Generati 30 g', 'Media s']
        if today is not None:
            head += ['Soci 30 g', 'Errori 30 g']
        values = []
        for r in rows:
            row = [f'<code>{esc(r["model"])}</code>' if r['model'] != 'sconosciuto' else 'Senza ID']
            if today is not None:
                day = today.get(r['model'])
                row.extend([num(day[k] if day else 0) for k in ('requests', 'completion')])
            row.extend([num(r['requests']), num(r['prompt']), num(r['completion']), f'{r["avg_s"]:.1f}'])
            if today is not None:
                row.extend([num(r['members']), num(r['failed'])])
            values.append(row)
        return '<h2>Uso per modello</h2>' + table(head, values, numeric=range(1, len(head)))

    def activity(self, session, model, names):
        act = self.store.activity_summary()
        windows = act['windows']
        busy = self.gate.total or self.gate.waiting
        last = ago(act['last_ts']) if act['last_ts'] else None
        idle = 'in uso' if busy else last or 'mai usato'
        recent = windows[5]
        text = ''
        if last:
            text = (f'<p>Ultima richiesta conclusa {last} fa · {esc(act["last_name"])} '
                    f'<code>{esc(act["last_model"] or "—")}</code></p>')
        text += '<p>' + ' · '.join(f'{m} min: <b>{num(w["requests"])}</b> richiest{"a" if w["requests"] == 1 else "e"} '
                                   f'({w["members"]} {"socio" if w["members"] == 1 else "soci"})'
                                   for m, w in windows.items()) + '</p>'
        if recent['requests']:
            text += '<p class="muted">Ultimi 5 minuti: ' + ', '.join(map(esc, recent['names'])) + '.</p>'
        c = self.control
        if c.switch_error:
            text += f'<p class="bad">{esc(c.switch_error)}</p>'
        if busy:
            impact = []
            if self.gate.total:
                active = ', '.join(esc(names.get(s, s)) for s in self.gate.active)
                impact.append(f'{self.gate.total} in corso ({active})')
            if self.gate.waiting:
                queued = ', '.join(esc(names.get(s, s)) for s in dict.fromkeys(w[0] for w in self.gate.waiting))
                impact.append(f'{len(self.gate.waiting)} in coda ({queued})')
            warning = '<p class="bad"><b>Il cambio interrompe subito le richieste: ' + ' e '.join(impact) + '.</b></p>'
        elif recent['requests']:
            warning = (f'<p class="warn"><b>Attività recente:</b> inattivo da {last}. '
                       'Qualcuno potrebbe essere tra un turno e l’altro.</p>')
        else:
            warning = '<p>Nessuna richiesta negli ultimi 5 minuti.</p>'
        if not (c.can_switch and c.state() == 'ready' and model and not self.proxy.maintenance()):
            return idle, text + (warning if not busy else '')
        text += ('<h2>Cambio modello</h2><div class="box">'
                 f'<b>Attivo: <code>{esc(model)}</code></b>'
                 '<p>Il motore salva la cache di ciascun modello su disco. Le risposte in memoria '
                 '(<code>previous_response_id</code>) andranno perse. Il riavvio può richiedere alcuni minuti. '
                 'I client dovranno usare il nuovo ID. '
                 'Le richieste interrotte vanno inviate di nuovo.</p>' + warning)
        snapshot = self.proxy.switch_snapshot(model)
        for key, info in self.cfg.models.items():
            if info['id'] == model:
                continue
            text += (f'<form class="switch-row" method="post" action="/service/switch">{self.token(session)}'
                     f'<input type="hidden" name="target" value="{esc(key)}">'
                     f'<input type="hidden" name="snapshot" value="{snapshot}">'
                     f'<p><b>{esc(info["label"])}</b> · <code>{esc(info["id"])}</code><br>{esc(info.get("note", ""))}</p>'
                     '<label><input type="checkbox" name="confirm" required> Confermo il cambio e l’interruzione del servizio</label> '
                     f'<button>Passa a {esc(info["label"])}</button></form>')
        return idle, text + '</div>'

    async def admin(self, request):
        session = self.guard(request)
        now, start, auto = time.time(), day_start(), request.query.get('auto') == '1'
        members = self.store.members()
        names = {m['sub']: m['name'] for m in members}
        link = lambda sub: f'<a href="/admin/members/{quote(sub, safe="")}">{esc(names.get(sub, sub))}</a>'
        today, month, keys = self.store.totals(start), self.store.totals(now-30*86400), self.store.key_counts()
        total = self.store.overall(start)
        box = await self.status_box(session, back='/admin')
        model = (await self.proxy.model_card()).get('id') if self.control.state() == 'ready' else ''
        idle, activity = self.activity(session, model, names)
        engine = {'ready': '<span class="ok">pronto</span>', 'starting': 'in avvio', 'paused': '<span class="bad">spento</span>',
                  'switching': 'cambio modello',
                  'down': '<span class="bad">non risponde</span>'}[self.control.state()]
        card = lambda label, value: f'<div class="card"><span class="muted">{label}</span><b>{value}</b></div>'
        body = (box + '<p class="muted">Aggiornamento automatico ogni 15 secondi: '
                + ('<b>attivo</b> · <a href="/admin">disattiva</a> (da disattivare prima di modificare i limiti)' if auto else '<a href="/admin?auto=1">attiva</a>')
                + '</p><div class="cards">'
                + card('Motore', engine)
                + card('Modello attivo', f'<code>{esc(model or "—")}</code>') + card('Inattivo da', idle)
                + card('In corso adesso', f'{self.gate.total} / {self.cfg.lanes}') + card('In coda', len(self.gate.waiting))
                + card('Soci attivi oggi', f'{total["members"]} / {len(members)}') + card('Richieste oggi', num(total['requests']))
                + card('Token generati oggi', num(total['completion'])) + card('Token letti oggi', num(total['prompt']))
                + card('Rifiutate oggi (429)', num(total['refused'])) + card('Errori oggi (5xx)', num(total['failed'])) + '</div>')
        live = [(link(sub), esc(path.removeprefix('/v1/')), 'in corso', ago(since)) for sub, path, since in self.proxy.running.values()] \
            + [(link(w[0]), '—', 'in coda', ago(w[3])) for w in self.gate.waiting]
        body += '<h2>Adesso</h2>' + (table(('Socio', 'API', 'Stato', 'Da'), live) if live else '<p class="muted">Nessuna generazione in corso.</p>')
        body += activity + self.model_table(self.store.by_model(now-30*86400), {r['model']: r for r in self.store.by_model(start)})
        rows = []
        for m in sorted(members, key=lambda m: -(month[m['sub']]['completion'] if m['sub'] in month else -1)):
            sub, t, mo = m['sub'], today.get(m['sub']), month.get(m['sub'])
            groups = ', '.join(json.loads(m['member_groups']))
            rows.append((f'{link(sub)}<br><span class="muted">{esc(m["email"])}{" · " + esc(groups) if groups else ""}</span>', when(m['last_login']), keys.get(sub, 0),
                         self.gate.active.get(sub, 0), num(t['requests'] if t else 0), num(t['completion'] if t else 0),
                         num(mo['requests'] if mo else 0), num(mo['prompt'] if mo else 0), num(mo['completion'] if mo else 0),
                         *self.limit_cells(session, m, '/admin')))
        body += ('<h2>Soci</h2>' + table(('Socio', 'Ultimo accesso', 'Chiavi', 'In corso', 'Richieste oggi', 'Generati oggi', 'Richieste 30 g', 'Letti 30 g',
                                          'Generati 30 g', 'Insieme', 'Token al giorno', 'Può spegnere', 'Sospeso', ''), rows, numeric=(2, 3, 4, 5, 6, 7, 8))
                 + self.LIMITS_HELP)
        days = [(d['day'], num(d['members']), num(d['requests']), num(d['prompt']), num(d['completion']), num(d['refused']), num(d['failed']))
                for d in self.store.days(now-30*86400)]
        body += '<h2>Per giorno, ultimi 30 giorni</h2>' + table(('Giorno', 'Soci attivi', 'Richieste', 'Token letti', 'Token generati', 'Rifiutate', 'Errori'),
                                                                 days, numeric=(1, 2, 3, 4, 5, 6))
        if self.control.enabled:
            what = {'pause': 'spento', 'resume': 'riacceso', 'auto-resume': 'riacceso da solo (GPU libera)', 'start': 'avvio richiesto',
                    'maintenance-on': 'manutenzione iniziata', 'maintenance-off': 'manutenzione finita'}
            what.update({'switch': 'cambio richiesto', 'switch-ok': 'modello caricato', 'switch-failed': 'cambio fallito'})
            events = []
            for e in self.store.events(20):
                verb, _, key = e['action'].partition(':')
                label = (self.cfg.models or {}).get(key, {}).get('label', key)
                events.append((when(e['ts']), esc(what.get(verb, verb) + (': ' + label if key else '')), esc(e['name'] or '—')))
            body += '<h2>Eventi del servizio</h2>' + table(('Quando', 'Cosa', 'Chi'), events)
        body += '<h2>Ultime 50 richieste</h2>' + self.requests_table(self.store.recent(50), names)
        return self.page('Amministrazione', body, session, refresh=self.settle() or (15 if auto else 0))

    async def member_page(self, request):
        session = self.guard(request)
        m = self.store.member(request.match_info['sub'])
        if not m:
            raise web.HTTPNotFound()
        sub, here = m['sub'], '/admin/members/'+quote(m['sub'], safe='')
        body = (f'<p><a href="/admin">← Amministrazione</a></p><h2>{esc(m["name"])}{" · sospeso" if m["disabled"] else ""}</h2>'
                f'<p class="muted">{esc(m["email"])} · gruppi: {esc(", ".join(json.loads(m["member_groups"])) or "nessuno")} · '
                f'identificativo <code>{esc(sub)}</code> · primo accesso {when(m["created"])} · '
                f'ultimo accesso {when(m["last_login"])} · in corso adesso: {self.gate.active.get(sub, 0)}</p>')
        body += ('<h2>Limiti e permessi</h2>' + table(('Insieme', 'Token al giorno', 'Può spegnere', 'Sospeso', ''), [self.limit_cells(session, m, here)])
                 + self.LIMITS_HELP)
        keys = [(esc(k['name']), f'<code>{esc(k["hint"])}</code>', when(k['created']), when(k['last_used']),
                 f'<form method="post" action="/admin/keys/{k["id"]}/revoke">{self.token(session)}<button>Revoca</button></form>')
                for k in self.store.keys(sub)]
        body += '<h2>Chiavi</h2>' + table(('Nome', 'Chiave', 'Creata', 'Ultimo uso', ''), keys)
        days = [(r['day'], num(r['requests']), num(r['prompt']), num(r['completion'])) for r in self.store.by_day(time.time()-30*86400, sub)]
        body += self.model_table(self.store.by_model(time.time()-30*86400, sub))
        body += '<h2>Uso, ultimi 30 giorni</h2>' + table(('Giorno', 'Richieste', 'Token letti', 'Token generati'), days, numeric=(1, 2, 3))
        body += '<h2>Ultime 50 richieste</h2>' + self.requests_table(self.store.recent(50, sub))
        return self.page(m['name'], body, session)

    async def set_member(self, request):
        _, data = await self.form(request, admin=True)
        sub = request.match_info['sub']
        if not self.store.member(sub):
            raise web.HTTPNotFound()
        def limit(name):
            text = str(data.get(name, '')).strip()
            if not text:
                return None
            if not text.isdigit() or len(text) > 12:
                raise web.HTTPBadRequest(text='Limite non valido')
            return int(text)
        self.store.set_limits(sub, limit('max_parallel'), limit('daily_tokens'), 'disabled' in data, 'can_pause' in data)
        back = str(data.get('back', ''))
        raise web.HTTPSeeOther(back if back.startswith('/admin') else '/admin')

    async def admin_revoke(self, request):
        await self.form(request, admin=True)
        owner = self.store.revoke_any_key(int(request.match_info['id']))
        raise web.HTTPSeeOther('/admin/members/'+quote(owner, safe='') if owner else '/admin')
