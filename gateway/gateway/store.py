"""SQLite: members, their keys, browser sessions, one usage row per request, owners of stored responses.
Keys and session tokens are stored only as SHA-256; the usage rows hold metadata, never content."""
import hashlib
import json
import secrets
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS members(
    sub TEXT PRIMARY KEY, email TEXT NOT NULL, name TEXT NOT NULL, created REAL NOT NULL, last_login REAL,
    max_parallel INTEGER, daily_tokens INTEGER, disabled INTEGER NOT NULL DEFAULT 0,
    member_groups TEXT NOT NULL DEFAULT '[]', can_pause INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS keys(
    id INTEGER PRIMARY KEY, sub TEXT NOT NULL REFERENCES members(sub), hash TEXT NOT NULL UNIQUE,
    hint TEXT NOT NULL, name TEXT NOT NULL, created REAL NOT NULL, last_used REAL, revoked REAL);
CREATE TABLE IF NOT EXISTS sessions(
    hash TEXT PRIMARY KEY, sub TEXT NOT NULL REFERENCES members(sub), csrf TEXT NOT NULL,
    admin INTEGER NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS usage(
    id INTEGER PRIMARY KEY, ts REAL NOT NULL, sub TEXT NOT NULL, key_id INTEGER, endpoint TEXT NOT NULL,
    status INTEGER NOT NULL, stream INTEGER NOT NULL, prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0, reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    queued_s REAL NOT NULL DEFAULT 0, first_s REAL, total_s REAL NOT NULL,
    model TEXT NOT NULL DEFAULT '');
CREATE INDEX IF NOT EXISTS usage_sub_ts ON usage(sub, ts);
CREATE INDEX IF NOT EXISTS usage_ts ON usage(ts);
CREATE TABLE IF NOT EXISTS responses(id TEXT PRIMARY KEY, sub TEXT NOT NULL, ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, ts REAL NOT NULL, sub TEXT, action TEXT NOT NULL);
"""
KEY_PREFIX = 'bjk-'


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def day_start(now=None) -> float:
    """Local midnight before `now`, as epoch seconds."""
    t = time.localtime(now if now is not None else time.time())
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path), isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript(SCHEMA)
        columns = {r['name'] for r in self.all('PRAGMA table_info(members)')}
        if 'member_groups' not in columns:
            self.db.execute("ALTER TABLE members ADD COLUMN member_groups TEXT NOT NULL DEFAULT '[]'")
        if 'can_pause' not in columns:
            self.db.execute('ALTER TABLE members ADD COLUMN can_pause INTEGER NOT NULL DEFAULT 0')
        ucols = {r['name'] for r in self.all('PRAGMA table_info(usage)')}
        if 'model' not in ucols:
            self.db.execute("ALTER TABLE usage ADD COLUMN model TEXT NOT NULL DEFAULT ''")
        self.db.execute('CREATE INDEX IF NOT EXISTS usage_model_ts ON usage(model, ts)')

    def close(self):
        self.db.close()

    def one(self, sql, *args):
        return self.db.execute(sql, args).fetchone()

    def all(self, sql, *args):
        return self.db.execute(sql, args).fetchall()

    # ---- members
    def login(self, sub, email, name, groups=()):
        """Create or refresh a member from what the identity provider says at login (groups included)."""
        now = time.time()
        self.db.execute('INSERT INTO members(sub,email,name,created,last_login,member_groups) VALUES(?,?,?,?,?,?) '
                        'ON CONFLICT(sub) DO UPDATE SET email=excluded.email,name=excluded.name,last_login=excluded.last_login,'
                        'member_groups=excluded.member_groups', (sub, email, name, now, now, json.dumps(list(groups))))
        return self.member(sub)

    def add_member(self, sub, email, name):
        self.db.execute('INSERT INTO members(sub,email,name,created) VALUES(?,?,?,?)', (sub, email, name, time.time()))
        return self.member(sub)

    def member(self, sub):
        return self.one('SELECT * FROM members WHERE sub=?', sub)

    def member_by_email(self, email):
        return self.all('SELECT * FROM members WHERE lower(email)=lower(?)', email)

    def members(self):
        return self.all('SELECT * FROM members ORDER BY lower(name), sub')

    def set_limits(self, sub, max_parallel, daily_tokens, disabled, can_pause):
        """Limits: None = follow the default of the configuration; 0 = no limit. can_pause: may stop the engine."""
        self.db.execute('UPDATE members SET max_parallel=?,daily_tokens=?,disabled=?,can_pause=? WHERE sub=?',
                        (max_parallel, daily_tokens, int(bool(disabled)), int(bool(can_pause)), sub))
        if disabled:
            self.db.execute('DELETE FROM sessions WHERE sub=?', (sub,))

    # ---- keys
    def create_key(self, sub, name):
        token = KEY_PREFIX+secrets.token_urlsafe(32)
        self.db.execute('INSERT INTO keys(sub,hash,hint,name,created) VALUES(?,?,?,?,?)',
                        (sub, digest(token), token[:8]+'…'+token[-4:], name, time.time()))
        return token

    def keys(self, sub):
        return self.all('SELECT * FROM keys WHERE sub=? AND revoked IS NULL ORDER BY created', sub)

    def revoke_key(self, sub, key_id):
        return self.db.execute('UPDATE keys SET revoked=? WHERE id=? AND sub=? AND revoked IS NULL',
                               (time.time(), key_id, sub)).rowcount == 1

    def key_owner(self, token):
        """(key id, member row) of a live key, or None."""
        if not token.startswith(KEY_PREFIX):
            return None
        row = self.one('SELECT id,sub FROM keys WHERE hash=? AND revoked IS NULL', digest(token))
        return (row['id'], self.member(row['sub'])) if row else None

    # ---- browser sessions
    def open_session(self, sub, admin, hours):
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
        self.db.execute('DELETE FROM sessions WHERE expires<?', (time.time(),))
        self.db.execute('INSERT INTO sessions VALUES(?,?,?,?,?)', (digest(token), sub, csrf, int(admin), time.time()+hours*3600))
        return token

    def session(self, token):
        return self.one('SELECT s.csrf,s.admin,m.* FROM sessions s JOIN members m USING(sub) '
                        'WHERE s.hash=? AND s.expires>? AND m.disabled=0', digest(token), time.time())

    def close_session(self, token):
        self.db.execute('DELETE FROM sessions WHERE hash=?', (digest(token),))

    # ---- usage
    def record(self, *, sub, key_id, endpoint, status, stream, prompt=0, completion=0, reasoning=0, queued=0.0, first=None, total=0.0, model=''):
        now = time.time()
        self.db.execute('INSERT INTO usage(ts,sub,key_id,endpoint,status,stream,prompt_tokens,completion_tokens,reasoning_tokens,'
                        'queued_s,first_s,total_s,model) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (now, sub, key_id, endpoint, status, int(stream), prompt, completion, reasoning, queued, first, total, str(model or '')))
        if key_id is not None:
            self.db.execute('UPDATE keys SET last_used=? WHERE id=?', (now, key_id))

    def generated_today(self, sub):
        return self.one('SELECT coalesce(sum(completion_tokens),0) n FROM usage WHERE sub=? AND ts>=?', sub, day_start())['n']

    def totals(self, since, sub=None):
        """Per member: requests and tokens since `since`."""
        where, args = ('WHERE ts>=? AND sub=?', (since, sub)) if sub else ('WHERE ts>=?', (since,))
        rows = self.all('SELECT sub,count(*) requests,sum(prompt_tokens) prompt,sum(completion_tokens) completion,'
                        f'sum(total_s) seconds FROM usage {where} GROUP BY sub', *args)
        return {r['sub']: r for r in rows}

    def overall(self, since):
        return self.one('SELECT count(*) requests,coalesce(sum(prompt_tokens),0) prompt,coalesce(sum(completion_tokens),0) completion,'
                        'count(DISTINCT sub) members,coalesce(sum(status=429),0) refused,coalesce(sum(status>=500),0) failed '
                        'FROM usage WHERE ts>=?', since)

    def days(self, since):
        """Per day, everyone together."""
        return self.all("SELECT date(ts,'unixepoch','localtime') day,count(*) requests,count(DISTINCT sub) members,sum(prompt_tokens) prompt,"
                        'sum(completion_tokens) completion,sum(status=429) refused,sum(status>=500) failed FROM usage WHERE ts>=? '
                        'GROUP BY day ORDER BY day DESC', since)

    def key_counts(self):
        return {r['sub']: r['n'] for r in self.all('SELECT sub,count(*) n FROM keys WHERE revoked IS NULL GROUP BY sub')}

    def revoke_any_key(self, key_id):
        """Administrators: revoke a key whoever owns it; returns the owner."""
        row = self.one('SELECT sub FROM keys WHERE id=? AND revoked IS NULL', key_id)
        if row:
            self.db.execute('UPDATE keys SET revoked=? WHERE id=?', (time.time(), key_id))
        return row['sub'] if row else None

    def by_day(self, since, sub=None):
        where, args = ('WHERE ts>=? AND sub=?', (since, sub)) if sub else ('WHERE ts>=?', (since,))
        return self.all("SELECT date(ts,'unixepoch','localtime') day,sub,count(*) requests,sum(prompt_tokens) prompt,"
                        f'sum(completion_tokens) completion,sum(total_s) seconds FROM usage {where} GROUP BY day,sub ORDER BY day DESC,sub', *args)

    def by_model(self, since, sub=None):
        """Per model totals since `since` (optionally for one member)."""
        where, args = ('WHERE ts>=? AND sub=?', (since, sub)) if sub else ('WHERE ts>=?', (since,))
        return self.all("SELECT coalesce(nullif(model,''), 'sconosciuto') model,count(*) requests,count(DISTINCT sub) members,"
                        'coalesce(sum(prompt_tokens),0) prompt,coalesce(sum(completion_tokens),0) completion,'
                        'coalesce(sum(status=429),0) refused,coalesce(sum(status>=500),0) failed,coalesce(avg(total_s),0) avg_s '
                        f'FROM usage {where} GROUP BY 1 ORDER BY completion DESC, requests DESC', *args)

    def activity_summary(self, now=None):
        """Last completed request and recent burst counts (5, 15, 60 min) so admins can distinguish idle vs bursty use."""
        now = time.time() if now is None else now
        # Rate limits, invalid model IDs and queue timeouts do not use the GPU.
        # A disconnect while waiting has total_s == queued_s. Once admitted, the
        # engine time is measured separately and can be shorter than the wait.
        used = '(status=200 OR (status IN (499,502,503) AND first_s IS NOT NULL) OR (status=499 AND total_s<>queued_s))'
        last = self.one(f'SELECT u.ts,u.sub,u.model,m.name FROM usage u LEFT JOIN members m USING(sub) WHERE {used} ORDER BY ts DESC,u.id DESC LIMIT 1')
        windows = {}
        for mins in (5, 15, 60):
            since = now - mins * 60
            users = self.all(
                f'SELECT u.sub,m.name,count(*) n FROM usage u LEFT JOIN members m USING(sub) WHERE ts>=? AND {used} '
                'GROUP BY u.sub ORDER BY lower(coalesce(m.name,u.sub))',
                since)
            windows[mins] = dict(requests=sum(r['n'] for r in users), members=len(users), names=[r['name'] or r['sub'] for r in users])
        return dict(last_ts=last['ts'] if last else None, last_sub=last['sub'] if last else None,
                    last_name=(last['name'] or last['sub']) if last else None,
                    last_model=(last['model'] or '') if last else '', windows=windows)

    def recent(self, limit, sub=None):
        where, args = ('WHERE u.sub=?', (sub, limit)) if sub else ('', (limit,))
        return self.all(f'SELECT u.*,m.name,k.name key_name FROM usage u LEFT JOIN members m USING(sub) LEFT JOIN keys k ON k.id=u.key_id '
                        f'{where} ORDER BY u.id DESC LIMIT ?', *args)

    # ---- small persistent values, and what was done to the engine
    def state(self, key):
        row = self.one('SELECT value FROM state WHERE key=?', key)
        return row['value'] if row else None

    def set_state(self, key, value):
        self.db.execute('INSERT INTO state VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value', (key, value))

    def set_maintenance(self, member):
        """Maintenance: the API answers only the keys of `member`, who is testing. None ends it."""
        self.set_state('maintenance', json.dumps(dict(sub=member['sub'], name=member['name'], at=time.time()) if member else None))
        self.event(member['sub'] if member else None, 'maintenance-on' if member else 'maintenance-off')

    def event(self, sub, action):
        self.db.execute('INSERT INTO events(ts,sub,action) VALUES(?,?,?)', (time.time(), sub, action))

    def events(self, limit):
        return self.all('SELECT e.ts,e.action,e.sub,m.name FROM events e LEFT JOIN members m USING(sub) ORDER BY e.id DESC LIMIT ?', limit)

    # ---- stored responses (Responses API): only their creator may read, delete or continue them
    def own_response(self, response_id, sub):
        self.db.execute('DELETE FROM responses WHERE ts<?', (time.time()-86400,))
        self.db.execute('INSERT OR IGNORE INTO responses VALUES(?,?,?)', (response_id, sub, time.time()))

    def response_owner(self, response_id):
        row = self.one('SELECT sub FROM responses WHERE id=?', response_id)
        return row['sub'] if row else None
