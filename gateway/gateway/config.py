"""Configuration: one TOML file. Relative paths are taken from the directory of that file."""
import json
import re
import stat
import tomllib
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    host: str
    port: int
    public_url: str          # how browsers and clients reach the gateway, no trailing slash
    engine_url: str          # the engine's API, no trailing slash and no /v1
    engine_key: str
    lanes: int               # generations the engine runs at once
    read_timeout: float      # seconds without a byte from the engine before giving up
    issuer: str
    client_id: str
    client_secret: str
    scopes: str
    admins: frozenset        # e-mail addresses, lower case
    group_claim: str         # dotted path in the userinfo claims that lists the member's groups, e.g. "groups"
    admin_groups: frozenset  # members of these groups are administrators
    group_limits: dict       # group -> {max_parallel, daily_tokens}: defaults for the members of a group
    max_parallel: int        # default per member; 0 = no limit
    daily_tokens: int        # default per member, generated tokens per day; 0 = no limit
    queue_seconds: float     # how long a request waits for a free slot before 429
    keepalive: float         # seconds of silence after which a waiting streaming client gets a comment line; 0 = never
    max_keys: int
    database: Path
    session_hours: float
    idp_hint: str            # Keycloak: alias of the identity provider the login goes straight to ('' = Keycloak's own page)
    title: str               # name of the service in the pages
    about: str               # what the service is, plain text, paragraphs separated by an empty line
    login_label: str
    stop_command: tuple      # engine pause: how to stop, start and observe the engine, and how to see who uses the GPU
    start_command: tuple
    status_command: tuple    # prints the state of the engine's unit as `systemctl is-active` does
    gpu_command: tuple       # prints one line per process using the GPU (nothing = unused)
    idle_minutes: float      # a paused engine restarts when the GPU has been unused this long
    control_interval: float  # seconds between two looks at engine and GPU; 0 = no watcher
    switch_command: tuple = ()   # optional: command with "{model}" placeholder to switch active engine/model
    models: dict = None          # optional: key -> {id, label, note}


def secret(path: Path, what: str) -> str:
    try:
        st = path.stat()
    except OSError as e:
        raise ConfigError(f'{what}: cannot read {path}') from e
    if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise ConfigError(f'{what}: {path} must not be readable by group or others (chmod 600)')
    value = path.read_text().strip()
    if not value:
        raise ConfigError(f'{what}: {path} is empty')
    return value


def load(path) -> Config:
    path = Path(path).resolve()
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f'{path}: {e}') from e
    base = path.parent

    def get(section, key, default=None, kind=str):
        value = raw.get(section, {}).get(key, default)
        if value is None:
            raise ConfigError(f'{path}: [{section}] {key} is required')
        if kind is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if not isinstance(value, kind) or isinstance(value, bool) and kind is not bool:
            raise ConfigError(f'{path}: [{section}] {key} must be {kind.__name__}')
        return value

    def url(section, key):
        value = get(section, key).rstrip('/')
        if not value.startswith(('http://', 'https://')):
            raise ConfigError(f'{path}: [{section}] {key} must start with http:// or https://')
        return value

    known = dict(server={'host', 'port', 'public_url', 'database', 'session_hours'},
                 engine={'url', 'key_file', 'lanes', 'read_timeout'},
                 oidc={'issuer', 'client_id', 'client_secret_file', 'scopes', 'idp_hint'},
                 site={'title', 'about', 'login_label'},
                 control={'stop_command', 'start_command', 'status_command', 'gpu_command', 'switch_command', 'idle_minutes', 'interval_seconds'},
                 access={'admins', 'group_claim', 'admin_groups'},
                 limits={'max_parallel', 'daily_tokens', 'queue_seconds', 'keepalive_seconds', 'max_keys'})
    models = raw.pop('models', {})
    if not isinstance(models, dict) or not all(
            isinstance(k, str) and re.fullmatch(r'[a-z0-9_][a-z0-9_-]{0,31}', k) and isinstance(v, dict)
            and set(v) <= {'id', 'label', 'note'} and isinstance(v.get('id'), str) and v['id'].strip()
            and isinstance(v.get('label'), str) and v['label']
            and (v.get('note') is None or isinstance(v.get('note'), str)) for k, v in models.items()):
        raise ConfigError(f'{path}: [models.KEY] requires id and label (optional note); KEY must be [a-z0-9_-]')
    models = {k: dict(id=v['id'], label=v['label'], note=v.get('note') or '') for k, v in models.items()}
    group_limits = raw.pop('groups', {})
    if not isinstance(group_limits, dict) or not all(
            isinstance(v, dict) and set(v) <= {'max_parallel', 'daily_tokens'}
            and all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in v.values()) for v in group_limits.values()):
        raise ConfigError(f'{path}: [groups.NAME] takes max_parallel and daily_tokens, numbers from 0')
    for section, keys in raw.items():
        extra = set(keys) - known.get(section, set()) if isinstance(keys, dict) and section in known else {section}
        if extra:
            raise ConfigError(f'{path}: unknown setting {sorted(extra)} in [{section}]')
    admins = get('access', 'admins', [], list)
    if not all(isinstance(a, str) and '@' in a for a in admins):
        raise ConfigError(f'{path}: [access] admins must be a list of e-mail addresses')
    admin_groups = get('access', 'admin_groups', [], list)
    if not all(isinstance(g, str) and g for g in admin_groups):
        raise ConfigError(f'{path}: [access] admin_groups must be a list of group names')
    def command(key):
        value = get('control', key, [], list)
        if not all(isinstance(a, str) and a for a in value):
            raise ConfigError(f'{path}: [control] {key} must be a list of strings (program and arguments)')
        return tuple(value)
    cfg = Config(
        host=get('server', 'host', '127.0.0.1'), port=get('server', 'port', 8090, int),
        public_url=url('server', 'public_url'),
        engine_url=url('engine', 'url'),
        engine_key=secret(base/get('engine', 'key_file'), 'engine key'),
        lanes=get('engine', 'lanes', 4, int), read_timeout=get('engine', 'read_timeout', 3600.0, float),
        issuer=url('oidc', 'issuer'), client_id=get('oidc', 'client_id'),
        client_secret=secret(base/get('oidc', 'client_secret_file'), 'OIDC client secret'),
        scopes=get('oidc', 'scopes', 'openid profile email'),
        admins=frozenset(a.lower() for a in admins),
        group_claim=get('access', 'group_claim', 'groups'), admin_groups=frozenset(admin_groups), group_limits=group_limits,
        max_parallel=get('limits', 'max_parallel', 2, int), daily_tokens=get('limits', 'daily_tokens', 0, int),
        queue_seconds=get('limits', 'queue_seconds', 900.0, float), keepalive=get('limits', 'keepalive_seconds', 15.0, float),
        max_keys=get('limits', 'max_keys', 5, int),
        database=base/get('server', 'database', 'gateway.sqlite3'),
        session_hours=get('server', 'session_hours', 12.0, float),
        idp_hint=get('oidc', 'idp_hint', ''),
        title=get('site', 'title', 'Blackjack'), about=get('site', 'about', ''), login_label=get('site', 'login_label', 'Accedi'),
        stop_command=command('stop_command'), start_command=command('start_command'), status_command=command('status_command'),
        gpu_command=command('gpu_command'), idle_minutes=get('control', 'idle_minutes', 30.0, float),
        control_interval=get('control', 'interval_seconds', 15.0, float),
        switch_command=command('switch_command'), models=models)
    if not 1 <= cfg.port < 65536 or cfg.lanes < 1 or min(cfg.max_parallel, cfg.daily_tokens, cfg.max_keys) < 0 \
            or cfg.queue_seconds < 0 or cfg.keepalive < 0 or cfg.read_timeout <= 0 or cfg.session_hours <= 0 or cfg.idle_minutes <= 0 or cfg.control_interval < 0:
        raise ConfigError(f'{path}: a number is out of range')
    if len({bool(cfg.stop_command), bool(cfg.start_command), bool(cfg.status_command)}) != 1:
        raise ConfigError(f'{path}: [control] stop_command, start_command and status_command go together')
    if cfg.switch_command and (not cfg.status_command or len(models) < 2 or
                               not any('{model}' in arg for arg in cfg.switch_command) or
                               len({v['id'] for v in models.values()}) != len(models)):
        raise ConfigError(f'{path}: switching requires engine control, unique model IDs and a {{model}} argument')
    return cfg


def limits(cfg, groups, own_parallel=None, own_daily=None):
    """(generations at once, generated tokens per day) for a member; 0 = no limit. A value set on the member wins;
    otherwise the most generous value among the member's groups that set one; otherwise the general default."""
    def pick(key, own, default):
        if own is not None:
            return own
        values = [cfg.group_limits[g][key] for g in groups if key in cfg.group_limits.get(g, {})]
        if not values:
            return default
        return 0 if 0 in values else max(values)
    return pick('max_parallel', own_parallel, cfg.max_parallel), pick('daily_tokens', own_daily, cfg.daily_tokens)


def member_limits(cfg, member):
    return limits(cfg, json.loads(member['member_groups']), member['max_parallel'], member['daily_tokens'])
