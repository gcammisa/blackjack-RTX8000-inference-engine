"""usage: python -m gateway CONFIG.toml [serve]
       python -m gateway CONFIG.toml members
       python -m gateway CONFIG.toml limits EMAIL [--parallel N|default] [--daily-tokens N|default] [--disable|--enable]
                                                 [--can-pause|--no-pause]
       python -m gateway CONFIG.toml usage [DAYS]
       python -m gateway CONFIG.toml issue EMAIL [KEY_NAME]
       python -m gateway CONFIG.toml maintenance EMAIL|off
maintenance: the API answers only the keys of that member, everyone else gets 503 `maintenance`; takes effect at once.
issue: a key for an account that does not log in through the identity provider (a service, a test).
Limits: 0 means no limit, "default" follows the configuration."""
import argparse
import json
import sys
import time

from aiohttp import web

from .app import build
from .config import ConfigError, limits, load
from .store import Store


def main():
    p = argparse.ArgumentParser(prog='python -m gateway', description='Blackjack gateway')
    p.add_argument('config')
    sub = p.add_subparsers(dest='command')
    sub.add_parser('serve')
    sub.add_parser('members')
    lim = sub.add_parser('limits')
    lim.add_argument('email')
    lim.add_argument('--parallel')
    lim.add_argument('--daily-tokens')
    lim.add_argument('--disable', action='store_true')
    lim.add_argument('--enable', action='store_true')
    lim.add_argument('--can-pause', action='store_true')
    lim.add_argument('--no-pause', action='store_true')
    iss = sub.add_parser('issue')
    iss.add_argument('email')
    iss.add_argument('name', nargs='?', default='chiave')
    sub.add_parser('maintenance').add_argument('who')
    use = sub.add_parser('usage')
    use.add_argument('days', nargs='?', type=int, default=30)
    a = p.parse_args()
    try:
        cfg = load(a.config)
    except ConfigError as e:
        sys.exit(str(e))
    if a.command in (None, 'serve'):
        web.run_app(build(cfg), host=cfg.host, port=cfg.port, access_log=None, handler_cancellation=True)
        return
    store = Store(cfg.database)
    show = lambda value, default: f'{default or "no limit"} (default)' if value is None else ('no limit' if value == 0 else str(value))
    if a.command == 'members':
        for m in store.members():
            parallel, daily = limits(cfg, json.loads(m['member_groups']))
            print(f'{m["email"] or m["sub"]:40} parallel {show(m["max_parallel"], parallel):14} daily tokens '
                  f'{show(m["daily_tokens"], daily):14} keys {len(store.keys(m["sub"]))}{"  DISABLED" if m["disabled"] else ""}')
    elif a.command == 'limits':
        found = store.member_by_email(a.email)
        if len(found) != 1:
            sys.exit(f'{len(found)} members with e-mail {a.email} (a member appears after their first login)')
        m = found[0]
        def value(text, current):
            if text is None:
                return current
            if text == 'default':
                return None
            if not text.isdigit():
                sys.exit('a limit is a number, 0 for no limit, or "default"')
            return int(text)
        disabled = True if a.disable else False if a.enable else bool(m['disabled'])
        can_pause = True if a.can_pause else False if a.no_pause else bool(m['can_pause'])
        store.set_limits(m['sub'], value(a.parallel, m['max_parallel']), value(a.daily_tokens, m['daily_tokens']), disabled, can_pause)
        m = store.member(m['sub'])
        parallel, daily = limits(cfg, json.loads(m['member_groups']))
        print(f'{m["email"]}: parallel {show(m["max_parallel"], parallel)}, daily tokens {show(m["daily_tokens"], daily)}'
              f'{", may pause the engine" if m["can_pause"] else ""}{", DISABLED" if m["disabled"] else ""}')
    elif a.command == 'issue':
        found = store.member_by_email(a.email)
        if len(found) > 1:
            sys.exit(f'{len(found)} members with e-mail {a.email}')
        m = found[0] if found else store.add_member('local:'+a.email.lower(), a.email, a.email)
        print(store.create_key(m['sub'], a.name))
    elif a.command == 'maintenance':
        found = [] if a.who == 'off' else store.member_by_email(a.who)
        if a.who != 'off' and len(found) != 1:
            sys.exit(f'{len(found)} members with e-mail {a.who}')
        store.set_maintenance(found[0] if found else None)
        print('maintenance: only the keys of '+found[0]['email'] if found else 'maintenance ended')
    elif a.command == 'usage':
        names = {m['sub']: m['email'] or m['sub'] for m in store.members()}
        rows = sorted(store.totals(time.time()-a.days*86400).values(), key=lambda r: -r['completion'])
        print(f'{"member":40} {"requests":>9} {"read":>13} {"generated":>13}')
        for r in rows:
            print(f'{names.get(r["sub"], r["sub"]):40} {r["requests"]:9} {r["prompt"]:13} {r["completion"]:13}')
    store.close()


if __name__ == '__main__':
    main()
