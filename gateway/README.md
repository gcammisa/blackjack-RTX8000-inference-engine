# Blackjack gateway

*[Italiano](README.it.md)*

Puts an OpenAI-compatible service with a single key (the Blackjack engine, or any other) in the hands of the members
of an organisation.

- **Login with the organisation's account**, through OpenID Connect (Keycloak or another provider).
- **Personal API keys.** Each member creates and revokes their own from a web page. The engine's key stays on the
  server.
- **Limits per member**: generations at once and tokens per day, with a default, per-group defaults and a value for
  the single member. A request that cannot start waits in a queue.
- **Usage per member and model**: one row per request with model ID, tokens, times and outcome, never the content.
  Members see their own; administrators see everyone's, live activity and idle time, and set the limits.
- **Lending the GPU and switching models.** Administrators and members with the permission can stop the engine to use
  the card for something else; it comes back by itself when the card has been unused for a while. Administrators can
  also switch between configured engines from the admin page.

One Python process (aiohttp), one SQLite file, nothing else.

```
client ──personal key──▶ gateway ──engine's key──▶ engine (loopback only)
browser ─────login─────▶    │
                            └──▶ OpenID provider
```

## Installing

Python 3.11 or later with `venv`, and systemd for `scripts/start`.

```sh
python3 scripts/setup                 # environment in .venv, pinned packages
scripts/test                          # stand-in engine and provider, no network
mkdir -m 700 data
cp gateway.example.toml data/gateway.toml          # then edit it
( umask 077; cp PATH/TO/engine.key data/engine.key; printf '%s\n' 'CLIENT-SECRET' > data/oidc.secret )
scripts/start                         # unit blackjack-gateway; scripts/stop stops it
```

`data/` holds configuration, secrets and the database, and stays out of Git. The gateway refuses to start if a secret
file is readable by others.

### The client on Keycloak

In the realm, *Clients → Create client*, type OpenID Connect.

| Setting | Value |
|---|---|
| Client ID | the `client_id` of `[oidc]`, for example `blackjack` |
| Client authentication | On; the secret is under *Credentials* and goes in `data/oidc.secret` |
| Authentication flow | *Standard flow* only |
| Valid redirect URIs | `PUBLIC_URL/auth/callback`, exact, no wildcards |

`issuer` is `https://HOST/realms/REALM`. The gateway uses the authorization code flow with PKCE and reads the identity
from the userinfo endpoint: the stable `sub`, plus `email` and `name`.

Everyone with an account in the realm can log in. To restrict access, do it in Keycloak.

**Groups.** For the gateway to know a member's groups, add to the client a *Group Membership* mapper with claim name
`groups`, "Full group path" off and "Add to userinfo" on. Groups do two things: `admin_groups` lists the groups whose
members are administrators of the gateway (or name administrators by e-mail with `admins`), and a `[groups.NAME]`
table gives the members of a group their own default limits. With several groups the most generous value applies; a
limit set on the single member wins over everything. Groups are read at login.

**Straight to the organisation's account.** When Keycloak brokers another provider (Google Workspace, for example),
`idp_hint` with that provider's alias sends the login button straight there. Local Keycloak accounts use the link
under the button.

### Pausing the engine

The `[control]` section of the configuration; without it the feature does not exist. The gateway has no privileges: it
stops, starts and observes the engine with four commands.

| Command | What it must do |
|---|---|
| `stop_command`, `start_command` | stop and start the engine |
| `status_command` | print the engine's state as `systemctl is-active` does |
| `gpu_command` | print one line per process using the GPU, nothing when it is free |

With the engine in a systemd unit, `deploy/` has what lets the gateway act on that unit alone: it writes `stop` or
`start` to a file, and a systemd `.path` unit running as root reacts.

```sh
install -d -o GATEWAY-USER -m 700 data/control
cp deploy/blackjack-engine-control.path deploy/blackjack-engine-control.service /etc/systemd/system/   # adapt paths and unit name
systemctl daemon-reload && systemctl enable --now blackjack-engine-control.path
```

### Switching models

The admin page shows idle time since the last generation, requests over 5, 15 and 60 minutes, and which members have
active or queued work. Usage is grouped by model; older rows recorded before the model column existed keep their totals
under “Senza ID”. Quotas and concurrency limits apply across models.

Enable `switch_command` and the `[models.KEY]` entries in `gateway.example.toml`. Install
`deploy/switch-engine` as a root-owned executable outside gateway-writable directories. Adapt its
checkout, unit and address; it expects the default `endpoint.key` and both releases. Append its
absolute path to `ExecStart` in `blackjack-engine-control.service` and reload systemd. The optional
third argument enables `switch:KEY` in `engine-control`. Only explicitly listed profiles may run.

A confirmed change interrupts running and queued generations. If activity changed since the page
loaded, refresh and check again. Clients receive `503 model_switch` or a final streaming error.
The switcher writes a systemd drop-in, checks readiness and the requested ID, and restores the
previous profile on failure. Cached prefixes are separate; stored Responses IDs expire on restart.

### Network

The gateway speaks HTTP and listens on loopback. Expose it through what your network uses: a TLS reverse proxy, or
`host` on an address only a trusted network reaches. `public_url` is the address members use; with `https://` the
session cookie is marked `Secure`. A reverse proxy must not buffer responses, or streaming arrives in lumps.

The engine must be reachable only by the gateway, and its key given to nobody: whoever holds it bypasses limits and
usage records.

## Using it

**Members** open `PUBLIC_URL`, log in, create a key (shown once) and configure their client with base URL
`PUBLIC_URL/v1` and that key. The guide page (`/guida`) adapts automatically to the active model, showing its ID,
limits, supported modalities, reasoning options, sampling defaults and client examples.

**Administrators** have one page with the state of the engine, what is running and waiting, today's totals, every
member's usage and limits, the trend by day and the last requests. The same from the command line:

```sh
.venv/bin/python -m gateway data/gateway.toml members
.venv/bin/python -m gateway data/gateway.toml limits member@example.org --parallel 0 --daily-tokens 2000000
.venv/bin/python -m gateway data/gateway.toml limits member@example.org --can-pause
.venv/bin/python -m gateway data/gateway.toml usage 30
.venv/bin/python -m gateway data/gateway.toml issue service@example.org     # a key for an account that does not log in
```

## How it behaves

- **Limits.** A request starts if the engine has a free lane and the member is under their number of generations at
  once; otherwise it waits up to `queue_seconds` (15 minutes by default), then gets 429. A freed lane goes to the
  waiting member who is running the fewest generations, so a member without a limit does not jump the queue.
- **Long waits.** A wait can last minutes: every lane busy, the engine reading a very long prompt, or a request that
  holds a lane while the engine makes room for its context ([its queues](../docs/engine.md#conversations-context-and-queues)). To a streaming
  client the gateway opens the response at once and writes a comment line (`: keep-alive`) every `keepalive_seconds`,
  so neither the client nor a proxy closes the connection for inactivity. Once the response is open, a refusal arrives
  as the last event of the stream with an `error` object, not as an HTTP status.
- **Daily quota.** Counts generated tokens since local midnight. It is checked before starting: the request that
  crosses the quota completes, the next one gets 429.
- **Token counts** come from the `usage` field of the engine's answers. For streamed answers the gateway always asks
  the engine for the final usage block and removes it when the client did not ask for it; otherwise requests and
  responses pass through unchanged.
- **Cancelling.** When a client closes the connection the gateway closes the one to the engine, which cancels the
  generation.
- **Paused engine.** Pausing asks for confirmation, stops the engine and from then on every API request gets 503
  `engine_paused`, which names who paused it. While it is paused the gateway watches the GPU: when no process has used
  it for `idle_minutes` in a row (30 by default) it starts the engine again. Who may pause may also bring it back at
  once; loading the weights can take a few minutes. The pause holds across a restart of the gateway.
- **Maintenance.** An administrator (button on the pages, or `python -m gateway CONFIG maintenance EMAIL|off`) closes
  the API to everyone but their own keys, to test an update on the running engine: the others get 503 `maintenance`.
- **Data.** Keys and sessions are stored as SHA-256. Usage rows hold metadata only.

## Code

| | |
|---|---|
| `gateway/proxy.py` | The API side: key, limits, forwarding, usage. |
| `gateway/gate.py` | Who may generate now: lanes, per-member limit, queue. |
| `gateway/control.py` | Pausing, starting and switching the engine. |
| `gateway/web.py` | Pages for members and administrators. |
| `gateway/oidc.py` | OpenID Connect login. |
| `gateway/store.py`, `config.py`, `app.py`, `__main__.py` | Database, configuration, assembly, command line. |
| `deploy/` | systemd units and the scripts that stop, start and switch the engine's unit. |
| `tests/` | End-to-end tests with a stand-in engine and provider. |

All the modules above live in the `gateway/` package directory (so `gateway/proxy.py` is `gateway/gateway/proxy.py`
from the repository root).
