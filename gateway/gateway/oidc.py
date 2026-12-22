"""OpenID Connect login against Keycloak (or any provider): authorization code flow with PKCE, confidential
client. The member's identity is read from the userinfo endpoint with the access token the provider handed us
directly, so no token signature has to be verified here."""
import base64
import hashlib
import secrets
import time
from urllib.parse import urlencode

import aiohttp


class LoginError(Exception):
    pass


class OIDC:
    def __init__(self, cfg, http):
        self.cfg, self.http = cfg, http
        self.meta = None
        self.pending = {}        # state -> (verifier, expires)

    @property
    def redirect_uri(self):
        return self.cfg.public_url+'/auth/callback'

    async def discover(self):
        if self.meta is None:
            url = self.cfg.issuer+'/.well-known/openid-configuration'
            try:
                async with self.http.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
                    meta = await r.json(content_type=None) if r.status == 200 else None
            except (aiohttp.ClientError, TimeoutError, ValueError) as e:
                raise LoginError(f'identity provider unreachable: {url}') from e
            need = ('authorization_endpoint', 'token_endpoint', 'userinfo_endpoint')
            if not isinstance(meta, dict) or meta.get('issuer', '').rstrip('/') != self.cfg.issuer or not all(meta.get(k) for k in need):
                raise LoginError(f'unexpected discovery document at {url}')
            self.meta = meta
        return self.meta

    async def begin(self, direct=False):
        """URL to send the browser to. direct: the provider's own login page even when a hint is configured."""
        meta = await self.discover()
        now = time.time()
        self.pending = {s: v for s, v in self.pending.items() if v[1] > now}
        if len(self.pending) > 1000:
            raise LoginError('too many logins in progress')
        state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(48)
        self.pending[state] = (verifier, now+600)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b'=').decode()
        query = dict(response_type='code', client_id=self.cfg.client_id, redirect_uri=self.redirect_uri, scope=self.cfg.scopes,
                     state=state, code_challenge=challenge, code_challenge_method='S256')
        if self.cfg.idp_hint and not direct:
            query['kc_idp_hint'] = self.cfg.idp_hint
        return meta['authorization_endpoint']+'?'+urlencode(query)

    async def finish(self, state, code):
        """Claims of the member who just logged in."""
        verifier, expires = self.pending.pop(state, (None, 0))
        if verifier is None or expires < time.time() or not code:
            raise LoginError('login expired or not started here: try again')
        meta = await self.discover()
        form = dict(grant_type='authorization_code', code=code, redirect_uri=self.redirect_uri, code_verifier=verifier,
                    client_id=self.cfg.client_id, client_secret=self.cfg.client_secret)
        try:
            limit = aiohttp.ClientTimeout(total=15)
            async with self.http.post(meta['token_endpoint'], data=form, timeout=limit) as r:
                token = await r.json(content_type=None) if r.status == 200 else None
            if not isinstance(token, dict) or not isinstance(token.get('access_token'), str):
                raise LoginError('the identity provider refused the login')
            async with self.http.get(meta['userinfo_endpoint'], headers={'Authorization': 'Bearer '+token['access_token']}, timeout=limit) as r:
                claims = await r.json(content_type=None) if r.status == 200 else None
        except (aiohttp.ClientError, TimeoutError, ValueError) as e:
            print(f'login: {type(e).__name__} while talking to the identity provider', flush=True)
            raise LoginError('identity provider unreachable') from e
        if not isinstance(claims, dict) or not isinstance(claims.get('sub'), str) or not claims['sub']:
            raise LoginError('the identity provider returned no identity')
        return claims


def claim(claims, path):
    """Value at a dotted path, e.g. realm_access.roles."""
    for part in path.split('.'):
        claims = claims.get(part) if isinstance(claims, dict) else None
    return claims


def groups_of(cfg, claims):
    """Names of the member's groups, without the leading slash of a full path."""
    value = claim(claims, cfg.group_claim) if cfg.group_claim else None
    value = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    return sorted({g.lstrip('/') for g in value if isinstance(g, str) and g.strip('/')})


def is_admin(cfg, claims):
    if str(claims.get('email', '')).lower() in cfg.admins and claims.get('email_verified', True) is not False:
        return True
    return bool(cfg.admin_groups.intersection(groups_of(cfg, claims)))
