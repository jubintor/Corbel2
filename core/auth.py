"""Signed JWT/OIDC authentication (RS256/JWKS for prod, HS256 for dev) building verified Principals."""

from __future__ import annotations

import ipaddress
import math
import os
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from jwt import InvalidTokenError, PyJWKClient

from core.security import Principal


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    length = len(value)
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _parse_int_env(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit():
        raise ValueError(f"{name} must be an integer >= {minimum}, got {raw!r}.")
    val = int(raw)
    if val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}.")
    return val


def _parse_float_env(name: str, default: float, *, minimum: float = 0.1) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number, got {raw!r}.") from exc
    if math.isnan(val) or math.isinf(val) or val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}.")
    return val


LOCALHOST_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_PLACEHOLDER_MARKERS = (
    "change-me",
    "changeme",
    "replace-me",
    "placeholder",
    "your-secret",
    "dev-only-insecure",
)


class AuthenticationError(PermissionError):
    """Raised when a bearer token is missing, malformed, expired, or has an invalid signature."""


def parse_dev_mode_flag(raw: str | None) -> bool:
    """Parse CORBEL_DEV_MODE consistently with trimming and case normalization."""
    return (raw or "").strip().lower() == "true"


def is_loopback_host(host: str | None) -> bool:
    """Return True only if host is 'localhost' or a valid IPv4/IPv6 loopback address."""
    if not host:
        return False
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned.startswith("::ffff:"):
        cleaned = cleaned[len("::ffff:") :]
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _extract_host_from_bind_spec(spec: str) -> str:
    """Extract host from IPv4:port, [IPv6]:port, bracketless IPv6, or bracketless IPv6:port."""
    s = spec.strip()
    if not s:
        return s

    if s.startswith("["):
        end = s.find("]")
        return s[1:end] if end != -1 else s

    try:
        ipaddress.ip_address(s)
        return s
    except ValueError:
        pass

    if "%" in s and s.count(":") >= 2:
        return s

    if s.count(":") >= 2 and ":" in s:
        host_part, maybe_port = s.rsplit(":", 1)
        if maybe_port.isdigit() and 1 <= len(maybe_port) <= 5:
            try:
                return str(ipaddress.IPv6Address(host_part))
            except ValueError:
                pass
        return s

    if s.count(":") == 1:
        return s.split(":", 1)[0]

    return s
def extract_cli_bind_hosts(argv: Sequence[str] | None = None) -> list[str]:
    """Parse actual --host / -b / --bind flags passed to uvicorn/gunicorn in process argv."""
    args = list(sys.argv[1:] if argv is None else argv)
    hosts: list[str] = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in ("--host", "--bind", "-b") and i + 1 < len(args):
            hosts.append(_extract_host_from_bind_spec(args[i + 1]))
            i += 2
            continue
        for prefix in ("--host=", "--bind=", "-b="):
            if tok.startswith(prefix):
                hosts.append(_extract_host_from_bind_spec(tok[len(prefix) :]))
                break
        i += 1
    return hosts


def assert_dev_mode_safe(
    *,
    dev_mode: bool,
    bind_host: str,
    argv: Sequence[str] | None = None,
) -> None:
    """Refuse startup if CORBEL_DEV_MODE=true on any non-localhost bind address."""
    if not dev_mode:
        return
    if not is_loopback_host(bind_host):
        raise RuntimeError(
            f"Refusing to start: CORBEL_DEV_MODE=true is forbidden when bound to "
            f"non-localhost host '{bind_host}'. Bind to 127.0.0.1/localhost or disable dev mode."
        )
    for cli_host in extract_cli_bind_hosts(argv):
        if not is_loopback_host(cli_host):
            raise RuntimeError(
                f"Refusing to start: CORBEL_DEV_MODE=true is forbidden with CLI bind host "
                f"'{cli_host}' (overrides CORBEL_BIND_HOST='{bind_host}')."
            )


def _validate_hs256_secret(secret: str) -> None:
    """Clear, actionable startup diagnostics for HS256 signing/verification secrets."""
    if not secret:
        raise ValueError(
            "JWT HS256 diagnostic [missing_secret]: CORBEL_JWT_SECRET is empty or unset."
        )
    if len(secret) < 32:
        raise ValueError(
            f"JWT HS256 diagnostic [insufficient_length]: CORBEL_JWT_SECRET is {len(secret)} chars; "
            "must be at least 32 characters."
        )
    lowered = secret.lower()
    for marker in _PLACEHOLDER_MARKERS:
        if marker in lowered:
            raise ValueError(
                f"JWT HS256 diagnostic [placeholder_detected]: CORBEL_JWT_SECRET matches known "
                f"placeholder pattern {marker!r}."
            )
    distinct_chars = len(set(secret))
    if distinct_chars < 10:
        raise ValueError(
            f"JWT HS256 diagnostic [low_character_variety]: CORBEL_JWT_SECRET has insufficient entropy "
            f"(only {distinct_chars} distinct characters; minimum 10 required)."
        )
    entropy = _shannon_entropy(secret)
    if entropy < 3.0:
        raise ValueError(
            f"JWT HS256 diagnostic [low_entropy]: CORBEL_JWT_SECRET Shannon entropy is "
            f"{entropy:.2f} bits/char (minimum 3.00 required)."
        )


class _BoundedJwksResolver:
    """Bounded in-memory JWKS signing-key cache with TTL and timeout controls."""

    def __init__(
        self,
        jwks_url: str,
        *,
        timeout_seconds: float = 5.0,
        cache_ttl_seconds: float = 300.0,
        max_cached_keys: int = 32,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._cache_ttl_seconds = cache_ttl_seconds
        self._max_cached_keys = max(1, max_cached_keys)
        self._client = PyJWKClient(jwks_url, timeout=timeout_seconds)
        # kid -> (expires_at_monotonic, key_obj)
        self._cache: dict[str, tuple[float, Any]] = {}

    def get_key(self, token: str) -> Any:
        now = time.monotonic()
        kid: str | None = None
        try:
            unverified_header = jwt.get_unverified_header(token)
            raw_kid = unverified_header.get("kid")
            if isinstance(raw_kid, str) and raw_kid.strip():
                kid = raw_kid.strip()
        except InvalidTokenError:
            kid = None

        if kid is not None and kid in self._cache:
            exp_at, cached_key = self._cache[kid]
            if exp_at > now:
                return cached_key
            del self._cache[kid]

        key = self._client.get_signing_key_from_jwt(token).key
        if kid is not None:
            if len(self._cache) >= self._max_cached_keys and kid not in self._cache:
                oldest_kid = min(self._cache.items(), key=lambda item: item[1][0])[0]
                del self._cache[oldest_kid]
            self._cache[kid] = (now + self._cache_ttl_seconds, key)
        return key


class JWTAuthenticator:
    """Verifies signed JWTs using RS256 (OIDC JWKS or PEM public key) or HS256 (local/dev)."""

    def __init__(
        self,
        *,
        secret: str | None = None,
        public_key: str | None = None,
        private_key: str | None = None,
        jwks_url: str | None = None,
        issuer: str | None = None,
        audience: str | None = None,
        algorithm: str | None = None,
        tenant_claim: str | None = None,
        scopes_claim: str | None = None,
        required_typ: str | None = None,
        allowed_kids: Sequence[str] | frozenset[str] | set[str] | None = None,
        jwks_timeout_seconds: float | None = None,
        jwks_cache_ttl_seconds: float | None = None,
        jwks_max_cached_keys: int | None = None,
    ) -> None:
        self._algorithm = (
            algorithm or os.getenv("CORBEL_JWT_ALGORITHM", "HS256")
        ).upper()
        self._issuer = issuer or os.getenv("CORBEL_JWT_ISSUER", "corbel-auth")
        self._audience = audience or os.getenv("CORBEL_JWT_AUDIENCE", "corbel-runtime")
        self._tenant_claim = (
            tenant_claim or os.getenv("CORBEL_JWT_TENANT_CLAIM", "tenant_id")
        ).strip()
        self._scopes_claim = (
            scopes_claim or os.getenv("CORBEL_JWT_SCOPES_CLAIM", "scopes")
        ).strip()
        if not self._tenant_claim or not self._scopes_claim:
            raise ValueError("tenant_claim and scopes_claim must be non-empty.")

        raw_typ = required_typ if required_typ is not None else os.getenv("CORBEL_JWT_TYP", "")
        self._required_typ: str | None = raw_typ.strip().upper() or None

        if allowed_kids is not None:
            self._allowed_kids: frozenset[str] | None = frozenset(
                k.strip() for k in allowed_kids if k and k.strip()
            )
        else:
            raw_kids = os.getenv("CORBEL_JWT_ALLOWED_KIDS", "").strip()
            self._allowed_kids = (
                frozenset(k.strip() for k in raw_kids.split(",") if k.strip())
                if raw_kids
                else None
            )

        self._jwks_url = jwks_url or os.getenv("CORBEL_JWKS_URL", "").strip() or None
        self._public_key = public_key or os.getenv("CORBEL_JWT_PUBLIC_KEY", "").strip() or None
        self._private_key = private_key
        self._secret = secret if secret is not None else os.getenv("CORBEL_JWT_SECRET", "")

        timeout_s = (
            jwks_timeout_seconds
            if jwks_timeout_seconds is not None
            else _parse_float_env("CORBEL_JWKS_TIMEOUT_SECONDS", 5.0, minimum=0.1)
        )
        ttl_s = (
            jwks_cache_ttl_seconds
            if jwks_cache_ttl_seconds is not None
            else _parse_float_env("CORBEL_JWKS_CACHE_TTL_SECONDS", 300.0, minimum=1.0)
        )
        max_keys = (
            jwks_max_cached_keys
            if jwks_max_cached_keys is not None
            else _parse_int_env("CORBEL_JWKS_MAX_CACHED_KEYS", 32, minimum=1)
        )

        self._jwks_resolver: _BoundedJwksResolver | None = None
        if self._jwks_url:
            self._jwks_resolver = _BoundedJwksResolver(
                self._jwks_url,
                timeout_seconds=timeout_s,
                cache_ttl_seconds=ttl_s,
                max_cached_keys=max_keys,
            )

        if self._algorithm == "HS256":
            _validate_hs256_secret(self._secret)
        elif self._algorithm == "RS256":
            if not self._jwks_resolver and not self._public_key:
                raise ValueError(
                    "RS256 requires either CORBEL_JWKS_URL or CORBEL_JWT_PUBLIC_KEY."
                )
        else:
            raise ValueError(
                f"Unsupported JWT algorithm '{self._algorithm}'. Use 'RS256' or 'HS256'."
            )

    def issue_token(
        self,
        *,
        tenant_id: str,
        user_id: str,
        scopes: list[str] | set[str] | frozenset[str],
        expires_minutes: int = 60,
        key_id: str | None = None,
    ) -> str:
        """Mint a signed JWT (used by dev token endpoint and automated test suites)."""
        Principal(tenant_id=tenant_id, user_id=user_id, scopes=frozenset(scopes))
        if self._algorithm == "RS256":
            if not self._private_key:
                raise ValueError(
                    "Cannot issue RS256 token without a private_key configured on JWTAuthenticator."
                )
            signing_key: Any = self._private_key
        else:
            signing_key = self._secret
            if not signing_key:
                raise ValueError(
                    f"Cannot issue token under {self._algorithm} without a signing key."
                )

        headers: dict[str, Any] = {}
        if self._required_typ:
            headers["typ"] = self._required_typ
        effective_kid = key_id or (
            next(iter(sorted(self._allowed_kids))) if self._allowed_kids else None
        )
        if effective_kid:
            headers["kid"] = effective_kid

        now = datetime.now(timezone.utc)
        payload: dict[str, Any] = {
            "sub": user_id,
            self._tenant_claim: tenant_id,
            self._scopes_claim: sorted(set(scopes)),
            "iss": self._issuer,
            "aud": self._audience,
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=expires_minutes)).timestamp()),
        }
        return jwt.encode(
            payload,
            signing_key,
            algorithm=self._algorithm,
            headers=headers or None,
        )

    def verify_bearer(self, authorization_header: str | None) -> Principal:
        """Validate Authorization: Bearer <token> and return a verified Principal."""
        if not authorization_header:
            raise AuthenticationError("Missing Authorization header.")
        parts = authorization_header.split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise AuthenticationError("Authorization header must be 'Bearer <token>'.")
        return self.verify_token(parts[1].strip())

    def _validate_header_policy(self, token: str) -> None:
        """Enforce required JWT header `typ` and `kid` allowlist before signature verification."""
        try:
            header = jwt.get_unverified_header(token)
        except InvalidTokenError as exc:
            raise AuthenticationError(f"Malformed JWT header: {exc}") from exc

        if self._required_typ is not None:
            raw_typ = header.get("typ")
            if not isinstance(raw_typ, str) or raw_typ.strip().upper() != self._required_typ:
                raise AuthenticationError(
                    f"JWT header typ {raw_typ!r} does not match required typ {self._required_typ!r}."
                )

        if self._allowed_kids is not None:
            raw_kid = header.get("kid")
            if not isinstance(raw_kid, str) or raw_kid.strip() not in self._allowed_kids:
                raise AuthenticationError(
                    f"JWT header kid {raw_kid!r} is not in allowed key IDs."
                )

    def _resolve_verification_key(self, token: str) -> Any:
        if self._algorithm == "HS256":
            return self._secret
        if self._jwks_resolver is not None:
            return self._jwks_resolver.get_key(token)
        return self._public_key

    def verify_token(self, token: str) -> Principal:
        """Decode and validate a JWT header policy, signature, issuer, audience, and expiry."""
        self._validate_header_policy(token)
        try:
            key = self._resolve_verification_key(token)
            claims = jwt.decode(
                token,
                key,
                algorithms=[self._algorithm],
                issuer=self._issuer,
                audience=self._audience,
                options={
                    "require": [
                        "sub",
                        self._tenant_claim,
                        self._scopes_claim,
                        "exp",
                        "iss",
                        "aud",
                    ]
                },
            )
        except AuthenticationError:
            raise
        except InvalidTokenError as exc:
            raise AuthenticationError(f"Invalid or expired JWT: {exc}") from exc
        except Exception as exc:
            raise AuthenticationError(f"JWT key resolution failed: {exc}") from exc

        raw_scopes = claims.get(self._scopes_claim)
        if isinstance(raw_scopes, str):
            scope_set = frozenset(s for s in raw_scopes.split() if s)
        elif isinstance(raw_scopes, list) and all(isinstance(s, str) for s in raw_scopes):
            scope_set = frozenset(raw_scopes)
        else:
            raise AuthenticationError(
                f"JWT '{self._scopes_claim}' claim must be a list of strings or space-delimited string."
            )

        try:
            return Principal(
                tenant_id=str(claims[self._tenant_claim]),
                user_id=str(claims["sub"]),
                scopes=scope_set,
            )
        except ValueError as exc:
            raise AuthenticationError(f"Invalid Principal claims in JWT: {exc}") from exc
