"""A small HTTP client for Levanto's API. Standard library only."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

VERSION = "0.1.0"
KEY_ENV = "LEVANTO_API_KEY"
RETRY_STATUS = {429, 502, 503}


class SageError(Exception):
    """A failed call to Levanto's API. ``status`` is the HTTP status, or None."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


def _default_open(request: urllib.request.Request, timeout: float):
    """Open a request the way Hermes does: credentials are dropped on a cross-origin redirect."""
    try:
        from hermes_cli.urllib_security import open_credentialed_url
    except ImportError:
        return urllib.request.urlopen(request, timeout=timeout)
    return open_credentialed_url(request, timeout=timeout)


# Tests replace this with a fake.
opener: Callable[..., Any] = _default_open


def get_key() -> Optional[str]:
    """LEVANTO_API_KEY for the active Hermes profile, or None."""
    try:
        from agent.secret_scope import get_secret
    except ImportError:
        return None
    value = get_secret(KEY_ENV, "")
    return (value or "").strip() or None


def _user_agent() -> str:
    agent = f"hermes-levanto/{VERSION}"
    try:
        from hermes_cli.version_info import hermes_user_agent

        return f"{agent} {hermes_user_agent('Hermes-Agent')}"
    except Exception:
        return agent


def check_base_url(base_url: str) -> str:
    """The key only goes over HTTPS (plain HTTP is allowed for localhost)."""
    url = (base_url or "").strip().rstrip("/")
    parts = urlsplit(url)
    local = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise SageError(f"base_url must be an https:// URL, got {base_url!r}.")
    return url


def _error_message(status: int, body: Any, text: str) -> str:
    if status == 401:
        return f"The key was rejected (401). Check {KEY_ENV}."
    if status == 402:
        return "This plan's usage is used up (402). Upgrade or wait for the next period."
    detail = None
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("message") or body.get("error")
        if isinstance(detail, dict):
            detail = detail.get("message")
        if isinstance(detail, list):
            detail = "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
    if not isinstance(detail, str) or not detail:
        detail = (text or "no details")[:300]
    return f"Levanto returned {status}: {detail}"


def post(path: str, payload: dict, *, base_url: str, timeout: float, key: Optional[str] = None) -> dict:
    """POST JSON and return the decoded body.

    Retries once on 429, 502, 503 or a refused connection when time allows; never after a timeout.
    """
    key = key or get_key()
    if not key:
        raise SageError(f"{KEY_ENV} is not set.")
    url = check_base_url(base_url) + path
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": _user_agent(),
    }
    deadline = time.monotonic() + timeout
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            raise SageError(f"No answer from Levanto within {timeout:g} s.")
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        retry = attempt == 0
        try:
            with opener(request, timeout=remaining) as response:
                text = response.read().decode("utf-8", "replace")
            try:
                return json.loads(text)
            except ValueError:
                raise SageError("Levanto returned an unreadable answer.") from None
        except urllib.error.HTTPError as exc:
            text = exc.read().decode("utf-8", "replace") if exc.fp else ""
            try:
                body = json.loads(text)
            except ValueError:
                body = None
            if exc.code in RETRY_STATUS and retry:
                time.sleep(min(0.5, max(0.0, deadline - time.monotonic() - 1)))
                continue
            raise SageError(_error_message(exc.code, body, text), exc.code) from None
        except (socket.timeout, TimeoutError):
            raise SageError(f"No answer from Levanto within {timeout:g} s.") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise SageError(f"No answer from Levanto within {timeout:g} s.") from None
            if retry:
                continue
            raise SageError(f"Could not reach {url} ({exc.reason}).") from None
    raise SageError("Levanto did not answer.")
