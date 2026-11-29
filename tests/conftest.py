"""Load the plugin directory as a package (its folder name has a hyphen) and fake the HTTP layer."""

import importlib.util
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "levanto_plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
plugin = importlib.util.module_from_spec(_spec)
sys.modules["levanto_plugin"] = plugin
_spec.loader.exec_module(plugin)

from levanto_plugin import guard, sage, tools  # noqa: E402


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeHTTP:
    """Records requests; answers from a queue of (status, body) or exceptions."""

    def __init__(self):
        self.requests = []
        self.replies = []

    def reply(self, body, status=200):
        self.replies.append((status, body))
        return self

    def raise_(self, exc):
        self.replies.append(exc)
        return self

    def __call__(self, request, timeout):
        self.requests.append({
            "url": request.full_url,
            "headers": dict(request.header_items()),
            "body": json.loads(request.data),
            "timeout": timeout,
        })
        r = self.replies.pop(0) if self.replies else (200, {})
        if isinstance(r, Exception):
            raise r
        status, body = r
        data = json.dumps(body).encode() if not isinstance(body, bytes) else body
        if status >= 400:
            raise urllib.error.HTTPError(request.full_url, status, "error", {}, io.BytesIO(data))
        return _Response(data)


@pytest.fixture
def http(monkeypatch):
    fake = FakeHTTP()
    monkeypatch.setattr(sage, "opener", fake)
    monkeypatch.setattr(sage, "get_key", lambda: "test-key")
    monkeypatch.setattr(sage.time, "sleep", lambda s: None)
    return fake


@pytest.fixture
def settings():
    return {}


@pytest.fixture
def g(settings):
    return guard.Guard(lambda key, default=None: settings.get(key, default))
