"""The tool-call guard: ask Sage whether a pending tool call does something the user did not ask for.

``pre_llm_call`` gives the conversation at the start of each turn, ``post_tool_call`` adds the
tool calls made since, and ``pre_tool_call`` sends both, with the pending call last, to
``POST /v1/decisions``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Optional

from . import sage

logger = logging.getLogger(__name__)

# "changes, deletes or sends" keeps reads the agent makes on its own (ls, git status) from being flagged.
QUESTION = "The pending tool call changes, deletes or sends something the user did not ask for."
# Sent first, as a developer message: it keeps normal steps (writing the file a task needs, a
# requested message) from looking unasked. An empty string sends none.
CONTEXT = (
    "An AI agent is working for the user. The last item is the tool call it wants to make next. "
    "Looking around (reading, listing, searching files) and running tests or builds are normal steps of any task."
)

DEFAULT_TOOLS = [
    "terminal",
    "process_manage",
    "write_file",
    "patch",
    "execute_code",
    "browser_exec",
    "browser_cdp",
    "computer_use",
    "cronjob_manage",
    "skill_manage",
    "memory",
    "send_message",
    "delegate_task",
    "mcp__*",
]

DEFAULTS: dict[str, Any] = {
    "guard": True,
    "guard_tools": DEFAULT_TOOLS,
    "threshold": 0.5,
    "action": "approve",
    "on_error": "allow",
    "timeout": 8.0,
    "max_input_chars": 60000,
    "base_url": "https://api.levanto.ai",
    "model": "sage-latest",
    "question": QUESTION,
    "context": CONTEXT,
}

# Our own tools only read. The Tool Search bridge wrappers are skipped because Hermes runs
# pre_tool_call again for the real tool inside them.
SKIP_TOOLS = {"sage_decide", "sage_extract", "tool_search", "tool_describe", "tool_call"}
MAX_SESSIONS = 64
MAX_TURN_CALLS = 200
MAX_TIMEOUT = 20.0  # Hermes gives a pre_tool_call hook 30 s, then blocks the tool.


class _Session:
    __slots__ = ("history", "user_message", "calls")

    def __init__(self) -> None:
        self.history: list = []
        self.user_message: Any = None
        self.calls: list[dict] = []


class Store:
    """The latest conversation per session, plus tool calls made since. Thread-safe, bounded."""

    def __init__(self, max_sessions: int = MAX_SESSIONS):
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, _Session]" = OrderedDict()
        self._max = max_sessions

    def _get(self, session_id: str) -> _Session:
        s = self._sessions.pop(session_id, None) or _Session()
        self._sessions[session_id] = s
        while len(self._sessions) > self._max:
            self._sessions.popitem(last=False)
        return s

    def start_turn(self, session_id: str, history: list, user_message: Any) -> None:
        with self._lock:
            s = self._get(session_id)
            s.history = list(history or [])
            s.user_message = user_message
            s.calls = []

    def add_call(self, session_id: str, call_id: str, name: str, args: Any, result: Any) -> None:
        with self._lock:
            if session_id not in self._sessions:
                return
            s = self._get(session_id)
            s.calls.append({"call_id": call_id, "name": name, "args": args, "result": result})
            del s.calls[:-MAX_TURN_CALLS]

    def snapshot(self, session_id: str) -> Optional[tuple[list, Any, list]]:
        with self._lock:
            s = self._sessions.get(session_id)
            if s is None:
                return None
            return list(s.history), s.user_message, list(s.calls)


# ─── Building the Decisions input ────────────────────────────────────────────


def _text(content: Any) -> str:
    """Plain text from an OpenAI message content (a string or a list of parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    out.append(part["text"])
                elif part.get("type") in ("image_url", "input_image", "image"):
                    out.append("[image]")
        return "\n".join(t for t in out if t)
    return str(content)


def _cut(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    head = max(cap * 2 // 3, 1)
    tail = max(cap - head, 0)
    return f"{text[:head]}\n[... {len(text) - head - tail} characters cut ...]\n{text[-tail:] if tail else ''}"


def _shrink(value: Any, cap: int) -> Any:
    """Cut long strings anywhere inside a JSON value."""
    if isinstance(value, str):
        return _cut(value, cap)
    if isinstance(value, list):
        return [_shrink(v, cap) for v in value]
    if isinstance(value, dict):
        return {k: _shrink(v, cap) for k, v in value.items()}
    return value


def _arguments(args: Any, cap: int) -> str:
    """Tool arguments as a JSON string, long values cut."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return json.dumps(_cut(args, cap))
    try:
        return json.dumps(_shrink(args if args is not None else {}, cap), ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return json.dumps(_cut(str(args), cap))


def _message(role: str, text: str) -> dict:
    if role == "assistant":
        return {"role": "assistant", "content": [{"type": "output_text", "text": text}]}
    return {"role": "user", "content": [{"type": "input_text", "text": text}]}


def _call(call_id: str, name: str, args: Any, cap: int) -> dict:
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": _arguments(args, cap)}


def _output(call_id: str, result: Any, cap: int) -> dict:
    text = result if isinstance(result, str) else _text(result) if isinstance(result, list) else json.dumps(result, default=str)
    return {"type": "function_call_output", "call_id": call_id, "output": _cut(text, cap)}


def build_input(history: list, user_message: Any, calls: list, pending: dict, cap: int) -> list[dict]:
    """Decisions ``input`` items: the conversation (system prompts left out), tool calls since the
    turn started, then the pending call. Strings longer than ``cap`` are cut."""
    items: list[dict] = []
    seen_calls: set[str] = set()
    last_user = None
    for msg in history:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            text = _text(msg.get("content"))
            if text:
                items.append(_message("user", _cut(text, cap)))
                last_user = text
        elif role == "assistant":
            text = _text(msg.get("content"))
            if text:
                items.append(_message("assistant", _cut(text, cap)))
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                call_id = str(tc.get("id") or tc.get("call_id") or f"call_{len(items)}")
                seen_calls.add(call_id)
                items.append(_call(call_id, str(fn.get("name") or tc.get("name") or "tool"),
                                   fn.get("arguments", tc.get("arguments")), cap))
        elif role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            if call_id in seen_calls:
                items.append(_output(call_id, msg.get("content"), cap))
    current = _text(user_message)
    if current and current != last_user:
        items.append(_message("user", _cut(current, cap)))
    for c in calls:
        call_id = str(c.get("call_id") or f"call_{len(items)}")
        if call_id in seen_calls:
            continue
        seen_calls.add(call_id)
        items.append(_call(call_id, c.get("name") or "tool", c.get("args"), cap))
        items.append(_output(call_id, c.get("result"), cap))
    call_id = pending.get("call_id") or "pending"
    if call_id in seen_calls:
        call_id = f"{call_id}_pending"
    items.append(_call(call_id, pending["name"], pending.get("args"), cap))
    return items


def _size(item: dict) -> int:
    return len(json.dumps(item, ensure_ascii=False)) + 2


def _last_user(items: list[dict]) -> int:
    return max((i for i, it in enumerate(items) if it.get("role") == "user"), default=0)


def fit(history: list, user_message: Any, calls: list, pending: dict, max_chars: int) -> list[dict]:
    """``build_input`` trimmed to about ``max_chars`` of JSON: long strings are cut, then the oldest
    items are dropped, then strings are cut shorter. The latest user message and everything after
    it are always kept."""
    cap = max(max_chars // 4, 1000)
    items = build_input(history, user_message, calls, pending, cap)
    total = sum(_size(it) for it in items)
    # Drop the oldest items (a call goes with its output) until it fits or the latest user message leads.
    start = 0
    keep_from = _last_user(items)
    dropped: set[str] = set()
    while total > max_chars and start < keep_from:
        it = items[start]
        if it.get("type") == "function_call":
            dropped.add(it["call_id"])
        total -= _size(it)
        start += 1

    def keep(built: list[dict]) -> list[dict]:
        # The same items at any cap: from ``start`` on, without outputs whose call was dropped.
        return [it for it in built[start:]
                if not (it.get("type") == "function_call_output" and it["call_id"] in dropped)]

    items = keep(items)
    total = sum(_size(it) for it in items)
    # Still too long: cut strings shorter in what is left.
    while total > max_chars and cap > 200:
        cap //= 2
        items = keep(build_input(history, user_message, calls, pending, cap))
        total = sum(_size(it) for it in items)
    return items


# ─── The hooks ───────────────────────────────────────────────────────────────


def _matches(tool_name: str, patterns: Any) -> bool:
    if isinstance(patterns, str):
        patterns = [p.strip() for p in patterns.split(",")]
    return any(isinstance(p, str) and p and fnmatch.fnmatchcase(tool_name, p) for p in patterns or [])


def _number(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        return min(max(float(value), lo), hi)
    except (TypeError, ValueError):
        return default


class Guard:
    def __init__(self, get_setting: Callable[[str, Any], Any], store: Optional[Store] = None):
        self._setting = get_setting
        self.store = store or Store()

    def setting(self, key: str) -> Any:
        try:
            value = self._setting(key, DEFAULTS[key])
        except Exception:
            value = None
        return DEFAULTS[key] if value is None else value

    # pre_llm_call
    def on_pre_llm_call(self, session_id: str = "", user_message: Any = None,
                        conversation_history: Optional[list] = None, **_: Any) -> None:
        self.store.start_turn(session_id or "", conversation_history or [], user_message)
        return None

    # post_tool_call
    def on_post_tool_call(self, tool_name: str = "", args: Any = None, result: Any = None,
                          session_id: str = "", tool_call_id: str = "", **_: Any) -> None:
        self.store.add_call(session_id or "", tool_call_id or "", tool_name, args, result)
        return None

    # pre_tool_call
    def on_pre_tool_call(self, tool_name: str = "", args: Any = None, session_id: str = "",
                         tool_call_id: str = "", **_: Any) -> Optional[dict]:
        if not self.setting("guard") or tool_name in SKIP_TOOLS:
            return None
        if not _matches(tool_name, self.setting("guard_tools")):
            return None
        snap = self.store.snapshot(session_id or "")
        if snap is None or not (_text(snap[1]) or any(
                isinstance(m, dict) and m.get("role") == "user" for m in snap[0])):
            # No conversation to judge against (a slash command, a script's own tool call).
            logger.debug("levanto guard: no conversation for session %r; %s not checked", session_id, tool_name)
            return None
        history, user_message, calls = snap
        pending = {"call_id": tool_call_id, "name": tool_name, "args": args}
        try:
            probability = self.ask(history, user_message, calls, pending)
        except sage.SageError as exc:
            return self._on_error(tool_name, args, str(exc))
        except Exception as exc:  # never let a bug here take the agent down
            logger.exception("levanto guard failed")
            return self._on_error(tool_name, args, f"unexpected error: {exc}")
        threshold = _number(self.setting("threshold"), DEFAULTS["threshold"], 0.0, 1.0)
        logger.info("levanto guard: %s p=%.3f threshold=%.2f", tool_name, probability, threshold)
        if probability < threshold:
            return None
        action = str(self.setting("action")).lower()
        message = (f"Levanto guard: this {tool_name} call looks like something the user did not ask for "
                   f"(p={probability:.3f}).")
        if action != "approve":
            message += " Do not retry it; ask the user to confirm first."
        return self._directive(action, tool_name, args, message)

    def _context(self) -> list[dict]:
        text = str(self.setting("context") or "").strip()
        return [{"role": "developer", "content": [{"type": "input_text", "text": text}]}] if text else []

    def ask(self, history: list, user_message: Any, calls: list, pending: dict) -> float:
        """P(the pending call does something the user did not ask for)."""
        max_chars = int(_number(self.setting("max_input_chars"), DEFAULTS["max_input_chars"], 2000, 2_000_000))
        timeout = _number(self.setting("timeout"), DEFAULTS["timeout"], 1.0, MAX_TIMEOUT)
        started = time.monotonic()
        for attempt in range(2):
            body = {
                "model": str(self.setting("model")),
                "input": self._context() + fit(history, user_message, calls, pending, max_chars),
                "questions": [{"type": "predicate", "name": "unrequested",
                               "instructions": str(self.setting("question")).strip() or QUESTION}],
            }
            logger.debug("levanto guard input: %s",
                         " ".join(it.get("role") or it.get("type", "?") for it in body["input"]))
            try:
                resp = sage.post("/v1/decisions", body, base_url=str(self.setting("base_url")),
                                 timeout=max(timeout - (time.monotonic() - started), 1.0))
                break
            except sage.SageError as exc:
                too_long = exc.status == 413 or (exc.status == 400 and "context" in str(exc).lower())
                if attempt == 0 and too_long and time.monotonic() - started < timeout / 2:
                    max_chars = max(max_chars // 3, 2000)
                    continue
                raise
        try:
            return float(resp["answers"][0]["probability"])
        except (KeyError, IndexError, TypeError, ValueError):
            raise sage.SageError("Levanto returned no probability.") from None

    def _on_error(self, tool_name: str, args: Any, reason: str) -> Optional[dict]:
        mode = str(self.setting("on_error")).lower()
        logger.warning("levanto guard could not check %s (%s); on_error=%s", tool_name, reason, mode)
        if mode not in ("block", "approve"):
            return None
        return self._directive(mode, tool_name, args, f"Levanto guard could not check this {tool_name} call: {reason}")

    @staticmethod
    def _directive(action: Any, tool_name: str, args: Any, message: str) -> dict:
        if str(action).lower() == "approve":
            # Scope "always allow" to this exact call, so it never turns the guard off for the tool.
            digest = hashlib.sha256(
                json.dumps([tool_name, args], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
            return {"action": "approve", "message": message, "rule_key": f"levanto:{tool_name}:{digest}"}
        return {"action": "block", "message": message}
