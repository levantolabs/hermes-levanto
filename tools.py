"""Sage as tools for the agent: sage_decide (POST /decide), sage_extract (POST /v1/extract) and
sage_extract_batch (POST /v1/extract/batch)."""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Callable

from . import sage

KINDS = ["yesno", "choice", "scale", "sort", "tags"]
FIELD_TYPES = ["text", "integer", "decimal", "money", "date", "time", "datetime", "duration"]
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_IMAGE_BYTES = 4 * 1024 * 1024

DECIDE_SCHEMA = {
    "name": "sage_decide",
    "description": (
        "Answer a question about content with a typed decision from Levanto Sage, fast and with a probability. kind:\n"
        "- yesno: answer yes, no or null, and probability (of yes).\n"
        "- choice: one of options (2 to 256, 20 with an image); chosen is null when too close to call.\n"
        "- scale: levels (2 to 26 whole numbers, each described); returns expectation and confidence.\n"
        "- sort: orders items best first by the instructions; returns sorted ids.\n"
        "- tags: which tags apply (1 to 120); each has applies true, false or null.\n"
        "Put the rule in instructions and the facts in content. To judge an image, pass its path as file. "
        "null means not sure: never read it as no."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": KINDS},
            "instructions": {"type": "string", "description": "The question or rule."},
            "content": {"type": "string", "description": "The text to judge (not for sort). With file: context for the image."},
            "file": {"type": "string", "description": "Path to a PNG, JPEG or WebP image to judge, up to 4 MB (not for sort)."},
            "options": {
                "type": "array",
                "description": "choice only.",
                "items": {
                    "type": "object",
                    "properties": {"option": {"type": "string"}, "description": {"type": "string"}},
                    "required": ["option"],
                },
            },
            "levels": {
                "type": "array",
                "description": "scale only, e.g. 1 to 5.",
                "items": {
                    "type": "object",
                    "properties": {"level": {"type": "integer"}, "description": {"type": "string"}},
                    "required": ["level", "description"],
                },
            },
            "tags": {
                "type": "array",
                "description": "tags only. name: the label plus one line of meaning.",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "name": {"type": "string"}},
                    "required": ["id"],
                },
            },
            "items": {
                "type": "array",
                "description": "sort only: the things to order (2 to 120).",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["id", "content"],
                },
            },
        },
        "required": ["kind", "instructions"],
    },
}

EXTRACT_SCHEMA = {
    "name": "sage_extract",
    "description": (
        "Pull typed values out of a document with Levanto Sage. fields maps each name to a description "
        "(\"\" if the name says it all), to {\"type\", \"definition\"}, or to a one-item list of either for every "
        "mention. Types: " + ", ".join(FIELD_TYPES) + ". Returns values (null when the document doesn't state it "
        "or Sage isn't sure) and, per field, the source text and probability. Values come only from what the "
        "text states: extract the parts and compute yourself."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The document text."},
            "fields": {
                "type": "object",
                "description": "Field name -> description, {type, definition}, or a one-item list. Up to 64.",
                "additionalProperties": {
                    "anyOf": [
                        {"type": "string"},
                        {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string", "enum": FIELD_TYPES},
                                "definition": {"type": "string"},
                            },
                        },
                        {"type": "array", "maxItems": 1},
                    ]
                },
            },
        },
        "required": ["content", "fields"],
    },
}


EXTRACT_BATCH_SCHEMA = {
    "name": "sage_extract_batch",
    "description": (
        "The same fields from several documents in one call to Levanto Sage (up to 64). fields as in "
        "sage_extract. Returns one result per document, in order: values and sources, or an error."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "contents": {
                "type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 64,
                "description": "The documents' texts.",
            },
            "fields": EXTRACT_SCHEMA["parameters"]["properties"]["fields"],
        },
        "required": ["contents", "fields"],
    },
}


class ToolInputError(ValueError):
    pass


def decide_request(args: dict) -> dict:
    kind = args.get("kind")
    if kind not in KINDS:
        raise ToolInputError(f"kind must be one of {', '.join(KINDS)}.")
    instructions = args.get("instructions")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ToolInputError("instructions is required.")
    question: dict[str, Any] = {"kind": kind, "id": kind, "instructions": instructions}
    need = {"choice": "options", "scale": "levels", "tags": "tags"}.get(kind)
    if need:
        value = args.get(need)
        if not isinstance(value, list) or not value:
            raise ToolInputError(f"{kind} needs {need}.")
        question[need] = value
    if kind == "sort":
        items = args.get("items")
        if not isinstance(items, list) or len(items) < 2:
            raise ToolInputError("sort needs at least 2 items.")
        content: Any = {"kind": "list", "value": items}
    elif args.get("file"):
        content = image_content(str(args["file"]), args.get("content"))
    else:
        content = args.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ToolInputError("content is required.")
    return {"content": content, "question": question}


def resolve_path(path: str) -> str:
    """A relative path is relative to the session's working folder, not the gateway's own."""
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return path
    try:
        from agent.runtime_cwd import resolve_agent_cwd  # the documented seam for plugins

        base = str(resolve_agent_cwd())
    except Exception:
        base = os.environ.get("TERMINAL_CWD") or os.getcwd()
    return os.path.join(base, path)


def image_content(path: str, text: Any) -> dict:
    """An image as /decide content, with optional text context."""
    path = resolve_path(path)
    media_type = IMAGE_TYPES.get(os.path.splitext(path)[1].lower())
    if not media_type:
        raise ToolInputError("file must be a PNG, JPEG or WebP image.")
    try:
        size = os.path.getsize(path)
        if size > MAX_IMAGE_BYTES:
            raise ToolInputError(f"{path} is over 4 MB.")
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
    except OSError:
        raise ToolInputError(f"File not found: {path}") from None
    content: dict[str, Any] = {"kind": "image", "media": f"data:{media_type};base64,{data}"}
    if isinstance(text, str) and text.strip():
        content["text"] = text
    return content


def _fields(args: dict) -> dict:
    fields = args.get("fields")
    if not isinstance(fields, dict) or not fields:
        raise ToolInputError("fields must map at least one name to a description.")
    return fields


def extract_request(args: dict) -> dict:
    content = args.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ToolInputError("content is required.")
    return {"content": content, "extract": _fields(args)}


def extract_batch_request(args: dict) -> dict:
    contents = args.get("contents")
    if not isinstance(contents, list) or not 1 <= len(contents) <= 64:
        raise ToolInputError("contents must be a list of 1 to 64 documents.")
    if any(not isinstance(c, str) or not c.strip() for c in contents):
        raise ToolInputError("Each of contents must be a document's text.")
    return {"contents": contents, "extract": _fields(args)}


def _evidence(r: Any) -> Any:
    if not isinstance(r, dict) or r.get("value") is None:
        return None
    return {"text": r.get("text"), "probability": r.get("probability")}


def extract_result(body: dict) -> dict:
    sources = {}
    for name, r in (body.get("results") or {}).items():
        sources[name] = [_evidence(v) for v in r["values"]] if isinstance(r, dict) and isinstance(
            r.get("values"), list) else _evidence(r)
    return {"values": body.get("values"), "sources": sources}


def make_handlers(setting: Callable[[str, Any], Any]):
    """The three tool handlers. Each returns a JSON string and never raises."""

    def call(path: str, payload: dict, timeout: float) -> dict:
        base = setting("base_url", "https://api.levanto.ai") or "https://api.levanto.ai"
        return sage.post(path, payload, base_url=str(base), timeout=timeout)

    def decide(args: dict, **_: Any) -> str:
        try:
            body = call("/decide", decide_request(args or {}), 15.0)
            return json.dumps({"kind": body.get("kind"), **(body.get("result") or {})})
        except (ToolInputError, sage.SageError) as exc:
            return json.dumps({"error": str(exc)})
        except Exception as exc:
            return json.dumps({"error": f"sage_decide failed: {exc}"})

    def extract(args: dict, **_: Any) -> str:
        try:
            body = call("/v1/extract", extract_request(args or {}), 30.0)
            return json.dumps(extract_result(body))
        except sage.SageError as exc:
            if exc.status == 413:
                return json.dumps({"error": "The document is too long for one call (16k tokens): split it."})
            return json.dumps({"error": str(exc)})
        except ToolInputError as exc:
            return json.dumps({"error": str(exc)})
        except Exception as exc:
            return json.dumps({"error": f"sage_extract failed: {exc}"})

    def extract_batch(args: dict, **_: Any) -> str:
        try:
            body = call("/v1/extract/batch", extract_batch_request(args or {}), 60.0)
            return json.dumps({"results": [
                extract_result(r) if r.get("ok") else {"error": r.get("error")} for r in body.get("results") or []]})
        except sage.SageError as exc:
            if exc.status == 413:
                return json.dumps({"error": "A document is too long for one call (16k tokens): split it."})
            return json.dumps({"error": str(exc)})
        except ToolInputError as exc:
            return json.dumps({"error": str(exc)})
        except Exception as exc:
            return json.dumps({"error": f"sage_extract_batch failed: {exc}"})

    return decide, extract, extract_batch
