"""Sage as tools for the agent: sage_decide (POST /decide), sage_decide_batch (POST /decide/batch),
sage_extract (POST /v1/extract) and sage_extract_batch (POST /v1/extract/batch)."""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Callable

from . import sage

KINDS = ["yesno", "choice", "scale", "sort", "tags"]
REASONING = ["off", "auto", "on"]
FIELD_TYPES = ["text", "integer", "decimal", "money", "date", "time", "datetime", "duration"]
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_IMAGE_OPTIONS = 20  # a choice about an image takes at most 20 options

REASONING_PROP = {
    "type": "string", "enum": REASONING,
    "description": "off (default) answers at once. auto thinks first when the question needs it; on always thinks. Slower.",
}

# One question, as sage_decide takes it; sage_decide_batch reuses these.
QUESTION_PROPS = {
    "kind": {"type": "string", "enum": KINDS},
    "instructions": {"type": "string", "description": "The question or rule. Optional for tags."},
    "options": {
        "type": "array", "minItems": 2, "maxItems": 256,
        "description": "choice only: 2 to 256 options, 20 with an image.",
        "items": {
            "type": "object",
            "properties": {"option": {"type": "string"}, "description": {"type": "string"}},
            "required": ["option"],
        },
    },
    "levels": {
        "type": "array", "minItems": 2, "maxItems": 26,
        "description": "scale only: 2 to 26 whole numbers, e.g. 1 to 5, each described.",
        "items": {
            "type": "object",
            "properties": {"level": {"type": "integer"}, "description": {"type": "string"}},
            "required": ["level", "description"],
        },
    },
    "tags": {
        "type": "array", "minItems": 1, "maxItems": 120,
        "description": "tags only: 1 to 120. name: the label plus one line of meaning.",
        "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "name": {"type": "string"}},
            "required": ["id"],
        },
    },
}

CONTENT_PROPS = {
    "content": {"type": "string", "description": "The text to judge (not for sort). With file: context for the image."},
    "file": {"type": "string", "description": "Path to a PNG, JPEG or WebP image to judge, up to 4 MB (not for sort)."},
    "items": {
        "type": "array", "minItems": 2, "maxItems": 120,
        "description": "sort only: the things to order (2 to 120).",
        "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "content": {"type": "string"}},
            "required": ["id", "content"],
        },
    },
}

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
        "properties": {**QUESTION_PROPS, **CONTENT_PROPS, "reasoning": REASONING_PROP},
        "required": ["kind"],
    },
}

DECIDE_BATCH_SCHEMA = {
    "name": "sage_decide_batch",
    "description": (
        "Several decisions in one call to Levanto Sage: a list of documents, each with one or more questions "
        "about it. Use it instead of many sage_decide calls, e.g. the same question over many items, or several "
        "questions about one document. A document's content counts once for all its questions. Each question "
        "takes the same fields as sage_decide plus an optional id. For sort, the document gives items instead of "
        "content or file, and all its questions are sort. Returns, per document in order, each question's answer "
        "as sage_decide returns it, or its error. null means not sure."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "documents": {
                "type": "array", "minItems": 1,
                "description": "The documents, each with content or file (or items, for sort), and its questions.",
                "items": {
                    "type": "object",
                    "properties": {
                        **CONTENT_PROPS,
                        "questions": {
                            "type": "array", "minItems": 1,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string", "description": "Your name for the answer. Defaults to q1, q2..."},
                                    **QUESTION_PROPS,
                                },
                                "required": ["kind"],
                            },
                        },
                    },
                    "required": ["questions"],
                },
            },
            "reasoning": REASONING_PROP,
        },
        "required": ["documents"],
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
                "description": "Field name -> description, {type, definition}, or a one-item list. Up to 256; past 64, the text is read and charged again for each further 64.",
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


TAG_SHAPE = {"name": "tags", "min": 1, "max": 120, "fields": {"id": True, "name": False},
             "example": '{"id": "billing", "name": "billing: payments and refunds"}'}
ITEM_SHAPE = {"name": "items", "min": 2, "max": 120, "fields": {"id": True, "content": True},
              "example": '{"id": "a", "content": "the text to rank"}'}


def _check_entries(entries: Any, shape: dict, where: str = "") -> None:
    """Check a list of {id, ...} entries before Sage sees it, so a wrong shape gets a short error
    naming the entry instead of the API's validation message. shape["fields"] maps each allowed
    field to whether it is a required string."""
    name, example, fields = shape["name"], shape["example"], shape["fields"]
    if not isinstance(entries, list):
        raise ToolInputError(f"{where}{name} must be a list of objects like {example}.")
    if not shape["min"] <= len(entries) <= shape["max"]:
        raise ToolInputError(f"{where}{name} takes {shape['min']} to {shape['max']} entries; got {len(entries)}.")
    ids = set()
    for i, e in enumerate(entries):
        at = f"{where}{name}[{i}]"
        if not isinstance(e, dict):
            raise ToolInputError(f"{at} must be an object like {example}, not {json.dumps(e)[:60]}.")
        for k in e:
            if k not in fields:
                raise ToolInputError(f'{at} has an unknown field "{k}"; use {" and ".join(fields)}.')
        for k, required in fields.items():
            v = e.get(k)
            if required and not (isinstance(v, str) and v.strip()):
                raise ToolInputError(f"{at}.{k} must be a non-empty string.")
            if not required and v is not None and not isinstance(v, str):
                raise ToolInputError(f"{at}.{k} must be a string.")
        if e["id"] in ids:
            raise ToolInputError(f'{at}: id "{e["id"]}" is used twice.')
        ids.add(e["id"])


def _question(q: Any, qid: str, where: str = "") -> dict:
    """One question for /decide or /decide/batch."""
    if not isinstance(q, dict) or q.get("kind") not in KINDS:
        raise ToolInputError(f"{where}kind must be one of {', '.join(KINDS)}.")
    kind = q["kind"]
    instructions = q.get("instructions")
    has_instructions = isinstance(instructions, str) and bool(instructions.strip())
    if not has_instructions and kind != "tags":
        raise ToolInputError(f"{where}instructions is required.")
    question: dict[str, Any] = {"kind": kind, "id": qid}
    if has_instructions:
        question["instructions"] = instructions
    need = {"choice": "options", "scale": "levels", "tags": "tags"}.get(kind)
    if need:
        value = q.get(need)
        if not isinstance(value, list) or not value:
            raise ToolInputError(f"{where}{kind} needs {need}.")
        if need == "tags":
            _check_entries(value, TAG_SHAPE, where)
        question[need] = value
    return question


def _content(args: dict, sort: bool, where: str = "") -> Any:
    """What the questions are about: items for sort, an image file, or text."""
    if sort:
        if args.get("content") is not None or args.get("file") is not None:
            raise ToolInputError(f"{where}sort orders items: put the things to order in items and any context "
                                 "in instructions, not in content or file.")
        items = args.get("items")
        if items is None or isinstance(items, list) and len(items) < 2:
            raise ToolInputError(f"{where}sort needs at least 2 items.")
        _check_entries(items, ITEM_SHAPE, where)
        return {"kind": "list", "value": items}
    if args.get("items") is not None:
        raise ToolInputError(f"{where}items are for sort questions; give content or file for the others.")
    if args.get("file"):
        return image_content(str(args["file"]), args.get("content"))
    content = args.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ToolInputError(f"{where}content is required.")
    return content


def _check_image_choice(content: Any, question: dict, where: str = "") -> None:
    if isinstance(content, dict) and content.get("kind") == "image" and question["kind"] == "choice" \
            and len(question["options"]) > MAX_IMAGE_OPTIONS:
        raise ToolInputError(f"{where}a choice about an image takes at most {MAX_IMAGE_OPTIONS} options.")


def _reasoning(args: dict, body: dict) -> dict:
    """Pass reasoning through when the agent sets it; otherwise the API's default (off) applies."""
    value = args.get("reasoning")
    if value is not None:
        if value not in REASONING:
            raise ToolInputError(f"reasoning must be one of {', '.join(REASONING)}.")
        body["reasoning"] = value
    return body


def decide_request(args: dict) -> dict:
    question = _question(args, str(args.get("kind")))
    content = _content(args, question["kind"] == "sort")
    _check_image_choice(content, question)
    return _reasoning(args, {"content": content, "question": question})


def decide_batch_request(args: dict) -> dict:
    documents = args.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ToolInputError("documents must list at least one document with its questions.")
    requests = []
    for i, doc in enumerate(documents):
        at = f"documents[{i}]: "
        if not isinstance(doc, dict) or not isinstance(doc.get("questions"), list) or not doc["questions"]:
            raise ToolInputError(f"{at}needs questions.")
        sorts = sum(1 for q in doc["questions"] if isinstance(q, dict) and q.get("kind") == "sort")
        if sorts and sorts < len(doc["questions"]):
            raise ToolInputError(f"{at}a sort document takes only sort questions; put the others in their own document.")
        content = _content(doc, bool(sorts), at)
        questions, ids = [], set()
        for j, q in enumerate(doc["questions"]):
            where = f"documents[{i}].questions[{j}]: "
            qid = q.get("id") if isinstance(q, dict) and isinstance(q.get("id"), str) and q["id"].strip() else f"q{j + 1}"
            if qid in ids:
                raise ToolInputError(f'{where}id "{qid}" is used twice in this document.')
            ids.add(qid)
            question = _question(q, qid, where)
            _check_image_choice(content, question, where)
            questions.append(question)
        requests.append({"content": content, "questions": questions})
    return _reasoning(args, {"requests": requests})


def decide_batch_result(body: dict, request: dict) -> dict:
    """Per document, each question's answer as sage_decide returns it, or its error, named by its id."""
    documents = []
    for i, group in enumerate(body.get("results") or []):
        asked = request["requests"][i]["questions"] if i < len(request["requests"]) else []
        answers = []
        for j, a in enumerate((group or {}).get("answers") or []):
            r = a.get("result") or {}
            qid = asked[j]["id"] if j < len(asked) else r.get("id")
            if a.get("ok"):
                answers.append({"id": qid, "kind": r.get("kind"), **(r.get("result") or {})})
            else:
                answers.append({"id": qid, "error": a.get("error") or "failed"})
        documents.append({"answers": answers})
    return {"documents": documents}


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
    """The tool handlers. Each returns a JSON string and never raises."""

    def call(path: str, payload: dict, timeout: float) -> dict:
        base = setting("base_url", "https://api.levanto.ai") or "https://api.levanto.ai"
        return sage.post(path, payload, base_url=str(base), timeout=timeout)

    def decide(args: dict, **_: Any) -> str:
        try:
            payload = decide_request(args or {})
            body = call("/decide", payload, 60.0 if payload.get("reasoning") in ("auto", "on") else 15.0)
            return json.dumps({"kind": body.get("kind"), **(body.get("result") or {})})
        except (ToolInputError, sage.SageError) as exc:
            return json.dumps({"error": str(exc)})
        except Exception as exc:
            return json.dumps({"error": f"sage_decide failed: {exc}"})

    def decide_batch(args: dict, **_: Any) -> str:
        try:
            payload = decide_batch_request(args or {})
            body = call("/decide/batch", payload, 90.0 if payload.get("reasoning") in ("auto", "on") else 30.0)
            return json.dumps(decide_batch_result(body, payload))
        except (ToolInputError, sage.SageError) as exc:
            return json.dumps({"error": str(exc)})
        except Exception as exc:
            return json.dumps({"error": f"sage_decide_batch failed: {exc}"})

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

    return decide, decide_batch, extract, extract_batch
