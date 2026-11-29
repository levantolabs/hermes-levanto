import json

import pytest

import levanto_plugin as plugin
from levanto_plugin import tools


@pytest.fixture
def handlers():
    return tools.make_handlers(lambda key, default=None: default)


def test_decide_yesno(handlers, http):
    decide, _ = handlers
    http.reply({"id": "x", "kind": "yesno", "result": {"answer": "yes", "probability": 0.98}, "meta": {}})
    out = json.loads(decide({"kind": "yesno", "instructions": "Is this a refund request?",
                             "content": "I want my money back."}))
    assert out == {"kind": "yesno", "answer": "yes", "probability": 0.98}
    req = http.requests[0]
    assert req["url"] == "https://api.levanto.ai/decide"
    assert req["body"] == {"content": "I want my money back.",
                           "question": {"kind": "yesno", "id": "yesno", "instructions": "Is this a refund request?"}}


def test_decide_choice_scale_tags(handlers, http):
    decide, _ = handlers
    http.reply({"kind": "choice", "result": {"chosen": "billing"}})
    decide({"kind": "choice", "instructions": "Team?", "content": "charged twice",
            "options": [{"option": "billing"}, {"option": "tech"}]})
    assert http.requests[0]["body"]["question"]["options"] == [{"option": "billing"}, {"option": "tech"}]
    http.reply({"kind": "scale", "result": {"expectation": 2.1}})
    decide({"kind": "scale", "instructions": "Severity?", "content": "x",
            "levels": [{"level": 1, "description": "low"}, {"level": 3, "description": "high"}]})
    assert "levels" in http.requests[1]["body"]["question"]
    http.reply({"kind": "tags", "result": {"tags": []}})
    decide({"kind": "tags", "instructions": "Topics", "content": "x", "tags": [{"id": "a", "name": "A"}]})
    assert http.requests[2]["body"]["question"]["tags"] == [{"id": "a", "name": "A"}]


def test_decide_sort_sends_a_list(handlers, http):
    decide, _ = handlers
    http.reply({"kind": "sort", "result": {"sorted": ["b", "a"], "confidence": 0.7}})
    out = json.loads(decide({"kind": "sort", "instructions": "Most urgent first",
                             "items": [{"id": "a", "content": "typo"}, {"id": "b", "content": "outage"}]}))
    assert out["sorted"] == ["b", "a"]
    assert http.requests[0]["body"]["content"] == {
        "kind": "list", "value": [{"id": "a", "content": "typo"}, {"id": "b", "content": "outage"}]}


@pytest.mark.parametrize("args, msg", [
    ({"kind": "maybe", "instructions": "x", "content": "y"}, "kind must be"),
    ({"kind": "yesno", "content": "y"}, "instructions"),
    ({"kind": "yesno", "instructions": "x"}, "content"),
    ({"kind": "choice", "instructions": "x", "content": "y"}, "options"),
    ({"kind": "sort", "instructions": "x", "items": [{"id": "a", "content": "a"}]}, "2 items"),
])
def test_decide_input_errors(handlers, http, args, msg):
    decide, _ = handlers
    assert msg in json.loads(decide(args))["error"]
    assert http.requests == []


def test_decide_api_error(handlers, http):
    decide, _ = handlers
    http.reply({"detail": "bad question"}, status=400)
    assert json.loads(decide({"kind": "yesno", "instructions": "x", "content": "y"})) == {
        "error": "Levanto returned 400: bad question"}


def test_extract(handlers, http):
    _, extract = handlers
    http.reply({
        "values": {"total": {"amount": 1080.0, "currency": "USD"}, "contacts": ["Dana Ruiz"], "due": None},
        "results": {
            "total": {"value": {"amount": 1080.0, "currency": "USD"}, "text": "$1080", "probability": 0.99,
                      "probabilities": []},
            "contacts": {"values": [{"value": "Dana Ruiz", "text": "Dana Ruiz", "probability": 0.96}]},
            "due": {"value": None, "probability": 0.9, "probabilities": []},
        },
        "meta": {}})
    fields = {"total": {"type": "money"}, "contacts": ["A contact person"], "due": {"type": "date"}}
    out = json.loads(extract({"content": "Invoice total $1080. Contact: Dana Ruiz.", "fields": fields}))
    assert out["values"]["total"] == {"amount": 1080.0, "currency": "USD"}
    assert out["sources"] == {"total": {"text": "$1080", "probability": 0.99},
                              "contacts": [{"text": "Dana Ruiz", "probability": 0.96}], "due": None}
    req = http.requests[0]
    assert req["url"] == "https://api.levanto.ai/v1/extract"
    assert req["body"] == {"content": "Invoice total $1080. Contact: Dana Ruiz.", "extract": fields}


def test_extract_too_long(handlers, http):
    _, extract = handlers
    http.reply({"detail": "too long"}, status=413)
    assert "split" in json.loads(extract({"content": "x", "fields": {"a": ""}}))["error"]


def test_extract_needs_fields(handlers, http):
    _, extract = handlers
    assert "fields" in json.loads(extract({"content": "x"}))["error"]


def test_register_matches_manifest():
    class Ctx:
        def __init__(self):
            self.hooks, self.tools = [], []

        def get_config(self, key, default=None):
            return default

        def register_hook(self, name, cb):
            self.hooks.append(name)

        def register_tool(self, name, **kw):
            self.tools.append(name)
            assert kw["check_fn"]() is True

    ctx = Ctx()
    plugin.register(ctx)
    import pathlib, re
    manifest = (pathlib.Path(plugin.__file__).parent / "plugin.yaml").read_text()
    assert sorted(ctx.hooks) == sorted(["pre_llm_call", "post_tool_call", "pre_tool_call"])
    assert ctx.tools == ["sage_decide", "sage_extract"]
    for name in ctx.hooks + ctx.tools:
        assert re.search(rf"^  - {name}$", manifest, re.M)
