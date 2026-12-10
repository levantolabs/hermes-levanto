import base64
import json

import pytest

import levanto_plugin as plugin
from levanto_plugin import tools


@pytest.fixture
def handlers():
    return tools.make_handlers(lambda key, default=None: default)


def test_decide_yesno(handlers, http):
    decide, *_ = handlers
    http.reply({"id": "x", "kind": "yesno", "result": {"answer": "yes", "probability": 0.98}, "meta": {}})
    out = json.loads(decide({"kind": "yesno", "instructions": "Is this a refund request?",
                             "content": "I want my money back."}))
    assert out == {"kind": "yesno", "answer": "yes", "probability": 0.98}
    req = http.requests[0]
    assert req["url"] == "https://api.levanto.ai/decide"
    assert req["body"] == {"content": "I want my money back.",
                           "question": {"kind": "yesno", "id": "yesno", "instructions": "Is this a refund request?"}}


def test_decide_choice_scale_tags(handlers, http):
    decide, *_ = handlers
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
    decide, *_ = handlers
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
    decide, *_ = handlers
    assert msg in json.loads(decide(args))["error"]
    assert http.requests == []


def test_decide_api_error(handlers, http):
    decide, *_ = handlers
    http.reply({"detail": "bad question"}, status=400)
    assert json.loads(decide({"kind": "yesno", "instructions": "x", "content": "y"})) == {
        "error": "Levanto returned 400: bad question"}


def test_extract(handlers, http):
    _, _, extract, _ = handlers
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
    _, _, extract, _ = handlers
    http.reply({"detail": "too long"}, status=413)
    assert "split" in json.loads(extract({"content": "x", "fields": {"a": ""}}))["error"]


def test_extract_needs_fields(handlers, http):
    _, _, extract, _ = handlers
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
    assert ctx.tools == ["sage_decide", "sage_decide_batch", "sage_extract", "sage_extract_batch"]
    for name in ctx.hooks + ctx.tools:
        assert re.search(rf"^  - {name}$", manifest, re.M)


# A 1x1 red PNG.
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")


def test_decide_image_file(handlers, http, tmp_path):
    decide, *_ = handlers
    path = tmp_path / "receipt.png"
    path.write_bytes(PNG)
    http.reply({"kind": "yesno", "result": {"answer": "yes", "probability": 0.97}})
    out = json.loads(decide({"kind": "yesno", "instructions": "Is this image mostly red?", "file": str(path),
                             "content": "A customer sent this."}))
    assert out["answer"] == "yes"
    content = http.requests[0]["body"]["content"]
    assert content == {"kind": "image", "media": "data:image/png;base64," + base64.b64encode(PNG).decode(),
                       "text": "A customer sent this."}
    for bad, msg in [(str(tmp_path / "notes.txt"), "PNG, JPEG or WebP"), (str(tmp_path / "missing.png"), "not found")]:
        assert msg in json.loads(decide({"kind": "yesno", "instructions": "x", "file": bad}))["error"]
    big = tmp_path / "big.webp"
    big.write_bytes(b"\0" * (4 * 1024 * 1024 + 1))
    assert "over 4 MB" in json.loads(decide({"kind": "yesno", "instructions": "x", "file": str(big)}))["error"]
    assert len(http.requests) == 1


def test_extract_batch(handlers, http):
    _, _, _, extract_batch = handlers
    http.reply({"results": [
        {"ok": True, "values": {"total": {"amount": 540.0, "currency": "EUR"}},
         "results": {"total": {"value": {"amount": 540.0, "currency": "EUR"}, "text": "540.00 EUR", "probability": 0.99}}},
        {"ok": False, "error": "too long"},
    ], "meta": {}})
    fields = {"total": {"type": "money"}}
    out = json.loads(extract_batch({"contents": ["Total due: 540.00 EUR", "x"], "fields": fields}))
    assert out == {"results": [
        {"values": {"total": {"amount": 540.0, "currency": "EUR"}}, "sources": {"total": {"text": "540.00 EUR", "probability": 0.99}}},
        {"error": "too long"},
    ]}
    req = http.requests[0]
    assert req["url"] == "https://api.levanto.ai/v1/extract/batch"
    assert req["body"] == {"contents": ["Total due: 540.00 EUR", "x"], "extract": fields}
    for args, msg in [({"contents": "x", "fields": fields}, "1 to 64"), ({"contents": ["x"] * 65, "fields": fields}, "1 to 64"),
                      ({"contents": ["ok", " "], "fields": fields}, "document's text"), ({"contents": ["x"]}, "fields")]:
        assert msg in json.loads(extract_batch(args))["error"]
    assert len(http.requests) == 1


def test_relative_image_path_uses_the_terminal_cwd(handlers, http, tmp_path, monkeypatch):
    decide, *_ = handlers
    (tmp_path / "shot.png").write_bytes(PNG)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.chdir("/")
    assert tools.resolve_path("shot.png") == str(tmp_path / "shot.png")
    http.reply({"kind": "yesno", "result": {"answer": "yes", "probability": 0.9}})
    assert json.loads(decide({"kind": "yesno", "instructions": "x", "file": "shot.png"}))["answer"] == "yes"


def test_decide_reasoning_passes_through(handlers, http):
    decide, *_ = handlers
    http.reply({"kind": "yesno", "result": {"answer": "no", "probability": 0.1}})
    decide({"kind": "yesno", "instructions": "x", "content": "y", "reasoning": "auto"})
    assert http.requests[0]["body"]["reasoning"] == "auto"
    assert http.requests[0]["timeout"] > 15
    http.reply({"kind": "yesno", "result": {"answer": "no", "probability": 0.1}})
    decide({"kind": "yesno", "instructions": "x", "content": "y"})
    assert "reasoning" not in http.requests[1]["body"]
    assert "reasoning must be" in json.loads(decide({"kind": "yesno", "instructions": "x", "content": "y",
                                                      "reasoning": "deep"}))["error"]
    assert len(http.requests) == 2


def test_decide_tags_without_instructions(handlers, http):
    decide, *_ = handlers
    http.reply({"kind": "tags", "result": {"tags": []}})
    decide({"kind": "tags", "content": "x", "tags": [{"id": "a"}]})
    assert http.requests[0]["body"]["question"] == {"kind": "tags", "id": "tags", "tags": [{"id": "a"}]}


def test_decide_image_choice_takes_20_options(handlers, http, tmp_path):
    decide, *_ = handlers
    path = tmp_path / "shot.png"
    path.write_bytes(PNG)
    options = [{"option": f"o{i}"} for i in range(21)]
    out = json.loads(decide({"kind": "choice", "instructions": "x", "file": str(path), "options": options}))
    assert "at most 20 options" in out["error"]
    # Text content takes the full 256: the plugin doesn't cap it below the API.
    http.reply({"kind": "choice", "result": {"chosen": "o1"}})
    decide({"kind": "choice", "instructions": "x", "content": "y", "options": [{"option": f"o{i}"} for i in range(256)]})
    assert len(http.requests[0]["body"]["question"]["options"]) == 256


def test_schema_limits_match_the_api():
    props = tools.DECIDE_SCHEMA["parameters"]["properties"]
    assert (props["options"]["minItems"], props["options"]["maxItems"]) == (2, 256)
    assert (props["levels"]["minItems"], props["levels"]["maxItems"]) == (2, 26)
    assert (props["tags"]["minItems"], props["tags"]["maxItems"]) == (1, 120)
    assert (props["items"]["minItems"], props["items"]["maxItems"]) == (2, 120)
    q = tools.DECIDE_BATCH_SCHEMA["parameters"]["properties"]["documents"]["items"]["properties"]["questions"]
    assert q["items"]["properties"]["options"]["maxItems"] == 256


def test_decide_batch(handlers, http, tmp_path):
    _, decide_batch, *_ = handlers
    path = tmp_path / "red.png"
    path.write_bytes(PNG)
    http.reply({"results": [
        {"answers": [
            {"ok": True, "result": {"id": "refund", "kind": "yesno", "result": {"answer": "yes", "probability": 0.97},
                                    "meta": {}}},
            {"ok": True, "result": {"id": "q2", "kind": "tags", "result": {"tags": [
                {"id": "billing", "applies": True, "probability": 0.9}]}, "meta": {}}},
        ]},
        {"answers": [{"ok": True, "result": {"id": "q1", "kind": "sort",
                                             "result": {"sorted": ["b", "a"], "confidence": 0.8}, "meta": {}}}]},
        {"answers": [{"ok": False, "result": None, "error": "bad image"}]},
    ], "meta": {}})
    out = json.loads(decide_batch({"reasoning": "off", "documents": [
        {"content": "Charged twice, refund please.", "questions": [
            {"id": "refund", "kind": "yesno", "instructions": "Refund request?"},
            {"kind": "tags", "tags": [{"id": "billing"}, {"id": "bug"}]},
        ]},
        {"items": [{"id": "a", "content": "typo"}, {"id": "b", "content": "outage"}],
         "questions": [{"kind": "sort", "instructions": "Most urgent first"}]},
        {"file": str(path), "questions": [{"kind": "yesno", "instructions": "Mostly red?"}]},
    ]}))
    assert out == {"documents": [
        {"answers": [{"id": "refund", "kind": "yesno", "answer": "yes", "probability": 0.97},
                     {"id": "q2", "kind": "tags", "tags": [{"id": "billing", "applies": True, "probability": 0.9}]}]},
        {"answers": [{"id": "q1", "kind": "sort", "sorted": ["b", "a"], "confidence": 0.8}]},
        {"answers": [{"id": "q1", "error": "bad image"}]},
    ]}
    req = http.requests[0]
    assert req["url"] == "https://api.levanto.ai/decide/batch"
    body = req["body"]
    assert body["reasoning"] == "off"
    assert body["requests"][0] == {"content": "Charged twice, refund please.", "questions": [
        {"kind": "yesno", "id": "refund", "instructions": "Refund request?"},
        {"kind": "tags", "id": "q2", "tags": [{"id": "billing"}, {"id": "bug"}]}]}
    assert body["requests"][1]["content"] == {"kind": "list", "value": [{"id": "a", "content": "typo"},
                                                                       {"id": "b", "content": "outage"}]}
    assert body["requests"][2]["content"]["kind"] == "image"


@pytest.mark.parametrize("args, msg", [
    ({}, "documents must list"),
    ({"documents": [{"content": "x"}]}, "needs questions"),
    ({"documents": [{"content": "x", "questions": [{"kind": "maybe", "instructions": "x"}]}]}, "kind must be"),
    ({"documents": [{"content": "x", "questions": [{"kind": "yesno"}]}]}, "instructions is required"),
    ({"documents": [{"questions": [{"kind": "yesno", "instructions": "x"}]}]}, "content is required"),
    ({"documents": [{"items": [{"id": "a", "content": "a"}, {"id": "b", "content": "b"}],
                     "questions": [{"kind": "sort", "instructions": "x"}, {"kind": "yesno", "instructions": "x"}]}]},
     "only sort questions"),
    ({"documents": [{"content": "x", "questions": [{"id": "a", "kind": "yesno", "instructions": "x"},
                                                   {"id": "a", "kind": "yesno", "instructions": "y"}]}]}, "used twice"),
    ({"documents": [{"content": "x", "questions": [{"kind": "yesno", "instructions": "x"}]}], "reasoning": "max"},
     "reasoning must be"),
])
def test_decide_batch_input_errors(handlers, http, args, msg):
    _, decide_batch, *_ = handlers
    out = json.loads(decide_batch(args))
    assert msg in out["error"], out
    assert http.requests == []


SORT_Q = [{"kind": "sort", "instructions": "Most urgent first"}]
TWO = [{"id": "a", "content": "typo"}, {"id": "b", "content": "outage"}]


@pytest.mark.parametrize("doc, msg", [
    ({"items": ["typo", "outage"], "questions": SORT_Q},
     'documents[0]: items[0] must be an object like {"id": "a", "content": "the text to rank"}, not "typo".'),
    ({"items": "typo, outage", "questions": SORT_Q}, "documents[0]: items must be a list of objects"),
    ({"items": [{"id": "a", "content": "x"}, {"id": "b", "text": "y"}], "questions": SORT_Q},
     'documents[0]: items[1] has an unknown field "text"; use id and content.'),
    ({"items": [{"id": "a", "content": "x"}, {"id": "b", "content": " "}], "questions": SORT_Q},
     "documents[0]: items[1].content must be a non-empty string."),
    ({"items": [{"id": "a", "content": "x"}, {"id": 2, "content": "y"}], "questions": SORT_Q},
     "documents[0]: items[1].id must be a non-empty string."),
    ({"items": [{"id": "a", "content": "x"}, {"id": "a", "content": "y"}], "questions": SORT_Q},
     'documents[0]: items[1]: id "a" is used twice.'),
    ({"items": [{"id": str(i), "content": "x"} for i in range(121)], "questions": SORT_Q},
     "documents[0]: items takes 2 to 120 entries; got 121."),
    ({"items": TWO, "content": "context", "questions": SORT_Q}, "documents[0]: sort orders items"),
    ({"content": "x", "items": TWO, "questions": [{"kind": "yesno", "instructions": "x"}]},
     "documents[0]: items are for sort questions"),
    ({"content": "x", "questions": [{"kind": "tags", "tags": ["billing"]}]},
     'documents[0].questions[0]: tags[0] must be an object like {"id": "billing", "name": "billing: payments and refunds"}'),
    ({"content": "x", "questions": [{"kind": "tags", "tags": [{"id": "a", "label": "A"}]}]},
     'documents[0].questions[0]: tags[0] has an unknown field "label"; use id and name.'),
    ({"content": "x", "questions": [{"kind": "tags", "tags": [{"id": "a", "name": 3}]}]},
     "documents[0].questions[0]: tags[0].name must be a string."),
    ({"content": "x", "questions": [{"kind": "tags", "tags": [{"id": "a"}, {"id": "a"}]}]},
     'documents[0].questions[0]: tags[1]: id "a" is used twice.'),
    ({"content": "x", "questions": [{"kind": "tags", "tags": [{"id": str(i)} for i in range(121)]}]},
     "documents[0].questions[0]: tags takes 1 to 120 entries; got 121."),
])
def test_decide_batch_checks_items_and_tags_before_calling(handlers, http, doc, msg):
    _, decide_batch, *_ = handlers
    out = json.loads(decide_batch({"documents": [doc]}))
    assert msg in out["error"], out
    assert http.requests == []


@pytest.mark.parametrize("args, msg", [
    ({"kind": "sort", "instructions": "x", "items": ["a", "b"]}, "items[0] must be an object like"),
    ({"kind": "sort", "instructions": "x", "items": [{"id": "a", "content": "x"}, {"id": "a", "content": "y"}]},
     'items[1]: id "a" is used twice.'),
    ({"kind": "sort", "instructions": "x", "content": "ctx", "items": TWO}, "sort orders items"),
    ({"kind": "yesno", "instructions": "x", "content": "y", "items": TWO}, "items are for sort questions"),
    ({"kind": "tags", "content": "y", "tags": ["a"]}, "tags[0] must be an object like"),
    ({"kind": "tags", "content": "y", "tags": [{"id": "", "name": "A"}]}, "tags[0].id must be a non-empty string."),
])
def test_decide_checks_items_and_tags_before_calling(handlers, http, args, msg):
    decide, *_ = handlers
    out = json.loads(decide(args))
    assert msg in out["error"], out
    assert http.requests == []


def test_version_is_the_same_everywhere():
    import re
    from pathlib import Path
    from levanto_plugin import sage
    manifest = (Path(tools.__file__).parent / "plugin.yaml").read_text()
    assert re.search(r"^version: (\S+)$", manifest, re.M).group(1) == sage.VERSION == "0.2.2"


def test_decide_batch_api_error(handlers, http):
    _, decide_batch, *_ = handlers
    http.reply({"detail": "too many"}, status=400)
    out = json.loads(decide_batch({"documents": [{"content": "x", "questions": [{"kind": "yesno", "instructions": "x"}]}]}))
    assert out == {"error": "Levanto returned 400: too many"}
