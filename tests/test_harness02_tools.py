"""Agent harnesses, Day 2: tools and the agent-computer interface. Every failure becomes something the model can read."""
from harness.loop import Harness
from harness.model import ScriptedModel, reply, tool_use
from harness.tools import MAX_RESULT_CHARS, Registry, validate

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["city", "days"],
          "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                         "units": {"type": "string", "enum": ["metric", "imperial"]}}}


def test_validate_names_each_problem():
    assert validate(SCHEMA, {"city": "Austin", "days": 3}) == []
    problems = validate(SCHEMA, {"days": "3", "units": "kelvin", "colour": "red"})
    text = " ".join(problems)
    assert "missing required argument 'city'" in text
    assert "'days' must be integer" in text
    assert "'units' must be one of" in text
    assert "unknown argument 'colour'" in text


def test_booleans_are_not_integers():
    assert validate(SCHEMA, {"city": "x", "days": True})


def test_unknown_tool_is_a_readable_error():
    r = Registry()
    r.add("search", "Search.", {"properties": {"q": {"type": "string"}}, "required": ["q"]}, lambda q: q)
    out = r.call("serach", {"q": "x"}, "t1")
    assert out["is_error"] and "Unknown tool 'serach'" in out["content"] and "search" in out["content"]


def test_invalid_arguments_never_reach_the_tool():
    called = []
    r = Registry()
    r.add("f", "F.", {"properties": {"n": {"type": "integer"}}, "required": ["n"]}, lambda n: called.append(n))
    out = r.call("f", {"n": "seven"}, "t1")
    assert out["is_error"] and "must be integer" in out["content"] and called == []


def test_a_tool_that_raises_returns_an_error_result():
    r = Registry()
    r.add("boom", "Fails.", {"properties": {}}, lambda: 1 / 0)
    out = r.call("boom", {}, "t1")
    assert out["is_error"] and "ZeroDivisionError" in out["content"]


def test_huge_outputs_are_truncated_with_a_hint():
    r = Registry()
    r.add("big", "Big.", {"properties": {}}, lambda: "x" * (MAX_RESULT_CHARS * 3))
    out = r.call("big", {}, "t1")
    assert len(out["content"]) < MAX_RESULT_CHARS + 300 and "truncated" in out["content"] and "Narrow" in out["content"]


def test_the_model_can_recover_from_a_bad_call():
    r = Registry()
    r.add("square", "Square an integer.", {"properties": {"n": {"type": "integer"}}, "required": ["n"]}, lambda n: n * n)
    m = ScriptedModel([reply(tool_use("square", {"n": "4"})), reply(tool_use("square", {"n": 4})), reply("16")])
    res = Harness(m, r).run("square 4")
    assert res.status == "done" and res.turns == 3
    assert m.requests[1]["messages"][-1]["content"][0]["is_error"] is True
    assert m.requests[2]["messages"][-1]["content"][0]["content"] == "16"


def test_specs_are_sorted_and_strict():
    r = Registry()
    r.add("b", "B.", {"properties": {}}, lambda: 1)
    r.add("a", "A.", {"properties": {}}, lambda: 1)
    specs = r.specs()
    assert [s["name"] for s in specs] == ["a", "b"]
    assert specs[0]["input_schema"]["additionalProperties"] is False
    # Strict is a promise the registry keeps: an argument the schema doesn't name comes back as an error result.
    out = r.call("a", {"surprise": 1}, "t1")
    assert out.get("is_error") is True and "surprise" in out["content"]
