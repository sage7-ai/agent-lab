import json

import pytest

from agentlab import fake, kb
from agentlab.context import HistoryEdited, assert_append_only, compact
from agentlab.fake import FakeClient
from agentlab.run import triage

from .helpers import ROOT, settings, store, task


def _retrieval_rows():
    return [json.loads(x) for x in (ROOT / "evals" / "retrieval.jsonl").read_text().splitlines() if x.strip()]


def test_bm25_finds_error_codes():
    chunks = kb.load_chunks()
    index = kb.BM25(chunks)
    top = index.search("E-SYNC-503", k=1)
    assert top[0].id == "sync-troubleshooting#e-sync-503-sync-service-unavailable"
    # ...and a plain question, where counting shared words picks the wrong section: rare words must weigh more.
    q = "how do I reset my password"
    assert kb.naive_search(chunks, q, 1)[0].id != "account-access#password-reset"
    assert index.search(q, 1)[0].id == "account-access#password-reset"


def test_bm25_beats_naive_on_the_labelled_set():
    rows, chunks = _retrieval_rows(), kb.load_chunks()
    index = kb.BM25(chunks)
    want = [r["chunk"] for r in rows]
    naive = kb.recall_at_k([[c.id for c in kb.naive_search(chunks, r["q"], 1)] for r in rows], want)
    bm25 = kb.recall_at_k([[c.id for c in index.search(r["q"], 1)] for r in rows], want)
    assert bm25 > naive
    assert kb.recall_at_k([[c.id for c in index.search(r["q"], 3)] for r in rows], want) >= 0.8


def test_recall_at_k():
    assert kb.recall_at_k([["a", "b"], ["c"]], ["b", "x"]) == 0.5


def test_the_loop_keeps_history_append_only():
    t = task("E01")["ticket"]
    client = FakeClient([fake.tool("search_kb", query="E-SYNC-409"),
                         fake.tool("set_triage", ticket_id=t["id"], category="technical", priority="P3"),
                         fake.text("done")])
    triage(t, settings(), client=client, store=store())
    for prev, nxt in zip(client.calls, client.calls[1:]):
        assert_append_only(prev, nxt)


def test_detects_an_edited_earlier_turn():
    prev = {"system": "s", "tools": [], "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    nxt = {"system": "s", "tools": [], "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "B"},
                                                    {"role": "user", "content": "c"}]}
    with pytest.raises(HistoryEdited):
        assert_append_only(prev, nxt)


def test_detects_a_changed_system_prompt():
    with pytest.raises(HistoryEdited):
        assert_append_only({"system": "v1", "messages": []}, {"system": "v1 plus today's date", "messages": []})


def test_simple_compaction_replaces_everything_with_one_message():
    msgs = [{"role": "user", "content": "ticket"}, {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}]
    out = compact(msgs, lambda m, prompt: "did X, Y left")
    assert len(out) == 1 and "did X, Y left" in out[0]["content"]
    # Compaction is the one deliberate break of the cached prefix, and the append-only check must see it as one.
    with pytest.raises(HistoryEdited):
        assert_append_only({"system": "s", "tools": [], "messages": msgs}, {"system": "s", "tools": [], "messages": out})


def test_never_compacts_mid_tool_round():
    msgs = [{"role": "user", "content": "t"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "x", "input": {}}]}]
    with pytest.raises(ValueError):
        compact(msgs, lambda m, p: "s")
    # Finishing the round instead (its result appended) keeps the history append-only, so the cache still holds.
    done = msgs + [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "ok"}]}]
    assert_append_only({"system": "s", "tools": [], "messages": msgs}, {"system": "s", "tools": [], "messages": done})
