"""Agent harnesses, Day 8: sub-agents in fresh contexts, and a feature list that can't be gamed."""
import json
import threading
import time

import pytest

from harness.loop import Harness
from harness.model import ScriptedModel, reply
from harness.orchestrate import FeatureList, delegate


def test_each_worker_gets_a_fresh_context_and_returns_a_summary():
    seen = []

    def make():
        m = ScriptedModel([lambda msgs, tools: seen.append(len(msgs)) or reply("finding: " + msgs[0]["content"] * 500)])
        return Harness(m)

    out = delegate(make, ["auth module", "billing module", "search module"], summary_chars=100)
    assert seen == [1, 1, 1], "a worker sees only its own subtask"
    assert [o.task for o in out] == ["auth module", "billing module", "search module"]
    assert all(o.status == "done" and len(o.summary) <= 100 + len(" [summary cut]") for o in out)


def test_workers_run_in_parallel_up_to_the_limit():
    active, peak, lock = [0], [0], threading.Lock()

    def slow(msgs, tools):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.2)
        with lock:
            active[0] -= 1
        return reply("ok")

    t0 = time.time()
    delegate(lambda: Harness(ScriptedModel([slow])), [f"t{i}" for i in range(6)], max_parallel=3)
    assert peak[0] == 3 and time.time() - t0 < 1.0


def test_one_failing_worker_does_not_fail_the_others():
    def make():
        return Harness(ScriptedModel([]))   # an empty script: this worker errors

    out = delegate(make, ["a"])
    assert out[0].status == "error" and "script" in out[0].error


def test_the_feature_list_accepts_only_passes_flags(tmp_path):
    fl = FeatureList.create(tmp_path / "features.json", ["login works", "logout works", "export to CSV"])
    items = fl.items()
    items[0]["passes"] = True
    fl.update(json.dumps(items))
    assert fl.next_failing()["id"] == "F002"

    cheat = fl.items()[:2]                       # delete the hard feature
    with pytest.raises(ValueError):
        fl.update(json.dumps(cheat))
    reword = fl.items()
    reword[2]["description"] = "export (skipped)"
    with pytest.raises(ValueError):
        fl.update(json.dumps(reword))
    undo = fl.items()
    undo[0]["passes"] = False
    with pytest.raises(ValueError):
        fl.update(json.dumps(undo))
    assert len(fl.items()) == 3 and not fl.done()
