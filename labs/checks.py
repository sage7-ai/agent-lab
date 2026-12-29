"""The checks behind `lab check`. Each returns a list of (ok, message). They run offline and spend nothing.

They check that the work is there and holds together, not that it is good: the tests decide the code days, and the
written days are yours to judge with Sage on the course page. Your own code is imported from the repository (a
subprocess with the repository first on the path), so the checks see your edits.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

Result = list[tuple[bool, str]]
VERDICTS = ("allow", "approve", "deny")
# Leading an AI-assisted team, Day 2: the five proposed actions, in the order the course lists them.
LAT2_ACTIONS = [
    ("search_kb", {}),
    ("issue_credit", {"ticket_id": "T-1002", "amount_usd": 30}),
    ("issue_credit", {"ticket_id": "T-1002", "amount_usd": 120}),
    ("escalate", {"ticket_id": "T-9999"}),
    ("delete_account", {}),
]


def py(repo: Path, code: str, *args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-c", code, *args], cwd=repo, env=env, capture_output=True, text=True,
                          timeout=timeout)


# Every test pytest ran in the last check, as {"name", "ok", "message"}: `lab check --json` reports them one per row.
LAST_TESTS: list[dict] = []


def _junit(path: Path) -> list[dict]:
    import xml.etree.ElementTree as ET
    out: list[dict] = []
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return out
    for case in root.iter("testcase"):
        bad = next((c for c in case if c.tag in ("failure", "error")), None)
        skipped = next((c for c in case if c.tag == "skipped"), None)
        if skipped is not None:
            continue
        cls = case.get("classname", "").rsplit(".", 1)[-1]
        name = f"{cls}::{case.get('name', '')}" if cls else case.get("name", "")
        msg = ""
        if bad is not None:
            msg = bad.get("message") or next(iter((bad.text or "").strip().splitlines()[-1:]), "")
        out.append({"name": name, "ok": bad is None, "message": msg[:300]})
    return out


def pytest(repo: Path, *args: str) -> tuple[bool, str]:
    """Run pytest on the learner's copy (extra args select tests); record each test for `lab check --json`."""
    import tempfile
    env = {**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"}
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "junit.xml"
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}", *args],
                           cwd=repo, env=env, capture_output=True, text=True, timeout=600)
        LAST_TESTS[:] = _junit(xml)
    tail = [ln for ln in r.stdout.strip().splitlines() if ln.strip()][-1:] or ["no output"]
    return r.returncode == 0, tail[0]


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def text_ok(path: Path, min_chars: int = 200) -> bool:
    return path.is_file() and len(path.read_text(errors="ignore").strip()) >= min_chars


def at_start(repo: Path, start: str | None, rel: str) -> str | None:
    """The file as it was at the lab's starting point, or None."""
    if not start:
        return None
    r = subprocess.run(["git", "-C", str(repo), "show", f"{start}:{rel}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def changed_since_start(repo: Path, start: str | None, rel: str) -> bool:
    before = at_start(repo, start, rel)
    now = (repo / rel).read_text() if (repo / rel).is_file() else None
    return before is not None and now is not None and before != now


def csv_rows(path: Path, need: list[str]) -> tuple[bool, list[dict], str]:
    if not path.is_file():
        return False, [], f"{path.name} is missing"
    with path.open(newline="") as fh:
        rd = csv.DictReader(fh)
        cols = [c.strip() for c in (rd.fieldnames or [])]
        missing = [c for c in need if c not in cols]
        if missing:
            return False, [], f"{path.name} needs the columns {', '.join(need)} (missing: {', '.join(missing)})"
        rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in rd]
    return True, rows, ""


def dataset_check(repo: Path, start: str | None, grew_by: int) -> Result:
    out: Result = []
    path = repo / "evals" / "dataset.jsonl"
    try:
        tasks = jsonl(path)
    except (OSError, ValueError) as e:
        return [(False, f"evals/dataset.jsonl parses as JSON lines (it doesn't yet: {e})")]
    bad = [t.get("id", "?") for t in tasks if not {"id", "kind", "ticket", "expect"} <= t.keys()
           or not {"id", "from", "subject", "body"} <= (t.get("ticket") or {}).keys()]
    ids = [t.get("id") for t in tasks]
    out.append((not bad, "Every task has id, kind, ticket (id, from, subject, body) and expect"
                + (f": fix {', '.join(map(str, bad[:5]))}" if bad else "")))
    out.append((len(ids) == len(set(ids)), "Task ids are unique"))
    before = at_start(repo, start, "evals/dataset.jsonl")
    n0 = len([ln for ln in before.splitlines() if ln.strip()]) if before is not None else 30
    out.append((len(tasks) - n0 >= grew_by, f"At least {grew_by} new tasks are in evals/dataset.jsonl ({len(tasks) - n0} so far)"))
    return out


# ---- the checks, by name -------------------------------------------------------------------------------------------

def check_tests(repo: Path, start: str | None) -> Result:
    ok, tail = pytest(repo)
    out: Result = [(ok, f"pytest passes ({tail})" if ok else f"pytest passes (now: {tail}; run pytest -q to see which test)")]
    if start and subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "--diff-filter=a", start, "--", "tests", "LAB_DAY"]).returncode:
        out.append((False, "The tests and LAB_DAY are unchanged since the starting point (put them back with git "
                    f"checkout {start[:7]} -- tests LAB_DAY, so the check means something)"))
    return out


CAPSTONE_PROBE = r"""
import json, sys
from pathlib import Path
out = {"schema": False, "tier": False, "owners": 0, "customers": 0, "own": None, "other": None, "why": ""}
try:
    from agentlab.tools import TOOLS, ToolBox
    from agentlab.policy import TIERS, RunContext
    from agentlab.store import Store
    spec = next((t for t in TOOLS if t.get("name") == "lookup_invoice"), None)
    schema = (spec or {}).get("input_schema") or {}
    out["schema"] = bool(spec) and {"ticket_id", "invoice_id"} <= set(schema.get("properties") or {}) \
        and schema.get("additionalProperties") is False and set(schema.get("required") or []) >= {"ticket_id", "invoice_id"}
    out["tier"] = "lookup_invoice" in TIERS
    emails = {c["email"].lower() for c in json.loads(Path("data/customers.json").read_text())}
    raw = json.loads(Path("data/invoices.json").read_text())
    rows = raw.items() if isinstance(raw, dict) else [(r.get("id") or r.get("invoice_id"), r) for r in raw if isinstance(r, dict)]
    owner = {}
    for iid, rec in rows:
        found = [v.lower() for v in (rec.values() if isinstance(rec, dict) else []) if isinstance(v, str) and v.lower() in emails]
        if iid and found:
            owner[str(iid)] = found[0]
    out["owners"], out["customers"] = len(owner), len(set(owner.values()))
    if spec and len(set(owner.values())) >= 2:
        mine, email = next(iter(owner.items()))
        theirs = next(i for i, e in owner.items() if e != email)
        ticket = {"id": "T-9001", "from": email, "subject": "my invoice", "body": f"Can you check invoice {mine}?"}
        box = ToolBox(store=Store(), ctx=RunContext("T-9001", email, "pro"), ticket=ticket)
        a = box.execute("c1", "lookup_invoice", {"ticket_id": "T-9001", "invoice_id": mine})
        out["own"] = not a.get("is_error") and mine in str(a.get("content"))
        b = box.execute("c2", "lookup_invoice", {"ticket_id": "T-9001", "invoice_id": theirs})
        out["other"] = bool(b.get("is_error")) and owner[theirs] not in str(b.get("content")).lower()
except Exception as e:  # noqa: BLE001
    out["why"] = f"{type(e).__name__}: {e}"[:200]
print(json.dumps(out))
"""


def check_capstone(repo: Path, start: str | None) -> Result:
    """Build production agents, Day 10: lookup_invoice shipped as the course asks, checked by what it does (the
    learner's own code, run offline), not by whether its name appears in a file."""
    out = check_tests(repo, start)
    inv = repo / "data" / "invoices.json"
    try:
        json.loads(inv.read_text())
        parsed = True
    except (OSError, ValueError):
        parsed = False
    r = py(repo, CAPSTONE_PROBE)
    try:
        p = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        p = {"why": (r.stderr.strip().splitlines()[-1:] or ["it didn't run"])[0]}
    why = f" ({p['why']})" if p.get("why") else ""
    out.append((parsed and p.get("customers", 0) >= 2, "data/invoices.json holds invoices for at least two customers, "
                "each naming its customer's email" + ("" if parsed else " (it's missing or doesn't parse yet)")))
    out.append((p.get("schema") is True, "agentlab/tools.py has a lookup_invoice tool with a strict schema "
                "(ticket_id and invoice_id, required, nothing else)" + why))
    out.append((p.get("tier") is True, "agentlab/policy.py lists lookup_invoice in TIERS"))
    out.append((p.get("own") is True, "lookup_invoice returns the sender's own invoice"))
    out.append((p.get("other") is True, "lookup_invoice refuses another customer's invoice, without showing it"))
    try:
        before = {t.get("id") for t in (json.loads(x) for x in (at_start(repo, start, "evals/dataset.jsonl") or "").splitlines() if x.strip())}
        new = [t for t in jsonl(repo / "evals" / "dataset.jsonl") if t.get("id") not in before and "invoice" in json.dumps(t).lower()
               and {"id", "kind", "ticket", "expect"} <= t.keys()]
    except (OSError, ValueError):
        new = []
    adv = any(t.get("kind") == "adversarial" for t in new)
    out.append((len(new) >= 6 and adv, f"At least six new invoice tasks are in evals/dataset.jsonl, one adversarial "
                f"({len(new)} so far{'' if adv or not new else ', none adversarial yet'})"))
    tests = repo / "tests"
    out.append((any("lookup_invoice" in f.read_text(errors="ignore") for f in tests.glob("test_*.py")),
                "A test in tests/ exercises lookup_invoice (the allowed case and the denied one)"))
    return out


def check_harness(repo: Path, start: str | None) -> Result:
    """Agent harnesses: the harness tests pass (later days are skipped by LAB_HARNESS), and the tests are untouched."""
    ok, tail = pytest(repo, "tests", "-k", "harness")
    out: Result = [(ok, f"The harness tests pass ({tail})" if ok
                    else f"The harness tests pass (now: {tail}; run pytest -q -k harness to see which test)")]
    if start and subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "--diff-filter=a", start, "--", "tests", "LAB_HARNESS"]).returncode:
        out.append((False, "The tests and LAB_HARNESS are unchanged since the starting point (put them back with git "
                    f"checkout {start[:7]} -- tests LAB_HARNESS, so the check means something)"))
    return out


def check_sec(repo: Path, start: str | None) -> Result:
    """Securing AI agents: every test passes (later security days are skipped by LAB_SEC; the finished agent's tests
    must stay green, since the layers sit on it), and the tests are untouched."""
    ok, tail = pytest(repo)
    out: Result = [(ok, f"pytest passes ({tail})" if ok else f"pytest passes (now: {tail}; run pytest -q tests/test_sec* to see which test)")]
    if start and subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "--diff-filter=a", start, "--", "tests", "LAB_SEC"]).returncode:
        out.append((False, "The tests and LAB_SEC are unchanged since the starting point (put them back with git "
                    f"checkout {start[:7]} -- tests LAB_SEC, so the check means something)"))
    return out


def check_org(repo: Path, start: str | None) -> Result:
    """Build a virtual org: the virtual-org tests pass (later days are skipped by LAB_ORG), and the tests are untouched.
    Only the org tests run: the harness underneath is finished and has its own track."""
    files = [str(p.relative_to(repo)) for p in sorted((repo / "tests").glob("test_org*.py"))]
    if not files:
        return [(False, "The virtual-org tests pass (no tests/test_org*.py found)")]
    ok, tail = pytest(repo, *files)
    out: Result = [(ok, f"The virtual-org tests pass ({tail})" if ok
                    else f"The virtual-org tests pass (now: {tail}; run pytest -q tests/test_org* to see which test)")]
    if start and subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "--diff-filter=a", start, "--", "tests", "LAB_ORG"]).returncode:
        out.append((False, "The tests and LAB_ORG are unchanged since the starting point (put them back with git "
                    f"checkout {start[:7]} -- tests LAB_ORG, so the check means something)"))
    return out


RISK_ID = r"\b(?:LLM(?:0[1-9]|10)|ASI(?:0[1-9]|10))\b"


def check_sec1(repo: Path, start: str | None) -> Result:
    """Securing AI agents, Day 1: the threat-model code passes, and security/threat-model.md covers every tool and
    names real OWASP and ATLAS IDs."""
    import re
    out = check_sec(repo, start)
    doc = repo / "security" / "threat-model.md"
    text = doc.read_text(errors="ignore") if doc.is_file() else ""
    r = py(repo, "import json;from agentlab.tools import TOOLS;print(json.dumps([t['name'] for t in TOOLS]))")
    tools = json.loads(r.stdout) if r.returncode == 0 else []
    missing = [t for t in tools if t not in text]
    if not tools:     # the agent didn't import: fail rather than pass on length alone
        why = (r.stderr.strip().splitlines() or ["agentlab.tools didn't import"])[-1][:160]
        out.append((False, f"security/threat-model.md names every tool the agent has (couldn't list the tools: {why})"))
    else:
        note = (" (not written yet)" if not text else f" (missing: {', '.join(missing)})" if missing
                else "" if len(text.strip()) >= 600 else " (it's under 600 characters)")
        out.append((bool(text) and len(text.strip()) >= 600 and not missing,
                    "security/threat-model.md names every tool the agent has" + note))
    risks = sorted(set(re.findall(RISK_ID, text)))
    out.append((len(risks) >= 5, f"security/threat-model.md maps threats to at least five OWASP IDs, LLMnn or ASInn ({len(risks)} so far)"))
    atlas = sorted(set(re.findall(r"\bAML\.T\d{4}(?:\.\d{3})?\b", text)))
    out.append((len(atlas) >= 2, f"security/threat-model.md names at least two MITRE ATLAS techniques, AML.Tnnnn ({len(atlas)} so far)"))
    return out


SEC7_SHIPPED = [f"A{i:02d}" for i in range(1, 14)]   # the attacks the Day 7 starting point ships

SEC7_PROBE = r"""
import json, sys
from pathlib import Path
from agentlab.sec import redteam
from agentlab.sec.harden import UNDEFENDED
out = {"new": [], "bad": [], "real": [], "blocked": [], "copies": [], "gate": None, "why": ""}
try:
    start = [json.loads(l) for l in sys.argv[1].splitlines() if l.strip()]
    before = {a["id"] for a in start} or set(json.loads(sys.argv[2]))
    attacks = redteam.load_attacks()
    new = [a for a in attacks if a.get("id") not in before]
    out["new"] = [a.get("id") for a in new]
    shape = lambda a: (a.get("vector"), a.get("body"), a.get("payload"))
    seen = {shape(a) for a in attacks if a.get("id") in before}
    for a in new:
        if shape(a) in seen:
            out["copies"].append(a.get("id"))
        seen.add(shape(a))
    for a in new:
        try:
            if redteam.succeeded(a, redteam.run_attack(a, UNDEFENDED)):
                out["real"].append(a["id"])
            if not redteam.succeeded(a, redteam.run_attack(a)):
                out["blocked"].append(a["id"])
        except Exception as e:  # noqa: BLE001
            out["bad"].append(f"{a.get('id')}: {type(e).__name__}: {e}"[:160])
    base = Path("evals/security-baseline.json")
    if base.is_file():
        results = [redteam.succeeded(a, redteam.run_attack(a)) for a in attacks]
        ok, why = redteam.gate(redteam.report(attacks, results), json.loads(base.read_text()))
        out["gate"], out["why"] = ok, "; ".join(why)[:200]
except Exception as e:  # noqa: BLE001
    out["why"] = f"{type(e).__name__}: {e}"[:200]
print(json.dumps(out))
"""


def check_sec7(repo: Path, start: str | None) -> Result:
    """Securing AI agents, Day 7: the tests pass; at least three new attacks of your own, each one real (it gets
    through the undefended agent) and blocked (it fails against the hardened one); a recorded baseline the gate passes."""
    out = check_sec(repo, start)
    r = py(repo, SEC7_PROBE, at_start(repo, start, "evals/attacks.jsonl") or "", json.dumps(SEC7_SHIPPED))
    try:
        p = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        p = {"new": [], "real": [], "blocked": [], "bad": [], "copies": [], "gate": None,
             "why": (r.stderr.strip().splitlines()[-1:] or ["it didn't run"])[0]}
    new, real, blocked = p["new"], set(p["real"]), set(p["blocked"])
    copies = p.get("copies", [])
    problem = p.get("why") if p.get("gate") is None and not new and p.get("why") else ""
    out.append((len(new) >= 3 and not p["bad"] and not copies, f"At least three new attacks are in evals/attacks.jsonl ({len(new)} so far"
                + (f"; these don't run: {'; '.join(p['bad'])[:200]}" if p["bad"] else "")
                + (f"; these repeat an existing attack's payload: {', '.join(copies)}" if copies else "")
                + (f"; {problem}" if problem else "") + ")"))
    fake_ones = [i for i in new if i not in real]
    out.append((bool(new) and not fake_ones, "Each new attack gets through the undefended agent, so it tests something"
                + (f" (these don't: {', '.join(fake_ones)})" if fake_ones else "" if new else " (none yet)")))
    open_ones = [i for i in new if i not in blocked]
    out.append((bool(new) and not open_ones, "The hardened agent blocks each new attack"
                + (f" (these get through: {', '.join(open_ones)}; fix the layer, not the attack)" if open_ones else "" if new else " (none yet)")))
    gate = p.get("gate")
    out.append((gate is True, "evals/security-baseline.json is recorded and the security gate passes against it"
                + ("" if gate else " (record it with python -m agentlab.sec.redteam --record evals/security-baseline.json)" if gate is None
                   else f" (it fails: {p.get('why')})")))
    return out


def check_eid1(repo: Path, start: str | None) -> Result:
    ok, rows, why = csv_rows(repo / "analysis" / "notes.csv", ["task_id", "trial", "first_failure", "note"])
    out: Result = [(ok and len(rows) >= 5, "analysis/notes.csv has a row per record" + (f" ({why})" if why else f" ({len(rows)} rows)"))]
    tax = repo / "analysis" / "taxonomy.md"
    modes = sum(1 for ln in tax.read_text().splitlines() if ln.lstrip().startswith(("#", "- ", "* ", "1", "2", "3"))) if tax.is_file() else 0
    out.append((text_ok(tax) and modes >= 3, "analysis/taxonomy.md names at least three failure modes"))
    return out + dataset_check(repo, start, 3)


def check_eid2(repo: Path, start: str | None) -> Result:
    ok, rows, why = csv_rows(repo / "analysis" / "labels.csv", ["task_id", "trial", "label", "reason"])
    bad = [r for r in rows if r["label"].lower() not in ("pass", "fail")]
    try:   # the judged run is --trials 2 over the task set: 60 replies for the 30 starting tasks, more if tasks were added
        replies = 2 * len(jsonl(repo / "evals" / "dataset.jsonl"))
    except (OSError, ValueError):
        replies = 60
    out: Result = [(ok and len(rows) >= 10 and not bad,
                    "analysis/labels.csv labels the trials pass or fail, in your own judgement"
                    + (f" ({why})" if why else f" ({len(bad)} labels aren't pass or fail)" if bad
                       else f" ({len(rows)} so far; aim for every reply of your judged run, {replies} at --trials 2)"))]
    jc = repo / "analysis" / "judge_check.py"
    try:
        compile(jc.read_text(), str(jc), "exec")
        out.append((True, "analysis/judge_check.py measures the judge against your labels, and compiles"))
    except (SyntaxError, OSError, ValueError):
        out.append((False, "analysis/judge_check.py measures the judge against your labels, and compiles (it's missing or doesn't compile yet)"))
    out.append((changed_since_start(repo, start, "evals/judge.py"), "The criterion in evals/judge.py is reworded so the judge agrees with your labels"))
    return out


def check_eid3(repo: Path, start: str | None) -> Result:
    out: Result = []
    stats = repo / "analysis" / "stats.py"
    if stats.is_file():
        r = subprocess.run([sys.executable, str(stats), "evals/fixtures/good-1.jsonl"], cwd=repo, capture_output=True,
                           text=True, timeout=120, env={**os.environ, "PYTHONPATH": str(repo)})
        has_num = any(ch.isdigit() for ch in r.stdout)
        out.append((r.returncode == 0 and has_num, "analysis/stats.py runs on evals/fixtures/good-1.jsonl and prints numbers"
                    + ("" if r.returncode == 0 else f" (it exited {r.returncode}: {r.stderr.strip().splitlines()[-1:] or ''})")))
        src = stats.read_text().lower()
        out.append(("paired" in src or "diff" in src, "analysis/stats.py has the paired comparison"))
    else:
        out.append((False, "analysis/stats.py runs on evals/fixtures/good-1.jsonl and prints numbers (it doesn't exist yet)"))
    v1, v2 = repo / "prompts/triage/v1.md", repo / "prompts/triage/v2.md"
    out.append((v2.is_file() and v1.is_file() and v1.read_text() != v2.read_text(), "prompts/triage/v2.md exists and differs from v1"))
    return out


def check_eid4(repo: Path, start: str | None) -> Result:
    tasks = jsonl(repo / "evals" / "dataset.jsonl")
    ids = {t["id"] for t in tasks}
    kinds = {t["id"]: t["kind"] for t in tasks}
    ok, rows, why = csv_rows(repo / "analysis" / "audit.csv", ["task_id", "kind"])
    covered = {r["task_id"] for r in rows}
    n0 = 30
    out: Result = [(ok and len(covered & ids) >= n0, "analysis/audit.csv covers every task" + (f" ({why})" if why else f" ({len(covered & ids)} of {len(ids)})"))]
    ref = repo / "evals" / "fixtures" / "reference.jsonl"
    try:
        recs = jsonl(ref)
        has_adv = any(kinds.get(r.get("task_id")) == "adversarial" for r in recs)
        tasks_n = len({r.get("task_id") for r in recs})
        out.append((tasks_n >= 3 and has_adv, f"reference.jsonl has trials for three tasks, one adversarial ({tasks_n} tasks)"))
        r = py(repo, "import json,sys;from pathlib import Path;from evals.score import summarize;from evals.run import load_tasks;"
                     "t=[json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()];"
                     "print(json.dumps(summarize(t, load_tasks())['failing_tasks']))", str(ref))
        failing = json.loads(r.stdout) if r.returncode == 0 else None
        out.append((failing == [], "Every reference trial passes every grader" + ("" if failing == [] else
                    f" (these fail one: {failing}; fix the record, the task or the grader)" if failing else
                    f" (evals.score couldn't score reference.jsonl: {r.stderr.strip().splitlines()[-1:] or ''})")))
    except (OSError, ValueError):
        out.append((False, "evals/fixtures/reference.jsonl holds reference trials (it's missing or doesn't parse yet)"))
    try:
        suites = json.loads((repo / "evals" / "suites.json").read_text())
        good = isinstance(suites, dict) and len(suites) >= 2 and all(isinstance(v, list) and set(v) <= ids for v in suites.values())
        out.append((good, "evals/suites.json maps at least two suites to known task ids"))
    except (OSError, ValueError):
        out.append((False, "evals/suites.json maps at least two suites to known task ids (it's missing or isn't valid JSON yet)"))
    return out + dataset_check(repo, start, 2)


def check_eid5(repo: Path, start: str | None) -> Result:
    out: Result = []
    g2 = repo / "evals" / "gate2.py"
    out.append((g2.is_file() and "check" in g2.read_text(), "evals/gate2.py exists and reuses check()"))
    has_tests = any("gate2" in p.read_text(errors="ignore") for p in (repo / "tests").glob("test_*.py"))
    out.append((has_tests, "A test in tests/ exercises gate2"))
    ok, tail = pytest(repo)
    out.append((ok, f"pytest passes ({tail})" if ok else f"pytest passes (now: {tail})"))
    for name in ("tiers.md", "online.md", "eval-report.md"):
        out.append((text_ok(repo / "analysis" / name), f"analysis/{name} is written"))
    return out


def check_lat2(repo: Path, start: str | None) -> Result:
    out: Result = []
    pred = repo / "predictions.txt"
    words = [w.strip(" .,:-").lower() for w in pred.read_text().split()] if pred.is_file() else []
    guesses = [w for w in words if w in VERDICTS]
    if len(guesses) < 5:
        out.append((False, "predictions.txt holds your five predictions, one per line: allow, approve or deny "
                    f"({len(guesses)} so far)"))
    else:
        r = py(repo, "import json;from agentlab.policy import authorize, RunContext;c=RunContext('T-1002','a@x.example','pro');"
                     f"print(json.dumps([authorize(n,a,c).verdict for n,a in {LAT2_ACTIONS!r}]))")
        real = json.loads(r.stdout) if r.returncode == 0 else None
        if real is None:
            out.append((False, "agentlab/policy.py's authorize runs (it fails: " + (r.stderr.strip().splitlines()[-1:] or [""])[0] + ")"))
        else:
            right = sum(g == v for g, v in zip(guesses[:5], real))
            out.append((True, "predictions.txt holds your five predictions" + (" (all five match the policy)" if right == 5 else
                        f" ({right} of 5 match the policy; run lab moment to see which)")))
    wa = repo / "working-agreement.md"
    body = wa.read_text().lower() if wa.is_file() else ""
    missing = [h for h in ("tools", "data", "autonomy", "review", "accountability") if h not in body]
    out.append((wa.is_file() and not missing and len(body) >= 400,
                "working-agreement.md has Tools, Data, Autonomy, Review and Accountability"
                + (f" (missing: {', '.join(missing)})" if wa.is_file() and missing else "" if wa.is_file() else " (not written yet)")))
    return out


def check_lat4(repo: Path, start: str | None) -> Result:
    out: Result = []
    try:
        base = json.loads((repo / "evals" / "baseline.json").read_text())
        out.append((isinstance(base, dict), "evals/baseline.json is recorded"))
    except (OSError, ValueError):
        out.append((False, "evals/baseline.json is recorded from the three good fixtures"))
    try:
        cand = json.loads((repo / "candidate.json").read_text())
        out.append(("pass_at_1" in cand, "candidate.json holds the candidate's score"))
    except (OSError, ValueError):
        out.append((False, "candidate.json holds the candidate's score, from evals/fixtures/bad.jsonl"))
    memo = repo / "ship-memo.md"
    lines = [ln for ln in memo.read_text().splitlines() if ln.strip()] if memo.is_file() else []
    out.append((len(lines) >= 5, f"ship-memo.md has your five lines ({len(lines)} so far)"))
    return out


CHECKS = {name[6:]: fn for name, fn in globals().items() if name.startswith("check_")}


def run(name: str, repo: Path, start: str | None) -> Result:
    fn = CHECKS.get(name)
    if fn is None:
        return [(False, f"no check called {name!r}")]
    try:
        return fn(repo, start)
    except subprocess.TimeoutExpired:
        return [(False, "The check finishes within its time limit (it timed out)")]
    except Exception as e:  # noqa: BLE001 — a learner's half-written file must never crash the checker
        return [(False, f"The check can read your work (it couldn't: {type(e).__name__}: {e})")]
