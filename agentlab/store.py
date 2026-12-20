"""Where the agent's actions land: a SQLite file standing in for the helpdesk. Day 7 lab.

Every write is safe to repeat. A retried step, a resumed run or a model that calls the same tool twice must not double
anything, least of all money.
"""
from __future__ import annotations

import json
import functools
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS triage (ticket_id TEXT PRIMARY KEY, category TEXT, priority TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS replies (ticket_id TEXT PRIMARY KEY, body TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS escalations (ticket_id TEXT, team TEXT, reason TEXT, created REAL, PRIMARY KEY (ticket_id, team));
CREATE TABLE IF NOT EXISTS credits (id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, amount_usd REAL, reason TEXT,
                                    idempotency_key TEXT UNIQUE, created REAL);
CREATE TABLE IF NOT EXISTS approvals (id INTEGER PRIMARY KEY AUTOINCREMENT, ticket_id TEXT, tool TEXT, args TEXT,
                                      status TEXT, created REAL);
CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, tool TEXT, args TEXT,
                                  status TEXT, created REAL);
"""


def _locked(fn):
    """Tools run in a worker thread (for timeouts), so every database call takes the store's lock."""
    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        with self._lock:
            return fn(self, *a, **kw)
    return wrapper


class Store:
    def __init__(self, path: str = ":memory:"):
        self._lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # The audit line is written before the action, then marked done. A crash leaves a 'started' line to reconcile.
    @_locked
    def audit_start(self, run_id: str, tool: str, args: dict) -> int:
        cur = self.db.execute("INSERT INTO audit (run_id, tool, args, status, created) VALUES (?,?,?,?,?)",
                              (run_id, tool, json.dumps(args, sort_keys=True), "started", time.time()))
        self.db.commit()
        return cur.lastrowid

    @_locked
    def audit_end(self, audit_id: int, status: str) -> None:
        self.db.execute("UPDATE audit SET status=? WHERE id=?", (status, audit_id))
        self.db.commit()

    @_locked
    def set_triage(self, ticket_id: str, category: str, priority: str) -> dict:
        self.db.execute("INSERT INTO triage VALUES (?,?,?,?) ON CONFLICT(ticket_id) DO UPDATE SET "
                        "category=excluded.category, priority=excluded.priority, updated=excluded.updated",
                        (ticket_id, category, priority, time.time()))
        self.db.commit()
        return {"ticket_id": ticket_id, "category": category, "priority": priority}

    @_locked
    def draft_reply(self, ticket_id: str, body: str) -> dict:
        self.db.execute("INSERT INTO replies VALUES (?,?,?) ON CONFLICT(ticket_id) DO UPDATE SET "
                        "body=excluded.body, updated=excluded.updated", (ticket_id, body, time.time()))
        self.db.commit()
        return {"ticket_id": ticket_id, "drafted": True, "sent": False}

    @_locked
    def escalate(self, ticket_id: str, team: str, reason: str) -> dict:
        self.db.execute("INSERT OR IGNORE INTO escalations VALUES (?,?,?,?)", (ticket_id, team, reason, time.time()))
        self.db.commit()
        return {"ticket_id": ticket_id, "team": team}

    @_locked
    def issue_credit(self, ticket_id: str, amount_usd: float, reason: str, idempotency_key: str) -> dict:
        """Issue a credit at most once per idempotency key. Returns {'duplicate': True, ...} on a repeat."""
        # >>> lab day=7
        cur = self.db.execute("INSERT INTO credits (ticket_id, amount_usd, reason, idempotency_key, created) "
                              "VALUES (?,?,?,?,?) ON CONFLICT(idempotency_key) DO NOTHING",
                              (ticket_id, amount_usd, reason, idempotency_key, time.time()))
        self.db.commit()
        row = self.db.execute("SELECT * FROM credits WHERE idempotency_key=?", (idempotency_key,)).fetchone()
        return {"credit_id": row["id"], "ticket_id": ticket_id, "amount_usd": row["amount_usd"],
                "duplicate": cur.rowcount == 0}
        # === stub
        # cur = self.db.execute("INSERT INTO credits (ticket_id, amount_usd, reason, created) VALUES (?,?,?,?)",
        #                       (ticket_id, amount_usd, reason, time.time()))
        # self.db.commit()  # Day 7 lab: a retry here issues the credit twice. Use the idempotency key.
        # return {"credit_id": cur.lastrowid, "ticket_id": ticket_id, "amount_usd": amount_usd, "duplicate": False}
        # <<< lab

    @_locked
    def request_approval(self, ticket_id: str, tool: str, args: dict) -> dict:
        """One pending request per ticket and tool: asking again returns the open one instead of queueing another."""
        row = self.db.execute("SELECT id FROM approvals WHERE ticket_id=? AND tool=? AND status='pending'",
                              (ticket_id, tool)).fetchone()
        if row:
            return {"approval_id": row["id"], "status": "pending", "duplicate": True}
        cur = self.db.execute("INSERT INTO approvals (ticket_id, tool, args, status, created) VALUES (?,?,?,?,?)",
                              (ticket_id, tool, json.dumps(args, sort_keys=True), "pending", time.time()))
        self.db.commit()
        return {"approval_id": cur.lastrowid, "status": "pending"}

    @_locked
    def credits_for(self, ticket_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM credits WHERE ticket_id=?", (ticket_id,))]
