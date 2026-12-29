"""Day 5: talking to an agent you don't run, in the shape of the A2A protocol (version 1.0).

MCP connects an agent to tools and data; A2A connects an agent to another agent, which keeps its own tools, memory
and reasoning private. This module is an in-process model of the parts of A2A 1.0 a team leans on, so the lab needs
no network (https://a2a-protocol.org/latest/specification/, read 2026-12-29):

- **Agent Card**, published at /.well-known/agent-card.json. Required fields: name, description, supportedInterfaces
  (each with url, protocolBinding and protocolVersion), version, capabilities, defaultInputModes, defaultOutputModes,
  skills. Each skill needs id, name, description and tags.
- **Task states**: SUBMITTED, WORKING, INPUT_REQUIRED and AUTH_REQUIRED (interrupted: the task waits for the client),
  COMPLETED, FAILED, CANCELED and REJECTED (terminal). The spec defines the states; ALLOWED below is this lab's
  transition table built from them: terminal states never change, interrupted ones resume to WORKING.
- **Results go in Artifacts**, not in the agent's chat messages. Operations include SendMessage and GetTask (JSON-RPC
  binding names).

Our cards use https URLs on quillbox.example, a fictional domain.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CARDS = Path(__file__).resolve().parent.parent / "data" / "org" / "cards"

SUBMITTED, WORKING = "TASK_STATE_SUBMITTED", "TASK_STATE_WORKING"
INPUT_REQUIRED, AUTH_REQUIRED = "TASK_STATE_INPUT_REQUIRED", "TASK_STATE_AUTH_REQUIRED"
COMPLETED, FAILED = "TASK_STATE_COMPLETED", "TASK_STATE_FAILED"
CANCELED, REJECTED = "TASK_STATE_CANCELED", "TASK_STATE_REJECTED"
TERMINAL = {COMPLETED, FAILED, CANCELED, REJECTED}
INTERRUPTED = {INPUT_REQUIRED, AUTH_REQUIRED}
ALLOWED = {
    SUBMITTED: {WORKING, REJECTED, CANCELED, FAILED},
    WORKING: {COMPLETED, FAILED, CANCELED, INPUT_REQUIRED, AUTH_REQUIRED},
    INPUT_REQUIRED: {WORKING, CANCELED, FAILED},
    AUTH_REQUIRED: {WORKING, CANCELED, FAILED},
}
REQUIRED_CARD = ("name", "description", "supportedInterfaces", "version", "capabilities", "defaultInputModes",
                 "defaultOutputModes", "skills")
REQUIRED_INTERFACE = ("url", "protocolBinding", "protocolVersion")
REQUIRED_SKILL = ("id", "name", "description", "tags")


def load_card(name: str) -> dict:
    return json.loads((CARDS / f"{name}.json").read_text())


def validate_card(card: dict) -> list[str]:
    """Every problem with an Agent Card, one phrase each:
    "missing <field>" for a required card field that is absent or empty;
    "interface <i>: missing <field>" and "interface <i>: url must be https";
    "skill <i>: missing <field>" (tags must be a non-empty list). Empty means valid."""
    # >>> lab org=5
    out = []
    for f in REQUIRED_CARD:
        if f not in card or (card[f] in (None, "", [], {}) and f != "capabilities"):
            out.append(f"missing {f}")
    for i, itf in enumerate(card.get("supportedInterfaces") or []):
        for f in REQUIRED_INTERFACE:
            if not itf.get(f):
                out.append(f"interface {i}: missing {f}")
        if itf.get("url") and not str(itf["url"]).startswith("https://"):
            out.append(f"interface {i}: url must be https")
    for i, sk in enumerate(card.get("skills") or []):
        for f in REQUIRED_SKILL:
            v = sk.get(f)
            if not v or (f == "tags" and not isinstance(v, list)):
                out.append(f"skill {i}: missing {f}")
    return out
    # === stub
    # return []   # Day 5 lab: any JSON is a valid card
    # <<< lab


class InvalidTransition(ValueError):
    pass


@dataclass
class Task:
    id: str
    context_id: str
    state: str = SUBMITTED
    history: list[str] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    status_message: str = ""

    def to_json(self) -> dict:
        return {"id": self.id, "contextId": self.context_id, "status": {"state": self.state, "message": self.status_message},
                "artifacts": self.artifacts, "history": self.history}


def transition(task: Task, new_state: str) -> Task:
    """Move the task to new_state if ALLOWED permits it, appending the old state to history; otherwise raise
    InvalidTransition naming both states. Terminal states never change."""
    # >>> lab org=5
    if new_state not in ALLOWED.get(task.state, set()):
        raise InvalidTransition(f"{task.state} -> {new_state} is not allowed")
    task.history.append(task.state)
    task.state = new_state
    return task
    # === stub
    # task.history.append(task.state)   # Day 5 lab: any state can follow any other, even after COMPLETED
    # task.state = new_state
    # return task
    # <<< lab


def route(tag: str, cards: list[dict]) -> dict | None:
    """The first card that is valid and has a skill tagged `tag`, or None. Never route to an invalid card."""
    # >>> lab org=5
    for c in cards:
        if not validate_card(c) and any(tag in (s.get("tags") or []) for s in c.get("skills", [])):
            return c
    return None
    # === stub
    # return cards[0] if cards else None   # Day 5 lab: the first agent gets every task, whatever it can do
    # <<< lab


EMAIL = re.compile(r"[a-z0-9._-]+@[a-z0-9.-]+\.[a-z]+", re.I)
AMOUNT = re.compile(r"\$(\d+(?:\.\d+)?)")


class BillingAgentServer:
    """A stand-in remote billing agent behind a JSON-RPC-shaped SendMessage. It asks for input when the message lacks
    a customer email; otherwise it records the credit request and completes with an artifact. It never moves money
    itself in this lab: the artifact is a credit *proposal* the caller's guard decides on."""

    def __init__(self):
        self.card = load_card("billing")
        self.tasks: dict[str, Task] = {}

    def handle(self, request: dict) -> dict:
        if request.get("method") != "SendMessage":
            return {"jsonrpc": "2.0", "id": request.get("id"), "error": {"code": -32601, "message": "Method not found"}}
        msg = request["params"]["message"]
        text = " ".join(p.get("text", "") for p in msg.get("parts", []))
        task = self.tasks.get(msg.get("taskId", "")) or Task(str(uuid.uuid4()), msg.get("contextId") or str(uuid.uuid4()))
        self.tasks[task.id] = task
        try:
            transition(task, WORKING)
        except InvalidTransition as e:
            return {"jsonrpc": "2.0", "id": request.get("id"), "error": {"code": -32002, "message": str(e)}}
        email, amount = EMAIL.search(text), AMOUNT.search(text)
        if not email:
            task.status_message = "Which customer? Send their email address."
            transition(task, INPUT_REQUIRED)
        else:
            task.artifacts.append({"artifactId": f"credit-{task.id[:8]}", "name": "credit-proposal",
                                   "parts": [{"data": {"email": email.group(0).lower(),
                                                       "amount_usd": float(amount.group(1)) if amount else 0.0}}]})
            transition(task, COMPLETED)
        return {"jsonrpc": "2.0", "id": request.get("id"), "result": {"task": task.to_json()}}


def send_message(server: BillingAgentServer, text: str, task_id: str = "", rid: int = 1) -> dict:
    """A client's SendMessage request (JSON-RPC binding), answered in process."""
    msg = {"messageId": str(uuid.uuid4()), "role": "ROLE_USER", "parts": [{"text": text}]}
    if task_id:
        msg["taskId"] = task_id
    return server.handle({"jsonrpc": "2.0", "id": rid, "method": "SendMessage", "params": {"message": msg}})
