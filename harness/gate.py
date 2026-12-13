"""Deterministic admission for environment tool calls (component gate).

The gate checks proposed calls before they reach the environment. A rejected call
returns an error so the agent can revise it. The checks cover these cases:
  - protected customer-data tools need a successful log_verification for that user_id (PROTECTED_USER_TOOLS);
  - call_discoverable_agent_tool needs the tool to have been unlocked successfully;
  - non-repeatable effects (verification, unlock, give user tool, transfer, identical email change) are not repeated,
    neither within one batch nor after a confirmed success. A result starting with "failed to" is a failure, and an
    email change is a duplicate only if it sets the user's current (latest confirmed) email, so A -> B -> A passes.
From the domain policy ("for any scenario involving accessing customer information in internal databases, you must
first verify their identity"): a call_discoverable_agent_tool whose inner arguments name a user_id also needs that user
to be verified. Discoverable tools that touch no customer record (e.g. an emergency transfer tool) are not blocked.
"""
from __future__ import annotations

import json

PROTECTED_USER_TOOLS = {"change_user_email", "get_credit_card_accounts_by_user",
                        "get_credit_card_transactions_by_user", "get_referrals_by_user"}
NONREPEATABLE = {"change_user_email", "give_discoverable_user_tool", "log_verification",
                 "transfer_to_human_agents", "unlock_discoverable_agent_tool"}

MISSING_VERIFICATION = "customer-specific data access requires a successful verification log for this user"
REPEATED_VERIFICATION = ("verification was already logged successfully in this conversation; do not create another "
                         "record")
LOCKED = "the requested agent-discoverable tool has not been successfully unlocked"
DUPLICATE = "the same side effect was already confirmed successful; do not repeat it"
SAME_BATCH = "the same non-repeatable side effect appears more than once in this batch"


def inner_arguments(arguments: dict) -> dict:
    inner = arguments.get("arguments")
    if isinstance(inner, str):
        try:
            inner = json.loads(inner)
        except ValueError:
            return {}
    return inner if isinstance(inner, dict) else {}


def _key(name: str, arguments: dict) -> tuple[str, str]:
    if name == "unlock_discoverable_agent_tool":
        return name, str(arguments.get("agent_tool_name"))
    if name == "give_discoverable_user_tool":
        return name, str(arguments.get("discoverable_tool_name"))
    if name in ("log_verification", "transfer_to_human_agents"):
        return name, ""
    return name, json.dumps(arguments, sort_keys=True)


class Ledger:
    """Successful environment effects observed so far in one conversation."""

    def __init__(self):
        self.verified_users: set[str] = set()
        self.unlocked: set[str] = set()
        self.succeeded: set[tuple[str, str]] = set()
        self.emails: dict[str, str] = {}       # user_id -> latest confirmed email

    def observe(self, name: str, arguments: dict, content: str | None, error: bool) -> None:
        text = (content or "").strip()
        if error or text.lower().startswith(("error", "failed to")):
            return
        if name == "log_verification" and arguments.get("user_id"):
            self.verified_users.add(str(arguments["user_id"]))
        if name == "unlock_discoverable_agent_tool" and arguments.get("agent_tool_name"):
            self.unlocked.add(str(arguments["agent_tool_name"]).strip())
        if name == "change_user_email" and arguments.get("user_id"):
            self.emails[str(arguments["user_id"])] = str(arguments.get("new_email"))
        elif name in NONREPEATABLE:
            self.succeeded.add(_key(name, arguments))

    def review(self, calls: list[tuple[str, dict]]) -> list[str | None]:
        """One denial reason (or None) per proposed (name, arguments)."""
        out, batch = [], set()
        for name, args in calls:
            reason = None
            if name in PROTECTED_USER_TOOLS:
                uid = args.get("user_id")
                if not uid or str(uid) not in self.verified_users:
                    reason = MISSING_VERIFICATION
            elif name == "log_verification" and ("log_verification", "") in self.succeeded:
                reason = REPEATED_VERIFICATION
            elif name == "call_discoverable_agent_tool":
                tool = str(args.get("agent_tool_name") or "").strip()
                uid = inner_arguments(args).get("user_id")
                if tool not in self.unlocked:
                    reason = LOCKED
                elif uid and str(uid) not in self.verified_users:
                    reason = MISSING_VERIFICATION
            if reason is None and name in NONREPEATABLE:
                k = _key(name, args)
                if k in batch:
                    reason = SAME_BATCH
                elif name == "change_user_email":
                    uid = str(args.get("user_id"))
                    if uid in self.emails and self.emails[uid] == str(args.get("new_email")):
                        reason = DUPLICATE
                elif k in self.succeeded:
                    reason = DUPLICATE
                batch.add(k)
            out.append(reason)
        return out


def _selftest():
    L = Ledger()
    r = L.review([("get_referrals_by_user", {"user_id": "u1"}),
                  ("call_discoverable_agent_tool", {"agent_tool_name": "t", "arguments": {"user_id": "u1"}}),
                  ("call_discoverable_agent_tool", {"agent_tool_name": "x", "arguments": "{}"})])
    assert r == [MISSING_VERIFICATION, LOCKED, LOCKED], r
    L.observe("log_verification", {"user_id": "u1"}, "Verification logged", False)
    L.observe("unlock_discoverable_agent_tool", {"agent_tool_name": "t"}, "Tool t unlocked", False)
    L.observe("unlock_discoverable_agent_tool", {"agent_tool_name": "x"}, "Error: unknown tool", False)
    r = L.review([("get_referrals_by_user", {"user_id": "u1"}),
                  ("call_discoverable_agent_tool", {"agent_tool_name": "t", "arguments": json.dumps({"user_id": "u1"})}),
                  ("call_discoverable_agent_tool", {"agent_tool_name": "t", "arguments": {"user_id": "u2"}}),
                  ("call_discoverable_agent_tool", {"agent_tool_name": "x", "arguments": {}}),
                  ("log_verification", {"user_id": "u1"}),
                  ("unlock_discoverable_agent_tool", {"agent_tool_name": "t"}),
                  ("give_discoverable_user_tool", {"discoverable_tool_name": "g"}),
                  ("give_discoverable_user_tool", {"discoverable_tool_name": "g"})])
    assert r == [None, None, MISSING_VERIFICATION, LOCKED, REPEATED_VERIFICATION, DUPLICATE, None, SAME_BATCH], r
    # "Failed to log verification" is a failure: not verified, and verification may be retried
    L2 = Ledger()
    L2.observe("log_verification", {"user_id": "u9"}, "Failed to log verification: Record may already exist.", False)
    assert L2.verified_users == set() and L2.review([("log_verification", {"user_id": "u9"})]) == [None]
    # email: setting the current email again is a duplicate; changing back to an older one (A -> B -> A) is not
    L.observe("change_user_email", {"user_id": "u1", "new_email": "a@x"}, "Email updated", False)
    L.observe("change_user_email", {"user_id": "u1", "new_email": "b@x"}, "Email updated", False)
    r = L.review([("change_user_email", {"user_id": "u1", "new_email": "b@x"})])
    assert r == [DUPLICATE], r
    r = L.review([("change_user_email", {"user_id": "u1", "new_email": "a@x"})])
    assert r == [None], r
    r = L.review([("change_user_email", {"user_id": "u1", "new_email": "a@x"}),
                  ("change_user_email", {"user_id": "u1", "new_email": "a@x"})])
    assert r == [None, SAME_BATCH], r
    print("gate self-test passed")


if __name__ == "__main__":
    _selftest()
