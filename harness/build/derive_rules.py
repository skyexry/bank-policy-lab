"""Offline derivation of data/derived_rules.json from the knowledge base and the official tool code. No labels, no
task data.

The args component uses `args_v2` (and `read_tools` / `base_read_tools` to tell lookups from writes); the other tables
are produced by the same run and kept in the file.
args_v2   From the KNOWLEDGE BASE only. For each discoverable WRITE tool, the procedure documents that name it and the
          tool's parameter list (official docstring) are shown to the model, which quotes character for character the
          rules that determine each rule-derived parameter (amounts, eligibility flags, liability, categories), with the
          source document; identifiers are skipped. Every quote is located in the documents in code; a quote that is
          not found is dropped.
reads, reads_v2  From the KNOWLEDGE BASE only: the read tools whose lookup the procedure for each write tool asks for.
args      Earlier form of args_v2 (rules without verified quotes).
order     From the OFFICIAL TOOL CODE only: the conditions on the customer's records that make each write tool refuse.

All tables use deepseek-flash, thinking off, temperature 0, JSON output, with the prompts below applied uniformly to
every tool. The output records the model, date and hashes of the corpus and tools.py; a table is re-derived only when
it is missing or its prompt changed. The file is not edited by hand.
Usage: python harness/build/derive_rules.py [out.json]   (default: harness/data/derived_rules.json; DeepSeek API)
"""
from __future__ import annotations

import ast
import glob
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import tau2  # noqa: E402
from tau2.utils.utils import DATA_DIR  # noqa: E402

DOCS_DIR = os.path.join(DATA_DIR, "tau2", "domains", "banking_knowledge", "documents")
TOOLS_PY = os.path.join(os.path.dirname(tau2.__file__), "domains", "banking_knowledge", "tools.py")
MODEL = "deepseek/deepseek-flash"
DOC_CHARS = 14000

READS_PROMPT = """You are given internal procedure document(s) of a bank that use the action tool {write}, and a catalog of read-only lookup tools the bank agent can unlock.

Go through the workflow in these documents that uses {write}, step by step. For every step or listed requirement that asks the agent to verify, check, confirm, review or look up something about the customer's records (eligibility conditions included), quote it and name the catalog tool that reports the information needed for it, or null if no catalog tool reports it (for example when the information comes from the customer or from the customer's profile).

Return only a JSON object: {{"checks": [{{"step": "<short verbatim quote>", "tool": "<exact tool name from the catalog, or null>"}}]}}.

Lookup tool catalog:
{catalog}

Procedure document(s):
{docs}"""

ORDER_PROMPT = """Below is the Python implementation of a bank action tool, {write}, and of the module helpers it calls.

List the conditions on the current state of the customer's records (other accounts, cards, disputes, orders, statuses, ages or dates, balances) that make this tool refuse to act. Ignore checks of argument format, missing or invalid parameters, unknown IDs, ownership of the record, and duplicate submissions. Write each condition as one plain sentence a bank agent can act on, without code or table names, and say what the tool requires rather than how it is checked.

Return only a JSON object: {{"preconditions": ["<sentence>", ...]}}. Return an empty list if there are none.

Implementation:
{code}"""


ARGS_PROMPT = """Below are the bank's procedure document(s) that use the action tool {write}, and the tool's parameters from its official definition.

For each parameter whose value the agent must determine by applying a rule, table, threshold or condition stated in these documents (for example amounts, fees, eligibility flags, liability, categories or reason codes), quote verbatim the sentences or table rows that determine it. Skip parameters that are only identifiers or facts copied from records or from the customer (IDs, names, dates the customer gives, free-text descriptions), and parameters the documents give no rule for.

Return only a JSON object: {{"args": [{{"name": "<parameter name>", "rule": "<verbatim quote(s) from the documents>"}}]}}. Return an empty list if no parameter qualifies.

Parameters:
{params}

Procedure document(s):
{docs}"""


# Version 2 tables (keys reads_v2 / args_v2).
# reads_v2 adds, per check, whether the workflow does it before or after the write (only "before" checks hold a write)
# and the source document; args_v2 asks for character-exact quotes with their document, which the program verifies.
READS_PROMPT_V2 = """You are given internal procedure document(s) of a bank that mention the action tool {write}, and a catalog of read-only lookup tools the bank agent can use.

Find the procedure in these documents in which the agent calls {write}, and go through it step by step. Use only that procedure: a document may also describe other requests that merely mention {write} (for example another request in which {write} is one possible step); do not take requirements of those other requests unless the documents also state them as requirements for calling {write}. For every step or listed requirement of that procedure that asks the agent to verify, check, confirm, review or look up something about the customer's records (eligibility conditions included):
- quote it, copied character for character from one document (a short sentence or phrase, no "..." inside);
- give the title of that document;
- name the catalog tool that reports the information needed for it, or null if no catalog tool reports it (for example when the information comes from the customer or from the customer's profile);
- in "why", say in a few words how the step relates to the call to {write} (for example "decides whether {write} may be called" or "confirms the result of {write}");
- say when the workflow does this step relative to calling {write} itself, not relative to other tools of the same workflow: "before" if it is done before {write} is called, which includes every step whose result decides whether to call {write} or with which values, even when that step comes after other tools of the workflow; "after" only if the workflow calls {write} first and does this step afterwards.

Return only a JSON object: {{"checks": [{{"step": "<exact quote>", "doc": "<document title>", "tool": "<exact tool name from the catalog, or null>", "why": "<a few words>", "when": "before" or "after"}}]}}.

Lookup tool catalog:
{catalog}

Procedure document(s):
{docs}"""

ARGS_PROMPT_V2 = """Below are the bank's procedure document(s) that use the action tool {write}, and the tool's parameters from its official definition.

For each parameter whose value the agent must determine by applying a rule, table, threshold or condition stated in these documents (for example amounts, fees, eligibility flags, liability, categories or reason codes), copy the sentences or table rows that determine it. Each quote must be copied character for character from one document: do not join separate passages, shorten, paraphrase or use "..." inside a quote; give several quotes instead. Give the title of the document each quote is from. Skip parameters that are only identifiers or facts copied from records or from the customer (IDs, names, dates the customer gives, free-text descriptions), and parameters the documents give no rule for.

Return only a JSON object: {{"args": [{{"name": "<parameter name>", "quotes": [{{"doc": "<document title>", "text": "<exact quote>"}}]}}]}}. Return an empty list if no parameter qualifies.

Parameters:
{params}

Procedure document(s):
{docs}"""


def norm(text: str) -> str:
    """Comparison form for verbatim checks: case, whitespace, typographic quotes/dashes and markdown marks ignored."""
    t = (text or "").translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                                              "\u2013": "-", "\u2014": "-", "\u00a0": " "}))
    t = re.sub(r"[*`#|]", " ", t)
    return re.sub(r"\s+", " ", t).strip().casefold()


def locate(quote: str, docs: list[dict], title: str = "") -> dict | None:
    """The document that contains the quote verbatim (normalised), preferring the one with the given title."""
    q = norm(quote)
    if len(q) < 8:
        return None
    ordered = sorted(docs, key=lambda d: norm(d["title"]) != norm(title))
    return next((d for d in ordered if q in norm(d["content"])), None)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def tools_from_code():
    """{name: (kind, source with helpers, docstring)} for every discoverable tool, from tools.py's decorators."""
    src = open(TOOLS_PY).read()
    tree = ast.parse(src)
    helpers = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KnowledgeTools")
    out = {}
    for n in cls.body:
        if not isinstance(n, ast.FunctionDef):
            continue
        for d in n.decorator_list:
            if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "is_discoverable_tool":
                kind = ast.unparse(d.args[0]).split(".")[-1] if d.args else "?"
                called = sorted({c.func.id for c in ast.walk(n) if isinstance(c, ast.Call)
                                 and isinstance(c.func, ast.Name) and c.func.id in helpers})
                code = "\n\n".join([ast.get_source_segment(src, n)] + [helpers[h] for h in called])
                out[n.name] = (kind, code, ast.get_docstring(n) or "")
    return out, sha(src)


# Base (always available) lookups of customer records that the reads_v2 catalog includes besides the discoverable
# ones. The profile lookups (get_user_information_by_*) are left out: the agent runs one for identity verification, and
# the prompt maps profile information to null.
BASE_READS = ("get_credit_card_accounts_by_user", "get_credit_card_transactions_by_user", "get_referrals_by_user")


def base_reads_from_code() -> dict[str, str]:
    """{name: docstring} for BASE_READS, which must be READ tools of KnowledgeTools (checked)."""
    src = open(TOOLS_PY).read()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "KnowledgeTools")
    out = {}
    for n in cls.body:
        if isinstance(n, ast.FunctionDef) and n.name in BASE_READS:
            assert any(isinstance(d, ast.Call) and getattr(d.func, "id", "") == "is_tool"
                       and ast.unparse(d.args[0]).endswith("READ") for d in n.decorator_list), n.name
            out[n.name] = ast.get_docstring(n) or ""
    assert set(out) == set(BASE_READS), set(BASE_READS) - set(out)
    return out


def load_docs():
    docs = [json.load(open(p)) for p in sorted(glob.glob(f"{DOCS_DIR}/*.json"))]
    return docs, sha(json.dumps([(d.get("id"), d["title"], d["content"]) for d in docs]))


def ask(prompt: str) -> dict:
    import litellm
    err = None
    for attempt in range(4):
        try:
            r = litellm.completion(model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0,
                                   extra_body={"thinking": {"type": "disabled"}}, response_format={"type": "json_object"})
            u = r.usage
            ask.tokens.append((u.prompt_tokens, u.completion_tokens))
            return json.loads(r.choices[0].message.content)
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 ** attempt)
    raise err


ask.tokens = []


def main(out_path: str):
    tools, tools_hash = tools_from_code()
    docs, corpus_hash = load_docs()
    writes = sorted(t for t, (k, _, _) in tools.items() if k == "WRITE" and t != "example_agent_tool_0000")
    reads = sorted(t for t, (k, _, _) in tools.items() if k == "READ")
    intro = {}
    for r in reads:
        for d in docs:
            if r in d["content"] and (r not in intro or "internal" in d["title"].lower()):
                intro[r] = d["title"]
    catalog = "\n".join(f"- {r}: {tools[r][2].split('Args:')[0].strip()} (KB document: {intro.get(r, 'none')})"
                        for r in reads)
    base = base_reads_from_code()
    catalog_v2 = catalog + "\n" + "\n".join(f"- {r}: {doc.split('Args:')[0].strip()} (always available: called "
                                             "directly, no unlock needed)" for r, doc in base.items())
    lookups_v2 = set(reads) | set(base)

    def reads_for(w):
        ds = [d for d in docs if w in d["content"]]
        if not ds:
            return w, {"required": [], "docs": []}
        body = "\n\n=====\n\n".join(f"# {d['title']}\n{d['content']}" for d in ds)[:DOC_CHARS]
        res = ask(READS_PROMPT.format(write=w, catalog=catalog, docs=body))
        checks = [x for x in res.get("checks", []) if isinstance(x, dict)]
        req, seen = [], set()
        for x in checks:
            if x.get("tool") in reads and x["tool"] not in seen:
                seen.add(x["tool"])
                req.append({"tool": x["tool"], "step": str(x.get("step", ""))[:300]})
        return w, {"required": req, "checks": checks, "docs": [d["title"] for d in ds]}

    def args_for(w):
        ds = [d for d in docs if w in d["content"]]
        params = tools[w][2].split("Args:", 1)[1].split("Returns:", 1)[0].strip() if "Args:" in tools[w][2] else ""
        if not ds or not params:
            return w, []
        body = "\n\n=====\n\n".join(f"# {d['title']}\n{d['content']}" for d in ds)[:DOC_CHARS]
        res = ask(ARGS_PROMPT.format(write=w, params=params, docs=body))
        return w, [{"name": str(x.get("name")), "rule": str(x.get("rule", ""))[:1500]} for x in res.get("args", [])
                   if isinstance(x, dict) and x.get("name") and str(x.get("rule", "")).strip()]

    def reads_for_v2(w):
        ds = [d for d in docs if w in d["content"]]
        if not ds:
            return w, {"required": [], "after": [], "checks": [], "dropped": [], "docs": []}
        body = "\n\n=====\n\n".join(f"# {d['title']}\n{d['content']}" for d in ds)[:DOC_CHARS]
        res = ask(READS_PROMPT_V2.format(write=w, catalog=catalog_v2, docs=body))
        checks, dropped = [], []
        for x in res.get("checks", []):
            if not isinstance(x, dict):
                continue
            src = locate(str(x.get("step", "")), ds, str(x.get("doc", "")))
            when = str(x.get("when", "")).strip().lower()
            if src is None or when not in ("before", "after"):
                dropped.append(x)
                continue
            checks.append({"step": str(x["step"]).strip(), "doc": src["title"], "doc_id": src.get("id"),
                           "tool": x.get("tool") if x.get("tool") in lookups_v2 else None,
                           "why": str(x.get("why", ""))[:200], "when": when})
        before, after = {}, {}
        for c in checks:
            if c["tool"]:
                (before if c["when"] == "before" else after).setdefault(c["tool"], c)
        req = [{"tool": t, "step": c["step"], "doc": c["doc"]} for t, c in before.items()]
        aft = [{"tool": t, "step": c["step"], "doc": c["doc"]} for t, c in after.items() if t not in before]
        return w, {"required": req, "after": aft, "checks": checks, "dropped": dropped, "docs": [d["title"] for d in ds]}

    def args_for_v2(w):
        ds = [d for d in docs if w in d["content"]]
        params = tools[w][2].split("Args:", 1)[1].split("Returns:", 1)[0].strip() if "Args:" in tools[w][2] else ""
        if not ds or not params:
            return w, {"args": [], "dropped": []}
        names = set(re.findall(r"^\s*(\w+)\s*(?:\(|:)", params, re.M))
        body = "\n\n=====\n\n".join(f"# {d['title']}\n{d['content']}" for d in ds)[:DOC_CHARS]
        res = ask(ARGS_PROMPT_V2.format(write=w, params=params, docs=body))
        out, dropped = [], []
        for x in res.get("args", []):
            if not isinstance(x, dict) or str(x.get("name")) not in names:
                dropped.append(x)
                continue
            quotes = []
            for q in x.get("quotes") or []:
                src = locate(str((q or {}).get("text", "")), ds, str((q or {}).get("doc", ""))) if isinstance(q, dict) else None
                if src is None:
                    dropped.append({"name": x["name"], "quote": q})
                elif all(norm(q["text"]) != norm(k["text"]) for k in quotes):
                    quotes.append({"doc": src["title"], "doc_id": src.get("id"), "text": str(q["text"]).strip()})
            if quotes:
                out.append({"name": str(x["name"]), "quotes": quotes})
        return w, {"args": out, "dropped": dropped}

    def order_for(w):
        res = ask(ORDER_PROMPT.format(write=w, code=tools[w][1]))
        return w, [str(x) for x in res.get("preconditions", []) if str(x).strip()]

    old = json.load(open(out_path)) if os.path.exists(out_path) else {}
    same = old.get("tools_sha") == tools_hash and old.get("corpus_sha") == corpus_hash

    def table(key, prompt, fn):   # re-asked only if missing or its prompt (with catalog) changed; keeps frozen tables
        if same and key in old and old.get("prompts", {}).get(key) == prompt:
            return old[key]
        with ThreadPoolExecutor(8) as ex:
            return dict(ex.map(fn, writes))
    reads_map = table("reads", READS_PROMPT, reads_for)
    order_map = table("order", ORDER_PROMPT, order_for)
    args_map = table("args", ARGS_PROMPT, args_for)
    p1_key = READS_PROMPT_V2 + "\n\nCatalog:\n" + catalog_v2
    reads_v2 = table("reads_v2", p1_key, reads_for_v2)
    args_v2 = table("args_v2", ARGS_PROMPT_V2, args_for_v2)
    pin, pout = map(sum, zip(*ask.tokens)) if ask.tokens else (0, 0)
    if old.get("tokens"):
        pin, pout = pin + old["tokens"]["prompt"], pout + old["tokens"]["completion"]
    out = {"model": MODEL, "date": time.strftime("%Y-%m-%d"), "corpus_sha": corpus_hash, "tools_sha": tools_hash,
           "tokens": {"prompt": pin, "completion": pout}, "read_tools": reads, "base_read_tools": sorted(base),
           "reads": reads_map, "order": order_map, "args": args_map, "reads_v2": reads_v2, "args_v2": args_v2,
           "prompts": {"reads": READS_PROMPT, "order": ORDER_PROMPT, "args": ARGS_PROMPT,
                       "reads_v2": p1_key, "args_v2": ARGS_PROMPT_V2}}
    json.dump(out, open(out_path, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {out_path}: {len(writes)} write tools, tokens in {pin} out {pout}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         "data", "derived_rules.json"))
