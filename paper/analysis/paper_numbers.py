"""Recompute every number reported in the paper from the raw experiment files.

Usage:  python paper/analysis/paper_numbers.py            (from the project root; ~2 min, needs only numpy-free stdlib)
Reads   results/<arm>/results.json.xz, results/<arm>/events.jsonl.xz, results/delivery.csv, results/scoped-search.csv,
        results/args_fields.txt, harness/data/derived_rules.json
Writes  paper/analysis/numbers.json and the pgfplots data files in paper/figures/data/.

Conventions
  * Cells are (task, trial) pairs; trials 0-3 are used for every arm (the official baseline also has a trial 4, which is
    reported separately). All arms share the same 67 tasks and the same per-cell seeds, so comparisons are paired.
  * pass^k is the unbiased estimator of Yao et al. (2024): mean over tasks of C(c, k) / C(n, k), n = 4 trials.
  * Confidence intervals: percentile bootstrap over tasks (20,000 resamples). p-values: two-sided sign-flip
    permutation test on per-task differences (20,000 draws).
  * For required-document delivery, a required document counts once per conversation if its
    ID appears in an environment tool result (KB_search / grep output) or in a harness event that put its full text in
    context (automatic recall, scoped search, read by ID). Harness events are matched to conversations by the hash of
    the first customer message, by time containment, and, for concurrent conversations with identical openings, by
    aligning recall events with customer-message timestamps. This reproduces results/delivery.csv exactly.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import hashlib
import json
import lzma
import math
import os
import random
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper", "analysis", "numbers.json")
DAT = os.path.join(ROOT, "paper", "figures", "data")
B = 20000
TRIALS = (0, 1, 2, 3)

# arm directory -> (short name used in the paper, components)
ARMS = {
    "official": ("B", "official tau2 LLM agent (bm25_grep retrieval)"),
    "method_no_retrieval": ("F", "B + hygiene + reply"),
    "method": ("M", "F + recall + nav (proposed)"),
    "full_no_retrieval": ("F+X+G", "F + facts + gate"),
    "full_no_facts": ("M+G", "M + gate"),
    "full_no_gate": ("M+X", "M + facts"),
    "full": ("M+X+G", "M + facts + gate"),
    "full_plus_args": ("M+X+G+A", "M + facts + gate + args"),
}
sys.path.insert(0, os.path.join(ROOT, "harness"))
from normalize import normalize_call  # noqa: E402

DOC = re.compile(r"doc_[A-Za-z0-9_()\-]+?_\d{3}")
SUFFIX = re.compile(r"\s*\((savings|checking)\)\s*$", re.I)
N = {}


def ts(x: str) -> float:
    return dt.datetime.fromisoformat(x).timestamp()


def load(arm: str) -> dict:
    with lzma.open(os.path.join(RES, arm, "results.json.xz"), "rt") as f:
        d = json.load(f)
    ev_path = os.path.join(RES, arm, "events.jsonl.xz")
    events = []
    if os.path.exists(ev_path):
        with lzma.open(ev_path, "rt") as f:
            events = [json.loads(line) for line in f]
    return {"sims": d["simulations"], "tasks": {t["id"]: t for t in d["tasks"]}, "info": d["info"], "events": events}


def first_hash(s):
    u = next((m for m in s["messages"] if m["role"] == "user" and m.get("content") and not m.get("tool_calls")), None)
    return hashlib.sha256(u["content"].encode()).hexdigest()[:12] if u else None


EVENT_OFFSET, ASSIGNING = {}, [None]


def assign_events(sims, events):
    """{index in sims: list of harness events of that conversation}; events of discarded conversations are dropped."""
    bysim = collections.defaultdict(list)
    for e in events:
        bysim[e["sim"]].append(e)
    info = []
    for s in sims:
        ut = [ts(m["timestamp"]) for m in s["messages"]
              if m["role"] == "user" and m.get("content") and not m.get("tool_calls") and m.get("timestamp")]
        info.append((first_hash(s), ts(s["start_time"]), ts(s["end_time"]), ut))
    offs = []
    for es in bysim.values():
        c = [i for i, w in enumerate(info) if w[0] == es[0].get("first")]
        if len(c) == 1:
            offs.append(min(e["t"] for e in es) - info[c[0]][1])
    off = round(statistics.median(offs) / 3600) * 3600 if offs else 0  # event clock (epoch) vs naive local timestamps
    EVENT_OFFSET[ASSIGNING[0]] = off
    out = collections.defaultdict(list)
    dropped = 0
    for es in bysim.values():
        lo, hi = min(e["t"] for e in es) - off, max(e["t"] for e in es) - off
        c = [i for i, w in enumerate(info) if w[0] == es[0].get("first") and w[1] - 2 <= lo and hi <= w[2] + 2]
        if not c:
            dropped += 1
            continue
        rt = [e["t"] - off for e in es if e["event"] == "recall"]

        def score(i):
            ut = info[i][3]
            if not rt or not ut:
                return lo - info[i][1]
            return sum(min(abs(t - u) for u in ut) for t in rt)

        out[min(c, key=score)].extend(es)
    return out, dropped, len(bysim)


def inner(args):
    x = (args or {}).get("arguments")
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except ValueError:
            x = {}
    return x if isinstance(x, dict) else {}


def boot_ci(d, seed=0):
    rng = random.Random(seed)
    n = len(d)
    bs = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(B))
    return bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def signflip_p(d, seed=1):
    rng = random.Random(seed)
    obs = abs(sum(d))
    hit = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12 for _ in range(B))
    return hit / B


def main():
    os.makedirs(DAT, exist_ok=True)
    D = {a: load(a) for a in ARMS}
    tasks = sorted(D["full"]["tasks"])
    req_docs = {t: D["official"]["tasks"][t]["required_documents"] for t in tasks}
    rew = {a: {(s["task_id"], s["trial"]): s["reward_info"]["reward"] for s in D[a]["sims"]} for a in ARMS}
    N["n_tasks"], N["n_trials"], N["n_cells_per_arm"] = len(tasks), len(TRIALS), len(tasks) * len(TRIALS)
    N["benchmark_tasks_total"] = 97
    N["reward_basis"] = dict(collections.Counter(json.dumps(D["official"]["tasks"][t]["evaluation_criteria"]["reward_basis"]) for t in tasks))
    N["required_docs"] = {"mean": statistics.mean(len(v) for v in req_docs.values()),
                          "median": statistics.median(len(v) for v in req_docs.values()),
                          "min": min(len(v) for v in req_docs.values()), "max": max(len(v) for v in req_docs.values())}
    N["termination"] = {ARMS[a][0]: dict(collections.Counter(s["termination_reason"] for s in D[a]["sims"])) for a in ARMS}
    N["provenance"] = {ARMS[a][0]: {"implementation": D[a]["info"]["agent_info"]["implementation"],
                                    "git": D[a]["info"].get("git_commit"), "agent_llm": D[a]["info"]["agent_info"]["llm"],
                                    "user_llm": D[a]["info"]["user_info"]["llm"], "retrieval": D[a]["info"].get("retrieval_config"),
                                    "n_sims": len(D[a]["sims"]),
                                    "dates": sorted({(s.get("start_time") or "")[:10] for s in D[a]["sims"]})} for a in ARMS}

    # ---- pass^k ----------------------------------------------------------------------------------------------
    def pk(a, t, k, trials=TRIALS):
        c = int(sum(rew[a][(t, i)] for i in trials))
        return math.comb(c, k) / math.comb(len(trials), k)

    N["pass_k"] = {ARMS[a][0]: {k: 100 * statistics.mean(pk(a, t, k) for t in tasks) for k in (1, 2, 3, 4)} for a in ARMS}
    N["pass_k_first_trials"] = {ARMS[a][0]: {k: 100 * statistics.mean(float(all(rew[a][(t, i)] == 1 for i in range(k))) for t in tasks)
                                             for k in (1, 2, 3, 4)} for a in ARMS}
    N["pass1_per_trial"] = {ARMS[a][0]: [100 * sum(rew[a][(t, i)] for t in tasks) / len(tasks)
                                         for i in sorted({i for (_, i) in rew[a]})] for a in ARMS}
    N["official_5trial_pass_k"] = {k: 100 * statistics.mean(pk("official", t, k, (0, 1, 2, 3, 4)) for t in tasks) for k in range(1, 6)}
    with open(os.path.join(DAT, "passk.dat"), "w") as f:
        f.write("k " + " ".join(ARMS[a][0].replace("+", "") for a in ARMS) + "\n")
        for k in (1, 2, 3, 4):
            f.write(f"{k} " + " ".join(f"{N['pass_k'][ARMS[a][0]][k]:.2f}" for a in ARMS) + "\n")

    pairs = [("method", "official"), ("method_no_retrieval", "official"), ("method", "method_no_retrieval"),
             ("full", "official"), ("full", "method"), ("full_no_facts", "method"), ("full_no_gate", "method"),
             ("full_no_retrieval", "full"), ("full_no_facts", "full"), ("full_no_gate", "full"),
             ("full_plus_args", "full"), ("full_no_retrieval", "method_no_retrieval"),
             ("full_no_retrieval", "official"), ("full_no_facts", "official"), ("full_no_gate", "official"),
             ("full_plus_args", "official"), ("full_plus_args", "method")]
    comps = {}
    for k in (1, 4):
        for a, b in pairs:
            d = [100 * (pk(a, t, k) - pk(b, t, k)) for t in tasks]
            lo, hi = boot_ci(d)
            comps[f"{ARMS[a][0]} vs {ARMS[b][0]} | pass^{k}"] = dict(
                diff=statistics.mean(d), lo=lo, hi=hi, p=signflip_p(d), up=sum(x > 0 for x in d), down=sum(x < 0 for x in d))
    N["comparisons"] = comps

    # A/A noise inside the baseline: every split of trials 0-3 into two pairs, pass^1 difference
    aa = []
    for A in [(0, 1), (0, 2), (0, 3)]:
        Bt = tuple(i for i in TRIALS if i not in A)
        aa.append(100 * statistics.mean((sum(rew["official"][(t, i)] for i in A) - sum(rew["official"][(t, i)] for i in Bt)) / 2 for t in tasks))
    N["aa_baseline_pass1_split_diffs"] = aa

    # ---- required-document delivery ---------------------------------------------------------------------------
    ref = {(r["task"], int(r["trial"])): r for r in csv.DictReader(open(os.path.join(RES, "delivery.csv")))}
    refcol = {"official": "official_delivered", "method_no_retrieval": "format_delivered", "method": "method_delivered"}
    deliv, assigned_events = {}, {}
    N["event_logs"] = {}
    for a in ARMS:
        sims = [s for s in D[a]["sims"] if s["trial"] in TRIALS]
        ASSIGNING[0] = a
        evmap, dropped, total = assign_events(sims, D[a]["events"]) if D[a]["events"] else ({}, 0, 0)
        assigned_events[a] = {(sims[i]["task_id"], sims[i]["trial"]): es for i, es in evmap.items()}
        N["event_logs"][ARMS[a][0]] = {"logged_conversations": total, "not_in_final_results": dropped}
        res, agree = {}, 0
        for i, s in enumerate(sims):
            need = set(req_docs[s["task_id"]])
            seen = set()
            for m in s["messages"]:
                if m["role"] == "tool":
                    seen |= set(DOC.findall(m.get("content") or ""))
            for e in evmap.get(i, []):
                seen |= set(e.get("docs") or [])
            key = (s["task_id"], s["trial"])
            res[key] = (len(need), len(need & seen), s["reward_info"]["reward"])
            if a in refcol:
                agree += res[key][1] == int(ref[key][refcol[a]])
        deliv[a] = res
        full = [v for v in res.values() if v[0] == v[1]]
        part = [v for v in res.values() if v[0] > v[1]]
        N.setdefault("delivery", {})[ARMS[a][0]] = dict(
            delivered=sum(v[1] for v in res.values()), required=sum(v[0] for v in res.values()),
            coverage=100 * sum(v[1] for v in res.values()) / sum(v[0] for v in res.values()),
            full_cov_convs=len(full), failed_with_full_coverage=sum(1 for v in full if v[2] != 1),
            failed=sum(1 for v in res.values() if v[2] != 1), success_given_full=100 * sum(v[2] for v in full) / len(full),
            success_given_partial=100 * sum(v[2] for v in part) / len(part),
            agreement_with_delivery_csv=(agree if a in refcol else None))
    # paired coverage differences: resample tasks, recompute pooled coverage for both arms
    covdiff = {}
    for x, y in (("method", "method_no_retrieval"), ("method", "official")):
        per = []
        for t in tasks:
            need = sum(deliv[x][(t, i)][0] for i in TRIALS)
            per.append((need, sum(deliv[x][(t, i)][1] for i in TRIALS), sum(deliv[y][(t, i)][1] for i in TRIALS)))
        rng = random.Random(0)
        bs = []
        for _ in range(B):
            sample = [rng.choice(per) for _ in per]
            bs.append(100 * (sum(v[1] for v in sample) - sum(v[2] for v in sample)) / sum(v[0] for v in sample))
        bs.sort()
        covdiff[f"{ARMS[x][0]} - {ARMS[y][0]}"] = dict(
            diff=100 * (sum(v[1] for v in per) - sum(v[2] for v in per)) / sum(v[0] for v in per),
            lo=bs[int(0.025 * B)], hi=bs[int(0.975 * B) - 1],
            tasks_up=sum(v[1] > v[2] for v in per), tasks_down=sum(v[1] < v[2] for v in per))
    N["coverage_differences"] = covdiff
    # within-task (Mantel-Haenszel) risk difference full vs partial coverage, pooled over all arms
    bytask = collections.defaultdict(list)
    for a in ARMS:
        for (t, _), v in deliv[a].items():
            bytask[t].append(v)
    num = den = 0.0
    for cs in bytask.values():
        A = [c[2] for c in cs if c[0] == c[1]]
        Bv = [c[2] for c in cs if c[0] > c[1]]
        if A and Bv:
            w = len(A) * len(Bv) / (len(A) + len(Bv))
            num += w * (sum(A) / len(A) - sum(Bv) / len(Bv))
            den += w
    N["mh_risk_difference_full_vs_partial"] = 100 * num / den

    # ---- buckets by number of required documents ----------------------------------------------------------------
    buckets = [("1-6", 1, 6), ("7-10", 7, 10), ("11+", 11, 99)]
    N["buckets"] = {}
    for name, lo, hi in buckets:
        ts_ = [t for t in tasks if lo <= len(req_docs[t]) <= hi]
        row = {"n_tasks": len(ts_)}
        for a in ARMS:
            cs = [deliv[a][(t, i)] for t in ts_ for i in TRIALS]
            row[ARMS[a][0]] = dict(success=100 * sum(c[2] for c in cs) / len(cs),
                                   coverage=100 * sum(c[1] for c in cs) / sum(c[0] for c in cs))
        for a, b in [("method", "official"), ("method", "method_no_retrieval"), ("method_no_retrieval", "official")]:
            d = [100 * (pk(a, t, 1) - pk(b, t, 1)) for t in ts_]
            lo_, hi_ = boot_ci(d)
            row[f"{ARMS[a][0]}-{ARMS[b][0]}"] = dict(diff=statistics.mean(d), lo=lo_, hi=hi_, p=signflip_p(d))
        N["buckets"][name] = row
    HYG = {"task_059", "task_060", "task_062", "task_067", "task_075"}
    N["buckets_excluding_hygiene_tasks"] = {}
    for name, lo, hi in buckets:
        ts_ = [t for t in tasks if lo <= len(req_docs[t]) <= hi and t not in HYG]
        row = {"n_tasks": len(ts_)}
        for a in ("official", "method_no_retrieval", "method"):
            cs = [deliv[a][(t, i)] for t in ts_ for i in TRIALS]
            row[ARMS[a][0]] = 100 * sum(c[2] for c in cs) / len(cs)
        for a, b in [("method", "official"), ("method", "method_no_retrieval"), ("method_no_retrieval", "official")]:
            d = [100 * (pk(a, t, 1) - pk(b, t, 1)) for t in ts_]
            lo_, hi_ = boot_ci(d)
            row[f"{ARMS[a][0]}-{ARMS[b][0]}"] = dict(diff=statistics.mean(d), lo=lo_, hi=hi_, p=signflip_p(d))
        N["buckets_excluding_hygiene_tasks"][name] = row
    with open(os.path.join(DAT, "buckets.dat"), "w") as f:
        f.write("bucket x B_s F_s M_s B_c F_c M_c\n")
        for j, (name, _, _) in enumerate(buckets):
            r = N["buckets"][name]
            f.write(f"{name} {j} " + " ".join(f"{r[x]['success']:.1f}" for x in ("B", "F", "M")) + " "
                    + " ".join(f"{r[x]['coverage']:.1f}" for x in ("B", "F", "M")) + "\n")
    # rank correlation between task gain (M - B, pass^1) and number of required documents
    gains = [pk("method", t, 1) - pk("official", t, 1) for t in tasks]
    nreq = [len(req_docs[t]) for t in tasks]

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for q in range(i, j + 1):
                r[order[q]] = (i + j) / 2
            i = j + 1
        return r

    rg, rn = ranks(gains), ranks(nreq)
    mg, mn = statistics.mean(rg), statistics.mean(rn)
    def rho(x, y):
        mx, my = statistics.mean(x), statistics.mean(y)
        return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))

    r0 = rho(rg, rn)
    prng = random.Random(7)
    perm = 0
    for _ in range(B):
        sh = rn[:]
        prng.shuffle(sh)
        perm += abs(rho(rg, sh)) >= abs(r0) - 1e-12
    N["spearman_gain_vs_required_docs"] = dict(rho=r0, p=perm / B)

    # ---- tasks never solved --------------------------------------------------------------------------------------
    never = [t for t in tasks if all(rew[a][(t, i)] == 0 for a in ARMS for i in TRIALS)]
    N["never_solved"] = {t: dict(required=len(req_docs[t]),
                                 M_cov=[deliv["method"][(t, i)][1] for i in TRIALS],
                                 B_cov=[deliv["official"][(t, i)][1] for i in TRIALS]) for t in never}
    N["never_solved_mean_coverage"] = {x: 100 * sum(sum(v[f"{x}_cov"]) for v in N["never_solved"].values())
                                       / sum(4 * v["required"] for v in N["never_solved"].values()) for x in ("M", "B")}

    # ---- failure taxonomy over DB-rewarded tasks: unmatched gold writes ----------------------------------------
    rules = json.load(open(os.path.join(ROOT, "harness", "data", "derived_rules.json")))
    reads = set(rules["read_tools"]) | set(rules["base_read_tools"])

    def tool_id(name, args):
        args = args or {}
        if name in ("call_discoverable_agent_tool", "unlock_discoverable_agent_tool"):
            return args.get("agent_tool_name")
        if name in ("call_discoverable_user_tool", "give_discoverable_user_tool"):
            return args.get("discoverable_tool_name") or args.get("tool_name") or name
        return name

    NON_WRITES = {"unlock_discoverable_agent_tool", "give_discoverable_user_tool", "log_verification", "get_current_time",
                  "KB_search", "grep"}

    def is_write(action):
        if action["name"] in NON_WRITES or action["name"].startswith("get_"):
            return False
        tid = tool_id(action["name"], action["arguments"]) or ""
        return tid not in reads and not tid.startswith("get_")

    # The official action check compares a discoverable tool's nested `arguments` as a raw JSON string, so a call with
    # the same content but another key order is flagged unmatched. The diagnostics below compare parsed content.
    # (Database-graded rewards do not depend on this; action-graded rewards are checked separately below.)
    WRAPPERS = ("call_discoverable_agent_tool", "call_discoverable_user_tool")

    def parsed(value):
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value

    def eq(x, y):
        if isinstance(x, dict) and isinstance(y, dict):
            return set(x) == set(y) and all(eq(x[k], y[k]) for k in x)
        if x == y:
            return True
        if isinstance(x, bool) or isinstance(y, bool):
            return False
        try:
            return float(x) == float(y)
        except (TypeError, ValueError):
            return False

    def fits(tc, action, parse=True):
        """Action.compare_with_tool_call at the pinned tau2 commit; parse=True decodes the nested JSON string first."""
        if tc["name"] != action["name"]:
            return False
        ca, ga = tc.get("arguments") or {}, action["arguments"] or {}
        keys = ca.keys() if action.get("compare_args") is None else action["compare_args"]
        if len(keys) == 0:
            return True

        def pick(d):
            return {k: (parsed(v) if parse and k == "arguments" else v) for k, v in d.items() if k in keys}
        return pick(ca) == pick(ga)

    def payload(name, args):
        if name in WRAPPERS:
            x = parsed((args or {}).get("arguments"))
            return x if isinstance(x, dict) else {}
        return dict(args or {})

    TARGETS = ("transaction_id", "account_id", "credit_card_account_id", "card_id", "account_class", "card_type")

    def differing_fields(tc, action):
        ga, ca = payload(action["name"], action["arguments"]), payload(tc["name"], tc.get("arguments"))
        keys = action.get("compare_args")
        if keys is not None and action["name"] in WRAPPERS and "arguments" not in keys:
            return []
        keys = set(ga) | set(ca) if (keys is None or action["name"] in WRAPPERS) else set(keys)
        return sorted(k for k in keys if not eq(ca.get(k), ga.get(k)))

    def ok_reply(r):
        return bool(r) and not r.get("error") and not (r.get("content") or "").startswith("Error")

    # Failure stages. Required operations are the reference writes (verification logging excluded). Each is paired with
    # at most one successful call of the same tool: first a call with the same content; then a call on the same record
    # (same transaction, account or product identifier) with the fewest differing fields; then any other successful call
    # of the tool (a different record). Operations left without a successful call are split by whether calls failed,
    # the tool was only unlocked or handed over, or nothing happened. A failed conversation is listed under the least
    # advanced stage among its operations that have no identical call.
    STAGES = ["never started", "unlocked, not run", "only failed calls", "run on a different record",
              "right record, a field differs"]

    def classify(s):
        resp = {m.get("id"): m for m in s["messages"] if m["role"] == "tool"}
        golds = [c["action"] for c in (s["reward_info"].get("action_checks") or []) if is_write(c["action"])]
        good, bad, prep = [], collections.Counter(), set()
        key = lambda name, args: (name, tool_id(name, args))
        for m in s["messages"]:
            for tc in (m.get("tool_calls") or []):
                n = tc["name"]
                if n in ("unlock_discoverable_agent_tool", "give_discoverable_user_tool"):
                    prep.add(tool_id(n, tc.get("arguments")))
                elif not is_write({"name": n, "arguments": tc.get("arguments")}):
                    continue
                elif ok_reply(resp.get(tc.get("id"))):
                    good.append(tc)
                else:
                    bad[key(n, tc.get("arguments"))] += 1
        used, done = set(), {}
        for i, g in enumerate(golds):
            for j, c in enumerate(good):
                if j not in used and fits(c, g):
                    used.add(j)
                    done[i] = ("identical", [])
                    break
        cand = []
        for i, g in enumerate(golds):
            if i in done:
                continue
            gp = payload(g["name"], g["arguments"])
            target = next((k for k in TARGETS if k in gp), None)
            for j, c in enumerate(good):
                if j in used or key(c["name"], c.get("arguments")) != key(g["name"], g["arguments"]):
                    continue
                if target and not eq(payload(c["name"], c.get("arguments")).get(target), gp.get(target)):
                    continue
                cand.append((len(differing_fields(c, g)), i, j))
        for _, i, j in sorted(cand):
            if i not in done and j not in used:
                used.add(j)
                done[i] = (STAGES[4], differing_fields(good[j], golds[i]))
        for i, g in enumerate(golds):
            if i in done:
                continue
            k = key(g["name"], g["arguments"])
            j = next((j for j, c in enumerate(good) if j not in used and key(c["name"], c.get("arguments")) == k), None)
            if j is not None:
                used.add(j)
                done[i] = (STAGES[3], [])
            elif bad[k]:
                done[i] = (STAGES[2], [])
            elif k[1] in prep:
                done[i] = (STAGES[1], [])
            else:
                done[i] = (STAGES[0], [])
        return golds, done, len(good) - len(used)

    tax, per_task = {}, {}
    for a in ARMS:
        per_task[a] = collections.Counter()
        conv, ops, fields = collections.Counter(), collections.Counter(), collections.Counter()
        identical_with_extra = 0
        for s in D[a]["sims"]:
            if s["trial"] not in TRIALS or s["reward_info"]["reward"] == 1:
                continue
            if D[a]["tasks"][s["task_id"]]["evaluation_criteria"]["reward_basis"] != ["DB"]:
                conv["action-graded task"] += 1
                continue
            _, done, extra = classify(s)
            un = [v for v in done.values() if v[0] != "identical"]
            if not un:
                identical_with_extra += extra > 0
                conv["all required operations identical, final state differs"] += 1
                continue
            for stage, diff in un:
                ops[stage] += 1
                fields.update(diff)
                per_task[a][(s["task_id"], stage)] += 1
            conv[min((stage for stage, _ in un), key=STAGES.index)] += 1
        tax[ARMS[a][0]] = dict(conversations=dict(conv), failed=sum(conv.values()), operations=dict(ops),
                               differing_fields=dict(fields.most_common()),
                               identical_but_extra_writes=identical_with_extra)
    N["failure_stages"] = tax
    # post hoc: change in unmatched operations per stage, resampling tasks
    stage_diff = {}
    for x, y in (("method_no_retrieval", "method"), ("official", "method")):
        for stage in STAGES:
            d = [per_task[x][(t, stage)] - per_task[y][(t, stage)] for t in tasks]
            rng = random.Random(0)
            bs = sorted(sum(rng.choice(d) for _ in d) for _ in range(B))
            stage_diff[f"{ARMS[x][0]} - {ARMS[y][0]} | {stage}"] = dict(diff=sum(d), lo=bs[int(0.025 * B)],
                                                                      hi=bs[int(0.975 * B) - 1])
    N["failure_stage_differences"] = stage_diff

    # ---- official string comparison versus parsed comparison ----------------------------------------------------
    strcmp = {}
    for a in ARMS:
        total = flagged = flips = disagree = 0
        for s in D[a]["sims"]:
            if s["trial"] not in TRIALS:
                continue
            calls = [tc for m in s["messages"] for tc in (m.get("tool_calls") or [])]
            checks = s["reward_info"].get("action_checks") or []
            sem = [any(fits(tc, c["action"]) for tc in calls) for c in checks]
            total += len(checks)
            disagree += sum(1 for c in checks
                            if any(fits(tc, c["action"], parse=False) for tc in calls) != c["action_match"])
            flagged += sum(1 for c, v in zip(checks, sem) if v and not c["action_match"])
            if (D[a]["tasks"][s["task_id"]]["evaluation_criteria"]["reward_basis"] == ["ACTION"]
                    and s["reward_info"]["reward"] != 1 and checks and all(sem)):
                flips += 1
        strcmp[ARMS[a][0]] = dict(action_checks=total, recorded_flags_not_reproduced=disagree,
                                  identical_content_flagged_unmatched=flagged,
                                  action_graded_failures_that_would_pass=flips)
    N["official_string_comparison"] = strcmp

    # ---- evaluator alignment: apply the two formatting rules to the official agent's failed calls ----------------
    def normalised(tc):
        new, _ = normalize_call(tc["name"], tc.get("arguments"))
        return {**tc, "arguments": new}

    rescued = []
    for s in D["official"]["sims"]:
        if s["trial"] not in TRIALS or s["reward_info"]["reward"] == 1:
            continue
        calls = [tc for m in s["messages"] for tc in (m.get("tool_calls") or [])]
        checks = s["reward_info"].get("action_checks") or []
        before = all(any(fits(t, c["action"]) for t in calls) for c in checks)
        after = all(any(fits(normalised(t), c["action"]) for t in calls) for c in checks)
        if not checks or before or not after:
            continue
        s2 = {**s, "messages": [{**m, "tool_calls": [normalised(t) for t in m["tool_calls"]]}
                                if m.get("tool_calls") else m for m in s["messages"]]}
        _, done, extra = classify(s2)
        if extra == 0 and all(v[0] == "identical" for v in done.values()):
            rescued.append((s["task_id"], s["trial"]))
    N["baseline_rescored_by_normalisation"] = dict(cells=len(rescued), tasks=sorted({t for t, _ in rescued}),
                                                   pass1_points=100 * len(rescued) / (len(tasks) * len(TRIALS)))
    # sensitivity: count the rescued baseline cells as successes and repeat the main contrasts
    rew["official_adj"] = dict(rew["official"])
    for c in rescued:
        rew["official_adj"][c] = 1.0
    sens = {}
    for k in (1, 4):
        for a in ("method", "method_no_retrieval"):
            d = [100 * (pk(a, t, k) - pk("official_adj", t, k)) for t in tasks]
            lo, hi = boot_ci(d)
            sens[f"{ARMS[a][0]} vs B_adj | pass^{k}"] = dict(diff=statistics.mean(d), lo=lo, hi=hi, p=signflip_p(d))
        sens[f"B_adj pass^{k}"] = 100 * statistics.mean(pk("official_adj", t, k) for t in tasks)
    N["sensitivity_baseline_with_hygiene_rescoring"] = sens

    hy = ["task_059", "task_060", "task_062", "task_067", "task_075"]
    N["hygiene_tasks_success_cells"] = {ARMS[a][0]: int(sum(rew[a][(t, i)] for t in hy for i in TRIALS)) for a in ARMS}
    N["hygiene_events_final"] = {ARMS[a][0]: sum(1 for es in assigned_events[a].values() for e in es if e["event"] == "hygiene") for a in ARMS}

    # ---- reply format -------------------------------------------------------------------------------------------
    def structured(t):
        return re.sub(r"^```[A-Za-z]*\s*", "", (t or "").strip()).startswith(("{", "["))

    fmt = {}
    for a in ARMS:
        n = js = md = 0
        with_js, without = [], []
        for s in D[a]["sims"]:
            if s["trial"] not in TRIALS:
                continue
            k = 0
            for m in s["messages"]:
                if m["role"] == "assistant" and not m.get("tool_calls") and m.get("content"):
                    n += 1
                    js += structured(m["content"])
                    k += structured(m["content"])
                    md += bool(re.search(r"^\s*(#+ |\|.*\|)", m["content"], re.M))
            (with_js if k else without).append(s["reward_info"]["reward"])
        fmt[ARMS[a][0]] = dict(replies=n, json_pct=100 * js / n, markdown_pct=100 * md / n, convs_with_json=len(with_js),
                               success_with_json=(100 * sum(with_js) / len(with_js) if with_js else None),
                               success_without_json=100 * sum(without) / len(without))
    N["reply_format"] = fmt

    # ---- gate ---------------------------------------------------------------------------------------------------
    N["task005_success_cells"] = {ARMS[a][0]: int(sum(rew[a][("task_005", i)] for i in TRIALS)) for a in ARMS}
    gate = {}
    for a in ("full", "full_no_facts", "full_no_retrieval", "full_plus_args"):
        c = collections.Counter()
        for es in assigned_events[a].values():
            for e in es:
                if e["event"] == "gate_reject":
                    for name, reason in e["denied"]:
                        c[f"{name}: {reason.split(';')[0][:48]}"] += 1
        gate[ARMS[a][0]] = dict(c.most_common())
    N["gate_rejections_final_conversations"] = gate

    # ---- embedding fallback (recall without the dense lane) ------------------------------------------------------
    N["recall_bm25_only"] = {ARMS[a][0]: dict(recall_events=sum(1 for e in D[a]["events"] if e["event"] == "recall"),
                                              bm25_only=sum(1 for e in D[a]["events"] if e["event"] == "recall" and not e.get("hybrid")))
                             for a in ARMS if D[a]["events"]}

    # ---- component event counts in final conversations ------------------------------------------------------------
    N["component_events_final"] = {ARMS[a][0]: dict(collections.Counter(
        (e["event"] if e["event"] != "internal" else "internal:" + e["name"]) for es in assigned_events[a].values() for e in es))
        for a in ARMS if D[a]["events"]}

    # ---- scoped search replay (results/scoped-search.csv) ----------------------------------------------------------
    rows = list(csv.DictReader(open(os.path.join(RES, "scoped-search.csv"))))
    h = [int(r["hybrid_hits"]) / int(r["required"]) for r in rows]
    lx = [int(r["lexical_hits"]) / int(r["required"]) for r in rows]
    by = collections.defaultdict(list)
    for r, a_, b_ in zip(rows, h, lx):
        by[r["task"]].append(a_ - b_)
    rng = random.Random(300)
    keys = sorted(by)
    bs = []
    for _ in range(B):
        sample = [x for t in (rng.choice(keys) for _ in keys) for x in by[t]]
        bs.append(100 * sum(sample) / len(sample))
    bs.sort()
    N["scoped_search"] = dict(queries=len(rows), tasks=len(keys), hybrid=100 * statistics.mean(h), lexical=100 * statistics.mean(lx),
                              hybrid_more=sum(int(r["hybrid_hits"]) > int(r["lexical_hits"]) for r in rows),
                              hybrid_less=sum(int(r["hybrid_hits"]) < int(r["lexical_hits"]) for r in rows),
                              ci=(bs[int(0.025 * B)], bs[int(0.975 * B) - 1]))

    # ---- argument rules (results/args_fields.txt summary lines) -------------------------------------------------
    txt = open(os.path.join(RES, "args_fields.txt")).read()
    m1 = re.search(r"covered by the args rule table: fixed (\d+), broken (\d+), both right (\d+), both wrong (\d+)", txt)
    m2 = re.search(r"not covered \(control\): fixed (\d+), broken (\d+), both right (\d+), both wrong (\d+)", txt)
    m3 = re.search(r"summary: (\{.*\})", txt)
    N["args_fields"] = dict(covered=[int(x) for x in m1.groups()], control=[int(x) for x in m2.groups()], band=m3.group(1))

    # ---- retrieval behaviour per conversation (environment tools from trajectories, harness tools from events) ----
    beh = {}
    for a in ("official", "method_no_retrieval", "method", "full"):
        sims = [s for s in D[a]["sims"] if s["trial"] in TRIALS]
        c = collections.Counter()
        for s in sims:
            for m in s["messages"]:
                for tc in (m.get("tool_calls") or []):
                    if tc["name"] in ("KB_search", "grep", "unlock_discoverable_agent_tool"):
                        c[tc["name"]] += 1
            c["assistant_turns"] += sum(1 for m in s["messages"] if m["role"] == "assistant")
        for es in assigned_events[a].values():
            for e in es:
                if e["event"] == "recall":
                    c["recall_notes"] += 1
                    c["recalled_docs"] += len(e.get("docs") or [])
                elif e["event"] == "internal":
                    c[e["name"]] += 1
        beh[ARMS[a][0]] = {k: v / len(sims) for k, v in c.items()}
    N["retrieval_behaviour_per_conversation"] = beh

    # ---- debit-dispute liability: agent values vs gold, matched by (task, transaction_id) --------------------------
    # Gold values are mostly the documented tiers ($50 / $500); one gold value equals the disputed amount.
    def wrapped_args(a):
        x = a.get("arguments") if isinstance(a, dict) else None
        if isinstance(x, str):
            try:
                x = json.loads(x)
            except ValueError:
                return {}
        return x if isinstance(x, dict) else {}

    gold_liab = {}
    for t in tasks:
        for x in D["method"]["tasks"][t]["evaluation_criteria"].get("actions") or []:
            i = wrapped_args(x["arguments"])
            if "customer_max_liability_amount" in i:
                gold_liab[(t, i["transaction_id"])] = (float(i["customer_max_liability_amount"]), float(i.get("disputed_amount") or 0))
    N["debit_dispute_gold_liability"] = dict(
        gold_disputes=len(gold_liab), tasks=sorted({t for t, _ in gold_liab}),
        tier_values=sum(v in (50.0, 500.0, -1.0) for v, _ in gold_liab.values()),
        equal_to_disputed_amount=sum(v == amt for v, amt in gold_liab.values()))
    liab = {}
    for a in ARMS:
        matched = correct = copied = wrong_copied = 0
        wrong_vals = collections.Counter()
        for s in D[a]["sims"]:
            if s["trial"] not in TRIALS:
                continue
            for m in s["messages"]:
                for tc in (m.get("tool_calls") or []):
                    args = tc.get("arguments") or {}
                    if tc["name"] != "call_discoverable_agent_tool" or args.get("agent_tool_name") != "file_debit_card_transaction_dispute_6281":
                        continue
                    i = wrapped_args(args)
                    key = (s["task_id"], i.get("transaction_id"))
                    if "customer_max_liability_amount" not in i or key not in gold_liab:
                        continue
                    matched += 1
                    try:
                        v = float(i["customer_max_liability_amount"])
                    except (TypeError, ValueError):
                        v = None
                    correct += v == gold_liab[key][0]
                    try:
                        copied += v == float(i.get("disputed_amount"))
                    except (TypeError, ValueError):
                        pass
                    if v != gold_liab[key][0]:
                        try:
                            wrong_copied += v == float(i.get("disputed_amount"))
                        except (TypeError, ValueError):
                            pass
                        wrong_vals["tier" if v in (50.0, 500.0, -1.0) else "other"] += 1
        dtasks = N["debit_dispute_gold_liability"]["tasks"]  # the five tasks whose gold sets a liability amount
        wins = sum(s["reward_info"]["reward"] == 1 for s in D[a]["sims"] if s["trial"] in TRIALS and s["task_id"] in dtasks)
        liab[ARMS[a][0]] = dict(calls_on_gold_transactions=matched, liability_equals_gold=correct,
                                liability_equals_disputed_amount=copied,
                                wrong_and_equal_to_disputed_amount=wrong_copied, wrong_values=dict(wrong_vals),
                                dispute_task_successes=wins, dispute_task_cells=len(set(dtasks)) * len(TRIALS))
    N["debit_dispute_liability_vs_gold"] = liab
    off_tier = [k for k, (v, amt) in gold_liab.items() if v not in (50.0, 500.0, -1.0)]
    N["debit_dispute_off_tier_reference"] = {}
    for a in ARMS:
        vals = collections.Counter()
        for s in D[a]["sims"]:
            if s["trial"] not in TRIALS:
                continue
            for m in s["messages"]:
                for tc in (m.get("tool_calls") or []):
                    args = tc.get("arguments") or {}
                    if args.get("agent_tool_name") != "file_debit_card_transaction_dispute_6281" or tc["name"] != "call_discoverable_agent_tool":
                        continue
                    i = wrapped_args(args)
                    if (s["task_id"], i.get("transaction_id")) in off_tier:
                        vals[str(float(i["customer_max_liability_amount"]))] += 1
        N["debit_dispute_off_tier_reference"][ARMS[a][0]] = dict(vals)

    # ---- how required documents first reached the agent under the proposed harness -----------------------------
    paths = collections.Counter()
    msims = [s for s in D["method"]["sims"] if s["trial"] in TRIALS]
    for i, s in enumerate(msims):
        need = set(req_docs[s["task_id"]])
        names = {tc["id"]: tc["name"] for m in s["messages"] for tc in (m.get("tool_calls") or [])}
        recs = [(ts(m["timestamp"]), "official search", set(DOC.findall(m.get("content") or "")))
                for m in s["messages"] if m["role"] == "tool" and names.get(m.get("id")) in ("KB_search", "grep")]
        for e in assigned_events["method"].get((s["task_id"], s["trial"]), []):
            d = set(e.get("docs") or [])
            if not d:
                continue
            kind = "recall" if e["event"] == "recall" else "agent-side navigation"
            recs.append((e["t"] - EVENT_OFFSET["method"], kind, d))
        seen = set()
        for _, kind, d in sorted(recs, key=lambda r: r[0]):
            for x in (d & need) - seen:
                paths[kind] += 1
                seen.add(x)
    N["first_delivery_paths_proposed_harness"] = dict(paths)

    # per-task gain scatter data (x jittered deterministically where points coincide)
    pts = [(t, len(req_docs[t]), round(100 * (pk("method", t, 1) - pk("official", t, 1)), 1)) for t in tasks]
    groups = collections.defaultdict(list)
    for t, x, y in pts:
        groups[(x, y)].append(t)
    with open(os.path.join(DAT, "task_gain.dat"), "w") as f:
        f.write("task nreq xj gain\n")
        for (x, y), ts_ in sorted(groups.items()):
            for i, t in enumerate(ts_):
                f.write(f"{t} {x} {x + 0.3 * (i - (len(ts_) - 1) / 2):.2f} {y}\n")
    # per-trial pass^1 per arm (trials 0-3), for the noise strip plot
    order = ["official", "method_no_retrieval", "method", "full_no_gate", "full_no_facts", "full", "full_plus_args",
             "full_no_retrieval"]
    with open(os.path.join(DAT, "pertrial.dat"), "w") as f:
        f.write("x xj arm trial pass1\n")
        for x, a in enumerate(order):
            for i in TRIALS:
                f.write(f"{x} {x + 0.11 * (i - 1.5):.3f} {ARMS[a][0].replace('+', '')} {i} "
                        f"{100 * sum(rew[a][(t, i)] for t in tasks) / len(tasks):.2f}\n")
    with open(os.path.join(DAT, "pertrial_mean.dat"), "w") as f:
        f.write("x arm pass1\n")
        for x, a in enumerate(order):
            f.write(f"{x} {ARMS[a][0].replace('+', '')} {N['pass_k'][ARMS[a][0]][1]:.2f}\n")

    json.dump(N, open(OUT, "w"), indent=1, default=str)
    print(json.dumps(N, indent=1, default=str))


if __name__ == "__main__":
    main()
