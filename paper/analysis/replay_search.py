"""Rebuild scoped-search.csv from saved hybrid results and an offline lexical replay."""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from paper_numbers import assign_events, load

TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
QUOTES = str.maketrans({"‘": "'", "’": "'"})


def tokens(text):
    return TOKEN.findall(text.translate(QUOTES).casefold())


def lexical_index(directory):
    docs = sorted((json.loads(p.read_text()) for p in directory.glob("*.json")), key=lambda d: d["id"])
    if not docs:
        raise ValueError(f"No banking documents in {directory}")
    counts = [Counter(tokens(d["title"] + "\n" + d["content"])) for d in docs]
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / len(lengths)
    df = Counter(term for c in counts for term in c)
    weights = defaultdict(dict)
    # BM25+ with k1=1.5 and b=.75. The additive query constant cancels in ranking.
    for d, c, length in zip(docs, counts, lengths):
        for term, freq in c.items():
            idf = math.log((len(docs) + 1) / df[term])
            weights[term][d["id"]] = idf * 2.5 * freq / (freq + 1.5 * (.25 + .75 * length / avg))
    return [d["id"] for d in docs], weights


def replay(directory, output):
    ids, weights = lexical_index(directory)
    families = {i: i.removeprefix("doc_").rsplit("_", 1)[0] for i in ids}
    run = load("method")
    groups, _, _ = assign_events(run["sims"], run["events"])
    rows = []
    for i, sim in enumerate(run["sims"]):
        task = sim["task_id"]
        required = set(run["tasks"][task]["required_documents"])
        for pos, event in enumerate(groups[i]):
            if event.get("name") != "search_product_documents" or not event.get("docs"):
                continue
            try:
                args = json.loads(event["args"])
            except json.JSONDecodeError:
                continue  # Recorded arguments can end at the logger's length limit.
            products = set(args.get("product_ids") or [])
            if not products:
                continue
            scores = dict.fromkeys(ids, 0.0)
            for term, number in Counter(tokens(args.get("query") or "")).items():
                for doc, weight in weights.get(term, {}).items():
                    scores[doc] += number * weight
            floor = min(scores.values()) + 1e-12
            candidates = [d for d in ids if families[d] in products and scores[d] > floor]
            candidates.sort(key=lambda d: (-scores[d], d))
            k = max(1, min(8, int(args.get("k") or 5)))
            rows.append((task, sim["trial"], pos, k, len(required),
                         len(required.intersection(event["docs"])), len(required.intersection(candidates[:k]))))
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("task", "trial", "event_index", "requested_k", "required", "hybrid_hits", "lexical_hits"))
        writer.writerows(sorted(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.documents, args.output)
