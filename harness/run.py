"""Run the official tau2 CLI with the harness agent registered (`--agent banking_harness`).

Same arguments as `tau2 run`. The agent, user simulator and evaluator code paths are tau2's own; this entry point only
  - registers the harness agent (agent.register());
  - with HARNESS_USAGE_LOG=<file>, appends one JSON line per LLM call with its token usage (prompt, cache hit / miss,
    completion, reasoning), through a litellm success callback;
  - with HARNESS_RATE_WAIT=<seconds>, retries a call refused by a provider rate limit after a 5-15 s pause until that
    many seconds have passed, instead of failing the conversation (litellm's own sync retries do not pause).
    Out-of-credit errors still raise at once.
Usage: python harness/run.py run --domain banking_knowledge --agent banking_harness ...   (see scripts/run_arm.sh)
"""
import json
import os
import random
import re
import sys
import threading
import time

import litellm
import tau2.utils.llm_utils as llm_utils  # resets litellm.success_callback at import: import it first
from tau2.cli import main

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent  # noqa: E402

agent.register()

USAGE_LOG = os.environ.get("HARNESS_USAGE_LOG")
_lock = threading.Lock()


def _log_usage(kwargs, response, start_time, end_time):
    try:
        u = getattr(response, "usage", None)
        if u is None:
            return
        d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
        ptd = d.get("prompt_tokens_details") or {}
        ctd = d.get("completion_tokens_details") or {}
        prompt = d.get("prompt_tokens") or 0
        hit = d.get("prompt_cache_hit_tokens")
        if hit is None:
            hit = ptd.get("cached_tokens") or 0
        miss = d.get("prompt_cache_miss_tokens")
        if miss is None:
            miss = prompt - hit
        rec = dict(t=round(time.time(), 2), model=kwargs.get("model"), prompt=prompt, hit=hit, miss=miss,
                   completion=d.get("completion_tokens") or 0, reasoning=ctd.get("reasoning_tokens"))
        with _lock, open(USAGE_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception as e:  # noqa: BLE001 - logging must never end a simulation
        with _lock, open(USAGE_LOG + ".err", "a") as f:
            f.write(repr(e) + "\n")


if USAGE_LOG:
    litellm.success_callback = list(litellm.success_callback or []) + [_log_usage]

if os.environ.get("HARNESS_RATE_WAIT"):
    _completion = llm_utils.completion

    def _patient_completion(*args, **kwargs):
        deadline = time.time() + float(os.environ["HARNESS_RATE_WAIT"])
        while True:
            try:
                return _completion(*args, **kwargs)
            except litellm.RateLimitError as e:
                # a concurrency limit clears as calls finish: wait; other credit / quota / balance errors raise
                msg = str(e)
                if (re.search(r"credit|quota|balance", msg, re.I) and not re.search(r"concurrency", msg, re.I)) \
                        or time.time() > deadline:
                    raise
                time.sleep(5 + 10 * random.random())

    llm_utils.completion = _patient_completion

if __name__ == "__main__":
    sys.argv = ["tau2"] + sys.argv[1:]
    sys.exit(main())
