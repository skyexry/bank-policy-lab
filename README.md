# Retrieval for knowledge-grounded banking agents

Code, saved conversations and analysis for *Where Do the Gains Come From? Design and Ablation Study of a Retrieval Harness for Knowledge-Grounded Banking Agents*.

### Benchmark and project components

| Where it comes from | What it provides |
| --- | --- |
| Official τ²-bench | The baseline `LLMAgent`, banking tools, evaluator, and benchmark tasks |
| `harness/` | The evaluated harness, including automatic recall, product navigation, formatting fixes, the decision-facts table, the call gate, and argument rules |
| `paper/analysis/` | Scripts that reproduce the reported statistics and figure data from the archived runs |
| `results/` | Saved conversations, benchmark scores, harness event logs, document-coverage counts, and search-replay results |

| Goal | Start here | Expected output |
|---|---|---|
| Run the agents on the banking tasks and obtain new scores | [Rerun the experiments](#rerun-the-experiments) | New conversations and evaluator rewards in `runs/`. Live trials use paid model APIs. |
| Check the numbers in the paper using the original runs | [Reproduce the reported results](#reproduce-the-reported-results) | The published statistics and five figure-data files. This runs offline with Python 3.12. |

## Rerun the experiments

### Install the benchmark and check the setup

Start from the directory where you want to keep the two repositories. The commands below use Bash or Zsh and Python 3.12.

```bash
git clone https://github.com/skyexry/bank-policy-lab.git
cd bank-policy-lab
git clone --branch v1.0.1 --depth 1 https://github.com/sierra-research/tau2-bench.git ../tau2-bench
git -C ../tau2-bench rev-parse HEAD
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ../tau2-bench -r requirements.txt
export TAU2_DATA_DIR="$(cd ../tau2-bench/data && pwd)"
```

The expected benchmark commit is `fc0055dc4e0a316c3f83133267fbd6faaa770992`. Run the remaining commands from the root of `bank-policy-lab`. These setup checks load the CLI, the task list and the saved document vectors without starting a conversation:

```bash
python harness/run.py run --help
python - <<'PY'
import os
from pathlib import Path
from harness.kb import KB

domain = Path(os.environ["TAU2_DATA_DIR"]) / "tau2/domains/banking_knowledge"
tasks = Path("data/test_task_ids.txt").read_text().split()
kb = KB(str(domain / "documents"), "harness/data/kb_vectors_te3l.npz")
assert len(tasks) == len(set(tasks)) == 67
assert all((domain / "tasks" / f"{task}.json").is_file() for task in tasks)
assert len(kb.ids) == 698
print("Found all 67 evaluation tasks and matched vectors to 698 documents.")
PY
```

### Run the paired evaluation

For live trials, set `DEEPSEEK_API_KEY` and `OPENAI_API_KEY` in the active shell. DeepSeek Flash acts as the agent with maximum reasoning effort. GPT-5.2 simulates the customer with low reasoning effort. Retrieval uses the supplied document vectors and requests new query vectors from OpenAI. The runner sets the banking domain, official BM25 and grep tools, seed 300 and a 200-step limit.

To reproduce the three main comparisons, run the following commands. Each uses the same 67 task IDs and runs four trials per task. The last argument is the concurrency limit.

```bash
scripts/run_arm.sh official official 4 24
scripts/run_arm.sh method_no_retrieval hygiene,reply 4 24
scripts/run_arm.sh method hygiene,recall,nav,reply 4 24
```

For the complete eight-configuration study, the following single command includes those three configurations and the five ablations. The [experiment launcher](scripts/run_all.sh) lists the component switches for each configuration. A repeated launch with the same settings and output directory resumes completed simulations.

```bash
scripts/run_all.sh 4 24
```

The evaluator writes the conversations and rewards to `runs/<configuration>/results.json`. Each folder also has a launcher log and a run log. Harness configurations record component events in `events.jsonl`. To score a completed four-trial run, use the directory name of the configuration as the argument below:

```bash
python - method <<'PY'
import json
import sys
from pathlib import Path

arm = sys.argv[1]
tasks = Path("data/test_task_ids.txt").read_text().split()
sims = json.loads((Path("runs") / arm / "results.json").read_text())["simulations"]
scores = {(s["task_id"], s["trial"]): s["reward_info"]["reward"] for s in sims}
expected = {(task, trial) for task in tasks for trial in range(4)}
assert len(sims) == len(scores) and scores.keys() == expected, "Expected 67 tasks × 4 trials"
assert all(reward in (0, 1) for reward in scores.values())
always = sum(all(scores[task, trial] for trial in range(4)) for task in tasks)
print(f"{arm}: pass¹ {sum(scores.values()) / len(scores):.1%}, pass⁴ {always / len(tasks):.1%}")
PY
```

The published formatting control ran on December 12 with the released harness. The proposed harness and execution-control configurations ran on December 8–9 with an earlier implementation. Fresh trials exercise the released code and depend on the providers' current models and sampled responses. Use the archived conversations below for exact numerical comparisons.

### Run the separate 97-task baseline

The paper also reports the official agent on the entire banking domain, with three trials and concurrency five. To run that experiment with its archived settings, use the same environment and API keys:

```bash
python - <<'PY'
import json
from pathlib import Path
from tau2.run import TextRunConfig, run_domain

settings = json.loads(Path("paper/analysis/full_domain_baseline/config.json").read_text())
settings["save_to"] = str(Path("runs/official_97").resolve())
run_domain(TextRunConfig(**settings))
PY
```

This writes `runs/official_97/results.json`. The 97-task score and the 67-task score refer to different evaluation sets. The first three official trials on the 67 tasks overlap with the full-domain run.

## Reproduce the reported results

From a clean checkout of this repository, run the following with Python 3.12. This analysis reads the supplied data using the Python standard library. It needs neither a benchmark installation nor API keys.

```bash
TZ=UTC python3.12 paper/analysis/paper_numbers.py > /dev/null
git diff --exit-code HEAD -- paper/analysis/numbers.json paper/figures/data/
```

The first command regenerates the summary JSON and five plot-data files. The second compares them with the published copies. An empty diff and exit code 0 mean that all six files match.

| Configuration | Saved runs under `results/` | Single-trial success (pass¹) | Tasks solved in all four trials (pass⁴) | Required-document coverage |
|---|---|---:|---:|---:|
| Official agent (B) | `official/` | 38.4% | 9/67 (13.4%) | 77.1% |
| Formatting control (F) | `method_no_retrieval/` | 45.1% | 14/67 (20.9%) | 78.1% |
| Proposed harness (M) | `method/` | 48.5% | 20/67 (29.9%) | 91.7% |

- **Task success.** The analysis reads the evaluator rewards from each configuration's `results.json.xz` and pairs trials 0–3 by task. The official archive includes a fifth trial, which is excluded from the paired comparison. See `pass_k` in `paper/analysis/numbers.json`.
- **Document delivery and failure analysis.** The script recovers deliveries from conversations and harness event logs and compares them with `results/delivery.csv`. The JSON fields `delivery`, `coverage_differences` and `failure_stages` give the coverage counts, paired intervals and failure table. Action comparisons decode nested JSON arguments. The archive retains messages, tool calls, returned values, seeds and rewards. Duplicate provider-response envelopes were removed to reduce its size.
### Reproduce the separate 97-task baseline

This run used the official τ²-bench `LLMAgent` (B) with `bm25_grep` (BM25 search and `grep`). The agent solved 41, 45, and 42 of the 97 tasks across three trials, for 128 successes out of 291 conversations (43.99% single-trial success).

The [run configuration](paper/analysis/full_domain_baseline/config.json), [conversation and grading archive](paper/analysis/full_domain_baseline/trajectories.jsonl.gz), and [per-trial scores](paper/analysis/full_domain_baseline/scores.csv) cover all 97 tasks. The compressed JSON Lines archive has one record per conversation with messages, tool calls and results, and evaluator details. Its trial indices start at 0, while the CSV trial numbers start at 1.

To check the scores against the archived conversations and reproduce the reported rate offline:

```bash
python3.12 - <<'PY'
import csv
import gzip
import json
from pathlib import Path

root = Path("paper/analysis/full_domain_baseline")
with (root / "scores.csv").open() as f:
    scores = {(row["task_id"], int(row["trial"]) - 1): int(row["reward"])
              for row in csv.DictReader(f)}
with gzip.open(root / "trajectories.jsonl.gz", "rt") as f:
    runs = [json.loads(line) for line in f]
archived_scores = {(run["task_id"], run["trial"]): run["reward_info"]["reward"]
                   for run in runs}
assert scores == archived_scores and len(runs) == len(scores) == 291
wins = sum(scores.values())
print(f"{wins}/{len(scores)} = {wins / len(scores):.2%}")
PY
```

Expected output: `128/291 = 43.99%`.

### Replay the product-scoped search comparison

The main analysis reads the supplied `results/scoped-search.csv`. To independently rebuild that input, use the 698 documents from the benchmark checkout above. This replay runs offline and reuses the logged hybrid results while recomputing lexical rankings for the same query, product scope and requested result count.

```bash
TZ=UTC python3.12 paper/analysis/replay_search.py ../tau2-bench/data/tau2/domains/banking_knowledge/documents /tmp/bank-policy-scoped-search.csv
cmp /tmp/bank-policy-scoped-search.csv results/scoped-search.csv
```

A matching CSV contains 848 replayable searches. Mean required-document recall per search was 16.55% for hybrid ranking and 16.78% for lexical ranking. The task-level experiment switches automatic recall and product navigation together. A retention-credit supplement informed by task 048 affects only the argument-rule configuration.
