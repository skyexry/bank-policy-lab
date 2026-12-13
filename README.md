# Retrieval for knowledge-grounded banking agents

Code and experimental records for *Where Do the Gains Come From? Design and Ablation Study of a Retrieval Harness for Knowledge-Grounded Banking Agents*.

## Reproduce the paper from saved conversations

From the repository root, use Python 3.12. The analysis uses the standard library and runs offline.

```bash
TZ=UTC python3 paper/analysis/paper_numbers.py > /dev/null
```

The script writes `paper/analysis/numbers.json` and the five plot data files in `paper/figures/data/`. These outputs are also included for comparison. `pass_k` contains the success rates, `coverage_differences` contains the paired document coverage intervals, and `failure_stages` contains the failure table. The action diagnostics decode nested JSON arguments. Task success uses the original benchmark rewards.

| Published comparison | Experiment directory in `results/` | Single-trial success | Tasks solved four times |
|---|---|---:|---:|
| Official agent (B) | `official` | 38.4% | 9/67 |
| Formatting control (F) | `method_no_retrieval` | 45.1% | 14/67 |
| Proposed harness (M) | `method` | 48.5% | 20/67 |

Each of the eight configurations has the same 67 tasks and four paired trials. The official archive also contains a fifth trial. The full-domain baseline is a separate summary of 97 tasks and three trials, with the first three official trials overlapping the paired data. To check its 128 successes in 291 conversations:

```bash
python3 -c "import csv; rows=list(csv.DictReader(open('paper/analysis/full_domain_baseline/scores.csv'))); print(sum(int(r['reward']) for r in rows), len(rows))"
```

## Inspect the retrieval comparison

The saved runs contain benchmark rewards, task definitions, conversation messages and, for harness runs, internal tool events. To reduce archive size, the duplicate provider response envelope (the message-level `raw_data` field) was removed. Model replies, tool calls, returned tool values, seeds and evaluator records are preserved. `results/delivery.csv` records counts per task and trial. The analysis independently extracts document IDs from the saved conversations and events. `results/scoped-search.csv` contains the query-level hybrid and lexical hit counts. To recreate the latter from the logged hybrid results, use the 698 original documents from the benchmark checkout below:

```bash
TZ=UTC python3 paper/analysis/replay_search.py ../tau2-bench/data/tau2/domains/banking_knowledge/documents /tmp/scoped-search.csv
cmp /tmp/scoped-search.csv results/scoped-search.csv
```

The replay compares identical queries, product scopes and retrieval depths. It includes the 848 searches with usable parameters and logged results. The aggregate required-document recall is 16.55% for hybrid ranking and 16.78% for lexical ranking.

## Run an agent

`harness/` contains the released agent, model-facing instructions, retrieval code, formatting rules, execution controls, rule-table builders and document embeddings. `data/test_task_ids.txt` fixes the evaluation set. Install the benchmark alongside this repository in a Python 3.12 environment:

```bash
git clone https://github.com/sierra-research/tau2-bench.git ../tau2-bench
git -C ../tau2-bench checkout fc0055dc4e0a316c3f83133267fbd6faaa770992
python -m pip install -e ../tau2-bench -r requirements.txt
export TAU2_DATA_DIR="$(cd ../tau2-bench/data && pwd)"
```

Live trials use paid APIs. Set `DEEPSEEK_API_KEY` for the agent and `OPENAI_API_KEY` for the customer simulator and query embeddings. From the repository root:

```bash
scripts/run_arm.sh method hygiene,recall,nav,reply
```

`scripts/run_all.sh` lists the exact switches for all eight configurations. It can also launch all eight. New live results go to `runs/`. The released runner uses DeepSeek Flash at maximum reasoning effort, GPT-5.2 at low effort, the official BM25 and grep tools, seed 300 and a 200-step limit. The archived full-domain baseline configuration is in `paper/analysis/full_domain_baseline/config.json`.

## Interpreting the runs

The formatting control ran on December 12 with the released harness. The proposed harness and execution-control configurations ran on December 8–9 using an earlier implementation. The saved logs are the record used to reproduce the paper's numerical results. A new live run exercises the released implementation and may give different conversations and scores. The analysis pairs internal events with the final conversations. It records extra event groups and embedding fallbacks in the diagnostics. A retention-credit supplement informed by task 048 affects only the argument-rule configuration.

The official agent and banking environment come from Sierra Research. The project's comparisons evaluate the two retrieval paths jointly and test formatting and execution controls with the configurations listed above.
