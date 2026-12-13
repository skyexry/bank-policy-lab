#!/bin/bash
# Run one arm on the 67 test tasks of tau2-bench banking_knowledge.
# usage: scripts/run_arm.sh <name> <components | official> [trials=4] [concurrency=24]
#   components  comma list of hygiene,recall,nav,facts,gate,reply,args for the harness agent, or "official" for tau2's
#               own llm_agent.
# Output: $OUT/<name>/results.json (tau2), usage.jsonl (token usage per LLM call), events.jsonl (component events),
#         run.log. Resumable: rerun the same command and tau2 --auto-resume keeps the finished simulations.
# Settings (environment variables; the defaults are the settings of the reported results):
#   PYTHON          python with tau2-bench installed (default: python)
#   OUT             output root (default: runs/)
#   TASK_FILE       task ids (default: data/test_task_ids.txt)
#   SEED            default 300
#   AGENT_LLM, AGENT_LLM_ARGS, USER_LLM, USER_LLM_ARGS   models and their litellm arguments
#   HARNESS_RATE_WAIT  seconds to keep retrying a call refused by a provider rate limit (unset: fail at once)
set -euo pipefail
NAME=${1:?name}; COMPS=${2:?components or official}; TRIALS=${3:-4}; CONC=${4:-24}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-python}
OUT=${OUT:-$ROOT/runs}
TASK_FILE=${TASK_FILE:-$ROOT/data/test_task_ids.txt}
SEED=${SEED:-300}
AGENT_LLM=${AGENT_LLM:-deepseek/deepseek-flash}
AGENT_LLM_ARGS=${AGENT_LLM_ARGS:-'{"extra_body":{"thinking":{"type":"enabled"},"reasoning_effort":"max"}}'}
USER_LLM=${USER_LLM:-openai/gpt-5.2}
USER_LLM_ARGS=${USER_LLM_ARGS:-'{"reasoning_effort":"low"}'}

D=$OUT/$NAME
mkdir -p "$D"
if [ "$COMPS" = official ]; then
  AGENT=llm_agent
  unset HARNESS_COMPONENTS
else
  AGENT=banking_harness
  export HARNESS_COMPONENTS=$COMPS
fi
echo "start $(date -u) name=$NAME agent=$AGENT components=$COMPS trials=$TRIALS seed=$SEED conc=$CONC" \
     "agent_llm=$AGENT_LLM agent_llm_args=$AGENT_LLM_ARGS user_llm=$USER_LLM user_llm_args=$USER_LLM_ARGS" >> "$D/launcher.log"
RC=0
HARNESS_USAGE_LOG=$D/usage.jsonl HARNESS_EVENT_LOG=$D/events.jsonl "$PYTHON" "$ROOT/harness/run.py" run \
  --domain banking_knowledge --agent $AGENT \
  --agent-llm "$AGENT_LLM" --agent-llm-args "$AGENT_LLM_ARGS" \
  --user-llm "$USER_LLM" --user-llm-args "$USER_LLM_ARGS" \
  --retrieval-config bm25_grep --num-trials "$TRIALS" --seed "$SEED" --max-steps 200 --max-errors 10 \
  --max-concurrency "$CONC" --auto-resume \
  --task-ids $(cat "$TASK_FILE") --save-to "$D" >> "$D/run.log" 2>&1 || RC=$?
echo "exit $RC $(date -u)" >> "$D/launcher.log"
exit $RC
