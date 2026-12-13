#!/bin/bash
# Run every arm of the reported results (67 test tasks x 4 trials each), one after another.
# usage: scripts/run_all.sh [trials=4] [concurrency=24]   (settings as in scripts/run_arm.sh)
set -euo pipefail
cd "$(dirname "$0")"
TRIALS=${1:-4}; CONC=${2:-24}
./run_arm.sh official          official                                  "$TRIALS" "$CONC"
./run_arm.sh method            hygiene,recall,nav,reply                  "$TRIALS" "$CONC"
./run_arm.sh full              hygiene,recall,nav,facts,gate,reply       "$TRIALS" "$CONC"
./run_arm.sh full_no_retrieval hygiene,facts,gate,reply                  "$TRIALS" "$CONC"
./run_arm.sh full_no_facts     hygiene,recall,nav,gate,reply             "$TRIALS" "$CONC"
./run_arm.sh full_no_gate      hygiene,recall,nav,facts,reply            "$TRIALS" "$CONC"
./run_arm.sh full_plus_args    hygiene,recall,nav,facts,gate,reply,args  "$TRIALS" "$CONC"
./run_arm.sh method_no_retrieval hygiene,reply                         "$TRIALS" "$CONC"
