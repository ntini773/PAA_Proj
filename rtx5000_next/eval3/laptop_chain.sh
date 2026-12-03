#!/usr/bin/env bash
# Laptop: wait for the running laptop smoke, then (unless its verdict is RED) run the long laptop profile, then build the insights.
#   setsid nohup bash eval3/laptop_chain.sh 10 > logs/eval3/laptop_chain.log 2>&1 < /dev/null &
# $1 = hours for the long run (default 10). Waits on the orchestrator lock (flock), so it never runs beside another eval3 run.
cd "$(dirname "$0")/.."
HOURS=${1:-10}
PY=${PY:-$(cd .. && pwd)/.pixi/envs/default/bin/python}
export PY
echo "[$(date +%H:%M)] waiting for the current eval3 run (lock) to finish"
flock .eval3_run.lock true
V=$($PY -c "import json; print(json.load(open('results_laptop_smoke/eval3/STATUS.json')).get('verdict'))" 2>/dev/null)
echo "[$(date +%H:%M)] laptop smoke verdict: $V"
if [ "$V" = "RED" ] || [ -z "$V" ] || [ "$V" = "None" ]; then
  echo "smoke not good enough for the long run; see results_laptop_smoke/eval3/STATUS.md"; exit 1
fi
$PY eval3/orchestrate.py --mode laptop --hours "$HOURS"
echo "[$(date +%H:%M)] long run ended; building insights"
EVAL3_RESULTS=results_laptop STEP_SIZES="256 512" SIZE_Q=512 $PY eval3/insights.py --size 512 --sizes "256 512"
echo "[$(date +%H:%M)] done: results_laptop/eval3/STATUS.md, VERIFY.md, INSIGHTS.md"
