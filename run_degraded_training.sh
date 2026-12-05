#!/usr/bin/env bash
# Plan items 1 + 2: test-like proxy validation, and DINO training on degraded
# copies of the training map with per-map feature statistics.
#
#   1. Baseline on the proxy: the existing DINO model validated on the
#      test-like map (training-map statistics, then whitened).   ~10 min
#   2. New training run: degraded map copies + per-map whitening; the best
#      checkpoint is chosen on the test-like proxy.              ~10-11 h
#   3. New model: validation (test-like and plain) and test inference.
#
# Usage, inside the lunar-xview workspace:
#   bash run_degraded_training.sh          # start everything in the background
#   bash run_degraded_training.sh status   # what is running, latest log lines
#   bash run_degraded_training.sh results  # numbers to paste back
PY=${PY:-/scratch/venv/bin/python}
DATA=${DATA:-/scratch/public_release}
SPLIT=${SPLIT:-/scratch/runs/polar}
OLD=${OLD:-/scratch/runs/bev_dino}
NEW=${NEW:-/scratch/runs/bev_dino_deg}
VARIANTS=${VARIANTS:-b1,b2,b3,b1.5g0.7,b1.5g1.4}
STEPS=${STEPS:-20000}
export TORCH_HOME=${TORCH_HOME:-/scratch/torch_cache} HOME=/scratch
cd "$(dirname "$0")"
LOG=$NEW/run.log

case "${1:-start}" in
start)
    if ps aux | grep -E "bev.py (train|validate|infer)" | grep -v grep >/dev/null; then
        echo "bev.py jobs are already running; not starting again. Use: bash $0 status"
        exit 1
    fi
    for f in "$PY" "$OLD/bev_best.pt" "$OLD/cache/train_band.npy" "$DATA/test/map/map.png" "$SPLIT/train.csv"; do
        [ -e "$f" ] || { echo "missing: $f"; exit 1; }
    done
    grep -q -- "--map-variants" bev.py || { echo "bev.py is too old: pull the latest code first"; exit 1; }
    mkdir -p "$NEW"
    [ -e "$NEW/cache" ] || ln -s "$OLD/cache" "$NEW/cache"
    nohup bash -c "
        set -x
        '$PY' bev.py validate --data-root '$DATA' --out '$OLD' --split-dir '$SPLIT' --checkpoint '$OLD/bev_best.pt' --val-map testlike --map-stats train --workers 8
        '$PY' bev.py validate --data-root '$DATA' --out '$OLD' --split-dir '$SPLIT' --checkpoint '$OLD/bev_best.pt' --val-map testlike --map-stats whiten --workers 8
        '$PY' bev.py train --arch dino --data-root '$DATA' --out '$NEW' --split-dir '$SPLIT' --steps $STEPS \
            --map-variants '$VARIANTS' --variant-weight 0.6 --train-map-stats whiten --val-map testlike \
            --val-every 1000 --workers 8 &&
        '$PY' bev.py validate --data-root '$DATA' --out '$NEW' --split-dir '$SPLIT' --checkpoint '$NEW/bev_best.pt' --val-map testlike --mirror-check 200 --workers 8 &&
        '$PY' bev.py validate --data-root '$DATA' --out '$NEW' --split-dir '$SPLIT' --checkpoint '$NEW/bev_best.pt' --workers 8 &&
        '$PY' bev.py infer --data-root '$DATA' --out '$NEW' --checkpoint '$NEW/bev_best.pt' --mirror-check 500 --workers 8
        echo ALL DONE" > "$LOG" 2>&1 &
    sleep 5
    echo "Started. Log: $LOG"
    echo "Check with: bash $0 status"
    ;;
status)
    ps aux | grep -E "bev.py (train|validate|infer)" | grep -v grep | head -1 | awk '{for (i = 12; i <= NF && i <= 15; i++) printf "%s ", $i; print ""}'
    echo "--- $LOG"
    [ -f "$LOG" ] && grep -aE "^\+ .*bev.py|honest validation|new best|ALL DONE|Error|Traceback" "$LOG" | sed 's/--data-root.*--checkpoint/... --checkpoint/' | tail -n 12
    [ -f "$LOG" ] && tail -n 2 "$LOG"
    ;;
results)
    echo "=== proxy (test-like map) and plain validation"
    for f in "$OLD"/bev_validation*testlike*.json "$NEW"/bev_validation*.json; do
        [ -f "$f" ] && "$PY" -c "
import json, sys
d = json.load(open('$f'))
print('$f'.replace('/scratch/runs/', ''), '| score', round(d['competition_score_per_10000']), '| within 5 m', round(d['within_5m'], 3), '| on distractor', round(d.get('top1_on_distractor_map') or 0, 3), '| mirror agree', (d.get('mirror_check') or {}).get('agreement_within_5m'))
"
    done
    echo "=== training-time proxy checks"
    grep -a "honest validation" "$LOG" | tail -n 25
    echo "=== test diagnostics (new model vs old)"
    "$PY" -c "
import json
for f in ['$OLD/test_diagnostics.json', '$OLD/test_diagnostics_whiten_bn-none.json', '$NEW/test_diagnostics.json']:
    try:
        d = json.load(open(f))
    except FileNotFoundError:
        continue
    print(f.replace('/scratch/runs/', ''), {k: d.get(k) for k in ['margin_quantiles', 'y_decile_max_relative_deviation', 'positions_shared_by_3plus_panoramas', 'largest_hub_size', 'mirror_agreement_within_5m']})
"
    ;;
*)
    echo "usage: bash $0 [start|status|results]"
    ;;
esac
