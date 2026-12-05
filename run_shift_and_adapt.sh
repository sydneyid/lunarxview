#!/usr/bin/env bash
# Train-vs-test data analysis plus the test-map adaptation experiments
# (BEV_APOLLO.md steps 8 and 9), in one go, in the background.
#
# Usage, inside the lunar-xview workspace:
#   bash run_shift_and_adapt.sh          # start everything
#   bash run_shift_and_adapt.sh status   # what is running, latest log lines
#   bash run_shift_and_adapt.sh results  # summaries to paste back
#
# Paths can be overridden with environment variables of the same names.
PY=${PY:-/scratch/venv/bin/python}
DATA=${DATA:-/scratch/public_release}
SPLIT=${SPLIT:-/scratch/runs/polar}
RUN=${RUN:-/scratch/runs/bev_dino}
CKPT=${CKPT:-$RUN/bev_best.pt}
REPORT=${REPORT:-/scratch/runs/data_report}
SHIFT=${SHIFT:-/scratch/runs/shift_report}
export TORCH_HOME=${TORCH_HOME:-/scratch/torch_cache} HOME=${HOME_OVERRIDE:-/scratch}
cd "$(dirname "$0")"

case "${1:-start}" in
start)
    if ps aux | grep -E "analyze_(maps|panoramas|shift)|bev.py (validate|infer)" | grep -v grep >/dev/null; then
        echo "Jobs are already running; not starting again. Use: bash $0 status"
        exit 1
    fi
    for f in "$PY" "$CKPT" "$DATA/test/map/map.png" "$SPLIT/val.csv" "$RUN/cache/test_band.npy"; do
        [ -e "$f" ] || { echo "missing: $f"; exit 1; }
    done
    mkdir -p "$REPORT" "$SHIFT"
    nohup "$PY" analyze_maps.py --data-root "$DATA" --out "$REPORT" > "$REPORT/maps.log" 2>&1 &
    nohup "$PY" analyze_panoramas.py --data-root "$DATA" --out "$REPORT" > "$REPORT/panos.log" 2>&1 &
    nohup bash -c "
        '$PY' analyze_shift.py --data-root '$DATA' --run '$RUN' --checkpoint '$CKPT' --out '$SHIFT' > '$SHIFT.log' 2>&1
        for c in 'whiten none' 'whiten both' 'train both' 'recentre none'; do
            set -- \$c
            echo \"=== map-stats \$1, adapt-bn \$2 ===\"
            '$PY' bev.py validate --data-root '$DATA' --out '$RUN' --split-dir '$SPLIT' --checkpoint '$CKPT' --map-stats \$1 --adapt-bn \$2 --workers 8 &&
            '$PY' bev.py infer --data-root '$DATA' --out '$RUN' --checkpoint '$CKPT' --map-stats \$1 --adapt-bn \$2 --mirror-check 500 --workers 8
        done
        echo ALL DONE" > "$RUN/adapt.log" 2>&1 &
    sleep 5
    echo "Started. Logs: $REPORT/maps.log  $REPORT/panos.log  $SHIFT.log  $RUN/adapt.log"
    echo "Check with: bash $0 status"
    ;;
status)
    ps aux | grep -E "analyze_(maps|panoramas|shift)|bev.py (validate|infer)" | grep -v grep | awk '{for (i = 11; i <= NF && i <= 14; i++) printf "%s ", $i; print ""}'
    for f in "$REPORT/maps.log" "$REPORT/panos.log" "$SHIFT.log" "$RUN/adapt.log"; do
        echo "--- $f"
        [ -f "$f" ] && tail -n 3 "$f"
    done
    ;;
results)
    echo "=== map shifts ($REPORT/maps.log)"; tail -n 25 "$REPORT/maps.log"
    echo "=== panorama shifts ($REPORT/panos.log)"; tail -n 25 "$REPORT/panos.log"
    echo "=== model-feature shifts ($SHIFT.log)"; sed -n '/=== summary/,$p' "$SHIFT.log"
    echo "=== test diagnostics per adaptation"
    "$PY" -c "
import json, glob
for f in sorted(glob.glob('$RUN/test_diagnostics*.json')):
    d = json.load(open(f))
    print(f.split('/')[-1], {k: d.get(k) for k in ['margin_quantiles', 'y_decile_max_relative_deviation', 'positions_shared_by_3plus_panoramas', 'largest_hub_size', 'mirror_agreement_within_5m']})
"
    echo "=== validation score per adaptation"
    grep -H '"competition_score_per_10000"' "$RUN"/bev_validation*.json
    ;;
*)
    echo "usage: bash $0 [start|status|results]"
    ;;
esac
