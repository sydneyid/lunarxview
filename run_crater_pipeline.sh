#!/bin/bash
# Crater-constellation pipeline on Apollo, in one job:
#   1. generate map-only training regions (crater catalogues)
#   2. generate full-resolution panorama regions (visible-crater labels)
#   3. train the map and panorama crater detectors
#   4. evaluate both detectors and end-to-end localisation on held-out regions
#
# Usage (inside a Run:ai workspace, from the code folder):
#   bash run_crater_pipeline.sh
# Optional environment variables:
#   P=/scratch/lunarx/venv/bin/python   OUT=/scratch/lunarx/craters
#   DEMS="/scratch/lunarx/dems/*.TIF"   (real lunar DEMs, rendered in addition to synthetic terrain)
#   SKIP_DATA=1                          (reuse already generated data)
set -euo pipefail
cd "$(dirname "$0")"
P=${P:-/scratch/lunarx/venv/bin/python}
OUT=${OUT:-/scratch/lunarx/craters}
LOG=$OUT/logs
mkdir -p "$LOG"
export TORCH_HOME=${TORCH_HOME:-/scratch/lunarx/torch_cache}

echo "== dependencies"
$P -m pip install -q scipy tifffile

if [ -z "${SKIP_DATA:-}" ]; then
  echo "== 1. map-only regions (100 synthetic, 6 km maps)"
  $P lunar_render.py --synthetic --out "$OUT/maps" --regions 100 --train 0 --test 0 \
     --tile-km 6 --context-km 1 --seed 1 2>&1 | tee "$LOG/gen_maps.log"
  echo "== 2. panorama regions (24 synthetic x 300 full-resolution panoramas, sun 2-30 deg)"
  $P lunar_render.py --synthetic --out "$OUT/panos" --regions 24 --train 250 --test 50 \
     --tile-km 6 --context-km 3 --seed 2 --sun-el 2 30 2>&1 | tee "$LOG/gen_panos.log"
  if [ -n "${DEMS:-}" ]; then
    echo "== 2b. regions from real lunar DEMs"
    $P lunar_render.py --dem $DEMS --out "$OUT/dem_panos" --max-tiles 3 --train 200 --test 50 \
       --sun-el 2 30 2>&1 | tee "$LOG/gen_dem.log"
  fi
fi

# Held-out regions: maps 90-99, panorama regions 20-23 (never used for training).
MAP_TRAIN=$(ls -d "$OUT"/maps/synthetic_[0-8]*)
MAP_VAL=$(ls -d "$OUT"/maps/synthetic_9*)
PANO_TRAIN="$(ls -d "$OUT"/panos/synthetic_[01]*) $(ls -d "$OUT"/dem_panos/* 2>/dev/null || true)"
PANO_VAL=$(ls -d "$OUT"/panos/synthetic_2*)

echo "== 3a. train map crater detector"
$P crater_nets.py train-map --regions $MAP_TRAIN $PANO_TRAIN --out "$OUT/models/map.pt" \
   --steps 8000 --batch 32 --workers 4 2>&1 | tee "$LOG/train_map.log"
echo "== 3b. train panorama crater detector"
$P crater_nets.py train-pano --regions $PANO_TRAIN --out "$OUT/models/pano.pt" \
   --steps 10000 --batch 16 --workers 6 2>&1 | tee "$LOG/train_pano.log"

echo "== 4. evaluation on held-out regions"
for thr in 0.3 0.5; do
  echo "map detector thr $thr" | tee -a "$LOG/eval_detectors.log"
  $P crater_nets.py eval-map --regions $MAP_VAL --model "$OUT/models/map.pt" --thr $thr 2>&1 | tee -a "$LOG/eval_detectors.log"
done
for thr in 0.2 0.3 0.5; do
  echo "panorama detector thr $thr" | tee -a "$LOG/eval_detectors.log"
  $P crater_nets.py eval-pano --regions $PANO_VAL --model "$OUT/models/pano.pt" --thr $thr 2>&1 | tee -a "$LOG/eval_detectors.log"
done
for R in $PANO_VAL; do
  name=$(basename "$R")
  $P craters.py eval --region "$R" --split test --map-model "$OUT/models/map.pt" \
     > "$LOG/localise_${name}_oracle_pano.json" 2>/dev/null
  $P craters.py eval --region "$R" --split test --map-model "$OUT/models/map.pt" --pano-model "$OUT/models/pano.pt" \
     > "$LOG/localise_${name}_learned.json" 2>/dev/null
done
echo "== done. Logs and results in $LOG"
