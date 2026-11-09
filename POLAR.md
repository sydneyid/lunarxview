# Polar cross-view model (`polar.py`)

North-aligned polar matching between ground panoramas and the overhead map. It runs alongside `baseline.py` and reuses its geometry, metrics and submission helpers.

## How it works

- **Panorama branch:** each panorama is resized to 2048×208 grayscale and rolled so that north (the centre column) is column 0. A ResNet-34 with wrap-around padding produces features, and attention over rows gives **one descriptor per 5.6° azimuth bin** (64 bins).
- **Map branch:** a ResNet-34 + FPN runs **once over the whole map**. To describe any point (x, y), the feature pyramid is sampled on a log-polar grid: 64 azimuth bins aligned with the panorama, and 32 rings from 20 m to 4 km. A coarser pyramid level is used for distant rings to avoid aliasing. An "inside map" channel marks samples that fall off the map. Attention over radius then gives the same 64-bin descriptor.
- **Loss:** InfoNCE in both directions. The gallery contains the true points plus 2 near-miss points 40–300 m away per panorama. Batches are built from groups of 4 panoramas within 600 m of each other, so batches contain hard negatives (Sample4Geo-style).
- **Augmentation:**
  - A random 90° rotation and/or east–west mirror is applied to the map and the panorama together. It is geometrically exact, and a test checks that the two stay consistent.
  - Panoramas only: exposure, gamma, a sun-side brightness gradient and noise.
- **Search:** score a 40 m grid over the whole map, keep the top 5 well-separated peaks, then refine at ±40 m in 20 m steps and at ±20 m in 5 m steps.
- **Artefact panoramas:** `exclude_train_ids` keeps the flagged panoramas out of training.

## Usage

```bash
.venv/bin/python polar.py prepare --data-root DATA_PATH   # split + panorama cache (~9 GB)
.venv/bin/python polar.py train   --data-root DATA_PATH
.venv/bin/python polar.py validate --data-root DATA_PATH
.venv/bin/python polar.py infer    --data-root DATA_PATH   # runs/polar/test_submission.json
.venv/bin/python polar.py benchmark                         # timing on this machine, no data needed
```

To resume training, add `--resume runs/polar/last.pt`. To override any config value, use `--set key=json`, for example `--set batch_size=16 epochs=3`.

## Things to check first

- **`pano_clockwise` = true (measured):** panorama columns run clockwise when seen from above, N → E → S → W going left to right, with north at the centre column. `skyline_check.py` measured this on the 10 example panoramas: it renders skylines from shading-derived heights at the true positions and compares them with the real skylines. With the large-scale tilt removed, the best common rotation is 1.4° clockwise, and the true position beats 91% of random positions. The anticlockwise reading performs at chance. An earlier version of this file set `false` based on the prototype paper's convention; runs trained with `false` saw mirrored geometry.
- **`split_buffer_m` = 2048:** validation panoramas sit more than 2 km from any training panorama. Their 4 km map context still overlaps the training area, so validation will be somewhat optimistic compared with the unseen test region.
