# Horizon model (`"model": "horizon"`)

This is a geometry-based alternative to the appearance-matching polar model. It uses the same `polar.py` commands, with `--config configs/horizon.json`.

## Why
The polar model learned the training area (training loss fell from 1.55 to 0.72) but not anything that transfers: validation stayed at about 5× chance. It could memorise how each patch of the map *looks*. Nothing in it forced it to reason about terrain height and skylines, which is what a panorama actually records.

## How it works
1. **Height from shading:** a ResNet-34 U-Net predicts relative terrain height, one value per 20 m. A shape-from-shading loss re-lights the predicted terrain with the map's known sun (azimuth 90° = east, elevation 20°) and requires it to correlate with the map. No height labels are used.
2. **Ray-casting:** for a candidate (x, y), sample the height map along 512 directions × 128 distances (10 m to 5 km, log-spaced). Distant rings use max-pooled heights so peaks aren't lost. Each sample gives an elevation angle:

   `e = atan((h − h₀ − 2.5 m − r²/2R) / r)`

   where R = 1,737.4 km (the Moon's radius) and r²/2R is the drop from the Moon's curvature. The running maximum along each ray gives occlusion, and its final value is the skyline. Samples off the map never occlude.
3. **Synthetic geometry panorama:** the ray-cast result is converted onto the real panorama's own 52 × 512 grid (cylindrical, horizon in the middle row, focal length = width/2π). It has three channels:
   - **ground vs sky:** a soft sigmoid, so the skyline receives gradients
   - **log distance** to the first terrain hit
   - **map coverage** along each ray
4. **Encoders:** a small CNN encodes the geometry panorama, and a ResNet-34 (up to layer 3) encodes the real one. Both give 16 numbers per 2.8° bin, 128 bins in all, and are trained with InfoNCE.
5. **Loss:** InfoNCE + shading loss + a small tilt penalty, since shading can't reveal a global tilt.

The map branch only sees the map *through the predicted heights*, so map brightness can't leak into the descriptor. Heights follow the same physics everywhere, which is what should make it generalise to unseen terrain. Ray-casting is exact under the rotation/mirror augmentation.

## Checks run
- **Flat ground:** the horizon renders exactly at the middle row, and a −10° row hits ground at 14.1 m (expected 14.0 m).
- **A single 100 m hill 1 km east:** it appears at the columns for due east under the configured azimuth convention (columns 382–385 when tested with the anticlockwise setting), peaking 5.3° above the horizon (expected 5.6°; rows are 0.64° apart).
- **Rotation/mirror consistency:** all 8 combinations match to within 1e-4.
- **Shading loss:** 0 for the true terrain and about 2 for inverted terrain. It is correct under all 8 rotation/mirror combinations.
- **Real training map:** the height network alone reaches **0.99 shading correlation** in 120 steps. Craters come out as depressions with raised rims.

## Changes from `configs/polar.json`
- `bins` = 128 (2.8°, previously 5.6°), because the skyline needs finer angles.
- `near_negative_m` = [80, 800] and `negative_radius_m` = 60 (previously [40, 300] and 40). Negatives closer than about 60 m are almost indistinguishable at this angular resolution.
- `positive_radius_m` = 15.
- `candidate_batch` = 256, because ray-casting uses more memory per point.

## Render-and-compare (on by default in `configs/horizon.json`)
- **Panorama geometry head:** the panorama branch also predicts the geometry panorama itself: terrain vs sky, and normalised log distance, on the 52 × 512 grid. It's trained against the rendering at the true position (`geometry_weight`, `depth_weight`). Gradients reach both branches, so the height network is also pushed to produce terrain whose skyline matches what the camera saw.
- **Geometric refinement** (`refine_mode: "geometry"`): after the coarse descriptor search, fine grids around the top 5 candidates are scored by **coverage-weighted disagreement** between predicted and rendered geometry, not by descriptor similarity.
- **Gradient refinement** (`gradient_steps`, `gradient_lr_px`): the position (x, y) itself is optimised by gradient descent through the differentiable renderer, keeping the best position seen.
- **Warm start:** `--set init_checkpoint='"…/best.pt"'` loads a trained horizon checkpoint. The new geometry head starts from its initial weights.

Checked on synthetic terrain with a perfect geometry prediction:
- The discrepancy has a single minimum at the true position (0.001 at 0 m, 0.005 at 4 m, 0.011 at 10 m, 0.04 at 40 m).
- Gradient refinement from 64–67 m away converges to under 1 m.

Real accuracy depends on how well the panorama network learns to predict geometry.

Measured on the M1 Max: 0.27 ms per rendered point and 0.6 ms per gradient step per query. For 10,000 test panoramas that's about 9 minutes of grid refinement plus about 4 minutes of gradient refinement.

## Shared by both configs
- `val_band` = `"middle"`: validation is a band through the middle of the training map, with a `split_buffer_m` gap on both sides. The old `"top"` band put every validation panorama within about 4 km of the map's top edge, where much of the 4–5 km context is off the map. Accuracy there was 2–3% within 1 km, against 14% further in. This split leaves 6,291 training panoramas instead of 7,468.
- `csls_k` = 10: hub correction at search time (CSLS). Map points that resemble many panoramas get their scores lowered. It uses only the unlabelled panorama descriptors, so it's valid on the test set. Set it to 0 to switch it off.

## Speed (M1 Max, measured)
5.4 s per training step, about 23 minutes per epoch. On the H200 the polar model was about 20× faster than the Mac, so I'd expect roughly 0.3 s per step and 1–2 minutes per epoch. That's an estimate; check with `benchmark`.

## Run
```bash
python polar.py benchmark --config configs/horizon.json --steps 10 --set workers=4
```

```bash
python polar.py prepare --config configs/horizon.json --data-root DATA --output-dir runs/horizon --set workers=4
```

```bash
python polar.py train --config configs/horizon.json --data-root DATA --output-dir runs/horizon --set workers=4
```

`prepare` can reuse the polar run's panorama cache if you copy or link `runs/polar/cache` into `runs/horizon/cache` first.
