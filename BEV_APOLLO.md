# Running `bev.py` on Apollo

How to train and compare the BEV localiser (`--arch dino` and `--arch cnn`) on the Apollo GPU cluster. For general cluster setup (access, VPN, installing the `runai` CLI), see [APOLLO.md](APOLLO.md).

## Paths on the PVC

The PVC (claim name `exa-pvc-lunarx`) is mounted at `/scratch`.

| What | Path |
|---|---|
| Code | `/scratch/lunar-x-view-starter-kit-main` |
| Dataset (`train/`, `test/`) | `/scratch/public_release` |
| Python venv | `/scratch/venv/bin/python` |
| Train/val split (`train.csv`, `val.csv`) | `/scratch/runs/polar` |
| BEV run outputs | `/scratch/runs/bev_dino`, `/scratch/runs/bev_cnn` |

The split CSVs are required by `train` and `validate`, not by `infer`. All runs use the same split so that their scores can be compared.

---

## 1. Start the workspace (from your laptop)

Check whether it already exists:

```bash
runai workspace list
```

If it's listed as suspended, resume it:

```bash
runai workspace resume lunar-xview
```

If it isn't listed, create it. **Don't use `--run-as-user`**: the cluster policy only allows the user and group IDs to come from your UniKey login.

```bash
runai workspace submit lunar-xview --image sydneyinformaticshub/dgx-interactive-terminal --gpu-devices-request 1 --cpu-core-request 8.0 --user-group-source fromIdpToken --create-home-dir --existing-pvc claimname=exa-pvc-lunarx,path=/scratch --command -- bash -c 'trap : TERM INT; sleep infinity & wait'
```

If that still fails with a `uidGidSource` policy error, leave the user settings out entirely:

```bash
runai workspace submit lunar-xview --image sydneyinformaticshub/dgx-interactive-terminal --gpu-devices-request 1 --cpu-core-request 8.0 --existing-pvc claimname=exa-pvc-lunarx,path=/scratch --command -- bash -c 'trap : TERM INT; sleep infinity & wait'
```

Wait until `runai workspace list` shows it as Running, then connect:

```bash
runai workspace bash lunar-xview
```

You'll see `groups: cannot find name for group ID …` and an `I have no name!` prompt. These are harmless.

If you get `could not locate desired workload`, the workspace doesn't exist or `runai project set` points at another project.

---

## 2. Environment (once per volume, then on every connect)

The image has no `tmux`, so long jobs run with `nohup` (see below). Each `runai workspace bash` starts a fresh shell, so keep the environment in a file on the volume. Create it once:

```bash
cat > /scratch/bev_env.sh <<'EOF'
export PY=/scratch/venv/bin/python DATA=/scratch/public_release SPLIT=/scratch/runs/polar TORCH_HOME=/scratch/torch_cache HOME=/scratch
cd /scratch/lunar-x-view-starter-kit-main
EOF
```

**Every time you connect**, load it first:

```bash
source /scratch/bev_env.sh
```

Why each variable is there:
- `HOME=/scratch`: the container user has no home directory, so pip and torch.hub need somewhere writable for their caches.
- `TORCH_HOME`: keeps the DINOv2 and ResNet-18 weights on the volume across restarts.

Install scipy once (`bev.py` needs it, and it isn't in `requirements.txt`), and check that the GPU is visible:

```bash
$PY -m pip install scipy && $PY -c "import torch, scipy; print(torch.cuda.get_device_name())"
```

This should print an H200.

Check that the uploaded code is the version with `--arch`. The count should be more than 0:

```bash
grep -c -- '--arch' bev.py && ls $DATA
```

---

## 3. Build the panorama cache (once)

This crops each panorama to its ground band and records the sun direction measured in each panorama (`*_sun.json`).

```bash
mkdir -p /scratch/runs/bev_dino && nohup $PY bev.py cache --data-root $DATA --out /scratch/runs/bev_dino --workers 8 > /scratch/runs/bev_dino/cache.log 2>&1 &
```

```bash
tail -f /scratch/runs/bev_dino/cache.log
```

`Ctrl-c` stops `tail`, not the job.

---

## 4. Smoke test the DINO model (a few minutes)

The DINO architecture hadn't been run before this. This short run checks that it works end to end. It also downloads the DINOv2 weights, so it tells you whether the cluster has internet access.

```bash
nohup $PY bev.py train --arch dino --data-root $DATA --out /scratch/runs/bev_dino --split-dir $SPLIT --max-panos 200 --steps 200 --val-every 100 --val-max 100 --workers 8 > /scratch/runs/bev_dino/smoke.log 2>&1 &
```

```bash
tail -f /scratch/runs/bev_dino/smoke.log
```

It passes if it finishes without a traceback and prints a validation score.

**If the weights download fails because there's no internet,** run this on your laptop:

```bash
TORCH_HOME=./torch_cache python -c "import torch; torch.hub.load('facebookresearch/dinov2','dinov2_vits14_reg')"
```

Then upload the resulting `torch_cache` folder to `/scratch/torch_cache`.

---

## 5. Full DINO run

```bash
nohup $PY bev.py train --arch dino --data-root $DATA --out /scratch/runs/bev_dino --split-dir $SPLIT --val-every 1000 --workers 8 >> /scratch/runs/bev_dino/train.log 2>&1 &
```

- The default is 20,000 steps.
- `bev_last.pt` is saved regularly, and `bev_best.pt` is kept for the best validation score.
- `competition_score_per_10000` is lower-is-better. For reference, the baseline scored 9822 and polar 9989; the leaders are about 4,900–5,000.

---

## 6. U-Net comparison run (`--arch cnn`)

Same settings, but with the U-Net map encoder. The cache is identical, so link it instead of rebuilding:

```bash
mkdir -p /scratch/runs/bev_cnn && ln -s /scratch/runs/bev_dino/cache /scratch/runs/bev_cnn/cache
```

```bash
nohup $PY bev.py train --arch cnn --data-root $DATA --out /scratch/runs/bev_cnn --split-dir $SPLIT --val-every 1000 --workers 8 >> /scratch/runs/bev_cnn/train.log 2>&1 &
```

With one GPU, run this after the DINO run finishes. If your project allows two GPUs, run it at the same time in a second workspace.

---

## 7. Compare, validate, submit

```bash
$PY compare_runs.py /scratch/runs/bev_dino /scratch/runs/bev_cnn
```

Full validation on the best checkpoint. Validation also searches the test map as a distractor, so check the "top-1 on distractor" rate.

```bash
$PY bev.py validate --data-root $DATA --out /scratch/runs/bev_dino --split-dir $SPLIT --checkpoint /scratch/runs/bev_dino/bev_best.pt --workers 8
```

Test predictions (writes `test_submission.json` in the run folder and checks its format):

```bash
$PY bev.py infer --data-root $DATA --out /scratch/runs/bev_dino --checkpoint /scratch/runs/bev_dino/bev_best.pt --workers 8
```

---

## 8. Test-map adaptation experiments (fix 1, no retraining)

The model was trained with feature statistics from the training map only. Two inference-time options re-estimate them on each searched map, with no labels needed:

| Option | Values | What it does |
|---|---|---|
| `--map-stats` | `train` (default), `recentre`, `rescale`, `whiten` | Re-centres, re-scales or fully re-whitens the DINO map features on the searched map's own statistics, keeping the training PCA basis |
| `--adapt-bn` | `none` (default), `map`, `pano`, `both` | AdaBN: re-measures BatchNorm statistics on the searched map and/or the panoramas being searched |

Non-default runs write files with a suffix, e.g. `test_submission_whiten_bn-both.json` and `test_diagnostics_whiten_bn-both.json`, so nothing is overwritten. The log line `map features under the training-map PCA: … std min/median/max …` shows how far the map's features are from the training map (1.0 = same).

Upload the new `bev.py` first. Then run these combinations one after another in the background (about 15–20 minutes each):

```bash
nohup bash -c 'for c in "whiten none" "whiten both" "train both" "recentre none"; do set -- $c; $PY bev.py validate --data-root $DATA --out /scratch/runs/bev_dino --split-dir $SPLIT --checkpoint /scratch/runs/bev_dino/bev_best.pt --map-stats $1 --adapt-bn $2 --workers 8 && $PY bev.py infer --data-root $DATA --out /scratch/runs/bev_dino --checkpoint /scratch/runs/bev_dino/bev_best.pt --map-stats $1 --adapt-bn $2 --mirror-check 500 --workers 8; done' > /scratch/runs/bev_dino/adapt.log 2>&1 &
```

Compare all runs, including the original (`test_diagnostics.json`):

```bash
$PY -c "import json,glob; [print(f.split('/')[-1], {k: json.load(open(f)).get(k) for k in ['margin_quantiles','y_decile_max_relative_deviation','positions_shared_by_3plus_panoramas','largest_hub_size','mirror_agreement_within_5m']}) for f in sorted(glob.glob('/scratch/runs/bev_dino/test_diagnostics*.json'))]"
```

A combination is worth a submission when, compared with the original:
- test median margin is higher, and closer to the validation median (0.0137);
- `y_decile_max_relative_deviation` is clearly lower (it was 2.98), meaning predictions are spread more evenly;
- there are fewer hubs (`positions_shared_by_3plus_panoramas` was 492, largest 21);
- `mirror_agreement_within_5m` is higher;
- and the matching `bev_validation_<suffix>.json` score is not much worse than 4774 (the change must not break the training map).

---

## 9. Train-vs-test data analysis (CPU scripts + one GPU script)

Studies how the test region differs from the training region without test labels. Upload `analyze_shift.py` with `bev.py` (it imports it).

**Pixel-level comparisons (CPU, can run alongside a GPU job):**

```bash
mkdir -p /scratch/runs/data_report && nohup $PY analyze_maps.py --data-root $DATA --out /scratch/runs/data_report > /scratch/runs/data_report/maps.log 2>&1 &
```

```bash
nohup $PY analyze_panoramas.py --data-root $DATA --out /scratch/runs/data_report > /scratch/runs/data_report/panos.log 2>&1 &
```

**Sun-direction comparison (a few seconds):**

```bash
$PY -c "
import json, numpy as np
for p in ['train', 'test']:
    s = np.array(json.load(open(f'/scratch/runs/bev_dino/cache/{p}_band_sun.json'))['sun']); f = s[s[:, 2] > 0]
    print(p, 'found %.0f%%' % (100 * len(f) / len(s)), 'azimuth counts by 45 deg:', np.histogram(f[:, 0], np.arange(0, 361, 45))[0].tolist(), 'elevation p10/50/90: %.1f/%.1f/%.1f' % tuple(np.percentile(f[:, 1], [10, 50, 90])))
"
```

**Shift in the model's own feature space (GPU, about 10–15 minutes):**

```bash
nohup $PY analyze_shift.py --data-root $DATA --run /scratch/runs/bev_dino --checkpoint /scratch/runs/bev_dino/bev_best.pt --out /scratch/runs/shift_report > /scratch/runs/shift_report.log 2>&1 &
```

```bash
tail -30 /scratch/runs/shift_report.log
```

For each feature group (panorama brightness and lighting, sun direction, DINO features, encoder output, BEV template; map tiles raw, DINO, map head), the summary prints:
- **adversarial AUC:** how well a classifier can tell test from train (0.5 = indistinguishable, 1.0 = completely different);
- **out of training range:** share of test samples farther from any training sample than almost all training samples are from each other;
- **largest shift:** the single feature that moved most.

It also reports whether low-margin test panoramas are the out-of-range ones, and what the "hub" map tiles (those attracting many predictions) look like compared with the rest of the test map. Full details go to `/scratch/runs/shift_report/shift_report.json`.

Paste the summary blocks from all three logs back into the conversation.

---

## 10. Degraded-map training with a test-like proxy validation

The shift analysis showed the test map is smoother and darker than the training map, and the DINO features of every test map tile fell outside the training range. Two options target that:

| Option | Command | What it does |
|---|---|---|
| `--val-map testlike` | `validate`, and `train` for its periodic checks | Validates on the training map degraded to match the test map's texture statistics (blur chosen so gradient energy matches, then values quantile-mapped). An honest proxy that needs no test labels |
| `--map-variants b1,b2,b3,b1.5g0.7,b1.5g1.4` | `train` | Adds blurred / re-toned copies of the training map (`bN` = blur sigma N px, `gN` = tone gamma), each with its own DINO features |
| `--train-map-stats whiten` | `train` | Gives every map and copy its own feature statistics; stored in the checkpoint, so `validate`/`infer` use the same by default |

`run_degraded_training.sh` runs it all: the old model on the proxy (about 10 minutes), the new training run (about 10–11 hours), then validation and test inference for the new model.

```bash
cd /scratch/lunarxview && bash run_degraded_training.sh
```

```bash
bash run_degraded_training.sh status
```

```bash
bash run_degraded_training.sh results
```

The first numbers to look at are the old model's proxy scores (`bev_validation_testlike.json` in `bev_dino`). If the proxy really behaves like the test map, they should be far worse than the plain 4,774, closer to the leaderboard.

---

## Managing jobs

| Task | Command |
|---|---|
| See running jobs | `pgrep -af bev.py` |
| Follow a log | `tail -f /scratch/runs/bev_dino/train.log` |
| Stop a job | `pkill -f "bev.py train"` |

`nohup` jobs survive disconnecting from the workspace, but not the workspace being suspended or deleted. Leave it running until training finishes.

## When finished

The PVC isn't backed up. Copy `/scratch/runs/bev_*` to RDS (see APOLLO.md step 7), then release the GPU:

```bash
runai workspace suspend lunar-xview
```
