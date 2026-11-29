# Running `polar.py` on the Apollo GPU cluster (remote)

Apollo is the Sydney Informatics Hub's GPU cluster: 3 × NVIDIA DGX H200 nodes with 24 H200 GPUs in total. It has **no SSH login and no SLURM**. Jobs run as **Run:ai workspaces** (Docker containers), which you drive from your laptop with the `runai` CLI. Files live on a **PVC** (a 1 TB project volume mounted at `/scratch`).

Source: [SIH GPU cluster onboarding guide](https://sydney-informatics-hub.github.io/gpu-cluster-onboarding-guide/).

> **The PVC is not backed up.** Keep the code and results on RDS or GitHub too, and copy `runs/` back when training finishes.

Placeholders used below:

| Placeholder | Meaning |
|---|---|
| `<unikey>` | Your UniKey |
| `<project>` | Your Run:ai project (mirrors your DashR shortcode, e.g. `rds-core-sih4hpc-rw`) |
| `<pvc-name>` | Your project's PVC claim name (shown in the Run:ai web UI under Data & storage) |
| `<PRJ>` | Your RDS project short ID |

---

## 0. One-off setup

1. **Access:** you must be a member of a DashR project with cluster access ([dashr.sydney.edu.au/projects](https://dashr.sydney.edu.au/projects)). A Chief Investigator manages membership, and provisioning can take a while.
2. **VPN:** off campus, connect to the University VPN first. Otherwise `gpu.sydney.edu.au` won't load.
3. **Install the Run:ai CLI:**
   1. Log in at <https://gpu.sydney.edu.au/> with your UniKey (Okta SSO).
   2. Open the **?** menu and choose **Researcher Command Line Interface**.
   3. Copy the install command and run it in a terminal on your laptop.
4. **Log in and select your project:**

```bash
runai login
```

```bash
runai project set <project>
```

---

## 1. Start a persistent workspace

A background workspace with 1 GPU keeps running after you disconnect, so training survives closing your laptop. Use more CPU cores than the guide's example (it uses 1), because the data loader decodes panoramas on the CPU.

```bash
runai workspace submit lunar-xview \
  --image sydneyinformaticshub/dgx-interactive-terminal \
  --gpu-devices-request 1 \
  --cpu-core-request 8.0 \
  --user-group-source fromIdpToken \
  --create-home-dir \
  --existing-pvc claimname=<pvc-name>,path=/scratch \
  --command -- bash -c 'trap : TERM INT; sleep infinity & wait'
```

Don't use `--run-as-user`: the cluster policy rejects it (`security.uidGidSource` must be `fromIdpToken`). If the flags above are still refused, drop both user flags.

Open a shell inside it whenever you need one. Every command in steps 2–6 runs inside this shell.

```bash
runai workspace bash lunar-xview
```

> If the workspace fails to start, the image or resource request may not match a configured environment. SIH warns that "your workload will very likely fail to start if a wrong environment is loaded". Check the available presets in the web UI, or ask SIH support. `runai workspace submit --help` lists every flag, including the memory request.

---

## 2. Get the code onto the PVC

This repository has no git remote yet. Use one of these two options.

**Option A, GitHub (simplest):**
1. Push the `polar-model` branch to a GitHub repo.
2. Inside the workspace, clone it. A private repo needs a personal access token.

```bash
cd /scratch && git clone -b polar-model https://github.com/<you>/lunar-x-view-starter-kit.git
```

**Option B, via RDS:**
1. On your laptop, from the repository's parent folder, create the archive. It excludes the virtual environments and the data, which are big and not needed.

```bash
tar czf lunar-xview-code.tgz --exclude=.venv --exclude=.ven --exclude=example_train_images --exclude=runs lunar-x-view-starter-kit
```

2. Upload `lunar-xview-code.tgz` to `/rds/PRJ-<PRJ>/` (Finder/SMB or `sftp`).
3. Inside the workspace, fetch it and unpack it:

```bash
cd /scratch && sftp <unikey>@research-data-ext.sydney.edu.au:/rds/PRJ-<PRJ>/lunar-xview-code.tgz . && tar xzf lunar-xview-code.tgz
```

---

## 3. Get the dataset (about 57 GB of zips)

**Option A: download directly from Zenodo inside the workspace.** This only works if the cluster allows outbound internet; the guide doesn't say. Try it first.

```bash
mkdir -p /scratch/lunar_data && cd /scratch/lunar_data
```

```bash
wget -c -O train.zip "https://zenodo.org/records/23657140/files/train.zip?download=1"
```

```bash
wget -c -O test.zip "https://zenodo.org/records/23657140/files/test.zip?download=1"
```

```bash
unzip -q train.zip && unzip -q test.zip && ls
```

`-c` resumes an interrupted download. After unzipping, the folder that contains `train/` and `test/` is your **DATA_PATH**. Check the layout matches:
- `train/labels.csv`
- `train/panoramas/`
- `train/map/map.png` and `train/map/train_map_metadata.json`
- the same structure under `test/`

If the zips unpack into an extra subfolder, point DATA_PATH at that subfolder. Once you've checked the layout, delete the zips to free about 57 GB.

**Option B: download to RDS first, then copy it in from a data-transfer workspace.** In the web UI:
1. Go to **Workloads → + NEW WORKLOAD → Workspace**.
2. Choose the `data-transfer-workspace` template, attach your PVC, then **CREATE → CONNECT → Terminal**.
3. Run:

```bash
sftp -r <unikey>@research-data-ext.sydney.edu.au:/rds/PRJ-<PRJ>/lunar_data /scratch/
```

Space needed on the PVC (1 TB):

| What | Size |
|---|---|
| Zips (deleted after unzipping) | about 57 GB |
| Extracted dataset | about 57 GB |
| Panorama cache from `prepare` | about 9 GB |
| Checkpoints | a few hundred MB |

---

## 4. Python environment (once, on the PVC)

Put the virtual environment on `/scratch` so it survives restarting the workspace. The standard PyPI PyTorch wheels support H200 (CUDA 12).

```bash
cd /scratch/lunar-x-view-starter-kit && python3 -m venv /scratch/venv-lunar && /scratch/venv-lunar/bin/pip install torch torchvision -r requirements.txt
```

```bash
/scratch/venv-lunar/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
```

This should print `True` and an H200 device name. If `pip` can't reach the internet, ask SIH for a PyTorch image, or build one (see their *Build a Docker image* page) and pass it to `--image` in step 1.

---

## 5. Benchmark, prepare and train

Run the long steps inside `tmux` so they keep going after you detach. If `tmux` isn't in the image, use `nohup … &` instead.

```bash
cd /scratch/lunar-x-view-starter-kit && tmux new -s train
```

Inside tmux:

```bash
export PY=/scratch/venv-lunar/bin/python DATA=/scratch/lunar_data
```

1. **Benchmark (about 1 minute, needs no data):** real speed on the H200. On the M1 Max the measured time was 3.4 s/step, about 7.8 h for 30 epochs; the H200 should be far faster.

```bash
$PY polar.py benchmark --steps 10 --set workers=8
```

2. **Prepare (once):** creates the spatial split, excludes the five artefact panoramas, and builds the panorama cache in `runs/polar/cache/`.

```bash
$PY polar.py prepare --data-root $DATA --output-dir /scratch/runs/polar --set workers=8
```

3. **Train:**

```bash
$PY polar.py train --data-root $DATA --output-dir /scratch/runs/polar --set workers=8 2>&1 | tee -a /scratch/runs/polar/train.log
```

Detach with `Ctrl-b d`. Later, reconnect with `runai workspace bash lunar-xview`, then `tmux attach -t train`.

- **Progress:** check `/scratch/runs/polar/history.jsonl`. The validation score `competition_score_per_10000` is lower-is-better.
- **Resume after an interruption:** add `--resume /scratch/runs/polar/last.pt` to the train command.
- **Bigger batches:** the H200 has 141 GB of memory, so you can try `--set batch_size=64 workers=8`. Re-run the benchmark first to compare per-epoch time.

---

## 6. Validate and make the submission

```bash
$PY polar.py validate --data-root $DATA --output-dir /scratch/runs/polar --set workers=8
```

```bash
$PY polar.py infer --data-root $DATA --output-dir /scratch/runs/polar --set workers=8
```

`infer` writes `/scratch/runs/polar/test_submission.json` and checks its format. Upload that file to the Kelvins competition platform.

---

## 7. Copy results back and release the GPU

1. Save the checkpoints, metrics and submission to RDS. Run this from a data-transfer workspace or from the training workspace:

```bash
cd /scratch/runs && sftp <unikey>@research-data-ext.sydney.edu.au:/rds/PRJ-<PRJ>/ <<< "put -r polar"
```

2. When you're finished, stop or delete the workspace so it doesn't hold a GPU. The guide asks users to terminate background workspaces. Data on the PVC is kept; anything outside `/scratch` is lost.

```bash
runai workspace suspend lunar-xview
```

```bash
runai workspace delete lunar-xview
```

---

## Not covered by the SIH guide (ask SIH support)

- Whether workspaces have outbound internet (needed for the Zenodo and pip downloads).
- Maximum runtime per workspace, and per-user GPU limits.
- Exact CPU and memory limits of each preset, and whether a memory request flag is needed.
- Whether `runai training submit` (a non-interactive batch job) is enabled for your project. That would be a cleaner alternative to the sleep-forever workspace plus tmux used here.

Support form: [SIH platform support](https://sydney.au1.qualtrics.com/jfe/form/SV_5mXyhFZsPIwZDBs?SupportType=Platforms&Q_PopulateResponse=%7B%22QID10%22:%224%22%7D)
