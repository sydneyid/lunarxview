# Lunar X-view — ResNet-18 Baseline

A two-branch ResNet-18 retrieval baseline that matches ground panoramas to overhead map crops and predicts `(x, y)` coordinates in metres.

## 1. Installation

Follow the setup instructions in `README.md`, then install `requirements.txt` using the same virtual environment.

GPU training is recommended. CPU execution is also supported.

For the commands below, use the Python interpreter from your virtual environment:

- Windows: `.\.venv\Scripts\python.exe`
- macOS / Linux: `.venv/bin/python`

Replace `python` in the examples with the appropriate interpreter.

## 2. Dataset

Download and extract the public dataset separately:

```text
public_release/
├── train/
│   ├── labels.csv
│   ├── panoramas/
│   └── map/
│       ├── map.png
│       └── train_map_metadata.json
└── test/
    ├── panoramas/
    └── map/
        ├── map.png
        └── test_map_metadata.json
```

Training labels use the header `panorama_id,x,y`. Map metadata defines coordinate bounds in metres.

Replace `DATA_PATH` in the commands below with the path to the extracted `public_release` directory.

## 3. Training

```bash
python baseline.py inspect --config configs/baseline.json --data-root "DATA_PATH"
python baseline.py train --config configs/baseline.json --data-root "DATA_PATH"
```

The baseline uses a spatial training/validation split. Checkpoints are saved under `runs/baseline/`.

To resume training:

```bash
python baseline.py train --config configs/baseline.json --data-root "DATA_PATH" --resume runs/baseline/last.pt
```

## 4. Validation

```bash
python baseline.py validate --config configs/baseline.json --data-root "DATA_PATH" --checkpoint runs/baseline/best.pt
```

Validation reports localisation errors and retrieval metrics on a held-out validation subset.

## 5. Prediction and Submission

Generate test predictions:

```bash
python baseline.py infer --config configs/baseline.json --data-root "DATA_PATH" --checkpoint runs/baseline/best.pt
```

Validate the submission:

```bash
python validate_submission.py runs/baseline/test_submission.json --panoramas "DATA_PATH/test/panoramas"
```

Upload `runs/baseline/test_submission.json` to the competition platform.

Submission format:

```json
{
  "00001.png": {"x": 100.0, "y": -200.0},
  "00002.png": {"x": 300.0, "y": 400.0}
}
```

The coordinates are illustrative. Predictions must use exact test panorama filenames and coordinates in metres.

## 6. Baseline Overview

Each panorama is divided into eight vertical sectors and encoded using ResNet-18. A separate ResNet-18 encodes overhead map crops. Both encoders are trained using contrastive learning.

During inference, the model searches a regular grid of candidate map locations and returns the highest-similarity location.

Default settings:

- Map crop footprint: 1024 m
- Candidate spacing: 128 m
- Embedding dimension: 256