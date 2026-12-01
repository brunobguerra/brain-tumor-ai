# brain-tumor-ai

Given one brain MRI image, a two-step research pipeline first identifies the plane (axial, coronal,
sagittal) and then the class (glioma, meningioma, pituitary, no tumor). Both steps are small CNNs
trained from scratch on CPU. **This is not a diagnostic tool.**

## Results

Validation only, run of 2026-11-30. The official `Testing` folder has **not** been scored.

| step | what | macro-F1 |
|---|---|---|
| 1 | plane, 772 validation files with a plane label | 0.994 |
| 2 | tumor class, image only, 3 seeds (selected) | 0.864 ± 0.042 |
| 2 | tumor class, image + plane, 3 seeds | 0.874 ± 0.018 |
| control | width, height, brightness, file size only | 0.618 |

- Adding the plane did not improve the classifier beyond seed variation, so the image-only model stays.
- The plane score does not carry over to `notumor`: plane labels barely cover that class, and a visual
  check found confident wrong predictions among images predicted coronal.
- The metadata control shows that part of the class signal may come from how the files were produced.

Full detail: `notebooks/02-end-to-end-pipeline.ipynb` (section 11) and `reports/validation_metrics.json`.

## Pipeline

```mermaid
flowchart TD
    A[Nickparvar Training] --> B[Split by file hash: train 4480 / validation 1120]
    C[BRISC 2025 plane labels] --> D[Drop copies of validation and Testing: pool 4025]
    B --> D
    D --> E[Step 1: plane model]
    B --> F[Image contract: grayscale, 128x128, /255]
    F --> E
    E --> G[Step 2: tumor classifier, with or without plane]
    F --> G
    G --> H[Selection and report on validation]
    H -.locked.-> I[Testing 1600, scored once]
```

## Setup

```bash
uv sync
```

## Data

Data is not committed. Do not modify the files under `data/raw/`.

| dataset | Kaggle id | place under | retrieved |
|---|---|---|---|
| Brain Tumor MRI Dataset (Nickparvar), `Training/` and `Testing/` | `masoudnickparvar/brain-tumor-mri-dataset` | `data/raw/brain-tumor-mri-dataset/` | 2026-11-21 |
| BRISC 2025, version 6 (plane code in file names) | `briscdataset/brisc2025` | `data/raw/brisc2025/` | 2026-11-30 |

BRISC is derived from Nickparvar and contains copies of its `Testing` files. Use it only through the
exclusion step of the notebook.

## Run

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02-end-to-end-pipeline.ipynb --ExecutePreprocessor.timeout=-1
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The full run trains 7 models on CPU and took about 1.5 hours on the development machine. Settings
are in `configs/baseline.yaml`. Models are written to `models/` (not committed).

## Structure

```
brain_tumor_ai/
  preparation/   file listing, split, image contract, duplicate and plane matching
  modeling/      small CNN
  evaluation/    scores and the test-set gate
  pipeline.py    two-step prediction from file paths
configs/         baseline.yaml
docs/crisp-dm/   protocol and phase notes
notebooks/       01 data understanding, 02 end-to-end pipeline
reports/         EDA, validation metrics, figures
tests/           synthetic-image tests (never real MRI)
```
