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

## Step 3: Add a heatmap to see where your AI is looking

Grad-CAM colours the parts of the scan that pushed the model toward its answer. If it's working, the heat should sit on the tumor, not on the edge of the image.

This project's CNN is Keras, so Grad-CAM is written by hand with `tf.GradientTape` (no extra
dependency). It uses the last `ReLU` layer, whose output is a 16x16 map before the final pooling.

```python
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

from brain_tumor_ai.preparation.data import CLASSES
from brain_tumor_ai.preparation.images import load_image

model = keras.models.load_model("models/tumor_baseline_seed42.keras")  # image-only classifier
last_relu = [layer for layer in model.layers if isinstance(layer, keras.layers.ReLU)][-1]
grad_model = keras.Model(model.input, [last_relu.output, model.output])

path = Path("...")  # a validation file, try other files to see other scans
x = load_image(path)[None]  # same image contract as training: grayscale, 128x128, /255

with tf.GradientTape() as tape:
    maps, probs = grad_model(x, training=False)
    pred = int(tf.argmax(probs[0]))
    score = probs[:, pred]
grads = tape.gradient(score, maps)
weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
cam = tf.nn.relu(tf.reduce_sum(weights * maps, axis=-1))[0].numpy()
heat = cv2.resize(cam / (cam.max() + 1e-8), (128, 128))

plt.imshow(x[0, ..., 0], cmap="gray")
plt.imshow(heat, cmap="jet", alpha=0.4)
plt.title(f"predicted: {CLASSES[pred]} ({float(probs[0, pred]):.0%})")
plt.axis("off")
plt.show()
```

The heatmap shows what pushed the model toward its predicted class, which is not always the real
class. Use validation files here: `Testing` stays locked until the final score. The method is from
the paper Grad-CAM: Visual Explanations from Deep Networks.

## Step 4: Score it on the validation scans

Run this in `notebooks/02-end-to-end-pipeline.ipynb` after the cell that builds `x_va` and `y_va`
(the validation images and labels, never used to fit the weights).

```python
from tensorflow import keras

from brain_tumor_ai.evaluation.metrics import score
from brain_tumor_ai.preparation.data import CLASSES

model = keras.models.load_model("models/tumor_baseline_seed42.keras")  # image-only classifier

pred = model.predict(x_va, verbose=0).argmax(1)
result = score(y_va, pred, labels=list(range(len(CLASSES))))
print(
    f"validation: accuracy {result['accuracy']:.1%}, macro-F1 {result['macro_f1']:.3f} (n={result['n']})"
)
```

Macro-F1 is the metric used in the Results table. The table reports the mean of 3 seeds, so one
seed will differ from it. This is a validation score, not the final one: the checkpoint and the
image-only model were chosen on these scans. The 1,600 `Testing` scans stay locked and are scored
once, through `require_unscored`.

## Next ideas

- Unfreeze the whole model and train a few more epochs with a smaller learning rate (`lr=1e-4`). It usually gets more accurate.
- Run the heatmap on the scans it gets wrong. That's where you learn the most about what it's really looking at.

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
