# 04 — Modeling

Status: first baseline trained on 2026-11-30. See the implementation notes at the end.

## Model

A small convolutional network in TensorFlow/Keras, trained from scratch on CPU. `tensorflow` is added with `uv add` at the start of this phase, not before.

The first training run lives in `notebooks/02-baseline-cnn.ipynb`. The notebook imports the persisted split and the OpenCV pipeline. It does not rebuild the split or refit preprocessing.

- Train on the training indices.
- Choose checkpoints and any training hyperparameters on the validation indices.
- Touch the official test set once, in evaluation, not in this loop.
- Seed 42 for every random operation the library exposes.

After the notebook runs top to bottom, the network moves into `brain_tumor_ai/modeling/` with a failing test first, then an entrypoint that reads `configs/baseline.yaml`.

## Out of this phase

A second architecture, transfer learning, and GPU training wait until this baseline exists and can be rerun.

## Implementation notes (2026-11-30)

Deviations from the plan above: the notebook is `notebooks/02-end-to-end-pipeline.ipynb` (not
`02-baseline-cnn.ipynb`), the code went straight into the package, and no entrypoint exists yet.

- Network: four convolution blocks (16, 32, 64, 128 filters, batch norm, max pool), global average
  pooling, dense 64, dropout 0.3. Adam 0.001, batch 64, at most 40 epochs, patience 8.
- Filters and epoch limit were reduced for CPU run time before any meaningful result was seen.
- Step 1, plane model: trained on the BRISC pool, checkpoint chosen on labelled validation files.
- Step 2, tumor classifier: image only and image plus plane probabilities, seeds 42, 43, 44.
- Selected: image only.
- Plane probabilities of train images are partly in-sample for the plane model.
