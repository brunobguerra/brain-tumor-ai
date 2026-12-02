# 05 — Evaluation

Status: validation evaluated on 2026-11-30. `Testing` has not been scored.

## Rule

The official `Testing` folder is scored once. Model selection uses validation. A metric that was used to pick the model is not recomputed on the test set in a loop.

Report macro-F1 (primary), accuracy, and the confusion matrix, with the dataset version or the date the files were placed in `data/raw/`.

The code will live in `brain_tumor_ai/evaluation/` and an `entrypoints` script that loads the saved model, the fitted preparation parameters, and the test loader. After that path exists, run the leakage reviewer on it.

## Validation results (2026-11-30)

Data: Nickparvar retrieved 2026-11-21, BRISC version 6 retrieved 2026-11-30. These are validation
numbers, used for selection, and somewhat optimistic. They are not test results.

| what | n | macro-F1 | accuracy |
|---|---|---|---|
| plane | 772 | 0.994 | 0.994 |
| image only, mean of 3 seeds (std 0.042) | 1120 | 0.864 | 0.865 |
| image + plane, mean of 3 seeds (std 0.018) | 1120 | 0.874 | 0.874 |
| image only, seed 42 | 1120 | 0.902 | 0.904 |
| image only, seed 42, no near copies of train | 993 | 0.892 | 0.895 |
| metadata only (control) | 1120 | 0.618 | 0.621 |

Confusion matrix (seed 42): `reports/figures/02-confusion-validation.png`. Meningioma recall is the
lowest (0.775).

## Before scoring `Testing`

1. A person checks the planes of `notumor` images (confident errors were seen by eye).
2. Decide on near-duplicate grouping and on the metadata shortcut.
3. Run the leakage reviewer.
4. Freeze model, seed and preparation, then set `RUN_FINAL_TEST = True` once.

The test gate lives in `brain_tumor_ai/evaluation/`; the `entrypoints` script is not written yet.
