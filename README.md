# Fundus-image classification with EfficientNet-B3

A PyTorch research pipeline for binary classification of dataset labels `GON+` and `GON-`. The implementation separates patient-grouped data splitting, model construction, training, evaluation, and Grad-CAM visualization into Python modules.

This repository does not include a trained checkpoint, saved notebook outputs, or measured model results. It is not a diagnostic tool and has not established clinical performance.

## Implementation

| Component | Source |
|---|---|
| Quality filtering, patient-grouped splits, augmentation and weighted sampling | [src/dataset.py](src/dataset.py) |
| ImageNet-pretrained EfficientNet-B3 backbone and binary classification head | [src/model.py](src/model.py) |
| AdamW training, cosine scheduling, early stopping and TensorBoard logging | [src/train.py](src/train.py) |
| Thresholded predictions, classification metrics and diagnostic plots | [src/evaluate.py](src/evaluate.py) |
| Gradient-based activation maps | [src/gradcam.py](src/gradcam.py) |
| Metrics, seeding and checkpoint helpers | [src/utils.py](src/utils.py) |

Grad-CAM visualizes gradients of the positive-class logit. It does not establish that highlighted regions are medically meaningful or explain a negative-class decision.

## Data and split checks

The tracked data consists of `data/Images/` and [data/Labels.csv](data/Labels.csv). The CSV includes `Image Name`, `Patient`, `Label`, and `Quality Score`. The existing dataset reference is the [HYGD dataset listing](https://www.kaggle.com/datasets/augieaditama/hillel-yaffe-glaucoma-dataset-hygd); confirm its attribution and reuse terms before redistribution.

The default [configuration](configs/efficientnet_b3.yaml) filters out quality scores below `3`, then uses two `GroupShuffleSplit` operations with seed `42`. Fractions apply to patient groups, not exact image counts. Running the source split function on the tracked labels gives:

| Subset | Images | Patient groups |
|---|---:|---:|
| Train | 514 | 200 |
| Validation | 110 | 43 |
| Test | 117 | 43 |

The three patient-group intersections are empty. This is a data-split check, not a model evaluation or proof that every source of leakage is absent. Keep the data, quality cutoff, split fractions and seed unchanged when evaluating a checkpoint.

## Environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Dependencies have lower bounds but are not locked. The full ML environment and GPU pipeline have not been exercised by the documentation audit. A CUDA GPU is recommended for the configured 50 epochs, batch size `32`, and 300 x 300 inputs; the scripts fall back to CPU when CUDA is unavailable.

## Training caveat

The default training path has a tensor-shape error that requires a source fix before a normal run. Both loops in `src/train.py` squeeze logits to shape `(B,)`; with default label smoothing `0.1`, `LabelSmoothingBCE.forward` in `src/model.py` calls `squeeze(1)` again. That dimension does not exist.

A configuration workaround is to set `training.label_smoothing: 0.0` before training, which selects plain `BCEWithLogitsLoss`. This workaround has not been verified with a full training run. The documented command is:

```bash
python src/train.py --config configs/efficientnet_b3.yaml
```

Optional CLI overrides are `--epochs`, `--batch_size`, `--lr`, and `--resume`. Training writes its best checkpoint to `outputs/checkpoints/best_model.pth`, histories and test metrics under `outputs/logs/`, and TensorBoard events. Repeated runs reuse output paths; preserve earlier artifacts yourself.

## Evaluation and visualization

These commands require a compatible checkpoint that is not supplied:

```bash
mkdir -p outputs/logs outputs/figures
python src/evaluate.py \
    --config configs/efficientnet_b3.yaml \
    --checkpoint outputs/checkpoints/best_model.pth \
    --split test --threshold 0.5

python src/gradcam.py \
    --config configs/efficientnet_b3.yaml \
    --checkpoint outputs/checkpoints/best_model.pth \
    --image_path data/Images/188_1.jpg

tensorboard --logdir outputs/logs/
```

Evaluation writes `test_predictions.csv` or `val_predictions.csv` to `cfg.paths.log_dir`, with columns `Image Name`, `True Label`, `Pred Label`, and `GON+ Probability`. It creates the figures directory but not the log directory, hence the explicit setup above.

The decision threshold controls predicted labels and classification metrics. AUC uses probabilities. `prob_distribution.png` always marks `0.5`, even if another threshold is supplied. Evaluation overwrites `roc_curve.png`, `confusion_matrix.png`, and `prob_distribution.png` when switching splits or thresholds.

## Notebooks

[01_eda.ipynb](notebooks/01_eda.ipynb) explores labels, quality scores and patient groups. [02_inference.ipynb](notebooks/02_inference.ipynb) loads a checkpoint and displays predictions and activation maps.

Notebook paths assume a working directory of `notebooks/`, while the YAML data paths assume the repository root. Before executing inference, resolve these paths consistently, for example by changing `cfg.paths.labels_csv` and `cfg.paths.images_dir` to `../data/Labels.csv` and `../data/Images/` when working from `notebooks/`. Create `outputs/figures/` before EDA saves plots. Neither notebook contains saved execution results.

## Limits and reuse

- Class weighting and quality-aware weighted sampling are enabled together by `training.use_weighted_loss`. Their combined effect needs validation rather than an assumption that it improves performance.
- Several configuration fields, including augmentation settings and `warmup_epochs`, are not consumed by the current implementation. Read the source before treating the YAML as a complete experiment specification.
- Fixed seeds do not guarantee identical results across hardware and dependency versions. No external validation, uncertainty calibration, or deployment evaluation is supplied.
- Load only trusted checkpoints. The loader in `src/utils.py` uses `torch.load`; its deserialization behavior depends on the installed PyTorch version.
- [LICENSE.txt](LICENSE.txt) contains ODC Attribution License text, which addresses database rights. It does not by itself resolve separate image rights or provide an unambiguous software license. Confirm permissions before reuse.

Dataset citations should come from a verified primary dataset record. No placeholder DOI or unverified bibliography is provided here.
