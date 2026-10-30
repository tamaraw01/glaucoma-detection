# 🔬 Glaucoma Detection from Deep Fundus Images

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch)
![License](https://img.shields.io/badge/License-ODC_By-green?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-HYGD-orange?style=flat-square)

**Binary classification of Glaucomatous Optic Neuropathy (GON) from Deep Fundus Images using EfficientNet-B3**

[Overview](#-overview) • [Dataset](#-dataset) • [Installation](#-installation) • [Usage](#-usage) • [Results](#-results) • [Citation](#-citation)

</div>

---

## 📋 Overview

This project implements a deep learning pipeline for automated detection of **Glaucomatous Optic Neuropathy (GON)** from Deep Fundus Images (DFIs). Using transfer learning with **EfficientNet-B3**, the model classifies each fundus image as either:

- `GON+` — Glaucomatous (positive)
- `GON-` — Non-glaucomatous (negative)

### Key Features

- ✅ Transfer learning with **EfficientNet-B3** (ImageNet pretrained)
- ✅ **Weighted loss** to handle class imbalance (548 GON+ vs 199 GON-)
- ✅ **Quality-score-aware** filtering & sample weighting
- ✅ Comprehensive evaluation: AUC-ROC, F1, Sensitivity, Specificity
- ✅ Grad-CAM visualizations for model explainability
- ✅ Full experiment logging with **TensorBoard**
- ✅ Reproducible training with fixed random seeds

---

## 📁 Dataset

**Hillel Yaffe Glaucoma Dataset (HYGD)** — 747 annotated Deep Fundus Images.

```
data/
├── Images/          ← 747 DFIs in JPG format (1:1 aspect ratio)
│   ├── 1_0.jpg
│   ├── 1_1.jpg
│   └── ...
└── Labels.csv       ← Metadata & annotations
```

| Column | Description |
|--------|-------------|
| `Image Name` | Filename (e.g. `188_1.jpg`) |
| `Patient` | Unique patient ID |
| `Label` | `GON+` or `GON-` |
| `Quality Score` | Image quality score (1–10) |

| Split | GON+ | GON- | Total |
|-------|------|------|-------|
| Train (70%) | 384 | 139 | 523 |
| Val (15%) | 82 | 30 | 112 |
| Test (15%) | 82 | 30 | 112 |

> ⚠️ Patient-level splitting is used to prevent data leakage.

### Download Dataset

1. Go to [Kaggle Dataset](https://www.kaggle.com/datasets/augieaditama/hillel-yaffe-glaucoma-dataset-hygd)
2. Download and extract to `data/`
3. Ensure structure matches above

---

## ⚙️ Installation

### Prerequisites
- Python 3.9+
- CUDA 11.8+ (optional, for GPU training)

### Setup

```bash
# Clone repository
git clone https://github.com/tamaraw01/Glaucoma-Detection-from-Deep-Fundus-Images.git
cd Glaucoma-Detection-from-Deep-Fundus-Images

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Exploratory Data Analysis

```bash
jupyter notebook notebooks/01_eda.ipynb
```

### 2. Train the Model

```bash
# Using default config
python src/train.py --config configs/efficientnet_b3.yaml

# Override specific parameters
python src/train.py --config configs/efficientnet_b3.yaml \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-4
```

### 3. Evaluate

```bash
python src/evaluate.py \
    --config configs/efficientnet_b3.yaml \
    --checkpoint outputs/checkpoints/best_model.pth
```

Evaluation options and outputs are defined in [`src/evaluate.py`](src/evaluate.py):

- `--split test` is the default; use `--split val` for the validation set.
- `--threshold` defaults to `0.5`. A probability at or above the threshold maps to `GON+`; lower values map to `GON-`.
- The prediction CSV is written to `cfg.paths.log_dir` as `test_predictions.csv` or `val_predictions.csv`. Its columns are `Image Name`, `True Label`, `Pred Label`, and `GON+ Probability` (rounded to four decimal places). Ensure this directory exists before evaluation; the evaluation script creates the figures directory but not the log directory.
- Figures are saved to `cfg.paths.figures_dir` as `roc_curve.png`, `confusion_matrix.png`, and `prob_distribution.png`. Repeated evaluations overwrite these files, even when switching splits. The probability-distribution plot always marks `0.5`, including when `--threshold` differs; the predicted labels, confusion matrix, and classification metrics use the supplied threshold. AUC uses the probabilities directly.

Evaluation rebuilds the data split using the supplied configuration. Keep the data, quality filter, split fractions, and seed consistent with training to evaluate the same held-out subset. The split logic is in [`src/dataset.py`](src/dataset.py).

### 4. Grad-CAM Visualization

```bash
python src/gradcam.py \
    --checkpoint outputs/checkpoints/best_model.pth \
    --image_path data/Images/188_1.jpg
```

### 5. Monitor Training

```bash
tensorboard --logdir outputs/logs/
```

---

## 📊 Results

> Results will be updated after training on full dataset.

| Metric | Value |
|--------|-------|
| AUC-ROC | — |
| Accuracy | — |
| Sensitivity (Recall) | — |
| Specificity | — |
| F1-Score | — |
| Precision | — |

### Training Curves

*(Generated after training — see `outputs/figures/`)*

---

## 🗂️ Project Structure

```
glaucoma-detection/
├── data/
│   ├── Images/                  ← Raw fundus images
│   └── Labels.csv               ← Annotations & metadata
│
├── src/
│   ├── dataset.py               ← PyTorch Dataset & DataLoader
│   ├── model.py                 ← EfficientNet-B3 model definition
│   ├── train.py                 ← Training loop
│   ├── evaluate.py              ← Evaluation & metrics
│   ├── gradcam.py               ← Grad-CAM visualization
│   └── utils.py                 ← Helper functions
│
├── configs/
│   └── efficientnet_b3.yaml     ← Hyperparameters & settings
│
├── notebooks/
│   ├── 01_eda.ipynb             ← Exploratory Data Analysis
│   └── 02_inference.ipynb       ← Inference & visualization
│
├── outputs/
│   ├── checkpoints/             ← Saved model weights
│   ├── logs/                    ← TensorBoard logs
│   └── figures/                 ← Plots & Grad-CAM outputs
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📖 Citation

If you use this dataset in your research, please cite:

```bibtex
@misc{hygd2025,
  author    = {Abramovich, O. and Pizem, H. and Fhima, J. and Berkowitz, E. and Gofrit, B. and Meisel, M. and others},
  title     = {Hillel Yaffe Glaucoma Dataset (HYGD) (version 1.0.0)},
  year      = {2025},
  publisher = {PhysioNet},
  doi       = {10.13026/xxxxx}
}

@article{gonet2025,
  author  = {Abramovich, O. and Pizem, H. and Fhima, J. and Berkowitz, E. and Gofrit, B. and Meisel, M. and others},
  title   = {GONet: A Generalizable Deep Learning Model for Glaucoma Detection},
  journal = {arXiv},
  year    = {2025}
}
```

If using quality scores, also cite:

```bibtex
@article{fundusqnet2023,
  author  = {Abramovich, O. and Pizem, H. and Van Eijgen, J. and Oren, I. and Melamed, J. and Stalmans, I. and others},
  title   = {FundusQ-Net: A regression quality assessment deep learning algorithm for fundus images quality grading},
  journal = {Computer Methods and Programs in Biomedicine},
  volume  = {239},
  pages   = {107522},
  year    = {2023}
}
```

---

## 📄 License

This project is licensed under the [ODC Attribution License (ODC-By)](https://opendatacommons.org/licenses/by/1-0/).

---

## 📬 Contact

For dataset inquiries: [orabramovich@campus.technion.ac.il](mailto:orabramovich@campus.technion.ac.il)

---

<div align="center">
Made with ❤️ for medical AI research
</div>
