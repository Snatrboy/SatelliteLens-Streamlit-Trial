# SatelliteLens

**Satellite Image Classification Based on Environmental Characteristics Using Deep Learning**

Streamlit trial · Python 3.11–3.13 (compatible wheel required) · TensorFlow 2.22 · 3 CNN architectures · 4 classes · Grad-CAM

## Table of contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Models architecture](#models-architecture)
- [Performance comparison](#performance-comparison)
- [Key features](#key-features)
- [Installation](#installation)
- [Usage](#usage)
- [Results and analysis](#results-and-analysis)
- [Live demo](#live-demo)
- [Project structure](#project-structure)
- [Technologies used](#technologies-used)
- [Contributors](#contributors)

## Overview

SatelliteLens is a web-based satellite image classifier that recognizes four environmental visual categories: **Cloudy**, **Desert**, **Green Area**, and **Water**. It compares three ImageNet-pretrained convolutional neural networks—MobileNetV2, EfficientNetB0, and ResNet50—under a shared training and evaluation protocol.

Remote observations contain a variety of visual patterns arising from vegetation, exposed land, water, and cloud cover. The objective of this project is to investigate how transfer learning and fine-tuning affect image classification performance and to deploy the selected checkpoints for interactive inference. The task is scene classification, not geographic mapping, land-cover segmentation, or estimation of area percentages.

**Academic context:** Machine Learning Final Exam (UAP), Informatics Laboratory, University of Muhammadiyah Malang. Theme: Nature.

### Project highlights

- Three deep learning architectures and six evaluated experiment stages.
- Dataset audit, exact duplicate removal, group-aware stratified splitting.
- Four-class prediction, comparison of model performance, error analysis, and visualizations.
- Single prediction, batch image/ZIP prediction, class filters and CSV exports.
- Interactive Grad-CAM explanation using the selected trained model.
- Responsive custom Streamlit v2 interface, using the original Flask UI and in-process inference handlers; no simulated predictions in production.

## Dataset

**Source:** [Satellite Image Classification — Kaggle](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification)

| Property | Value |
|---|---|
| Original images | 5,631 |
| Exact duplicates removed | 39 |
| Corrupted images | 0 |
| Clean images before splitting | 5,592 |
| Target classes | 4 |
| Original dimensions and mode | Cloudy 256×256 CMYK; Desert 256×256 RGB; Green Area and Water 64×64 RGB |
| Input pipeline | EXIF correction, RGB, 64×64 Lanczos, 160×160 bilinear antialias |
| Augmentation | None; 5,592 clean images already exceed the 5,000-image requirement |

### Class distribution and split

| Category | Original | Clean | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Cloudy | 1,500 | 1,500 | 1,194 | 150 | 156 |
| Desert | 1,131 | 1,092 | 877 | 107 | 108 |
| Green Area | 1,500 | 1,500 | 1,203 | 150 | 147 |
| Water | 1,500 | 1,500 | 1,207 | 148 | 145 |
| **Total** | **5,631** | **5,592** | **4,481** | **555** | **556** |

Clean class distribution:

```text
Cloudy      ███████████████████████████  1500 (26.82%)
Desert      ████████████████████         1092 (19.53%)
Green Area  ███████████████████████████  1500 (26.82%)
Water       ███████████████████████████  1500 (26.82%)
```

The largest/smallest class ratio is approximately 1.37. The dataset is relatively balanced; no augmentation or extra resampling was used.

Audit: 26 potential near-duplicate pairs were flagged, including 10 cross-class pairs. Nine non-singleton groups were identified. Exact duplicates were removed before splitting; candidate near-duplicate groups were kept within the same split using stratified group splitting. A single split was reused for all models (seed 42). Geographic overlap or acquisition-source bias cannot be ruled out because original geolocation and acquisition metadata are incomplete.

The executed training notebook is in [notebooks/SatelliteLens_Deep_Learning_Executed.ipynb](notebooks/SatelliteLens_Deep_Learning_Executed.ipynb). For full training, place the original Kaggle archive at `MyDrive/SatelliteLens/dataset/archive.zip` in Colab.

## Models architecture

All three models use ImageNet-pretrained backbones without their original classification layer.

```text
RGB image → standardize to 64 × 64 → resize to 160 × 160
       ↓ architecture-specific preprocessing
Pretrained CNN backbone (include_top=False)
       ↓
GlobalAveragePooling2D → Dropout(0.3) → Dense(4, softmax)
       ↓
Cloudy / Desert / Green Area / Water
```

| Model | Backbone characteristic | Model preprocessing | Total parameters | Fine-tune last N backbone layers* |
|---|---|---|---:|---:|
| MobileNetV2 | Inverted residuals, depthwise separable convolution | [-1, 1] | 2,263,108 | 30 |
| EfficientNetB0 | Compound-scaled CNN and MBConv blocks | RGB 0–255; internal rescaling | 4,054,695 | 40 |
| ResNet50 | Residual blocks with skip connections | ImageNet BGR mean subtraction | 23,595,908 | 50 |

*Batch normalization layers remain frozen.

### Training configuration

| Configuration | Baseline | Fine-tuning |
|---|---|---|
| Backbone weights | ImageNet; frozen | Initialize from best baseline checkpoint |
| Trainable layers | Classifier head | Last 30/40/50 backbone layers except BatchNorm; classifier |
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 0.00001 |
| Maximum epochs | 15 | 15 |
| Loss | Sparse categorical crossentropy | Sparse categorical crossentropy |
| Batch size | 32 | 32 |
| Early stopping | Validation loss, patience 5 | Validation loss, patience 5 |
| Dropout | 0.3 | 0.3 |

Select the best checkpoint within each training stage by validation loss; choose the final stage of each architecture using validation macro-F1. The internal test set was evaluated after stage selection. All three fine-tuned stages were selected.

| Model | Baseline val macro-F1 | Fine-tuned val macro-F1 | Selected |
|---|---:|---:|---|
| MobileNetV2 | 98.47% | 99.63% | Fine-tuned |
| EfficientNetB0 | 98.23% | 98.59% | Fine-tuned |
| ResNet50 | 99.63% | 99.83% | Fine-tuned |

## Performance comparison

### Internal held-out test (556 images)

| Model | Stage | Accuracy | Macro precision | Macro recall | Macro F1 | Stage training time |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV2 | Baseline | 98.56% | 98.64% | 98.66% | 98.65% | 159.16 s |
| MobileNetV2 | Fine-tuned | 99.28% | 99.26% | 99.33% | 99.29% | 137.71 s |
| EfficientNetB0 | Baseline | 97.66% | 97.69% | 97.77% | 97.73% | 173.55 s |
| EfficientNetB0 | Fine-tuned | 99.10% | 99.17% | 99.14% | 99.15% | 187.20 s |
| ResNet50 | Baseline | 100.00% | 100.00% | 100.00% | 100.00% | 234.32 s |
| ResNet50 | Fine-tuned | 100.00% | 100.00% | 100.00% | 100.00% | 201.48 s |

![Internal accuracy and macro F1 comparison](docs/results/performance_comparison.png)

| Selected model | Correct / test | Export size | Median measured inference time |
|---|---:|---:|---:|
| MobileNetV2 | 552 / 556 | 9.64 MB | 194.09 ms |
| EfficientNetB0 | 551 / 556 | 17.06 MB | 294.99 ms |
| ResNet50 | 556 / 556 | 95.04 MB | 291.92 ms |

Times are from the notebook environment, not latency guarantees for deployment. Export sizes refer to the inference-only .keras files (not optimizer-containing checkpoints). The notebook verified that all three exports could be reloaded and returned equivalent outputs.

### Accuracy and loss curves

| MobileNetV2 | EfficientNetB0 | ResNet50 |
|---|---|---|
| ![MobileNetV2 training curves](docs/results/mobilenetv2_training_curves.png) | ![EfficientNetB0 training curves](docs/results/efficientnetb0_training_curves.png) | ![ResNet50 training curves](docs/results/resnet50_training_curves.png) |

## Key features

| Page | Function |
|---|---|
| Overview | Dataset and architecture overview; task summary |
| Single test | Upload or sample, select a model, inspect four softmax probabilities and Grad-CAM |
| Batch test | Multiple files or ZIP, predicted class distribution, filter, CSV export |
| Models | Accuracy, macro F1, precision, recall, parameters, baseline/fine-tuning comparison, confusion matrix, per-class report, real error examples, agreement and recorded Grad-CAM |
| Dataset | Representative images, distribution, audit, class-wise train/validation/test split |

### Explainable AI (Grad-CAM)

The web application applies Grad-CAM to the final spatial feature tensor of the selected backbone. Gradients of the predicted-class logit are globally averaged over spatial dimensions, then used to weight feature maps. A ReLU and normalization produce a relative activation heatmap. The result is shown next to the 160×160 standardized RGB input and on an overlay. A flat map is explicitly reported when there is no positive activation. This implementation uses logits to reduce saturation effects; the notebook's earlier Grad-CAM used the softmax probability.

Grad-CAM is a coarse spatial explanation, not a segmentation mask, geolocation estimate, or proof of correctness. Batch inference omits Grad-CAM to keep runtime and memory usage manageable.

## Installation

See the complete [Indonesian installation and deployment guide](INSTALL_ID.md). This project is a separate Streamlit trial; the original Flask project remains unchanged.

### Prerequisites and local setup

- Compatible Python 3.11–3.13 (Python 3.11 recommended), Git, and the original four model export files.
- Download the selected exports from `MyDrive/SatelliteLens/runs/6d27eefb03d71058/models/`: `MobileNetV2.keras`, `EfficientNetB0.keras`, `ResNet50.keras` and `model_metadata.json`.
- Put these four files under `models/`. The model metadata verifies class order, preprocessing and SHA-256 checksums. No retraining is required.

After creating the trial repository as described in the guide:

```bash
git clone https://github.com/Snatrboy/SatelliteLens-Streamlit-Trial.git
cd SatelliteLens-Streamlit-Trial
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.port 8501
```

Use an installed compatible Python executable; on Windows use `py -3.11` and `.venv\Scripts\Activate.ps1`. Open http://localhost:8501. Flask is a reusable in-process request handler; a separate Flask server is not required.

### PDM alternative

Install PDM with `brew install pdm` (macOS) or `pipx install pdm`, then:

```bash
pdm use -f 3.11
pdm install
pdm run python -m streamlit run streamlit_app.py --server.port 8501
```

See INSTALL_ID.md for Windows, model provisioning, troubleshooting, and repository setup.

### Reproducing training

The [executed notebook](notebooks/SatelliteLens_Deep_Learning_Executed.ipynb) includes original outputs. To reproduce, upload the Kaggle dataset archive to `MyDrive/SatelliteLens/dataset/` and run the notebook in Google Colab GPU. The current results and app contract refer to run `6d27eefb03d71058`; do not use the test set to choose hyperparameters.

## Usage

1. Check `3/3 model files ready` at the top. This indicates recognition of the export files, not yet successful model loading.
2. Single test: choose a model and upload an image; leave **Generate Grad-CAM** selected, then click **Run classification**. Inspect probabilities and explanation.
3. Batch test: select a model, upload multiple images or ZIP, click Run batch, filter and export a CSV. Limits: 100 images, 15 MB per image, 100 MB total uncompressed data, 110 MB request.
4. Repeat on each architecture to confirm real inference.
5. Visit Models and Dataset to inspect the research results.

Unit tests:

```bash
python -m unittest discover -s tests -v
# or: pdm run python -m unittest discover -s tests -v
```

The test suite includes API transport using a test double, validation, and a TensorFlow Grad-CAM numerical smoke test using a small isolated model. No dummy predictions are used in the app itself.

## Results and analysis

### 1. Validation and checkpoint selection

The best epoch in each experiment was determined by minimum **validation loss**. The selection of baseline versus fine-tuned models then used validation macro-F1 (higher is better), validation loss as the first tie-breaker, and baseline preference as the final tie-breaker. The checkpoint selections were saved before the held-out test evaluation; the test was not used for hyperparameter tuning.

| Architecture | Stage | Best epoch within stage | Validation accuracy | Validation macro F1 | Validation loss | Trainable parameters |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV2 | Baseline | 13 | 98.56% | 98.47% | 0.054525 | 5,124 |
| MobileNetV2 | Fine-tuned | 10 | 99.64% | 99.63% | 0.026162 | 1,515,844 |
| EfficientNetB0 | Baseline | 14 | 98.20% | 98.23% | 0.063591 | 5,124 |
| EfficientNetB0 | Fine-tuned | 15 | 98.56% | 98.59% | 0.045039 | 2,042,644 |
| ResNet50 | Baseline | 14 | 99.64% | 99.63% | 0.013070 | 8,196 |
| ResNet50 | Fine-tuned | 5 | 99.82% | 99.83% | 0.002998 | 16,930,564 |

All three fine-tuned stages were selected. ResNet50 had the highest validation macro-F1. The fine-tuning log shows that unfreezing a limited number of layers (excluding BatchNorm) and reducing the learning rate from 0.001 to 0.00001 improved validation macro-F1 for every architecture.

### 2. Fine-tuning improvement and loss analysis

| Architecture | Baseline test accuracy | Fine-tuned test accuracy | Accuracy gain (pp) | Validation macro-F1 gain (pp) | Baseline test loss | Fine-tuned test loss |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV2 | 98.56% | 99.28% | +0.72 | +1.16 | 0.0543 | 0.0170 |
| EfficientNetB0 | 97.66% | 99.10% | +1.44 | +0.37 | 0.0504 | 0.0217 |
| ResNet50 | 100.00% | 100.00% | +0.00 | +0.20 | 0.0053 | 0.0000* |

*Test loss for fine-tuned ResNet50 is shown at the notebook's four-decimal reporting precision; it is not proof of mathematical zero.

- **MobileNetV2:** accuracy improved from 548 to 552 correct predictions, while macro F1 reached 99.29%. It has the smallest exported model and lowest measured median inference latency of the three selected models.
- **EfficientNetB0:** accuracy improved from 543 to 551 correct predictions, the largest test accuracy gain. Its final macro F1 reached 99.15%, with a compact footprint compared with ResNet50.
- **ResNet50:** both stages correctly classified all 556 test images. Fine-tuning still reduced validation loss and improved validation macro-F1. It has the highest measured internal performance, but requires substantially more parameters and storage.

The training and validation accuracy/loss plots in [Performance comparison](#performance-comparison) document both stages for each model. They are interpreted with the selected validation checkpoints rather than selecting by training accuracy. The final validation/test accuracy differences are small (absolute differences of about 0.36, 0.54 and 0.18 percentage points, respectively), but this alone cannot rule out same-distribution overfitting or shortcut learning.

### 3. Classification reports — all six experiments

Precision measures correct positive predictions among predicted positives, recall measures coverage of the true class, and F1 is their harmonic mean. Support is the number of true test examples. Macro average weights each class equally; weighted average weights by support. These values are copied from the executed notebook at its reported precision (four decimal places).

#### MobileNetV2

| Stage | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Baseline | Cloudy | 0.9935 | 0.9808 | 0.9871 | 156 |
| Baseline | Desert | 1.0000 | 1.0000 | 1.0000 | 108 |
| Baseline | Green Area | 0.9799 | 0.9932 | 0.9865 | 147 |
| Baseline | Water | 0.9724 | 0.9724 | 0.9724 | 145 |
| Baseline | macro avg | 0.9864 | 0.9866 | 0.9865 | 556 |
| Baseline | weighted avg | 0.9857 | 0.9856 | 0.9856 | 556 |
| Fine-tuned | Cloudy | 1.0000 | 0.9936 | 0.9968 | 156 |
| Fine-tuned | Desert | 0.9908 | 1.0000 | 0.9954 | 108 |
| Fine-tuned | Green Area | 1.0000 | 0.9864 | 0.9932 | 147 |
| Fine-tuned | Water | 0.9796 | 0.9931 | 0.9863 | 145 |
| Fine-tuned | macro avg | 0.9926 | 0.9933 | 0.9929 | 556 |
| Fine-tuned | weighted avg | 0.9929 | 0.9928 | 0.9928 | 556 |

#### EfficientNetB0

| Stage | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Baseline | Cloudy | 0.9804 | 0.9615 | 0.9709 | 156 |
| Baseline | Desert | 0.9817 | 0.9907 | 0.9862 | 108 |
| Baseline | Green Area | 0.9799 | 0.9932 | 0.9865 | 147 |
| Baseline | Water | 0.9655 | 0.9655 | 0.9655 | 145 |
| Baseline | macro avg | 0.9769 | 0.9777 | 0.9773 | 556 |
| Baseline | weighted avg | 0.9766 | 0.9766 | 0.9766 | 556 |
| Fine-tuned | Cloudy | 0.9873 | 1.0000 | 0.9936 | 156 |
| Fine-tuned | Desert | 1.0000 | 1.0000 | 1.0000 | 108 |
| Fine-tuned | Green Area | 0.9865 | 0.9932 | 0.9898 | 147 |
| Fine-tuned | Water | 0.9930 | 0.9724 | 0.9826 | 145 |
| Fine-tuned | macro avg | 0.9917 | 0.9914 | 0.9915 | 556 |
| Fine-tuned | weighted avg | 0.9910 | 0.9910 | 0.9910 | 556 |

#### ResNet50

| Stage | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Baseline | Cloudy | 1.0000 | 1.0000 | 1.0000 | 156 |
| Baseline | Desert | 1.0000 | 1.0000 | 1.0000 | 108 |
| Baseline | Green Area | 1.0000 | 1.0000 | 1.0000 | 147 |
| Baseline | Water | 1.0000 | 1.0000 | 1.0000 | 145 |
| Baseline | macro avg | 1.0000 | 1.0000 | 1.0000 | 556 |
| Baseline | weighted avg | 1.0000 | 1.0000 | 1.0000 | 556 |
| Fine-tuned | Cloudy | 1.0000 | 1.0000 | 1.0000 | 156 |
| Fine-tuned | Desert | 1.0000 | 1.0000 | 1.0000 | 108 |
| Fine-tuned | Green Area | 1.0000 | 1.0000 | 1.0000 | 147 |
| Fine-tuned | Water | 1.0000 | 1.0000 | 1.0000 | 145 |
| Fine-tuned | macro avg | 1.0000 | 1.0000 | 1.0000 | 556 |
| Fine-tuned | weighted avg | 1.0000 | 1.0000 | 1.0000 | 556 |

### 4. Confusion matrices and error analysis

The matrices below use actual labels as rows and predicted labels as columns. Every off-diagonal entry is a misclassification; diagonals count correct classifications.

| MobileNetV2 | EfficientNetB0 | ResNet50 |
|---|---|---|
| ![MobileNetV2 selected confusion matrix](docs/results/mobilenetv2_confusion_matrix.png) | ![EfficientNetB0 selected confusion matrix](docs/results/efficientnetb0_confusion_matrix.png) | ![ResNet50 selected confusion matrix](docs/results/resnet50_confusion_matrix.png) |

| Selected model | Correct | Incorrect | Error rate | Actual → predicted errors |
|---|---:|---:|---:|---|
| MobileNetV2 | 552 | 4 | 0.72% | Cloudy → Water (1); Green Area → Water (2); Water → Desert (1) |
| EfficientNetB0 | 551 | 5 | 0.90% | Green Area → Water (1); Water → Cloudy (2); Water → Green Area (2) |
| ResNet50 | 556 | 0 | 0.00% | No errors observed on the internal test set |

**MobileNetV2 — all four errors** (sorted by confidence):

![MobileNetV2 actual misclassified images](static/evaluation/mobilenetv2_errors.png)

The most confident wrong prediction was Green Area → Water (98.0%). Dark, visually uniform imagery and low-contrast boundaries may contribute to confusion between vegetation and water. This is an interpretation of visible examples, not a proven causal explanation.

**EfficientNetB0 — all five errors:**

![EfficientNetB0 actual misclassified images](static/evaluation/efficientnetb0_errors.png)

Four of the errors originate from Water, including two Water → Cloudy predictions (89.2% and 86.0% confidence). The grey-toned and dark-blue examples suggest ambiguous appearance; Water also has the lowest per-class F1 for both compact models (98.63% and 98.26%).

**ResNet50:** no misclassified examples exist for its 556-image internal test set. All four classes are correctly classified. This is a valid observed result, not a guarantee of perfect performance on new distributions.

### 5. Model agreement

| Agreement of selected models | Count | Share | All models correct |
|---|---:|---:|---:|
| Full | 548 | 98.56% | 548 |
| Partial | 8 | 1.44% | 0 |
| None | 0 | 0.00% | 0 |

All three selected models agree and are correct on 548 images. The remaining eight images are cases of partial agreement, not necessarily eight errors for a single model. Agreement on internal data does not guarantee correctness on unseen imagery.

### 6. Grad-CAM — all selected models

| MobileNetV2 | EfficientNetB0 | ResNet50 |
|---|---|---|
| [View notebook explanations](docs/results/mobilenetv2_gradcam_notebook.png) | [View notebook explanations](docs/results/efficientnetb0_gradcam_notebook.png) | [View notebook explanations](docs/results/resnet50_gradcam_notebook.png) |

The notebook generates explanations from the final spatial backbone feature map for each selected architecture. Live Grad-CAM uses the predicted-class **logit**, whereas the recorded notebook used the predicted-class probability. The website offers input, heatmap and overlay for each live single test, with explicit reporting when there is no positive activation. These maps can support qualitative error investigation; they do not provide causal validation, exact segmentation, or proof that a prediction is correct.

### 7. Deployment trade-offs and limitations

| Selected architecture | Inference-only export | Median latency | P95 latency | Interpretation |
|---|---:|---:|---:|---|
| MobileNetV2 | 9.64 MB | 194.09 ms | 216.62 ms | Smallest and fastest measured selected model |
| EfficientNetB0 | 17.06 MB | 294.99 ms | 408.77 ms | Compact intermediate-size architecture |
| ResNet50 | 95.04 MB | 291.92 ms | 322.96 ms | Highest internal accuracy and macro F1 |

Latency was measured on already-preprocessed batch-1 tensors with five warm-up runs and 20 timed runs in the notebook environment. It excludes upload, decoding, Grad-CAM, initial model loading, and web overhead. File size is the inference-only export; it is not peak RAM or the optimizer-containing training checkpoint size.

The near-perfect internal scores likely reflect strong within-dataset separability, transfer learning and the selected checkpoints. Dataset audit and group-aware splitting reduce identified duplicate leakage, but do not guarantee independence of acquisition sources or geography. Original resolution and color mode are correlated with some classes, so shortcut learning remains a possible risk. The four-class task assumes a known category; confidence is not measured accuracy, especially for arbitrary uploads. The website reports internal research metrics only and does not treat unlabeled test images as a measured external accuracy benchmark.

## Live demo

**Live demo:** Pending real model deployment and validation; insert the actual public HTTPS URL after testing.

**Local:** http://localhost:8501.

**Trial repository:** proposed `Snatrboy/SatelliteLens-Streamlit-Trial` (not yet created). See [INSTALL_ID.md](INSTALL_ID.md) for creating the isolated repo, adding authorized model files, and deploying to [Streamlit Community Cloud](https://share.streamlit.io). Set main file path to `streamlit_app.py`, branch `main`, Python 3.11 if available. No Docker or tunnel required. Test all models and Grad-CAM on the cloud before submitting; free hosting can run out of memory or sleep. Existing Flask deployment remains the fallback.

## Project structure

```text
SatelliteLens_Streamlit/
├── streamlit_app.py       # Streamlit entry point
├── streamlit_frontend.py  # reuse original HTML/CSS/JS
├── streamlit_transport.py # bounded component request bridge
├── app.py                 # existing Flask API, in-process via test client
├── inference.py           # unchanged Keras inference and Grad-CAM
├── .streamlit/config.toml
├── pyproject.toml
├── requirements.txt
├── README.md
├── INSTALL_ID.md
├── models/                # supply original trained files
├── templates/index.html
├── static/                # CSS, JS, samples, internal evaluation images
├── docs/results/
├── notebooks/SatelliteLens_Deep_Learning_Executed.ipynb
└── tests/
```

## Technologies used

Python, Streamlit Components v2, TensorFlow/Keras, Flask (in-process), NumPy, Pillow, scikit-learn (training notebook), pandas (training notebook), Matplotlib/Seaborn (training notebook), HTML, CSS, JavaScript, PDM/pip. Google Colab was used for model experiments. Model weights are excluded from Git by default; provide documented access to the original model files for the assessor.

## Contributors

Farrel Abimanyu — Machine Learning Final Exam project. Add the required student identification / group information before submission.

## Submission checklist

- Verify unique topic in the class spreadsheet.
- Test all original models (single, Grad-CAM, batch, CSV).
- Commit source, documentation, notebook and internal result figures.
- Provide the reviewer access to the selected model exports according to dataset/model terms.
- Deploy and verify public demo, then fill the README and class spreadsheet links.
- Explain the experiment, limitations, and architecture trade-offs to the assigned assistant.
