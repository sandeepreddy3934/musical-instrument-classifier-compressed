# An Intelligent Computer Vision Framework for Automated Musical Instrument Classification Using Deep Learning and Visual Feature Analysis

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-orange.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green.svg)](https://opencv.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-black.svg)](https://flask.palletsprojects.com/)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-99.33%25-brightgreen.svg)]()

---

## 1. Project Introduction

Automated visual identification of musical instruments from natural photographs is a challenging task due to complex instrument geometries, specular wood and metal reflections, intricate details (strings, soundholes, keys, valves), and background noise.

This project delivers an end-to-end Computer Vision and Deep Learning framework for classifying musical instruments across **30 distinct instrumental categories** using the local `archive` dataset. The platform integrates:
- **Adaptive image enhancement** (Bilateral edge-preserving denoising + LAB-space CLAHE)
- **Classical instrument region segmentation** (Otsu binarization, morphological consolidation, contour extraction, bounding box, and convex hull envelope)
- **Multi-domain visual feature extraction** (Geometric shape descriptors, GLCM texture analysis, Canny edge density, Harris corners, and HOG orientation vectors)
- **Transfer-learned MobileNetV2 deep neural network** with inverted residual blocks and customized classification head
- **Comprehensive empirical evaluation** with confusion matrices, classification reports, and interactive web dashboard.

---

## 2. Project Modules

### Module 1: Musical Instrument Image Dataset Collection & Class Preparation
- **Dynamic Dataset Discovery:** Automatically detects dataset folder structure (`train/`, `valid/`, `test/` or flat folders).
- **Class Detection:** Detects all 30 instrument classes directly from directory names without hardcoding:
  `Didgeridoo`, `Tambourine`, `Xylophone`, `acordian`, `alphorn`, `bagpipes`, `banjo`, `bongo drum`, `casaba`, `castanets`, `clarinet`, `clavichord`, `concertina`, `drums`, `dulcimer`, `flute`, `guiro`, `guitar`, `harmonica`, `harp`, `marakas`, `ocarina`, `piano`, `saxaphone`, `sitar`, `steel drum`, `trombone`, `trumpet`, `tuba`, `violin`.
- **Integrity Validation:** Validates image files, filtering corrupted files.
- **Leakage-Free Partitioning:** Ensures independent training (4,793 images), validation (150 images), and testing (150 images).

### Module 2: Image Enhancement & Instrument Region Segmentation
- **Resizing & Normalization:** Standardizes inputs to $224 \times 224$ with PyTorch ImageNet channel normalization.
- **Bilateral Filtering:** Denoises image surfaces while preserving fine instrument edges and strings.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Amplifies local contrast in CIE LAB color space ($8 \times 8$ tile grid, clip limit $2.2$).
- **Instrument Region Segmentation:** Multi-threshold Otsu binarization and morphological gradient extraction.
- **Morphometric Envelopes:** Computes primary contour, bounding rectangle, and convex hull to separate foreground instrument bodies from background clutter.

### Module 3: Shape, Texture and Structural Feature Extraction
- **Geometric Shape Features:** Area, Perimeter, Circularity ($4 \pi \cdot \text{Area} / \text{Perimeter}^2$), Aspect Ratio, Bounding Box Extent, Convex Hull Solidity.
- **GLCM Texture Metrics:** Quantized Gray-Level Co-occurrence Matrix calculating Contrast, Dissimilarity, Homogeneity, Energy (Angular Second Moment), Correlation, and Entropy.
- **Structural Edge & Keypoint Analysis:** Canny edge density maps, Sobel directional gradients, and Harris corner detector keypoints.
- **HOG (Histogram of Oriented Gradients):** 9-bin gradient orientation histograms across $8 \times 8$ cells normalized over $16 \times 16$ blocks.

### Module 4: Deep Learning-Based Musical Instrument Classification
- **Deep Architecture:** MobileNetV2 backbone with depthwise separable convolutions and linear bottlenecks.
- **Transfer Learning:** Pretrained ImageNet feature weights fine-tuned on the 30-class instrument dataset.
- **Custom Projection Head:** Dropout ($p=0.35$), Linear layer ($1280 \to 384$), Batch Normalization, ReLU, Dropout ($p=0.25$), and Final Classification Layer ($384 \to 30$).
- **Optimization:** AdamW optimizer with weight decay, Cross-Entropy Loss, and `ReduceLROnPlateau` scheduler.
- **Background Execution:** Asynchronous background training manager with live epoch/batch telemetry, early stopping, and automatic checkpointing.

### Module 5: Interactive Recognition Application & Performance Evaluation
- **Web Interface:** Drag-and-drop image upload, sample test image selector, real-time predictions with top-3 softmax confidence scores.
- **Out-of-Distribution Warning:** Flags low confidence ($< 25\%$) when unclassifiable or non-instrument objects are submitted.
- **Empirical Evaluation:** Evaluates test dataset (150 images) generating:
  - **Overall Test Accuracy:** **99.33%**
  - **Top-3 Accuracy:** **100.00%**
  - **Macro Precision / Recall / F1-Score:** **99.44% / 99.33% / 99.33%**
  - **$30 \times 30$ Confusion Matrix**
  - **Per-Class Classification Report**

---

## 3. Technology Stack

- **Backend:** Python 3.14, Flask 3.1, PyTorch 2.11, Torchvision 0.22, OpenCV 4.13, Scikit-Learn 1.8, SciPy 1.17, NumPy 2.3, Pandas 3.0, Pillow 12.1
- **Frontend:** HTML5, CSS3, JavaScript (ES6+), Bootstrap 5.3, FontAwesome 6.4, Chart.js 4.4
- **Model Checkpoints:** PyTorch `.pth` binary format, JSON metadata

---

## 4. Project Folder Structure

```
musical_instrument_classifier/
├── archive/                          <- Dataset (train, valid, test, 6 test samples)
│   ├── train/                        <- 4,793 images across 30 classes
│   ├── valid/                        <- 150 images across 30 classes
│   ├── test/                         <- 150 images across 30 classes
│   ├── 6 test samples/               <- Instant sample test images
│   ├── class_dict.csv
│   └── instruments.csv
├── config.py                         <- Global configuration & hyperparameter definitions
├── requirements.txt                  <- Dependency list
├── train_cli.py                      <- Standalone CLI training script
├── app.py                            <- Flask web server & REST API
│
├── models/                           <- Model checkpoints & metrics
│   ├── pretrained/                   <- Local offline MobileNetV2 weights
│   │   └── mobilenet_v2.pth
│   ├── best_model.pth                <- Best trained model weights (99.33% accuracy)
│   ├── last_checkpoint.pth           <- Resumable training checkpoint
│   ├── labels.json                   <- Class-to-index and index-to-class mapping
│   ├── training_history.json         <- Loss and accuracy curves per epoch
│   └── evaluation_results.json       <- Complete test set metrics & confusion matrix
│
├── training/
│   ├── __init__.py
│   ├── dataset_loader.py             <- Dataset scanner, integrity checker, and DataLoaders
│   ├── model.py                      <- MobileNetV2 transfer learning architecture
│   ├── train.py                      <- Background thread-safe training manager
│   └── evaluate.py                   <- Test set evaluation engine
│
├── preprocessing/
│   ├── __init__.py
│   ├── image_enhancement.py          <- Bilateral denoising, LAB-space CLAHE
│   ├── segmentation.py               <- Otsu thresholding, contour & convex hull segmentation
│   └── feature_extraction.py         <- Shape, GLCM texture, Canny/Sobel edges, HOG
│
├── inference/
│   ├── __init__.py
│   └── predictor.py                  <- Full prediction & visual analysis pipeline
│
├── templates/
│   ├── base.html                     <- Master responsive layout & navigation
│   ├── index.html                    <- Page 1: Home Dashboard
│   ├── dataset.html                  <- Page 2: Dataset Explorer
│   ├── training.html                 <- Page 3: Model Training Studio
│   ├── recognition.html              <- Page 4: Instrument Recognition & CV
│   ├── evaluation.html               <- Page 5: Model Evaluation & Performance
│   └── about.html                    <- Page 6: About Project & Documentation
│
└── static/
    ├── css/
    │   └── style.css                 <- Dark blue, purple & clean white dashboard styling
    ├── js/
    │   ├── main.js                   <- Global system status monitor
    │   ├── dataset.js                <- Dataset charts & tables
    │   ├── training.js               <- Real-time training telemetry & Chart.js curves
    │   ├── recognition.js            <- Drag-and-drop inference & visual feature viewer
    │   └── evaluation.js             <- Confusion matrix heatmap & classification report
    ├── uploads/                      <- Saved upload images
    └── results/                      <- Preprocessing, segmentation, and feature visualization outputs
```

---

## 5. Installation & Execution Guide

### Prerequisites
- Windows 10/11
- Python 3.10+ (Python 3.14 tested and supported)

### Step 1: Clone or Navigate to the Project Directory
Open PowerShell or Command Prompt:
```powershell
cd "c:\4 slots oct-dec\slot A ita0513 computer vision\An Intelligent Computer Vision Framework for Automated Musical Instrument Classification Using Deep Learning and Visual Feature Analysis"
```

### Step 2: (Optional) Create and Activate Virtual Environment
```powershell
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Run the Web Application
```powershell
python app.py
```
Output:
```text
[Config] Using device: cpu
[Predictor] Successfully loaded model with 30 classes on cpu.
Starting Musical Instrument Classification Server on port 5000...
Dataset location: ...\archive
PyTorch Device: cpu
 * Running on http://127.0.0.1:5000/
```

### Step 5: Open the Web Application
Open your web browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 6. How to Use the Application

### 1. Home Dashboard (`/`)
- View system status, total images ($5,093$), number of classes ($30$), and model accuracy ($99.33\%$).
- Quick navigation to recognition, training, and dataset exploration.

### 2. Dataset Explorer (`/dataset`)
- Inspect dataset distribution across all 30 classes.
- View interactive stacked bar charts of Train, Validation, and Test partitions.
- Search and filter classes in the real-time table.

### 3. Model Training Studio (`/training`)
- Re-train or fine-tune the model with custom epochs, batch size, and learning rate.
- Monitor live training progress bar, batch steps, real-time loss, and validation accuracy.
- Watch live updating Chart.js loss and accuracy curves.

*(Note: The model is already trained and saved in `models/best_model.pth` with 99.33% test accuracy, ready for immediate inference).*

### 4. Instrument Recognition (`/recognition`)
- Drag and drop any image, or click **"Browse Files"**, or click one of the **Sample 1 to Sample 6** chips.
- Click **"Classify Instrument"**.
- View:
  - Top predicted instrument name with confidence score.
  - Top 3 probability rankings.
  - Side-by-side tabs: Original, Enhanced (CLAHE), Segmented Foreground, Contour & Hull Boundaries, Canny Edges, and HOG Gradients.
  - Extracted Shape metrics (Circularity, Aspect Ratio, Solidity, Extent).
  - Extracted GLCM Texture metrics (Contrast, Homogeneity, Energy, Entropy).
  - Structural metrics (Edge Density, Harris Keypoints, HOG Energy).

### 5. Performance Evaluation (`/evaluation`)
- View empirical test set evaluation ($150$ test images).
- Examine the $30 \times 30$ interactive Confusion Matrix heatmap.
- Inspect the Per-Class Classification Report (Precision, Recall, F1-Score, Support).

### 6. About Project (`/about`)
- Read theoretical background, mathematical formulas (CLAHE, Otsu, GLCM, HOG, MobileNetV2), and project objectives.

---

## 7. Model Evaluation Results Summary

| Metric | Score |
|---|---|
| **Test Accuracy (Top-1)** | **99.33%** |
| **Top-3 Accuracy** | **100.00%** |
| **Macro Precision** | **99.44%** |
| **Macro Recall** | **99.33%** |
| **Macro F1-Score** | **99.33%** |
| **Weighted F1-Score** | **99.33%** |
| **Evaluated Test Images** | **150 images (5 per class)** |
| **Total Dataset Images** | **5,093 images** |
| **Classes** | **30 musical instrument categories** |

---

## 8. License & Academic Disclaimer
This project was implemented as a final-year Computer Vision engineering project. All metrics and evaluations are generated from real model inference on the verified dataset.
