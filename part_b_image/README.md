<div align="center">

# Flower Recognition
### Part B · Classical Machine Learning · Image Classification

**Daisy · Sunflower · Tulip**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Models](https://img.shields.io/badge/Models-3-334155?style=flat-square)
![Classes](https://img.shields.io/badge/Flower%20classes-3-15803D?style=flat-square)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Not%20used-64748B?style=flat-square)

A classical machine-learning project that classifies flower images using **Logistic Regression**, **K-Nearest Neighbors (KNN)**, and **K-Means**. It includes image cleaning, handcrafted feature extraction, model evaluation, three saved model bundles, and a prediction module integrated with the repository's Streamlit application.

**Validation-selected classifier: Logistic Regression · Test benchmark accuracy: 78.17%**

[Overview](#project-overview) · [Workflow](#machine-learning-workflow) · [Features](#preprocessing-and-feature-extraction) · [Results](#model-results) · [Confusion Matrices](#confusion-matrices) · [Setup](#installation-and-quick-start) · [GUI](#streamlit-gui-integration)

</div>

---

## Project overview

The objective is to classify a flower photo into one of **three classes** selected from the original five-class Flowers Recognition dataset.

| Class | Label |
|:--|:--|
| **Daisy** | `daisy` |
| **Sunflower** | `sunflower` |
| **Tulip** | `tulip` |

The project uses three classes to meet the coursework requirement of classifying 3–5 classes. Results apply to this three-class task and should not be compared directly with results from a five-class setup.

### Project summary

| Item | Details |
|:--|:--|
| Task | Image classification and clustering comparison |
| Supervised models | Logistic Regression and KNN |
| Unsupervised model | K-Means |
| Original images scanned | 2,481 |
| Exact duplicate images removed | 2 |
| Unreadable images | 0 |
| Conflicting-label images/groups | 0 |
| Clean image count | **2,479** |
| Dataset split | **1,737 Train / 371 Validation / 371 Test** |
| Image representations | Raw RGB pixels, HOG, HSV color histograms |
| Dimensionality reduction | StandardScaler and PCA where applicable |
| Evaluation metrics | Accuracy, Macro F1, per-class Precision/Recall/F1, Confusion Matrix, and K-Means Silhouette Score |
| Validation-selected classifier | **Logistic Regression** |
| Saved models | Three `.joblib` model bundles |
| Prediction interface | `part_b_image/predict_flower.py` |
| GUI integration | Streamlit Images page at `gui/views/images.py` |

### Dataset distribution

![Dataset distribution across classes and splits](figures/dataset_distribution.png)

The group-aware split is approximately **70% Training, 15% Validation, and 15% Test**. The exact percentages result from assigning DCT fingerprint groups to splits.

| Flower | Train | Validation | Test | Total |
|:--|--:|--:|--:|--:|
| Daisy | 535 | 114 | 115 | **764** |
| Sunflower | 512 | 110 | 109 | **731** |
| Tulip | 690 | 147 | 147 | **984** |
| **Total** | **1,737** | **371** | **371** | **2,479** |

> **Dataset availability:** The original flower images are not included in this GitHub repository. Download the [Flowers Recognition dataset from Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition), then place the three selected class folders in the local `data/flowers/` directory at the repository root. The root `.gitignore` excludes the `data/` directory. Check the dataset's licensing conditions before redistributing images.

---

## Machine learning workflow

```mermaid
flowchart TD
    A[Original flower images] --> B[Image validation and duplicate checks]
    B --> C[Select Daisy, Sunflower, Tulip]
    C --> D[DCT group-aware Train / Validation / Test split]
    D --> E[Image loading, RGB conversion and resizing]
    E --> F[Raw pixels / HOG / HSV histograms]
    F --> G[Training-only scaling and PCA where used]
    G --> H[Logistic Regression / KNN / K-Means]
    H --> I[Validation-based model selection]
    I --> J[Test evaluation and performance reports]
    J --> K[Three saved models]
    K --> L[Prediction module and Streamlit GUI]
```

## Data validation and cleaning

The notebook checks each image before feature extraction:

1. **Image readability:** images are opened and checked for valid dimensions.
2. **Exact duplicate detection:** SHA-256 hashes identify identical image content.
3. **Similar-image grouping:** a DCT-based fingerprint is generated to group visually similar images.
4. **Conflicting-label removal:** images are excluded when the same exact hash or DCT group appears with different class labels.
5. **Group-aware splitting:** images in the same DCT fingerprint group are assigned to the same split.

The recorded cleaning results are:

| Cleaning check | Result |
|:--|--:|
| Original images scanned | 2,481 |
| Unreadable images | 0 |
| Conflicting images removed | 0 |
| Exact duplicates removed | 2 |
| Images retained | **2,479** |

The DCT fingerprint is used as a grouping method. It reduces the chance of related images appearing in different splits; it is not a separate classification model and does not guarantee detection of every visually similar image.

The split uses stratification, shuffling, and `random_state=42`. Group membership is kept intact across Training, Validation, and Test.

---

## Preprocessing and feature extraction

The same feature-extraction procedure is used for dataset images and new photos in `predict_flower.py`.

### Image loading and preprocessing

The project uses **Pillow (PIL)** to:

- Open image files.
- Correct image orientation using EXIF information.
- Convert images to RGB.
- Resize images using bilinear interpolation.

Images are resized to **128 × 128 pixels** for HOG and HSV processing. Pixel values are normalized to the **0–1** range. A separate **24 × 24 RGB** version is used to create the Raw Pixels representation.

**OpenCV is not used in the current project pipeline.** HOG extraction and RGB/HSV color conversion are handled by `scikit-image`.

### Feature representations

| Feature | Extraction method | Feature dimensions | Information captured |
|:--|:--|--:|:--|
| **Raw RGB pixels** | Resize to 24 × 24 × 3 and flatten | 1,728 | Basic pixel and color information |
| **HOG** | 9 orientations, 16 × 16 pixels per cell, 2 × 2 cells per block | 1,764 | Edges, gradients, and flower shape |
| **HSV histograms** | Six image regions; 18 × 8 Hue/Saturation bins and 12 Value bins per region | 936 | Color distribution across the image |

The six HSV regions are the full image, a central crop, and the four image quadrants. The histogram values are normalized by the number of pixels in each region.

The complete feature vector contains **4,428 features**:

\[
1,728 + 1,764 + 936 = 4,428
\]

No Data Augmentation is applied in the current notebook. The pipeline uses image resizing, normalization, and handcrafted feature extraction.

### Feature scaling and PCA

`StandardScaler` and **PCA with 40 components** are fitted using Training data only for the Raw Pixels, HOG, and HSV feature blocks. The fitted transformations are then applied to Validation and Test data.

| Model | Input features | Processing |
|:--|:--|:--|
| **Logistic Regression** | HOG + HSV histograms | Each block is scaled and reduced to 40 PCA components; the two reduced blocks are concatenated into 80 features |
| **KNN** | HSV color histograms | Uses the original 936 normalized histogram features |
| **K-Means** | Raw RGB pixels | Raw features are scaled and reduced to 40 PCA components |

The Validation and Test partitions are transformed using the already-fitted Training scalers and PCA objects. They are not used to fit those transformations.

---

## Model training and selection

### Logistic Regression

Logistic Regression is trained with the following regularization values:

`C = 0.003, 0.01, 0.03, 0.1`

The model is selected using Validation accuracy. When settings are within one percentage point of the highest Validation accuracy, the setting with the smaller Train–Validation accuracy gap is preferred.

**Selected configuration:** `C = 0.01`, `max_iter = 500`.

### K-Nearest Neighbors (KNN)

KNN compares:

- `k = 9, 15, 25, 41`
- Manhattan and Euclidean distance
- Uniform voting

The final setting is selected from Validation results. Settings with similar Validation accuracy are compared using their Train–Validation gap.

**Selected configuration:** `k = 25`, Manhattan distance, uniform weights.

### K-Means

K-Means is trained without class labels and compares:

`3, 6, 12, 24 clusters`

Each cluster is assigned the most common flower label among its Training images. This **majority-label mapping is learned from Training data only** and is then applied to Validation and Test predictions.

The number of clusters is selected using Validation accuracy after applying the Training-derived mapping. Silhouette Score is reported separately as a measure of cluster separation.

**Selected configuration:** `24 clusters`, `n_init=10`, `random_state=42`.

---

## Evaluation protocol

The current notebook uses the partitions as follows:

| Partition | Purpose |
|:--|:--|
| **Training** | Fit models, scalers, PCA transformations, and the K-Means cluster-to-label mapping |
| **Validation** | Compare hyperparameters and select the final model configurations |
| **Test** | Report the final Accuracy, Macro F1, per-class metrics, Confusion Matrices, and K-Means Silhouette Score |

The current model settings are selected using the Validation partition. The notebook also records that the same dataset's Test partition was evaluated during earlier coursework versions. Therefore, the Test results below are presented as **project benchmark results**, not as an untouched external evaluation.

---

## Model results

### Accuracy and Macro F1 comparison

![Training, validation, and test accuracy comparison for the three models](figures/accuracy_comparison.png)

| Model | Train accuracy | Validation accuracy | Test accuracy | Test Macro F1 | Train–Validation gap |
|:--|--:|--:|--:|--:|--:|
| **Logistic Regression** | **81.52%** | **76.55%** | **78.17%** | **78.00%** | 4.97 pp |
| KNN | 77.72% | 74.39% | 71.16% | 70.42% | 3.33 pp |
| K-Means | 57.69% | 59.03% | 57.95% | 57.61% | -1.34 pp |

**Logistic Regression** is the best supervised classifier based on Validation accuracy. It achieved a Test benchmark accuracy of **78.17%** and a Test Macro F1 of **78.00%**.

KNN achieved a Test accuracy of **71.16%**. K-Means achieved **57.95%** after its clusters were mapped to flower labels using the Training-set majority-label mapping.

### K-Means Silhouette Score

Silhouette Score evaluates how close samples are to their assigned cluster compared with the nearest alternative cluster. It ranges from -1 to +1; values near zero indicate overlapping clusters.

| Split | Silhouette Score |
|:--|--:|
| Training | 0.0584 |
| Validation | 0.0412 |
| Test | 0.0426 |

These are overall Silhouette Scores for each split, calculated from the K-Means cluster assignments in the reduced Raw Pixels feature space. They are not per-flower classification scores. Per-class Precision, Recall, and F1 are reported separately below.

The selected K-Means configuration uses **24 clusters**, chosen by Validation accuracy after cluster-to-label mapping. It was not selected using Silhouette Score.

---

## Confusion matrices

A Confusion Matrix compares **actual labels (rows)** with **predicted labels (columns)**. Diagonal values represent correct predictions, while off-diagonal values represent misclassifications. Each matrix below uses the same **371-image Test partition**.

### Logistic Regression — best supervised classifier

![Logistic Regression test confusion matrix](figures/confusion_matrix_logistic_regression.png)

Logistic Regression correctly classified **84 Daisy**, **86 Sunflower**, and **120 Tulip** images.

### KNN

![KNN test confusion matrix](figures/confusion_matrix_knn.png)

KNN correctly classified **63 Daisy**, **85 Sunflower**, and **116 Tulip** images. Daisy had the lowest Recall among the three classes for this model.

### K-Means

![K-Means test confusion matrix](figures/confusion_matrix_k_means.png)

After applying the Training-set majority-label mapping, K-Means correctly classified **75 Daisy**, **49 Sunflower**, and **91 Tulip** images.

### Per-class Test Precision, Recall, and F1-score

The following values are percentages rounded to two decimal places. Support is the number of actual Test images in each class.

| Model | Flower | Precision | Recall | F1-score | Support |
|:--|:--|--:|--:|--:|--:|
| Logistic Regression | Daisy | 77.06 | 73.04 | 75.00 | 115 |
| Logistic Regression | Sunflower | 79.63 | 78.90 | 79.26 | 109 |
| Logistic Regression | Tulip | 77.92 | 81.63 | 79.73 | 147 |
| KNN | Daisy | 74.12 | 54.78 | 63.00 | 115 |
| KNN | Sunflower | 70.25 | 77.98 | 73.91 | 109 |
| KNN | Tulip | 70.30 | 78.91 | 74.36 | 147 |
| K-Means | Daisy | 60.98 | 65.22 | 63.03 | 115 |
| K-Means | Sunflower | 62.82 | 44.95 | 52.41 | 109 |
| K-Means | Tulip | 53.53 | 61.90 | 57.41 | 147 |

---

## Project structure

```text
machine-learning-project/
├── .gitignore
├── data/                         # Local dataset; excluded by .gitignore
│   └── flowers/
│       ├── daisy/
│       ├── sunflower/
│       └── tulip/
├── gui/
│   ├── app.py                    # Streamlit application
│   └── views/
│       └── images.py             # Flowers GUI page
└── part_b_image/
    ├── README.md
    ├── flowers_recognition.ipynb
    ├── predict_flower.py
    ├── requirements.txt
    ├── figures/
    │   ├── accuracy_comparison.png
    │   ├── dataset_distribution.png
    │   ├── confusion_matrix_logistic_regression.png
    │   ├── confusion_matrix_knn.png
    │   └── confusion_matrix_k_means.png
    └── models/
        ├── logistic_regression.joblib
        ├── knn.joblib
        └── kmeans.joblib
```

The notebook creates `outputs/` and `new_images/` when it runs. These folders are used for generated evaluation files and new images to classify.

### Main files

| File | Purpose |
|:--|:--|
| `flowers_recognition.ipynb` | Image cleaning, feature extraction, model training, evaluation, visualizations, and model export |
| `predict_flower.py` | Reusable image loading, feature extraction, model loading, and prediction functions |
| `models/logistic_regression.joblib` | Logistic Regression model and its preprocessing objects |
| `models/knn.joblib` | KNN model and its label encoder |
| `models/kmeans.joblib` | K-Means model, Raw Pixels scaler/PCA, label encoder, and cluster mapping |
| `figures/` | Dataset distribution, accuracy comparison, and Test Confusion Matrices |

---

## Installation and quick start

### Environment

The Part B model bundles were saved with **Python 3.12** and **scikit-learn 1.5.2**. The dedicated `part_b_image/requirements.txt` pins the main inference dependencies to the versions used for these saved models.

Use the Part B requirements in a separate virtual environment to avoid conflicts with packages installed for other project parts.

### Install dependencies

Open PowerShell in the repository folder:

```powershell
cd part_b_image
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The requirements file contains the pinned image-processing and model-inference dependencies. To run the complete notebook, install its additional notebook and plotting dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install "pandas<3" matplotlib notebook ipykernel
```

### Run the prediction script

From the `part_b_image` directory:

```powershell
.\.venv\Scripts\python.exe predict_flower.py "C:\path\to\flower.jpg"
```

The script loads all three saved model bundles and prints one prediction from each model:

```text
logistic_regression: sunflower
knn: sunflower
kmeans: daisy
```

The example shows the output format. Predictions depend on the supplied image.

### Run the training notebook

1. Download the Flowers Recognition dataset from Kaggle.
2. Create the local dataset folders shown below.
3. Start Jupyter from the `part_b_image` directory so the notebook's relative paths resolve correctly.
4. Open `flowers_recognition.ipynb` and run the cells in order.

```powershell
.\.venv\Scripts\python.exe -m notebook
```

The notebook reads the dataset from `../data/flowers` relative to the `part_b_image` working directory:

```text
machine-learning-project/
├── data/
│   └── flowers/
│       ├── daisy/
│       ├── sunflower/
│       └── tulip/
└── part_b_image/
    └── flowers_recognition.ipynb
```

The dataset folder is local and excluded from Git by the root `.gitignore`.

---

## Streamlit GUI integration

The repository includes a Streamlit application. The Flowers page is implemented in `gui/views/images.py` and uses the Part B prediction module:

- `gui/app.py` defines the application navigation.
- `gui/views/images.py` provides the flower image upload and model selection interface.
- `part_b_image/predict_flower.py` loads the saved models and performs predictions.
- The page displays the selected model's prediction and a comparison of all three model outputs.

### Run the GUI

First, install Streamlit and Pandas into the Part B virtual environment:

```powershell
# Run from the repository root
.\part_b_image\.venv\Scripts\python.exe -m pip install streamlit pandas
```

Then start the application:

```powershell
.\part_b_image\.venv\Scripts\python.exe -m streamlit run gui/app.py
```

Open the local URL printed by Streamlit, then select **Images (Flowers)** from the navigation menu.

### Reusable prediction functions

The same functions process dataset images and new photos:

```python
from predict_flower import load_models, predict_flower, predict_all

# Load the saved model bundles once
models = load_models()

# Predict with one selected model
flower = predict_flower("flower.jpg", "logistic_regression", models)

# Get predictions from all three models
results = predict_all("flower.jpg", models)
print(results)
```

The prediction functions accept an image file path, a PIL Image, or a compatible uploaded file object.

### Model keys

| GUI model | Python key | Saved file |
|:--|:--|:--|
| Logistic Regression | `logistic_regression` | `models/logistic_regression.joblib` |
| KNN | `knn` | `models/knn.joblib` |
| K-Means | `kmeans` | `models/kmeans.joblib` |

### Prediction notes

1. Load the saved models once and reuse them; do not retrain during prediction.
2. The prediction module reproduces the notebook's feature extraction and applies the saved scaling and PCA transformations.
3. K-Means cluster IDs are converted to flower labels using the saved Training-derived `cluster_mapping`.
4. The current prediction API returns class labels, not calibrated confidence probabilities.
5. Only Daisy, Sunflower, and Tulip are supported. An image of another flower will still be assigned one of these three labels.
6. Load `.joblib` files only from trusted sources.

---

## Scope and limitations

- **Three classes only:** the model predicts Daisy, Sunflower, or Tulip. It does not include an unknown-flower class.
- **Handcrafted features:** Raw Pixels, HOG, and HSV histograms are explainable classical features, but performance can be affected by backgrounds, framing, and lighting.
- **No Data Augmentation:** the current training pipeline does not create rotated, flipped, or otherwise augmented training images.
- **No OpenCV:** image loading and resizing use Pillow; HOG and color conversion use scikit-image.
- **K-Means separation:** the Silhouette Scores are close to zero, indicating overlap in the selected reduced Raw Pixels feature space.
- **Test-set history:** the same dataset's Test partition was evaluated during earlier coursework versions. The reported Test metrics are therefore project benchmarks rather than results from a completely untouched external test set.
- **Dataset redistribution:** the original Kaggle images are not included in this repository. Download and use them according to the source's licensing conditions.

---

<div align="center">

**Part B — Flower Image Recognition**  
*Logistic Regression · KNN · K-Means · HOG · HSV Histograms · PCA*

</div>
