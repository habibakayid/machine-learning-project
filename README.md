<div align="center">

# Machine Learning Project
### Numerical Data · Image Classification · Text Classification

**Three Machine Learning Tasks · One Streamlit Application**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Classical%20ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Parts](https://img.shields.io/badge/Project%20Parts-3-334155?style=flat-square)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Not%20used-64748B?style=flat-square)

This coursework project applies **classical Machine Learning** to three different data types:

- **Part A — Numerical Data:** predict medical insurance charges using regression models.
- **Part B — Image Data:** classify flower images using handcrafted image features and three ML models.
- **Part C — Text Data:** detect spam messages in English and Arabic using TF-IDF and text classifiers.

A unified **Streamlit application** brings the three parts together in one interface.

[Project Overview](#project-overview) · [Architecture](#application-architecture) · [Part A](#part-a-numerical-data--medical-insurance) · [Part B](#part-b-image-data--flower-recognition) · [Part C](#part-c-text-data--sms-spam-detection) · [Run the App](#installation-and-running-the-application)

</div>

---

## Project overview

The goal of the project is to explore how different classical Machine Learning algorithms can be applied to numerical, image, and text data. Each part follows its own preprocessing and modelling workflow, evaluates multiple models, and provides saved artifacts or prediction code for application integration.

### Project at a glance

| Part | Data type | Task | Main models |
|:--|:--|:--|:--|
| **Part A** | Numerical | Medical insurance charge prediction | Linear Regression, KNN Regressor, Voting Regressor |
| **Part B** | Images | Three-class flower recognition | Logistic Regression, KNN, K-Means |
| **Part C** | Text | English and Arabic SMS spam detection | Logistic Regression, Linear SVM |

### Main capabilities

- Data inspection, cleaning, and exploratory analysis.
- Train / Validation / Test splitting.
- Numerical preprocessing, image feature extraction, and text vectorization.
- Model training and hyperparameter selection.
- Evaluation using task-appropriate metrics.
- Saved models and reusable prediction functions.
- Interactive Streamlit pages for all three project parts.

---

## Project structure

```text
machine-learning-project/
│
├── gui/
│   ├── app.py
│   └── views/
│       ├── home.py
│       ├── numerical.py
│       ├── images.py
│       └── text.py
│
├── part_a_numerical/
│   ├── insurance.csv
│   ├── Medical_MLProject2_with_ensemble.ipynb
│   ├── insurance_model.pkl
│   ├── insurance_voting_model.pkl
│   └── README.md
│
├── part_b_image/
│   ├── README.md
│   ├── flowers_recognition.ipynb
│   ├── predict_flower.py
│   ├── requirements.txt
│   ├── figures/
│   │   ├── accuracy_comparison.png
│   │   ├── dataset_distribution.png
│   │   ├── confusion_matrix_logistic_regression.png
│   │   ├── confusion_matrix_knn.png
│   │   └── confusion_matrix_k_means.png
│   └── models/
│       ├── logistic_regression.joblib
│       ├── knn.joblib
│       └── kmeans.joblib
│
├── part_c_text/
│   ├── Arabic SMS/
│   │   ├── ArabicSMS_Spam_ML_(Final).ipynb
│   │   ├── Arabic_Dataset.md
│   │   └── Arabic_Spam/
│   │       └── Arabic_Spam.csv
│   └── English SMS/
│       ├── SMS_Spam_ML (Final).ipynb
│       └── English_Dataset.md
│
├── sms_spam/
│   ├── app.py
│   ├── requirements.txt
│   ├── ArabicSMS_Spam_ML_(Final) (2) (1).ipynb
│   ├── SMS_Spam_ML_(Final) (4) (1).ipynb
│   └── models/
│       ├── arabic/
│       │   ├── tfidf_vectorizer.pkl
│       │   ├── logistic_regression_model.pkl
│       │   └── linear_svm_model.pkl
│       └── english/
│           ├── tfidf_vectorizer.pkl
│           ├── logistic_regression_model.pkl
│           └── linear_svm_model.pkl
│
├── requirements.txt
└── .gitignore
```

The flower image dataset is stored locally in the root `data/` directory and is excluded from Git by `.gitignore`. It is not included in this repository archive.

### Important folders

| Folder | Responsibility |
|:--|:--|
| `part_a_numerical/` | Medical insurance dataset, regression notebook, and saved model artifacts |
| `part_b_image/` | Flower image notebook, feature extraction, saved models, figures, and prediction module |
| `part_c_text/` | Coursework notebooks and dataset references for Arabic and English SMS classification |
| `sms_spam/` | SMS inference application, saved text models, vectorizers, and application-oriented notebook copies |
| `gui/` | Unified Streamlit application and its three task pages |

---

## Application architecture

The unified application uses Streamlit navigation to expose the three ML tasks through separate pages.

```mermaid
flowchart TD
    U[User] --> APP[Streamlit Application]
    APP --> HOME[Home Page]
    APP --> A[Numerical Data Page]
    APP --> B[Flower Image Page]
    APP --> C[SMS Spam Page]

    A --> A1[Insurance preprocessing]
    A1 --> A2[Linear Regression / KNN / Voting Regressor]
    A2 --> A3[Predicted insurance charges]

    B --> B1[Image loading and feature extraction]
    B1 --> B2[Logistic Regression / KNN / K-Means]
    B2 --> B3[Daisy / Sunflower / Tulip]

    C --> C1[English or Arabic text cleaning]
    C1 --> C2[Saved TF-IDF vectorizer]
    C2 --> C3[Logistic Regression / Linear SVM]
    C3 --> C4[Spam / Not Spam]
```

### Streamlit pages

| Page | Input | Output |
|:--|:--|:--|
| **Home** | Page selection | Overview and navigation to the three tasks |
| **Numerical Data (Insurance)** | Age, sex, BMI, children, smoking status, and region | Predicted yearly and approximate monthly insurance charges |
| **Images (Flowers)** | Uploaded flower image and selected model | Predicted flower class and comparison of all three model predictions |
| **Text (SMS Spam)** | Message language and SMS text | Spam / Not Spam prediction from Logistic Regression and Linear SVM |

The unified app is defined in `gui/app.py`. The individual page implementations are stored in `gui/views/`.

---

# Part A: Numerical Data — Medical Insurance

## Objective

Part A predicts an individual's **medical insurance charges** using demographic and health-related input features.

The target variable is `charges`. The input features are:

| Feature | Description |
|:--|:--|
| `age` | Age of the individual |
| `sex` | Sex |
| `bmi` | Body Mass Index |
| `children` | Number of children |
| `smoker` | Smoking status |
| `region` | Residential region |

### Dataset

The project uses the Medical Cost Personal Dataset.

- **Source:** [Medical Cost Personal Dataset — Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- **File in repository:** `part_a_numerical/insurance.csv`
- **Rows after duplicate removal:** 1,337
- **Columns:** 7
- **Missing values:** 0
- **Duplicate rows removed:** 1

## Workflow

```mermaid
flowchart TD
    A[Insurance CSV] --> B[Data inspection and cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Separate features and target]
    D --> E[Train / Validation / Test split]
    E --> F[Encode categorical features]
    F --> G[Scale numerical features]
    G --> H[Train regression models]
    H --> I[Validation comparison]
    I --> J[Final Test evaluation]
    J --> K[Save model artifacts]
    K --> L[Streamlit prediction page]
```

### Data preprocessing

The notebook uses a `ColumnTransformer` to process numerical and categorical columns separately.

| Feature type | Columns | Preprocessing |
|:--|:--|:--|
| Numerical | `age`, `bmi`, `children` | `StandardScaler` |
| Categorical | `sex`, `smoker`, `region` | `OneHotEncoder(handle_unknown="ignore")` |

The dataset is split into Training, Validation, and Test partitions using `random_state=42`.

| Partition | Rows |
|:--|--:|
| Training | 935 |
| Validation | 201 |
| Test | 201 |
| **Total** | **1,337** |

### Models

The notebook explores four regression approaches and an ensemble:

1. **Linear Regression (Scikit-learn):** a standard linear regression model.
2. **Linear Regression from Scratch:** computes the coefficients using the pseudoinverse.
3. **Linear Regression with Gradient Descent:** learns the coefficients iteratively using gradient updates.
4. **KNN Regressor:** predicts charges using nearby training examples; the notebook compares `k = 3, 5, 7, 9, 11, 15, 20`.
5. **Voting Regressor:** combines Linear Regression and KNN Regressor by averaging their predictions.

The numerical evaluation uses **MAE**, **RMSE**, and **R²**. Lower MAE/RMSE and higher R² indicate better regression performance.

## Part A results

### Validation RMSE

| Model | Validation RMSE |
|:--|--:|
| Linear Regression | 6,316.682 |
| Linear Regression from Scratch | 6,316.682 |
| Linear Regression from Scratch — Gradient Descent | 6,462.055 |
| KNN Regressor (`k=5`) | 6,857.457 |
| **Voting Regressor** | **6,252.106** |

The Voting Regressor achieved the lowest Validation RMSE among the compared final models.

### Test-set comparison

| Model | MAE | RMSE | R² |
|:--|--:|--:|--:|
| Linear Regression | 4,041.915 | 6,162.781 | 0.777 |
| Linear Regression from Scratch | 4,041.915 | 6,162.781 | 0.777 |
| Linear Regression from Scratch — Gradient Descent | 4,185.939 | 6,318.182 | 0.766 |
| KNN Regressor | 3,627.134 | 6,108.211 | 0.781 |
| **Voting Regressor** | **3,577.073** | **5,834.111** | **0.801** |

The Voting Regressor achieved the lowest Test MAE and RMSE and the highest R² among the models in the final comparison.

### Saved artifacts

| File | Purpose |
|:--|:--|
| `insurance_model.pkl` | Saved Linear Regression model and preprocessing artifacts |
| `insurance_voting_model.pkl` | Saved Voting Regressor artifact used by the application |

The Streamlit page uses the saved preprocessing object to transform user inputs before prediction. It provides a model selector and also compares predicted charges for the same input with smoker status set to `no` and `yes`.

---

# Part B: Image Data — Flower Recognition

## Objective

Part B classifies flower images into three categories selected from the original Flowers Recognition dataset:

- Daisy
- Sunflower
- Tulip

The project uses classical image-processing and Machine Learning methods. **No Deep Learning or pretrained neural network is used.**

### Dataset

- **Source:** [Flowers Recognition — Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)
- **Selected classes:** Daisy, Sunflower, Tulip
- **Images scanned:** 2,481
- **Exact duplicates removed:** 2
- **Clean images:** 2,479
- **Unreadable images:** 0

### Dataset distribution

![Dataset distribution across flower classes and splits](part_b_image/figures/dataset_distribution.png)

| Flower | Train | Validation | Test | Total |
|:--|--:|--:|--:|--:|
| Daisy | 535 | 114 | 115 | 764 |
| Sunflower | 512 | 110 | 109 | 731 |
| Tulip | 690 | 147 | 147 | 984 |
| **Total** | **1,737** | **371** | **371** | **2,479** |

## Workflow

```mermaid
flowchart TD
    A[Flower images] --> B[Image validation]
    B --> C[SHA-256 exact duplicate checks]
    C --> D[DCT similarity grouping]
    D --> E[Group-aware data splitting]
    E --> F[Resize and normalize]
    F --> G[Raw Pixels / HOG / HSV]
    G --> H[Scaling and PCA]
    H --> I[Logistic Regression / KNN / K-Means]
    I --> J[Validation-based configuration selection]
    J --> K[Evaluation and Confusion Matrices]
    K --> L[Saved models and prediction module]
```

### Cleaning and splitting

- Pillow is used to open images, correct EXIF orientation, convert images to RGB, and resize them.
- SHA-256 identifies exact duplicate image content.
- DCT-based fingerprints group visually similar images.
- Images from the same fingerprint group are kept in the same data partition to reduce similarity leakage.
- The split uses `random_state=42`.

### Feature extraction

The project creates three feature representations:

| Feature | Description | Dimensions |
|:--|:--|--:|
| **Raw RGB Pixels** | A 24 × 24 × 3 RGB image flattened into a vector | 1,728 |
| **HOG** | Histogram of Oriented Gradients using 9 orientations, 16 × 16 cells, and 2 × 2 cells per block | 1,764 |
| **HSV Histograms** | HSV color histograms from the full image, center crop, and four quadrants | 936 |
| **Total** | Combined feature representation | **4,428** |

`StandardScaler` and PCA are fitted on Training data only for the feature blocks that use dimensionality reduction. PCA uses 40 components per block.

**OpenCV is not used** in the current pipeline. Pillow handles image loading and resizing, while `scikit-image` handles HOG and color conversion.

### Models and selected configurations

| Model | Feature input | Selected configuration |
|:--|:--|:--|
| Logistic Regression | Reduced HOG + reduced HSV | `C = 0.01`, `max_iter = 500` |
| KNN | HSV color histograms | `k = 25`, Manhattan distance, uniform voting |
| K-Means | Reduced Raw RGB pixels | `24 clusters`, `n_init = 10` |

Logistic Regression and KNN are supervised classifiers. K-Means is unsupervised; its clusters are mapped to flower labels using majority voting on Training labels.

## Part B results

### Accuracy comparison

![Flower model accuracy comparison](part_b_image/figures/accuracy_comparison.png)

| Model | Train Accuracy | Validation Accuracy | Test Accuracy | Test Macro F1 |
|:--|--:|--:|--:|--:|
| **Logistic Regression** | **81.52%** | **76.55%** | **78.17%** | **78.00%** |
| KNN | 77.72% | 74.39% | 71.16% | 70.42% |
| K-Means | 57.69% | 59.03% | 57.95% | 57.61% |

Logistic Regression achieved the highest Validation and Test accuracy among the three models.

**Evaluation note:** the same flower dataset's Test partition was evaluated during earlier coursework versions. The figures above are therefore reported as project benchmark results, not as results from a completely untouched external test set.

### K-Means Silhouette Score

| Split | Silhouette Score |
|:--|--:|
| Training | 0.0584 |
| Validation | 0.0412 |
| Test | 0.0426 |

The Silhouette Scores are close to zero, indicating overlap between clusters in the reduced Raw Pixels feature space. Silhouette Score measures cluster separation; it is not a per-class Precision, Recall, or F1 metric.

### Confusion Matrices

#### Logistic Regression

![Logistic Regression confusion matrix](part_b_image/figures/confusion_matrix_logistic_regression.png)

#### KNN

![KNN confusion matrix](part_b_image/figures/confusion_matrix_knn.png)

#### K-Means

![K-Means confusion matrix](part_b_image/figures/confusion_matrix_k_means.png)

### Prediction module

`part_b_image/predict_flower.py` loads the three saved `.joblib` bundles and provides:

- `load_models()` — loads the model bundles.
- `predict_flower()` — predicts using one selected model.
- `predict_all()` — runs all three models on the same image.

The prediction module applies the same feature extraction and saved preprocessing transformations used by the training notebook.

For full Part B documentation, see [`part_b_image/README.md`](part_b_image/README.md).

---

# Part C: Text Data — SMS Spam Detection

## Objective

Part C develops SMS spam classifiers for two languages:

- **English SMS**
- **Arabic SMS**

Each language has its own preprocessing workflow, TF-IDF vectorizer, and trained Logistic Regression and Linear SVM models.

The target classes are:

- **Ham:** normal message.
- **Spam:** unwanted or fraudulent message.

## Common workflow

```mermaid
flowchart TD
    A[SMS dataset] --> B[Inspect labels and messages]
    B --> C[Remove duplicate messages]
    C --> D[Language-specific text cleaning]
    D --> E[Train / Validation / Test split]
    E --> F[TF-IDF vectorization]
    F --> G[Logistic Regression / Linear SVM]
    G --> H[Validation-based C tuning]
    H --> I[Final Test evaluation]
    I --> J[Save vectorizer and models]
    J --> K[Streamlit SMS Spam Detector]
```

### Text representation: TF-IDF

Both language pipelines use `TfidfVectorizer` to convert cleaned SMS messages into numerical feature vectors.

- The vectorizer is fitted on Training messages.
- Validation and Test messages are transformed using the fitted vectorizer.
- The vocabulary learned from Training data is reused during prediction.

### Models

| Model | Description |
|:--|:--|
| **Logistic Regression** | Linear classifier that estimates the probability of each class |
| **Linear SVM** | Linear Support Vector Machine classifier |

The regularization parameter `C` is tuned using the Validation set and Spam F1-score. The notebooks compare:

`C = 0.01, 0.1, 1, 10, 100`

---

## English SMS Spam Detection

### Dataset

- **Source:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Original messages:** 5,572
- **Duplicate rows removed:** 414
- **Rows after duplicate removal:** 5,158
- **Original class distribution:** 4,825 Ham and 747 Spam
- **Empty cleaned messages in the Part C coursework notebook:** 5

The English dataset is referenced by the notebook but is not included as a CSV file in this repository. Download it from UCI and provide it to the notebook in the expected Google Drive location, or update the data-loading path when running in another environment.

### Text preprocessing

The English cleaning pipeline:

1. Converts text to lowercase.
2. Expands common negative contractions such as `can't`, `won't`, and `n't`.
3. Removes HTML tags.
4. Removes numeric characters.
5. Removes punctuation.
6. Removes English stopwords while preserving negation terms such as `not`, `no`, and `nor`.

### Dataset split and TF-IDF

| Partition | Messages |
|:--|--:|
| Training | 3,610 |
| Validation | 774 |
| Test | 774 |
| **Total after duplicate removal** | **5,158** |

The Part C coursework notebook produces a TF-IDF vocabulary of **6,214 terms**.

### Selected hyperparameters

| Model | Selected C |
|:--|--:|
| Logistic Regression | 100 |
| Linear SVM | 10 |

### Part C coursework notebook results

| Model | Test Accuracy | Spam Precision | Spam Recall | Spam F1 |
|:--|--:|--:|--:|--:|
| Logistic Regression | **98.32%** | 98.82% | 87.50% | 92.82% |
| Linear SVM | **98.32%** | 97.70% | 88.54% | **92.90%** |

---

## Arabic SMS Spam Detection

### Dataset

- **Source:** [Arabic SMS Spam Dataset — GitHub](https://github.com/KhalidAlsantali/Arabic-SMS-Spam-Data)
- **CSV included in repository:** `part_c_text/Arabic SMS/Arabic_Spam/Arabic_Spam.csv`
- **Original messages:** 494
- **Duplicate messages removed:** 31
- **Messages after cleaning:** 463
- **Original class distribution:** 330 Ham and 164 Spam

### Arabic text preprocessing

The Arabic cleaning pipeline:

1. Applies Unicode NFKC normalization.
2. Converts text to lowercase.
3. Replaces URLs and domain names with `URLTOKEN`.
4. Removes Arabic diacritics and selected combining marks.
5. Removes Tatweel.
6. Normalizes Alef variants: `أ`, `إ`, `آ`, and `ٱ` to `ا`.
7. Normalizes `ى` to `ي`.
8. Normalizes Persian Yeh and Kaf characters to Arabic Yeh and Kaf.
9. Removes punctuation and extra whitespace.

### Dataset split and TF-IDF

| Partition | Messages |
|:--|--:|
| Training | 324 |
| Validation | 69 |
| Test | 70 |
| **Total after cleaning** | **463** |

The Arabic TF-IDF vectorizer produces a vocabulary of **1,564 terms**.

### Selected hyperparameters

| Model | Selected C |
|:--|--:|
| Logistic Regression | 100 |
| Linear SVM | 1 |

### Arabic coursework notebook results

| Model | Test Accuracy | Spam Precision | Spam Recall | Spam F1 |
|:--|--:|--:|--:|--:|
| Logistic Regression | **97.14%** | 92.31% | **100.00%** | **96.00%** |
| Linear SVM | **97.14%** | 92.31% | **100.00%** | **96.00%** |

---

## Part C notebooks and application model artifacts

The repository keeps the coursework notebooks under `part_c_text/` and the SMS application code and saved model files under `sms_spam/`.

The `sms_spam/` folder also contains application-oriented notebook copies. The English copy removes three rows with empty cleaned messages before splitting, so its data split and evaluation outputs differ from the English notebook in `part_c_text/`.

| English notebook version | Cleaned rows | Train | Validation | Test | Test Accuracy — LR | Test Accuracy — SVM |
|:--|--:|--:|--:|--:|--:|--:|
| `part_c_text/English SMS/` | 5,158 | 3,610 | 774 | 774 | 98.32% | 98.32% |
| `sms_spam/` application copy | 5,155 | 3,608 | 773 | 774 | 97.67% | 98.06% |

These results belong to different notebook preprocessing runs and should not be combined into one comparison table. The Streamlit application loads the serialized text models and vectorizers from `sms_spam/models/` and uses the inference-time cleaning functions in `gui/views/text.py`.

### Saved SMS models

Each language has three saved files:

| File | Purpose |
|:--|:--|
| `tfidf_vectorizer.pkl` | Converts cleaned messages into TF-IDF feature vectors |
| `logistic_regression_model.pkl` | Logistic Regression spam classifier |
| `linear_svm_model.pkl` | Linear SVM spam classifier |

The text application loads the vectorizer and both classifiers for the selected language. It displays the chosen model's prediction and compares the outputs of Logistic Regression and Linear SVM. Logistic Regression also provides a Spam probability when the spam class is available in its probability output.

---

## Installation and running the application

### Requirements

The repository-level `requirements.txt` includes the main packages used by the Streamlit application:

- Streamlit
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Scikit-image
- Pillow
- Joblib
- NLTK

The Part B folder has a separate `requirements.txt` that pins the versions used for the saved flower model bundles, including **scikit-learn 1.5.2**.

### Saved-model version compatibility

The serialized scikit-learn artifacts in this repository were created with different scikit-learn versions:

| Artifacts | Embedded scikit-learn version |
|:--|--:|
| Part A — Insurance models | **1.9.1** |
| Part B — Flower models | **1.5.2** |
| Part C — English and Arabic SMS models | **1.9.1** |

Scikit-learn does not guarantee that serialized estimators can be loaded reliably across different library versions. The root `requirements.txt` does not pin a scikit-learn version, while `part_b_image/requirements.txt` pins version 1.5.2.

- For Part A and Part C artifacts, use scikit-learn **1.9.1**.
- For Part B artifacts, use the dedicated `part_b_image/requirements.txt` environment with scikit-learn **1.5.2**.
- Installing the Part B requirements into the same environment used for Part A and Part C changes the scikit-learn version and may affect model loading.
- The repository does not currently provide one verified, unified dependency lockfile for all three saved-model families.

The long-term way to remove this mismatch is to retrain and re-export all model artifacts under one agreed scikit-learn version, then test the complete application. This README documents the saved artifacts as they currently exist; it does not modify or re-export them.

### 1. Clone the repository

```bash
git clone https://github.com/malakmohamed172/machine-learning-project.git
cd machine-learning-project
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 3. Install the application dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install the pinned Part B dependencies for compatibility with the saved flower models:

```powershell
.\.venv\Scripts\python.exe -m pip install -r part_b_image/requirements.txt
```

### 4. Run the unified Streamlit application

Run this command from the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run gui/app.py
```

Streamlit prints a local URL in the terminal. Open that URL in a browser.

### 5. Navigate between the project parts

Use the application navigation to open:

- **Numerical Data (Insurance)**
- **Images (Flowers)**
- **Text (SMS Spam)**

For the English SMS page, NLTK downloads the English stopwords corpus if it is not already available in the environment. An internet connection may be required on the first run.

---

## Running the individual notebooks

The notebooks are coursework and training workflows. The unified GUI uses the saved artifacts and does not need to retrain the models every time it starts.

### Part A — Medical Insurance

The notebook reads `insurance.csv` relative to its working directory.

```powershell
cd part_a_numerical
```

Open `Medical_MLProject2_with_ensemble.ipynb` in Jupyter and run the cells in order.

### Part B — Flower Recognition

The notebook reads the selected flower folders from `../data/flowers` relative to the `part_b_image` working directory.

Expected local structure:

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

Download the Flowers Recognition dataset, place the three selected class folders in `data/flowers/`, then start Jupyter from `part_b_image/`.

```powershell
cd part_b_image
```

### Part C — English and Arabic SMS

The Part C notebooks use Google Colab imports and Google Drive file paths for dataset loading. They are structured to run in **Google Colab** with the corresponding datasets available in the expected Drive locations.

- English dataset: download from the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- Arabic dataset: the CSV is included at `part_c_text/Arabic SMS/Arabic_Spam/Arabic_Spam.csv`; the notebook's Drive path can be set to this file when adapting the notebook environment.

The `sms_spam/` folder contains the model artifacts used by the application and notebook copies associated with the saved SMS models.

---

## Standalone SMS Spam application

In addition to the unified application, a standalone SMS Spam Detector is available:

```powershell
.\.venv\Scripts\python.exe -m streamlit run sms_spam/app.py
```

This opens the SMS-only interface with:

- English and Arabic language selection.
- Logistic Regression and Linear SVM selection.
- Spam / Not Spam prediction.
- Comparison of both model outputs.
- Logistic Regression Spam probability.
- Display of the cleaned text used for prediction.

---

## Model artifacts and inference

The application loads pre-trained artifacts from the repository:

| Project part | Saved artifacts | Used by |
|:--|:--|:--|
| Numerical | `insurance_model.pkl`, `insurance_voting_model.pkl` | `gui/views/numerical.py` |
| Images | Three `.joblib` bundles | `part_b_image/predict_flower.py` and `gui/views/images.py` |
| Text | Arabic and English TF-IDF vectorizers and classifiers | `gui/views/text.py` and `sms_spam/app.py` |

The application performs inference using the saved preprocessing and model artifacts. Training notebooks are not executed when a user submits an input through the GUI.

**Security note:** Pickle and Joblib files can execute code when loaded. Only load model files from this trusted repository or another trusted source.

---

## Scope and limitations

- **Classical Machine Learning:** the project uses regression, distance-based methods, linear classifiers, clustering, TF-IDF, and handcrafted image features. It does not use deep learning.
- **Part A target:** the Medical Insurance model estimates charges from the six available input features. It is a coursework prediction model, not a medical or insurance underwriting decision system.
- **Part B class scope:** the flower classifier supports Daisy, Sunflower, and Tulip only. Other flower types are still assigned one of these labels.
- **Part B image data:** original flower photos are not included in the repository; they must be downloaded separately to retrain the image models.
- **Part B clustering:** K-Means is unsupervised. Its cluster IDs are mapped to flower labels using Training-set majority labels. The low Silhouette Scores indicate limited cluster separation in the selected feature space.
- **Part C dataset size:** the Arabic SMS dataset is much smaller than the English SMS dataset. Performance metrics should be interpreted in the context of the dataset sizes and class distributions.
- **Part C notebook versions:** the English coursework notebook and the application-oriented notebook copy use slightly different empty-message handling and therefore have different split sizes and reported results.
- **Dataset paths:** the Part C coursework notebooks use Google Colab / Google Drive paths. Dataset paths must be available in that environment to rerun those notebooks as written.
- **Saved-model compatibility:** use the package versions specified in `part_b_image/requirements.txt` when loading the saved flower model bundles.

---

## Dataset sources

| Project part | Dataset | Source |
|:--|:--|:--|
| Part A | Medical Cost Personal Dataset | [Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance) |
| Part B | Flowers Recognition | [Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) |
| Part C — English | SMS Spam Collection | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) |
| Part C — Arabic | Arabic SMS Spam Dataset | [GitHub — KhalidAlsantali](https://github.com/KhalidAlsantali/Arabic-SMS-Spam-Data) |

Dataset owners retain their respective rights and licenses. Review the source terms before redistributing dataset files.

---

<div align="center">

**Machine Learning Project**  
*Numerical Regression · Flower Image Recognition · Arabic & English SMS Spam Detection*

</div>
