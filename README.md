# Titanic Survival Prediction

![Python](https://img.shields.io/badge/Python-3.12.16-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C)

A machine learning classification project that explores the classic Titanic passenger dataset and builds predictive models to determine whether a passenger survived. The workflow covers exploratory data analysis (EDA), data preprocessing, stratified train/test splitting, multi-model cross-validation, hyperparameter tuning with `GridSearchCV`, and final evaluation on a held-out test set.

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [Key Features](#key-features)
- [Dataset Summary](#dataset-summary)
- [Model Comparison & Results](#model-comparison--results)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [How to Run Locally](#how-to-run-locally)
- [Usage & Workflow](#usage--workflow)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)

---

## Project Overview & Objectives

This project implements an end-to-end supervised binary classification pipeline on `Titanic-Dataset.csv` (891 passenger records). The primary objectives are to:

1. Analyze survival patterns across passenger demographics and ticket classes.
2. Clean, encode, and impute missing values without introducing data leakage between training and test sets.
3. Benchmark six `scikit-learn` classification algorithms using 5-fold cross-validation.
4. Tune a `GradientBoostingClassifier` using `GridSearchCV` and evaluate its generalization performance on unseen test data.

---

## Key Features

- **Exploratory Data Analysis**: Inspects schema, missing value counts, target class distribution, and survival rates grouped by `Sex` and `Pclass`.
- **Leak-Free Preprocessing**: Splits the dataset *before* computing the median `Age` (`28.5`) on the training set to impute missing values in both `X_train` and `X_test`.
- **Feature Engineering & Encoding**: Removes non-predictive/high-cardinality identifiers (`PassengerId`, `Name`, `Ticket`, `Cabin`), binary-encodes `Sex`, and one-hot encodes `Embarked` into integer indicator columns.
- **Model Benchmarking**: Compares Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, K-Nearest Neighbors, and Support Vector Machine (SVM) classifiers via 5-fold cross-validation.
- **Hyperparameter Tuning**: Optimizes `GradientBoostingClassifier` across `n_estimators` and `max_depth` using 5-fold `GridSearchCV`.
- **Detailed Evaluation**: Reports test accuracy against the majority-class baseline (`0.61`), along with a confusion matrix and per-class precision, recall, and F1-score.

---

## Dataset Summary

The notebook expects `Titanic-Dataset.csv` in the same directory.

- **Shape**: `891` rows × `12` columns (reduced to `9` feature columns after dropping `PassengerId`, `Name`, `Ticket`, `Cabin` and one-hot encoding `Embarked`).
- **Target Variable (`Survived`)**: `0` = Did not survive (`549` passengers), `1` = Survived (`342` passengers).
- **Missing Values (Raw Dataset)**:
  - `Age`: `177` missing (imputed with training-set median: `28.5`)
  - `Cabin`: `687` missing (column dropped)
  - `Embarked`: `2` missing (one-hot encoded with `pd.get_dummies`)

### Exploratory Findings

| Feature | Group | Survival Rate |
| :--- | :--- | :---: |
| **Sex** | `female` | `74.2%` (`0.742038`) |
| **Sex** | `male` | `18.9%` (`0.188908`) |
| **Pclass** | `1` (First) | `63.0%` (`0.629630`) |
| **Pclass** | `2` (Second) | `47.3%` (`0.472826`) |
| **Pclass** | `3` (Third) | `24.2%` (`0.242363`) |

---

## Model Comparison & Results

The dataset is split using an 80/20 stratified split (`random_state=42`), producing `712` training samples and `179` test samples. The majority-class baseline accuracy on the test set is **`0.61`**.

### 5-Fold Cross-Validation Scores (Training Set)

| Model | Preprocessing Pipeline | Mean CV Accuracy |
| :--- | :--- | :---: |
| **SVM (`SVC`)** | `StandardScaler` | **`0.827`** |
| **Gradient Boosting (`GradientBoostingClassifier`)** | None (`random_state=42`) | `0.820` |
| **Decision Tree (`DecisionTreeClassifier`)** | None (`max_depth=4`, `random_state=42`) | `0.817` |
| **KNN (`KNeighborsClassifier`)** | `StandardScaler` | `0.808` |
| **Logistic Regression (`LogisticRegression`)** | `StandardScaler` | `0.795` |
| **Random Forest (`RandomForestClassifier`)** | None (`random_state=42`) | `0.792` |

### Hyperparameter Tuning (`GridSearchCV`)

A `GridSearchCV` (5-fold CV) was run on `GradientBoostingClassifier(random_state=42)` over:
- `n_estimators`: `[100, 200]`
- `max_depth`: `[2, 3, 4, 5]`

- **Best Parameters**: `{'max_depth': 4, 'n_estimators': 100}`
- **Best CV Accuracy**: `0.822`

### Final Test Set Evaluation (`179` samples)

- **Test Accuracy**: **`0.816`** (vs. `0.61` baseline)

**Confusion Matrix:**

```text
[[100  10]
 [ 23  46]]
```

**Classification Report:**

| Class | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| **0 (Not Survived)** | `0.81` | `0.91` | `0.86` | `110` |
| **1 (Survived)** | `0.82` | `0.67` | `0.74` | `69` |
| **Accuracy** | — | — | **`0.82`** | `179` |
| **Macro Avg** | `0.82` | `0.79` | `0.80` | `179` |
| **Weighted Avg** | `0.82` | `0.82` | `0.81` | `179` |

---

## Technologies Used

- **Python** `3.12.16`
- **Jupyter Notebook** (IPython kernel `python3`)
- **NumPy** — Numerical array operations (imported in notebook)
- **pandas** — Data loading, cleaning, grouping, and encoding
- **Matplotlib** — Imported for data visualization
- **scikit-learn** — Splitting, scaling, pipelines, classification models, cross-validation, grid search, and metrics

---

## Project Structure

Based on the files referenced in the notebook:

```text
.
├── <your-notebook-name>.ipynb   # Main EDA, modeling, and evaluation notebook
├── Titanic-Dataset.csv          # Input dataset (required in working directory)
└── README.md                    # Project documentation
```

---

## Installation & Setup

1. **Clone the repository** (replace with your actual repository URL):

   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   ```

2. **Create and activate a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   # On Linux/macOS:
   source .venv/bin/activate
   # On Windows:
   .venv\Scripts\activate
   ```

3. **Install the required packages**:

   ```bash
   pip install numpy pandas matplotlib scikit-learn jupyter
   ```

4. **Ensure the dataset is in place**:

   Place `Titanic-Dataset.csv` in the same directory as the `.ipynb` notebook file.

---

## How to Run Locally

Launch Jupyter Notebook from the project root directory:

```bash
jupyter notebook
```

Open the `.ipynb` file in your browser and select **Kernel → Restart & Run All** to execute every cell sequentially and reproduce all outputs.

---

## Usage & Workflow

The notebook executes sequentially in the following stages:

1. **Data Loading & Inspection**: Loads `Titanic-Dataset.csv` and runs `.head()`, `.info()`, `.isnull().sum()`, `.value_counts()`, and `.groupby()` summaries.
2. **Feature Selection & Encoding**: Drops `PassengerId`, `Name`, `Ticket`, and `Cabin`; maps `Sex` (`male` → `0`, `female` → `1`); one-hot encodes `Embarked`.
3. **Train/Test Split**: Splits `X` and `y` with `test_size=0.2`, `stratify=y`, and `random_state=42`.
4. **Imputation**: Computes `age_median` from `X_train["Age"]` and fills missing `Age` values in both `X_train` and `X_test`.
5. **Model Benchmarking**: Evaluates 6 classifiers with `cross_val_score(..., cv=5)`.
6. **Tuning & Final Evaluation**: Fits `GridSearchCV` on `GradientBoostingClassifier`, selects `best_estimator_`, and prints the test accuracy, confusion matrix, and classification report.

---

## Future Improvements

- Tune the highest-performing CV model (**SVM**, `0.827` mean CV accuracy) alongside `RandomForestClassifier` and `LogisticRegression` using `GridSearchCV`.
- Engineer additional features from the dropped columns (e.g., passenger titles extracted from `Name`, family size from `SibSp + Parch`, or cabin deck indicators from `Cabin`).
- Add visualizations using the imported `matplotlib.pyplot` module (e.g., survival distributions, confusion matrix heatmap, feature importances, and ROC curves).
- Encapsulate imputation inside a `scikit-learn` `Pipeline` / `ColumnTransformer` with `SimpleImputer` to simplify cross-validation and future inference.

---

## Contributing

Contributions are welcome! To propose a change:

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-feature-name`).
3. Commit your changes (`git commit -m "Add your feature description"`).
4. Push to the branch (`git push origin feature/your-feature-name`).
5. Open a Pull Request.
