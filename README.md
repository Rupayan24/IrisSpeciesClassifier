# Iris Species Classification

A supervised multiclass machine learning pipeline built to automate the botanical identification of *Iris* flower species (*Iris-setosa*, *Iris-versicolor*, and *Iris-virginica*) from sepal and petal measurements.

---

## Problem Statement

Manual botanical classification of *Iris* species using physical ruler measurements is time-consuming, error-prone, and difficult to scale. This project trains and compares three supervised classification algorithms—**Logistic Regression**, **Gaussian Naive Bayes**, and **K-Nearest Neighbors (KNN)**—to accurately predict flower species from four morphological features.

---

## Dataset Overview

* **Total Records:** `150` samples (`50` per species, zero missing values)
* **Input Features (`4`):**
  * `SepalLengthCm`: Length of the sepal in centimeters
  * `SepalWidthCm`: Width of the sepal in centimeters
  * `PetalLengthCm`: Length of the petal in centimeters
  * `PetalWidthCm`: Width of the petal in centimeters
* **Target Variable (`Species`):** `Iris-setosa`, `Iris-versicolor`, `Iris-virginica`

---

## Methodology & Workflow

1. **Data Cleaning & Feature Selection:** Dropped the `Id` column to eliminate row-order data leakage and isolated the four numerical measurement features (`X`) and target species (`y`).
2. **Train-Test Split:** Split the dataset `80/20` (`120` training samples, `30` testing samples) using `random_state=42`.
3. **Model Training & Hyperparameter Tuning:**
   * **Logistic Regression:** Configured with `max_iter=1000` for multinomial softmax convergence across all three classes.
   * **Gaussian Naive Bayes:** Trained default `GaussianNB()` assuming per-class Gaussian feature distributions.
   * **K-Nearest Neighbors (KNN):** Wrapped `StandardScaler()` and `KNeighborsClassifier()` inside a `scikit-learn` `Pipeline` to prevent cross-validation data leakage, tuning `n_neighbors` across `[3, 5, 7, 9]` via 5-fold `GridSearchCV` (`scoring="recall_macro"`).
4. **Multiclass Evaluation:** Evaluated all models on the held-out test set using **Accuracy**, **Macro Precision**, and **Macro Recall** (`average="macro"`).

---

## Model Performance Comparison

| Model | Configuration | Accuracy | Macro Precision | Macro Recall |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression** | `max_iter=1000` (Multinomial Softmax) | 100.0% | 100.0% | 100.0% |
| **Gaussian Naive Bayes** | Default `GaussianNB()` | 100.0% | 100.0% | 100.0% |
| **K-Nearest Neighbors (KNN)** | `StandardScaler` + `GridSearchCV` (`cv=5`, best `k=3`) | 100.0% | 100.0% | 100.0% |

### Key Takeaways
* **Optimal KNN Neighborhood:** 5-fold cross-validation selected `n_neighbors = 3`, keeping local decision boundaries tight between *Iris-versicolor* and *Iris-virginica*.
* **Model Selection:** All three classifiers achieved `100.0%` test accuracy, precision, and recall. **Gaussian Naive Bayes** and **Logistic Regression** offer the fastest inference without requiring runtime distance computations or feature scaling, making them ideal lightweight choices for deployment.

---

## Tech Stack

* **Language:** Python 3
* **Libraries:** `pandas`, `scikit-learn` (`LogisticRegression`, `GaussianNB`, `KNeighborsClassifier`, `StandardScaler`, `Pipeline`, `GridSearchCV`)
* **Environment:** JupyterLab / Jupyter Notebook (`IrisFlower.ipynb`)

---

## How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/Rupayan24/IrisSpeciesClassifier.git](https://github.com/Rupayan24/IrisSpeciesClassifier.git)
   cd IrisSpeciesClassifier
