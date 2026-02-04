# Heart Disease Prediction 🫀 - Kaggle Playground S6E2

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Playground%20S6E2-blue?logo=kaggle)](https://www.kaggle.com/competitions/playground-series-s6e2)
[![Python](https://img.shields.io/badge/Python-3.10%2B-yellow?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

This repository contains a solution for the **Kaggle Playground Series - Season 6, Episode 2**. The objective is to predict the presence of heart disease in patients using a dataset of health attributes.

## 📌 Project Overview

**Goal:** Build a binary classification model to predict the target variable `Heart Disease` (`Presence` vs `Absence`).

**Approach:** This solution utilizes a **LightGBM** model with a robust validation strategy involving **Stratified K-Fold cross-validation** and **multi-seed averaging** to maximize ROC AUC scores and minimize overfitting.

## 📊 Dataset

The dataset is synthetically generated from deep learning models trained on the *Cleveland Heart Disease* dataset.

* **Train Set:** 630,000 samples
* **Test Set:** 270,000 samples
* **Target:** `Heart Disease` (Binary)

### Key Features
* **Demographics:** `Age`, `Sex`
* **Vitals:** `BP` (Blood Pressure), `Cholesterol`, `Max HR` (Maximum Heart Rate)
* **Clinical:** `Chest pain type`, `FBS over 120`, `EKG results`, `Exercise angina`, `ST depression`, `Slope of ST`, `Number of vessels fluro`, `Thallium`

## 🛠️ Methodology

### 1. Preprocessing
* **Target Encoding:** Mapped `Heart Disease` to binary values (`Presence` = 1, `Absence` = 0).
* **Categorical Features:** Cast features like `Sex`, `Chest pain type`, and `Thallium` to the `category` data type to utilize LightGBM's native categorical handling (more efficient than One-Hot Encoding for tree models).

### 2. Model Architecture
* **Algorithm:** LightGBM (Gradient Boosting Decision Tree)
* **Optimization:**
    * Reduced `learning_rate` to **0.02** for better generalization.
    * tuned `num_leaves` (24) and `max_depth` (6) to control model complexity.
    * Used `bagging_fraction` and `feature_fraction` (0.6) to prevent overfitting.

### 3. Validation Strategy
* **Stratified K-Fold:** 5 folds were used to maintain class distribution across splits.
* **Multi-Seed Averaging:** To reduce variance, the model was trained across 5 distinct random seeds (`42`, `123`, `456`, `789`, `2024`). The final predictions are the average of these 25 total models (5 seeds × 5 folds).

## 🏆 Results

Performance evaluated on the validation set using **ROC AUC**.

| Strategy | ROC AUC Score |
| :--- | :--- |
| Single-Seed Baseline | 0.9553 |
| **Multi-Seed Average (Final)** | **0.9555** |

## 💻 Requirements

To reproduce the results, ensure you have the following Python packages installed:

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
lightgbm
```
## 🚀 Usage

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Bassel1000/heart-disease-prediction-s6e2.git
    cd heart-disease-prediction-s6e2
    ```

2.  **Download Data:**
    Download `train.csv` and `test.csv` from the [competition page](https://www.kaggle.com/competitions/playground-series-s6e2/data) and place them in an `input/` folder.

3.  **Run the Notebook:**
    ```bash
    jupyter notebook predicting-heart-disease-s6e2.ipynb
    ```

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙌 Acknowledgements

* **Kaggle** for hosting the Playground Series.
* **UCI Machine Learning Repository** for the original Heart Disease dataset.
