# Machine Learning Lab Projects — Lending Club Loan Risk Analysis

A comprehensive collection of **15 end-to-end Machine Learning lab implementations** in Python with visual diagnostics, statistical tests, and memory-optimized data pipelines built on the **Lending Club Loan Dataset**.

---

## Student & Course Information

| Field | Details |
| :--- | :--- |
| **Student Name** | Muhammad Mahad Malik |
| **Roll Number / Reg ID** | F23-0198 |
| **Course / Subject** | Machine Learning Lab |
| **Instructor** | Sir Adeel Ahmad |
| **Dataset Used** | Lending Club Loan Data (`accepted_2007_to_2018Q4.csv`) |

---

## Repository Contents

1. **`ML_Projects_[F23_0198].ipynb`** — Complete executable Google Colab / Jupyter Notebook containing memory-optimized data loading and all 15 lab projects with full console outputs and visualizations.
2. **`ML_Lab_Projects_Report.docx`** — Formatted MS Word lab report featuring project objectives, clean Python source code, and verified visual & console outputs for all 15 implementations.

---

## Memory Optimization Highlight
The full Lending Club dataset contains **2.2M+ rows and 150+ columns** (~5 GB in RAM), which can crash standard 12 GB Google Colab runtimes. In **Section 0**, the pipeline loads strictly the **13 required columns** via `usecols`, filtering to completed loans (`Fully Paid` vs. `Charged Off`) and keeping total memory usage under **500 MB**.

---

## List of 15 Implemented Projects

| # | Project Title | Key Techniques & Visuals |
| :-: | :--- | :--- |
| **0** | **Setup & Memory-Optimized Loading** | Column pruning (`usecols`), target encoding, class distribution bar chart |
| **1** | **Data Leakage Detection Lab** | Correlation audit, leaky (`recoveries`, `total_pymnt`) vs. clean pipeline ROC-AUC comparison |
| **2** | **Missing Data Mechanism Analysis** | `missingno` matrix, Kolmogorov-Smirnov (`ks_2samp`) MCAR test, Median vs. Iterative Imputation |
| **3** | **Feature Stability Under Distribution Shift** | Temporal split (`issue_d`), KS covariate shift detection, KDE shift plot, stable-only retraining |
| **4** | **Model Explainability vs. Performance Tradeoff** | XGBoost vs. Logistic Regression, Permutation Importance, SHAP Summary Plot |
| **6** | **Bias & Fairness Evaluation Lab** | Demographic Parity, Equalized Odds (TPR/FPR diff) across `home_ownership`, threshold mitigation |
| **10** | **Class Imbalance Strategy Comparison** | Baseline vs. Class Weighting vs. SMOTE vs. Threshold Tuning (0.30) using Recall & F1-Score |
| **11** | **Feature Engineering from Raw Text Logs** | Text cleaning on `emp_title`, TF-IDF vectorization, TruncatedSVD (10 components), ROC Curve |
| **12** | **Model Calibration Lab** | Gaussian Naive Bayes, Platt Scaling (Sigmoid), Isotonic Regression, Brier Score & Reliability Curves |
| **14** | **Hyperparameter Search Efficiency** | Grid Search vs. Random Search vs. Bayesian Optimization (`Optuna`) runtime & CV AUC benchmark |
| **15** | **Model Robustness to Noise Injection** | Gaussian noise injection, feature sensitivity analysis, Noise Data Augmentation + L2 recovery |
| **16** | **Ensemble Diversity Analysis** | Decision Tree, Logistic Regression & Naive Bayes correlation heatmap, redundant model pruning |
| **17** | **Dimensionality Reduction for Visualization** | Side-by-side 2D embeddings using PCA, t-SNE, and UMAP |
| **18** | **Streaming Data Simulation Lab** | Chronological batches with `SGDClassifier.partial_fit`, decay detection & automated retraining |
| **19** | **Error Analysis & Model Debugging** | Confusion Matrix & False Negative diagnosis, risk interaction & loan-to-income feature engineering |
| **20** | **End-to-End ML System Design** | Production Scikit-Learn `Pipeline` + `ColumnTransformer` + balanced Random Forest, ROC & Confusion Matrix |

---

## How to Run in Google Colab

1. Download the **Lending Club Loan Dataset** (`accepted_2007_to_2018Q4.csv`) from Kaggle (https://www.kaggle.com/datasets/wordsforthewise/lending-club?select=rejected_2007_to_2018Q4.csv.gz) and place it in your Google Drive. *(Note: The raw CSV is excluded from this repository due to GitHub's file size limit.)*
2. Open `ML_Projects_[F23_0198].ipynb` in **Google Colab**.
3. Install the optional dependencies in a cell:
   ```bash
   !pip install -q xgboost shap imbalanced-learn optuna umap-learn missingno
   ```
4. Update `DATA_PATH` in the first cell to match your Google Drive path and run all cells sequentially.
