<div align="center">

# 🛡️ FRAUDGUARD AI

### **Intelligent Credit Card Fraud Detection System**

*"Intelligence That Protects Every Transaction."*

![Python](https://img.shields.io/badge/Python-3.13-3B82F6?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-22D3EE?style=for-the-badge&logo=scikit-learn&logoColor=080D1B)
![Imbalanced-Learn](https://img.shields.io/badge/Imbalanced--Learn-SMOTE-10B981?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-EF4444?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive_Analytics-3B82F6?style=for-the-badge&logo=plotly&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest_Verified-10B981?style=for-the-badge&logo=pytest&logoColor=white)

</div>

---

## 1. Project Introduction

**FRAUDGUARD AI** is an industry-structured, end-to-end Machine Learning and fintech analytics platform built for credit card fraud detection. It combines **unsupervised anomaly detection (Isolation Forest)** with a **leakage-free supervised benchmark (SMOTE + Random Forest)** and exposes real-time scoring, exploratory intelligence, and comparative evaluation diagnostics through a dark-mode **Streamlit & Plotly** enterprise interface.

---

## 2. Problem Statement

Electronic payment networks process massive transaction volumes in which fraudulent activity represents a tiny fraction of total volume. This creates three operational challenges:

- **Severe Class Imbalance:** Standard classifiers optimized for raw accuracy can score >99% while failing to catch fraudulent transactions.
- **Data Leakage Risk:** Scaling or oversampling before train-test splitting leaks test distributions into training and inflates offline metrics.
- **Cost Asymmetry:** False Negatives (`FN`) cause direct financial loss and chargebacks, whereas excessive False Positives (`FP`) block legitimate cardholders and overwhelm fraud analysts.

---

## 3. Project Objectives

- Build a modular, testable, production-style Python ML architecture.
- Perform comprehensive Exploratory Data Analysis (EDA) with interactive Plotly diagnostics.
- Guarantee zero data leakage via duplicate removal, stratified splitting, train-only `RobustScaler` fitting, and train-only SMOTE resampling.
- Keep **unsupervised anomaly detection (Isolation Forest)** strictly separated from **SMOTE-resampled supervised learning (Random Forest)**.
- Evaluate both models on identical untouched test records using Precision, Recall, F1-Score, ROC-AUC, PR-AUC, and Confusion Matrices.
- Deliver a commercial-grade 6-page fintech Streamlit dashboard for batch CSV scoring, analytics, model diagnostics, and dataset exploration.

---

## 4. Technologies Used

| Layer | Technologies | Purpose |
| :--- | :--- | :--- |
| **Core Runtime** | Python 3.13 | Application & pipeline runtime |
| **Data Processing** | NumPy, Pandas, SciPy | Tabular engineering, statistics, array operations |
| **Machine Learning** | Scikit-learn, Imbalanced-learn, Joblib | Isolation Forest, Random Forest, `RobustScaler`, `SMOTE`, model persistence |
| **Visualization** | Plotly, Matplotlib, Seaborn | Interactive HTML charts & high-DPI PNG diagnostics |
| **Web Interface** | Streamlit | 6-page dark-fintech interactive dashboard |
| **Configuration & QA** | PyYAML, python-dotenv, Pytest, AppTest | Config management, unit/integration/UI testing |

---

## 5. Dataset Information

FRAUDGUARD AI is designed for the publicly available **Kaggle Credit Card Fraud Detection** dataset (`mlg-ulb/creditcardfraud`).

- **Expected Location:** `dataset/creditcard.csv`
- **Features (31 columns):**
  - `Time`: Seconds elapsed between each transaction and the first transaction in the dataset.
  - `V1` – `V28`: Anonymized numerical principal components obtained via PCA transformation.
  - `Amount`: Transaction monetary amount.
  - `Class`: Binary target label (`0` = **Legitimate**, `1` = **Fraudulent**).

> [!NOTE]
> Large dataset CSV files and trained `.pkl`/`.joblib` binaries are excluded via `.gitignore` to keep the repository lightweight for GitHub. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `dataset/creditcard.csv`.

---

## 6. Architecture

### Repository Structure

```text
Credit-Card-Fraud-Detection/
│
├── .streamlit/
│   └── config.toml                 # Dark fintech Streamlit theme defaults
├── dashboard/
│   ├── views/                      # Modular 6-page UI views
│   │   ├── home.py                 # Page 1: Command Center KPIs & status
│   │   ├── analytics.py            # Page 2: Interactive Plotly EDA & filters
│   │   ├── detection.py            # Page 3: CSV upload, scoring & export
│   │   ├── performance.py          # Page 4: ROC, PR-AUC & confusion matrices
│   │   ├── explorer.py             # Page 5: Schema, missingness & preview
│   │   └── about.py                # Page 6: Methodology & limitations
│   ├── app.py                      # Streamlit entrypoint & session routing
│   ├── components.py               # Reusable glassmorphism KPIs & sidebar nav
│   └── theme.py                    # Custom CSS & FRAUDGUARD AI color tokens
├── dataset/                        # Place creditcard.csv here (git-ignored)
├── models/                         # Saved isolation_forest.pkl, random_forest_smote.pkl, preprocessor.joblib
├── notebooks/
│   └── 01_eda.ipynb                # Interactive EDA notebook
├── outputs/
│   ├── charts/                     # Generated Plotly HTML & PNG charts
│   └── reports/                    # eda_report.md, preprocessing_info.json, model_evaluation.txt
├── src/
│   ├── config.py                   # Project paths, brand identity & hex palette
│   ├── data_loader.py              # Dataset loading, schema validation & download guidance
│   ├── eda.py                      # 10-dimension EDA engine & report generator
│   ├── visualizations.py           # Branded interactive Plotly EDA charts
│   ├── preprocessing.py            # Leakage-free cleaning, RobustScaler & SMOTE
│   ├── models.py                   # Isolation Forest & SMOTE + Random Forest training
│   ├── evaluation.py               # Real-prediction metrics, diagnostic charts & report
│   └── inference.py                # Artifact discovery & batch scoring service
├── tests/                          # Automated unit, UI & integration test suite
├── main.py                         # Unified CLI entrypoint
├── requirements.txt                # Pinned compatible dependency ranges
└── .gitignore                      # Excludes .venv, datasets, models & outputs
```

### System Flow

```mermaid
flowchart LR
    A["dataset/creditcard.csv"] --> B["src/data_loader.py\nSchema & Type Validation"]
    B --> C["src/eda.py & visualizations.py\nEDA Report + Plotly Charts"]
    B --> D["src/preprocessing.py\nDedup + Stratified Split + RobustScaler"]
    D -->|"Unresampled X_train"| E["Isolation Forest\n(Unsupervised)"]
    D -->|"SMOTE Train Split Only"| F["Random Forest\n(Supervised Benchmark)"]
    E --> G["models/isolation_forest.pkl"]
    F --> H["models/random_forest_smote.pkl"]
    D -->|"Untouched X_test, y_test"| I["src/evaluation.py\nMetrics + ROC/PR + Report"]
    G --> I
    H --> I
    G --> J["src/inference.py\nBatch CSV Scoring"]
    H --> J
    J --> K["dashboard/app.py\n6-Page Streamlit UI"]
```

---

## 7. Machine Learning Workflow

1. **Ingestion & Validation:** `load_credit_card_dataset()` validates presence of all 31 columns, numeric integrity, absence of `+/-inf`, and valid `{0, 1}` targets.
2. **Exploratory Data Analysis:** `compute_eda()` computes dimensions, dtypes, missingness, duplicates, summary statistics, class imbalance, amount/time distributions, and correlations with `Class`.
3. **Leakage-Free Cleaning & Splitting:** Exact duplicates are removed prior to splitting (`train_test_split(..., stratify=y, test_size=0.2, random_state=42)`).
4. **Train-Only Imputation & Scaling:** `SimpleImputer(strategy="median")` and `RobustScaler` on `["Time", "Amount"]` are fitted exclusively on `X_train` and applied to `X_test` and live inference batches via `models/preprocessor.joblib`.
5. **Separated Training Branches:** Isolation Forest trains on unresampled `X_train_unsupervised`; Random Forest trains on SMOTE-balanced `(X_train_smote, y_train_smote)`.
6. **Identical Test Evaluation:** Both models predict on the exact same untouched `(X_test, y_test)` split.

---

## 8. Isolation Forest Explanation

**Isolation Forest** (`sklearn.ensemble.IsolationForest`) is an **unsupervised anomaly detection** algorithm. Rather than modeling normal density or requiring fraud labels, it recursively partitions feature space using random feature splits:

- Anomalies are rare and structurally distinct, so they are isolated near tree roots with **shorter average path lengths**.
- `contamination` is derived dynamically from the observed training fraud ratio (clipped to `(0, 0.5]`), and raw predictions are mapped deterministically: `+1` (inlier) → `0` (Legitimate), `-1` (outlier) → `1` (Fraudulent).
- **Important:** Isolation Forest trains strictly on the **unresampled** scaled training feature distribution so real-world anomaly prevalence is preserved.

---

## 9. SMOTE Explanation

**SMOTE** (*Synthetic Minority Over-sampling Technique*, via `imbalanced-learn`) addresses extreme class imbalance for the **supervised Random Forest benchmark**:

- For each minority-class (`Class = 1`) training sample, SMOTE selects k-nearest minority neighbors and synthesizes new feature vectors along the connecting line segments.
- **Leakage Prevention:** SMOTE is applied **only after** stratified splitting and train-only scaling, strictly on `(X_train_scaled, y_train)`. Neither `X_test` nor Isolation Forest inputs are ever oversampled.
- Before/after resampling counts are exported to `outputs/reports/preprocessing_info.json` and `outputs/charts/smote_distribution.png`.

---

## 10. Model Evaluation

`src/evaluation.py` computes all metrics dynamically from real test-set predictions (never hardcoded) and persists a full diagnostic analysis to `outputs/reports/model_evaluation.txt`:

| Evaluation Dimension | Purpose in Fraud Detection |
| :--- | :--- |
| **Precision & Recall** | Measures false-alarm friction (`FP`) vs. fraud capture sensitivity (`FN`) |
| **F1-Score** | Harmonic balance between Precision and Recall |
| **PR-AUC (Average Precision)** | Primary ranking metric under severe class imbalance |
| **ROC-AUC** | Threshold-independent separability across TPR and FPR |
| **Confusion Matrix** | Exact `TN`, `FP`, `FN`, `TP` operational error counts |
| **Accuracy (with Baseline Context)** | Reported alongside naive majority-class accuracy to show why accuracy alone misleads |

Generated interactive Plotly charts in `outputs/charts/`:
- `confusion_matrix_isolation_forest.html` & `confusion_matrix_random_forest.html`
- `roc_curve_comparison.html` & `precision_recall_curve_comparison.html`
- `model_performance_comparison.html` & `precision_vs_recall_comparison.html`

---

## 11. Dashboard Interface & Screenshots

FRAUDGUARD AI provides a 6-page dark-fintech interface (`#080D1B` canvas, `#101A30` sidebar, `#151F35` glass cards, `#3B82F6` primary blue, `#22D3EE` cyan, `#10B981` success, `#EF4444` danger):

| Page | Key Capabilities |
| :--- | :--- |
| **Dashboard** | Hero KPIs (Total, Legitimate, Fraudulent, Detection Rate), distribution & donut charts, recent batch predictions, live model status indicator |
| **Transaction Analytics** | Interactive filters (Class, Amount range, Hour of Day) updating KPIs, histograms, temporal risk curves, and correlation heatmap |
| **Fraud Detection** | CSV uploader, live schema validation, model selector (`Isolation Forest` / `SMOTE + Random Forest`), risk histogram, filterable table & CSV download |
| **Model Performance** | Side-by-side metrics table, confusion matrices, ROC & PR curves, Precision vs Recall error trade-off, and evaluation report download |
| **Dataset Explorer** | Row/column summary, missingness & dtype audit, class balance table, configurable preview slice & CSV export |
| **About Project** | System architecture, ML workflow, Isolation Forest & SMOTE methodology, and operational limitations |

> [!TIP]
> Launch the dashboard locally (`python main.py --dashboard`) after running `python main.py --all` to inspect live interactive views and capture environment-specific screenshots for presentations or portfolios.

---

## 12. Installation Guide

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

### 2. Create and Activate Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 13. Execution Guide

1. **Place Dataset:** Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `dataset/creditcard.csv`.
2. **Run Individual Phases or Full Pipeline:**

```bash
# Check workspace & architecture status
python main.py --status

# Phase 2: Exploratory Data Analysis & Plotly charts
python main.py --eda

# Phase 3: Preprocessing, Stratified Split & SMOTE
python main.py --preprocess

# Phase 4: Train Isolation Forest & SMOTE + Random Forest
python main.py --train

# Phase 5: Evaluate models & generate outputs/reports/model_evaluation.txt
python main.py --evaluate

# Run Phases 2 -> 5 end-to-end in one command
python main.py --all
```

3. **Launch Interactive Dashboard:**

```bash
python main.py --dashboard
```

4. **Run Automated Test Suite:**

```bash
pytest -v
```

---

## 14. Project Limitations

- **Anonymized PCA Features (`V1`–`V28`):** Restricts domain-level feature engineering (e.g., merchant category velocity or device fingerprinting) because original raw attributes are unavailable.
- **Unsupervised False Positives:** Isolation Forest detects statistical outliers regardless of fraud intent, which can flag legitimate high-value or atypical transactions.
- **SMOTE Boundary Interpolation:** Synthetic oversampling in high-dimensional PCA space can introduce minor false-positive overlap near decision boundaries.
- **Static Thresholds & Concept Drift:** Adversarial fraud patterns evolve over time; production use requires threshold calibration and periodic retraining.

---

## 15. Future Improvements

- Cost-sensitive threshold optimization aligned with chargeback vs. manual-review costs.
- Gradient-boosted supervised benchmarks (`XGBoost` / `LightGBM`) with SHAP explainability per flagged transaction.
- FastAPI inference microservice with real-time streaming simulation and drift monitoring.
- Automated CI/CD workflow (GitHub Actions) running `pytest` on every pull request.

---

## 16. Author Information

- **Project:** FRAUDGUARD AI — Intelligent Credit Card Fraud Detection System
- **Author:** `<Your Name>`
- **GitHub:** `https://github.com/<your-username>`
- **Contact:** `<your-email@example.com>`
