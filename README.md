<h1 align="center">Team Analytics Avengers</h1>

# Telecom Customer Churn Analysis

Supervised binary classification pipeline using **Logistic Regression** to predict telecom subscriber churn (`Churn = 1`) vs. retention (`Churn = 0`), optimize the decision threshold for proactive retention, and quantify feature-level churn drivers via log-odds coefficients.

---

## Key Results

| Metric | Baseline (`threshold = 0.50`) | Tuned Cutoff (`threshold = 0.2573`, Youden's J) |
| :--- | :---: | :---: |
| **Accuracy** | `0.8045` | `0.7242` |
| **Precision** | `0.6505` | `0.4887` |
| **Recall (Churners)** | `0.5722` | `0.8102` |
| **F1-Score** | `0.6088` | `0.6097` |

- **ROC-AUC:** `0.8506` (Train) · `0.8361` (Test)
- **Why tune the threshold?** Acquiring a new customer is typically 5–7× more expensive than retaining an existing one. Lowering the probability cutoff from `0.50` to `0.2573` boosts churner recall from **57.2%** to **81.0%** so retention teams catch far more at-risk subscribers early.

---

## Top Churn Drivers & Protective Factors

From the fitted `LogisticRegression` log-odds coefficients and odds ratios ($\exp(\beta)$):

| Positive Risk Drivers (Increase Churn Odds) | Coef ($\beta$) | Odds Ratio | Protective Factors (Decrease Churn Odds) | Coef ($\beta$) | Odds Ratio |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `InternetService_Fiber optic` | `+1.1217` | `3.07` | `tenure` | `-1.3558` | `0.26` |
| `TotalCharges` | `+0.6418` | `1.90` | `Contract_Two year` | `-1.3512` | `0.26` |
| `PaymentMethod_Electronic check` | `+0.3863` | `1.47` | `Contract_One year` | `-0.7435` | `0.48` |
| `StreamingTV_Yes` | `+0.3749` | `1.45` | `PhoneService` | `-0.5229` | `0.59` |
| `MultipleLines_Yes` | `+0.3627` | `1.44` | `OnlineSecurity_Yes` | `-0.3708` | `0.69` |
| `StreamingMovies_Yes` | `+0.3476` | `1.42` | `TechSupport_Yes` | `-0.3297` | `0.72` |

---

## Project Structure

```text
.
├── customer_churn_prediction.ipynb   # End-to-end EDA, preprocessing, modeling, ROC tuning & interpretability
├── data/
│   ├── customer_data.csv             # Demographics (7,043 × 5)
│   ├── internet_data.csv             # Core & add-on services (7,043 × 9)
│   └── churn_data.csv                # Tenure, contract, billing & Churn target (7,043 × 9)
├── .gitignore
└── README.md
```

---

## Pipeline Overview

1. **Data Integration:** Inner-join the three subscriber tables on `customerID` → `(7043, 21)` with `0` duplicate IDs (`26.54%` overall churn rate).
2. **Exploratory Data Analysis:** Churn breakdowns across demographics, tenure/contract lifecycle, payment methods, core & value-added services, and billing metrics.
3. **Preprocessing & Feature Engineering:**
   - Index on `customerID` to prevent leakage from arbitrary identifiers.
   - Coerce `TotalCharges` to numeric and drop `11` rows with `tenure == 0` and blank `TotalCharges` → `(7032, 20)`.
   - Binary-encode `Yes/No` & `gender` fields; one-hot encode multi-category features (`drop_first=True`) → `30` features.
   - Stratified `80/20` split (`5,625` train / `1,407` test) and `StandardScaler` fit strictly on training continuous features (`tenure`, `MonthlyCharges`, `TotalCharges`).
4. **Modeling & Threshold Optimization:** Fit `LogisticRegression(max_iter=1000, random_state=42)`, plot ROC curves, and select the optimal cutoff via Youden's $J = \text{TPR} - \text{FPR}$ on training probabilities.
5. **Evaluation & Interpretability:** Compare default vs. tuned confusion matrices and visualize top positive/negative log-odds coefficients.

---

## Quickstart

```bash
git clone https://github.com/Stellar-Prex/Customer-Churn-Analysis.git
cd Customer-Churn-Analysis

python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

jupyter notebook customer_churn_prediction.ipynb
```
