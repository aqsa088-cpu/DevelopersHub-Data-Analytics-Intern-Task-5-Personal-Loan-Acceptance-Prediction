# 🏦 Personal Loan Acceptance Prediction

## 📌 Task Objective

The goal of this project is to analyze a **bank marketing campaign dataset** (`bank.csv`) and build Machine Learning models to:

1. **Predict whether a customer will subscribe to a term deposit** (binary classification)
2. **Predict whether a customer will accept a personal loan offer** (binary classification)
3. **Identify customer segments** most likely to respond positively to bank offers

This is a **classification problem** where we use customer demographics, financial profile, and campaign interaction data to predict loan and deposit acceptance behavior.

---

## 📋 Dataset Features

| Feature | Description |
|---------|-------------|
| `age` | Age of the customer |
| `job` | Type of job (blue-collar, management, etc.) |
| `marital` | Marital status (married, single, divorced) |
| `education` | Education level (primary, secondary, tertiary) |
| `default` | Has credit in default? (yes/no) |
| `balance` | Average yearly balance (euros) |
| `housing` | Has housing loan? (yes/no) |
| `loan` | Has personal loan? **(target variable)** |
| `contact` | Contact communication type |
| `month` | Last contact month |
| `duration` | Last contact duration (seconds) |
| `campaign` | Number of contacts during campaign |
| `pdays` | Days since last contact from previous campaign |
| `poutcome` | Outcome of previous marketing campaign |
| `deposit` | Subscribed to term deposit? (yes/no) |

---

## 🛠️ Approach

### 1. Data Loading & Exploration
- Loaded the dataset using `pandas`
- Inspected shape, data types, and descriptive statistics
- Checked for missing values and data quality issues

### 2. Data Preprocessing
- Applied **One-Hot Encoding** on all categorical features (job, marital, education, contact, month, poutcome)
- Used `drop_first=True` to avoid multicollinearity
- Replaced `-1` in `pdays` column with `999` (indicating no prior contact) for meaningful numerical representation
- Applied **StandardScaler** on numerical features (age, balance, duration, campaign, pdays, previous)

### 3. Exploratory Data Analysis (EDA)
- Visualized distribution of `age`, `job`, and `marital status`
- Analyzed deposit acceptance rates by:
  - Job category (Blue-Collar vs Others)
  - Marital status
  - Education level
  - Housing loan status
  - Personal loan status
  - Contact method
  - Month of contact
  - Previous campaign outcome (`poutcome`)

### 4. Model 1 — Term Deposit Prediction
- **Target variable:** `deposit_yes`
- Trained Logistic Regression (unscaled) as initial baseline
- Retrained with **StandardScaler** applied to numerical features
- Evaluated using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix

### 5. Model 2 — Personal Loan Prediction
- **Target variable:** `loan_yes`
- Dropped temporary segmentation columns and previous target
- Applied fresh StandardScaler for this model
- Trained **Logistic Regression** with scaled features
- Evaluated using the same classification metrics

---

## 📊 Results & Insights

### Model Performance

| Model | Target | Accuracy | Notes |
|-------|--------|----------|-------|
| Logistic Regression (unscaled) | Term Deposit | ~80% | Baseline |
| Logistic Regression (scaled) | Term Deposit | **~80–82% ✅** | Improved convergence |
| Logistic Regression (scaled) | Personal Loan | **~85–87% ✅** | High class imbalance handled |

> *Feature scaling improved model convergence and slightly boosted performance.*

---

### 🔑 Key Insights from Customer Segmentation

1. **Previous campaign success is the strongest signal** — Customers where `poutcome = success` have significantly higher acceptance rates for new offers.

2. **Contact method matters** — Customers contacted via **cellular** are more likely to subscribe to a term deposit compared to telephone or unknown methods.

3. **Single customers accept more** — Single individuals show a higher deposit acceptance rate compared to married or divorced customers.

4. **Blue-collar workers are less likely** to subscribe to term deposits compared to other job categories.

5. **Tertiary-educated customers** respond more positively to bank marketing offers.

6. **Customers without housing or personal loans** are more likely to accept new financial products.

7. **Month of contact influences outcomes** — Certain months (March, September, October, December) show notably higher acceptance rates.

8. **Personal loan prediction is harder** due to class imbalance (most customers don't have personal loans), making Precision and Recall more important metrics than Accuracy.

---

## 🧰 Tools & Libraries

- **Python**
- `pandas` — Data manipulation
- `matplotlib` & `seaborn` — Data visualization
- `scikit-learn` — Preprocessing, model building & evaluation

---

## 🚀 How to Run

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install pandas matplotlib seaborn scikit-learn
   ```
3. Open the notebook:
   ```bash
   jupyter notebook Personal_Loan_Acceptance_Prediction.ipynb
   ```
4. Run all cells in order

---

*Project completed as part of DevelopersHub Internship Program*
