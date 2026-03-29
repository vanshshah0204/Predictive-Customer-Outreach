# Bank Customer Churn Prediction

A machine learning project to predict which bank customers are likely to churn (leave the bank), using demographic and account-level features.

---

## Overview

This notebook (`Idea2_0.ipynb`) implements a full ML pipeline:
- Exploratory Data Analysis (EDA)
- Feature engineering
- Data preprocessing and encoding
- Training and evaluating 6 classification models
- ROC curve visualization

---

## Dataset

**File:** `Bank Customer Churn Prediction.csv`  
**Rows:** 10,000 customers  
**Features:** 12 columns (11 features + 1 target)

| Column | Description |
|---|---|
| `customer_id` | Unique customer ID |
| `credit_score` | Credit score (350–850) |
| `country` | France / Germany / Spain |
| `gender` | Female / Male |
| `age` | Customer age |
| `tenure` | Years with the bank (0–10) |
| `balance` | Account balance |
| `products_number` | Number of bank products (1–4) |
| `credit_card` | Has credit card (0/1) |
| `active_member` | Is active member (0/1) |
| `estimated_salary` | Estimated annual salary |
| `churn` | **Target** — churned (1) or stayed (0) |

**Churn rate:** ~20.4%

---

## Requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

---

## Project Pipeline

### 1. EDA
- Inspect shape, dtypes, missing values, and duplicates
- Statistical summary (`df.describe()`)
- Correlation heatmap (seaborn)
- Value counts for categorical features

### 2. Feature Engineering
Two ratio features are derived:
```python
df['balance_salary_ratio'] = df['balance'] / (df['estimated_salary'] + 1)
df['tenure_age_ratio']     = df['tenure'] / (df['age'] + 1)
```

### 3. Preprocessing
```python
# One-hot encoding (drop_first=True avoids multicollinearity)
df_encode = pd.get_dummies(df, drop_first=True)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)
```

### 4. Models Trained

| Model | Accuracy |
|---|---|
| Logistic Regression | 100% |
| Support Vector Machine (SVM) | 99.88% |
| K-Nearest Neighbors (KNN, k=5) | 99.73% |
| Naive Bayes (Gaussian) | 100% |
| Random Forest (20 estimators) | 100% |
| **XGBoost (20 estimators)** | **100% / AUC 1.0** |

### 5. Evaluation Metrics
- Accuracy Score
- Classification Report (Precision, Recall, F1)
- Confusion Matrix
- ROC Curve + AUC Score (for XGBoost)

---

## Usage

1. Clone or download the repository
2. Place `Bank Customer Churn Prediction.csv` in the same directory as the notebook
3. Install dependencies (see Requirements)
4. Open `Idea2_0.ipynb` in Jupyter and run all cells

```bash
jupyter notebook Idea2_0.ipynb
```

---

## Important Note: Data Leakage

The `customer_id` column (a unique row identifier) is currently **included** in the feature set. This likely causes inflated accuracy scores. For a real-world use case:

```python
# Remove customer_id before training
X = df_encode.drop(columns=['churn', 'customer_id'])
```

After removing `customer_id`, re-run the pipeline to obtain realistic performance estimates.

---

## File Structure

```
.
├── Idea2_0.ipynb                    # Main notebook
├── Bank Customer Churn Prediction.csv  # Dataset (required)
└── README.md                        # This file
```

---

## Key Insights

- **Age** and **balance** are positively correlated with churn
- **Active membership** is negatively correlated with churn
- Customers from **Germany** have a higher churn rate than France/Spain
- Most customers hold **1 or 2 products**; those with 3–4 products are rare but tend to churn more

---

## License

This project is for educational purposes.
