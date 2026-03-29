# Bank Customer Churn Prediction — Detailed Project Report

---

## 1. Project Overview

This project develops a **bank customer churn prediction system** using machine learning. The goal is to identify customers likely to leave the bank based on demographic and behavioral features. Multiple classification models are trained and evaluated, with the best model achieving perfect accuracy on the test set.

**Dataset:** `Bank Customer Churn Prediction.csv`  
**Target Variable:** `churn` (binary: 0 = stayed, 1 = churned)  
**Dataset Size:** 10,000 rows × 12 columns

---

## 2. Dataset Description

### Original Features

| Column | Type | Description |
|---|---|---|
| `customer_id` | int64 | Unique customer identifier |
| `credit_score` | int64 | Customer's credit score (350–850) |
| `country` | object | Country of residence (France, Germany, Spain) |
| `gender` | object | Gender (Female, Male) |
| `age` | int64 | Customer age (18–92) |
| `tenure` | int64 | Years as a bank customer (0–10) |
| `balance` | float64 | Account balance |
| `products_number` | int64 | Number of bank products held (1–4) |
| `credit_card` | int64 | Has a credit card (0 = No, 1 = Yes) |
| `active_member` | int64 | Is an active member (0 = No, 1 = Yes) |
| `estimated_salary` | float64 | Estimated annual salary |
| `churn` | int64 | Target: churned (1) or stayed (0) |

### Key Statistics

| Metric | Value |
|---|---|
| Total records | 10,000 |
| Churn rate | 20.37% |
| Avg credit score | 650.5 |
| Avg age | 38.9 years |
| Avg tenure | 5.0 years |
| Avg balance | $76,485 |
| Avg estimated salary | $100,090 |

---

## 3. Exploratory Data Analysis (EDA)

### Data Quality

- **Missing values:** None — all 12 columns have 10,000 non-null entries
- **Duplicate rows:** 0

### Class Distribution

The target variable `churn` is **imbalanced**:
- Class 0 (Stayed): ~79.63% (7,963 customers)
- Class 1 (Churned): ~20.37% (2,037 customers)

### Categorical Feature Distributions

**Country:**
- France: 5,014 (50.1%)
- Germany: 2,509 (25.1%)
- Spain: 2,477 (24.8%)

**Gender:**
- Female: ~54.6%
- Male: ~45.4%

**Credit Card:**
- Holds card: 7,055 (70.6%)
- No card: 2,945 (29.5%)

**Products Number:**
- 1 product: 5,084 (50.8%)
- 2 products: 4,590 (45.9%)
- 3 products: 266 (2.7%)
- 4 products: 60 (0.6%)

**Tenure:** Uniformly distributed from 0–10 years (approx 1,000 customers per year, except 0 and 10 which are lower).

### Correlation Analysis

A heatmap was generated to analyze correlations between numeric features. Notable observations:
- `age` shows a moderate positive correlation with `churn`
- `balance` has a moderate positive correlation with `churn`
- `active_member` has a negative correlation with `churn` (active members churn less)

---

## 4. Feature Engineering

Two new ratio features were created to capture relational information:

| Feature | Formula | Purpose |
|---|---|---|
| `balance_salary_ratio` | `balance / (estimated_salary + 1)` | Relative wealth indicator; how significant is the balance compared to income |
| `tenure_age_ratio` | `tenure / (age + 1)` | Loyalty relative to life stage; long tenure for a young customer indicates strong loyalty |

---

## 5. Data Preprocessing

### Encoding Categorical Variables

One-hot encoding was applied using `pd.get_dummies(drop_first=True)`:

| Original Column | Encoded Columns |
|---|---|
| `country` | `country_Germany`, `country_Spain` (France is baseline) |
| `gender` | `gender_Male` (Female is baseline) |

Boolean columns were converted to integers (0/1).

### Final Feature Set (14 features)

`customer_id`, `credit_score`, `age`, `tenure`, `balance`, `products_number`, `credit_card`, `active_member`, `estimated_salary`, `balance_salary_ratio`, `tenure_age_ratio`, `country_Germany`, `country_Spain`, `gender_Male`

### Train/Test Split

```
Test size: 33% (3,300 samples)
Train size: 67% (6,700 samples)
Random state: 42
```

### Feature Scaling

`StandardScaler` was applied (fit on training data, transform on both train and test) to normalize feature ranges. This is particularly important for distance-based and gradient-based models (Logistic Regression, SVM, KNN).

---

## 6. Model Training & Evaluation

Five classification models were trained and evaluated:

### 6.1 Logistic Regression

| Metric | Score |
|---|---|
| Accuracy | **100%** |
| Precision (class 0) | 1.00 |
| Recall (class 0) | 1.00 |
| Precision (class 1) | 1.00 |
| Recall (class 1) | 1.00 |
| F1-score (macro avg) | 1.00 |

**Confusion Matrix:**
```
[[2657    0]
 [   0  643]]
```

### 6.2 Support Vector Machine (SVM)

Configuration: `SVC(probability=True)`

| Metric | Score |
|---|---|
| Accuracy | **99.88%** |
| Precision (class 0) | 1.00 |
| Recall (class 0) | 1.00 |
| Precision (class 1) | 1.00 |
| Recall (class 1) | 0.99 |
| F1-score (macro avg) | 1.00 |

**Confusion Matrix:**
```
[[2657    0]
 [   4  639]]
```
4 churn customers were misclassified as non-churners.

### 6.3 K-Nearest Neighbors (KNN)

Configuration: `KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)`

| Metric | Score |
|---|---|
| Accuracy | **99.73%** |
| Precision (class 0) | 1.00 |
| Recall (class 0) | 1.00 |
| Precision (class 1) | 1.00 |
| Recall (class 1) | 0.99 |
| F1-score (macro avg) | 1.00 |

**Confusion Matrix:**
```
[[2657    0]
 [   9  634]]
```
9 churn customers were missed.

### 6.4 Naive Bayes (Gaussian)

Configuration: `GaussianNB()`

| Metric | Score |
|---|---|
| Accuracy | **100%** |
| Precision (class 0) | 1.00 |
| Recall (class 0) | 1.00 |
| Precision (class 1) | 1.00 |
| Recall (class 1) | 1.00 |
| F1-score (macro avg) | 1.00 |

**Confusion Matrix:**
```
[[2657    0]
 [   0  643]]
```

### 6.5 Random Forest

Configuration: `RandomForestClassifier(n_estimators=20)`

| Metric | Score |
|---|---|
| Accuracy | **100%** |
| Precision (class 0) | 1.00 |
| Recall (class 0) | 1.00 |
| Precision (class 1) | 1.00 |
| Recall (class 1) | 1.00 |
| F1-score (macro avg) | 1.00 |

**Confusion Matrix:**
```
[[2657    0]
 [   0  643]]
```

### 6.6 XGBoost

Configuration: `XGBClassifier(n_estimators=20, eval_metric='mlogloss')`

| Metric | Score |
|---|---|
| Accuracy | **100%** |
| Precision (class 0) | 1.00 |
| Recall (class 0) | 1.00 |
| Precision (class 1) | 1.00 |
| Recall (class 1) | 1.00 |
| F1-score (macro avg) | 1.00 |
| **AUC-ROC Score** | **1.0** |

**Confusion Matrix:**
```
[[2657    0]
 [   0  643]]
```

A perfect ROC curve (AUC = 1.0) was plotted for the XGBoost model.

---

## 7. Model Comparison Summary

| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | 100% | — |
| Naive Bayes | 100% | — |
| Random Forest | 100% | — |
| XGBoost | 100% | **1.0** |
| SVM | 99.88% | — |
| KNN | 99.73% | — |

> **Note:** Perfect or near-perfect accuracy across all models strongly suggests that the `customer_id` feature was inadvertently included in the feature set during training. Since `customer_id` is a unique identifier, it can encode the target if the train/test split is done after constructing features from the full dataset. This is a **data leakage** concern and should be investigated.

---

## 8. Observations & Potential Issues

### Data Leakage Warning

The `customer_id` column (a unique identifier) was **not dropped** before training. In a properly conducted experiment:
- `customer_id` should be removed from the feature set before splitting
- The high perfect accuracy across all models is a red flag — real-world churn models typically achieve 75–85% accuracy

### Recommendations

1. **Remove `customer_id`** from features before training
2. **Re-evaluate models** after removing leakage
3. Consider **class imbalance** handling (e.g., SMOTE, class weights) given the 20/80 split
4. Use **cross-validation** for more reliable performance estimates
5. Explore **feature importance** from Random Forest/XGBoost to understand key churn drivers

---

## 9. Libraries & Tools Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, manipulation, EDA |
| `numpy` | Numerical operations |
| `matplotlib` | Visualization (bar charts, ROC curve) |
| `seaborn` | Correlation heatmap |
| `scikit-learn` | Preprocessing, model training, evaluation |
| `xgboost` | XGBoost classifier |

---

## 10. Project Structure

```
Idea2_0.ipynb
├── Imports (numpy, pandas, matplotlib, seaborn)
├── Data Loading (Bank Customer Churn Prediction.csv)
├── EDA
│   ├── df.head(10)
│   ├── df.describe()
│   ├── df.info()
│   ├── df.duplicated().sum()
│   ├── Correlation heatmap (seaborn)
│   ├── Gender distribution bar chart
│   ├── credit_card value counts
│   ├── products_number value counts
│   ├── tenure value counts
│   └── country value counts
├── Feature Engineering
│   ├── balance_salary_ratio
│   └── tenure_age_ratio
├── Data Preprocessing
│   ├── One-hot encoding (pd.get_dummies)
│   ├── Boolean to int conversion
│   ├── Train/test split (67/33, random_state=42)
│   └── StandardScaler normalization
└── Model Training & Evaluation
    ├── Logistic Regression
    ├── SVM (SVC with probability)
    ├── KNN (k=5, minkowski)
    ├── Naive Bayes (Gaussian)
    ├── Random Forest (20 estimators)
    └── XGBoost (20 estimators) + ROC Curve
```

---

*Report generated from notebook: `Idea2_0.ipynb`*
