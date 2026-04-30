
#  🏦 Loan Approval Prediction — Machine Learning Pipeline

An end-to-end machine learning project that predicts loan approval outcomes using Logistic Regression, XGBoost, and LightGBM — from raw data ingestion through to model evaluation.

## 📌 Project Overview
Financial institutions process thousands of loan applications every year. This project builds a robust, automated ML pipeline to predict whether a loan will be Approved or Rejected based on applicant financial profiles and asset information.


## 🗂️ Project Structures
Machine learning project-Loan approval prediction/
│
├── load datasets/
│   └── loan_approval_dataset.csv       # Raw dataset
│
├── Loan_Approval_Analytics.ipynb       # Main analysis notebook
├── ML_project details.ipynb            # Project planning & documentation
├── loan_approval_prediction.pkl        # Saved model (after training)
└── README.md                           # Project documentation



## 🔄 ML Pipeline Workflow

| Step | Phase | Description | Key Functions |
|------|-------|-------------|---------------|
| 01 | **Data Ingestion & Cleaning** | Importing the dataset, handling invisible whitespaces, and standardizing column names | `.read_csv()`, `.str.replace()`, `.strip()` |
| 02 | **Exploratory Data Analysis** | Automated distribution checks (Countplots & Histograms) and identifying key correlations | `sns.countplot()`, `sns.heatmap()` |
| 03 | **Data Preprocessing** | Encoding categorical variables and standardizing numerical features | `ColumnTransformer()`, `OneHotEncoder()` |
| 04 | **Model Training & Evaluation** | Benchmarking Logistic Regression, XGBoost, and LightGBM with Confusion Matrices | `accuracy_score()`, `confusion_matrix()` |

## 📊 Dataset Description

**Source:** `loan_approval_dataset.csv`  
**Records:** 4,269 loan applications

| Column | Type | Description |
|--------|------|-------------|
| `loan_id` | int | Unique loan identifier |
| `no_of_dependents` | int | Number of dependents (0–5) |
| `education` | categorical | Graduate / Not Graduate |
| `self_employed` | categorical | Yes / No |
| `income_annum` | float | Annual income of applicant |
| `loan_amount` | float | Requested loan amount |
| `loan_term` | int | Loan term in years (2–20) |
| `cibil_score` | int | Credit score (300–900) |
| `residential_assets_value` | float | Value of residential assets |
| `commercial_assets_value` | float | Value of commercial assets |
| `luxury_assets_value` | float | Value of luxury assets |
| `bank_asset_value` | float | Value of bank assets |
| `loan_status` | categorical | **Target** — Approved / Rejected |

### 📈 Statistical Summary

| Statistic | loan_id | no_of_dependents | income_annum | loan_amount | loan_term | cibil_score | residential_assets_value | commercial_assets_value | luxury_assets_value | bank_asset_value |
|-----------|---------|-----------------|--------------|-------------|-----------|-------------|--------------------------|------------------------|-------------------|-----------------|
| count | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 |
| mean | 2135.00 | 2.50 | 5,059,123.92 | 15,133,450.46 | 10.90 | 599.94 | 7,472,616.54 | 4,973,155.31 | 15,126,305.93 | 4,976,692.43 |
| std | 1232.50 | 1.70 | 2,806,839.83 | 9,043,362.98 | 5.71 | 172.43 | 6,503,636.59 | 4,388,966.09 | 9,103,753.67 | 3,250,185.31 |
| min | 1.00 | 0.00 | 200,000.00 | 300,000.00 | 2.00 | 300.00 | -100,000.00 | 0.00 | 300,000.00 | 0.00 |
| 25% | 1068.00 | 1.00 | 2,700,000.00 | 7,700,000.00 | 6.00 | 453.00 | 2,200,000.00 | 1,300,000.00 | 7,500,000.00 | 2,300,000.00 |
| 50% | 2135.00 | 3.00 | 5,100,000.00 | 14,500,000.00 | 10.00 | 600.00 | 5,600,000.00 | 3,700,000.00 | 14,600,000.00 | 4,600,000.00 |
| 75% | 3202.00 | 4.00 | 7,500,000.00 | 21,500,000.00 | 16.00 | 748.00 | 11,300,000.00 | 7,600,000.00 | 21,700,000.00 | 7,100,000.00 |
| max | 4269.00 | 5.00 | 9,900,000.00 | 39,500,000.00 | 20.00 | 900.00 | 29,100,000.00 | 19,400,000.00 | 39,200,000.00 | 14,700,000.00 |


### 1️⃣ Categorical Feature Distributions (Countplots)

Understanding the spread of categorical features helps identify class imbalance 
and patterns in the data. Each bar is annotated with its exact count for clarity.
Key columns explored include `loan_status`, `education`, `self_employed`, and 
`no_of_dependents` — giving a quick snapshot of the applicant demographics 
and target variable balance.

![Countplot Distributions](images/countplot_distributions.png)

<details>
<summary>📂 View Code</summary>

```python
sns.set_style("darkgrid")

fig, axes = plt.subplots(3, 2, figsize=(14, 12))
axes = axes.flatten()

for i, col in enumerate(cols_for_count):
    ax = sns.countplot(
        data=df,
        x=col,
        ax=axes[i],
        palette="Set2")
    
    axes[i].set_title(f"{col} Distribution", fontsize=12, weight="bold")
    axes[i].tick_params(axis='x', rotation=30)

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            f"{int(height)}",
            (p.get_x() + p.get_width() / 2., height),
            ha="center",
            va="bottom",
            fontsize=9)

if len(cols_for_count) < len(axes):
    for j in range(len(cols_for_count), len(axes)):
        fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("images/countplot_distributions.png", dpi=150, bbox_inches="tight")
plt.show()
```

</details>

### 2️⃣ Numerical Feature Distributions (Histograms + KDE)

Each numerical feature is plotted as a histogram with a KDE (Kernel Density Estimate) 
curve overlay using the `cividis` color palette. This helps identify the shape, spread, 
and skewness of each variable — key indicators for understanding data behavior before 
modelling. Features like `income_annum`, `loan_amount`, and asset values show right-skewed 
distributions, while `cibil_score` appears more uniformly spread across applicants.

![Histogram Distributions](images/histograms.png)

<details>
<summary>📂 View Code</summary>

```python
sns.set_style("whitegrid")

fig, axes = plt.subplots(7, 2, figsize=(15, 20))
axes = axes.flatten()

palette = sns.color_palette("cividis", n_colors=len(cols_for_hist))

for i, col in enumerate(cols_for_hist):
    ax = sns.histplot(
        data=df,
        x=col,
        ax=axes[i],
        bins=20,
        kde=True,
        color=palette[i])
    
    axes[i].set_title(f"{col} Distribution", fontsize=12, weight="bold")
    axes[i].set_ylabel("Frequency")

if len(cols_for_hist) < len(axes):
    for j in range(len(cols_for_hist), len(axes)):
        fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("images/histograms.png", dpi=150, bbox_inches="tight")
plt.show()
```

</details>

### 3️⃣ Asset Values & CIBIL Score vs Annual Income (Scatter + Regression)

Each scatter plot explores how key financial features — `cibil_score`, 
`residential_assets_value`, `commercial_assets_value`, `luxury_assets_value`, 
and `bank_asset_value` — correlate with an applicant's annual income. Points are 
colored by `loan_status` (Approved vs Rejected) and a red regression line captures 
the general trend. Higher CIBIL scores and asset values tend to align with approved 
loans, reinforcing their importance as predictive features.

![Scatter Income vs Assets](images/scatter_income_vs_assets.png)

<details>
<summary>📂 View Code</summary>

```python
custom_palette = ["#005F73", "#E9D8A6"]

plt.figure(figsize=(18, 20))
plt.subplots_adjust(hspace=0.4, wspace=0.3)

features = [
    "cibil_score", 
    "residential_assets_value", 
    "commercial_assets_value", 
    "luxury_assets_value", 
    "bank_asset_value"
]

for i, col in enumerate(features, 1):
    plt.subplot(3, 2, i)
    
    sns.scatterplot(
        x=col, 
        y="income_annum", 
        hue="loan_status", 
        palette=custom_palette, 
        data=df, 
        alpha=0.5, 
        s=80, 
        edgecolor="white",
        linewidth=0.5
    )
    
    sns.regplot(
        x=col, 
        y="income_annum", 
        data=df, 
        scatter=False, 
        color="#B22222", 
        line_kws={"linewidth": 4, "label": "General Trend"}
    )
    
    clean_title = col.replace('_', ' ').title()
    plt.title(f"Correlation: {clean_title} vs Income", fontsize=15, fontweight='bold')
    plt.xlabel(clean_title, fontsize=12)
    plt.ylabel("Annual Income", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.2)
    plt.legend(title="Loan Status", loc="upper left")

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("images/scatter_income_vs_assets.png", dpi=150, bbox_inches="tight")
plt.show()
```

</details>

### 4️⃣ Loan Amount vs Annual Income (by Loan Status, Education & Employment)

These scatter plots examine how `loan_amount` relates to `income_annum` across 
three different applicant segments — `loan_status`, `education`, and `self_employed`. 
The two-tone palette makes it easy to spot clustering patterns between groups. 
Notably, income and loan amount show a broadly positive relationship regardless 
of education level or employment type, suggesting both groups apply for similarly 
sized loans relative to their income.

![Scatter Loan Amount vs Income](images/scatter_loan_amount_vs_income.png)

<details>
<summary>📂 View Code</summary>

```python
custom_palette = ["#264653", "#E76F51"]

plt.figure(figsize=(13, 9))

hue_columns = ["loan_status", "education", "self_employed"]

for i, column in enumerate(hue_columns, 1):
    plt.subplot(2, 2, i)
    
    sns.scatterplot(
        x="loan_amount", 
        y="income_annum", 
        hue=column, 
        palette=custom_palette, 
        data=df,
        alpha=0.7,
        edgecolor="white",
        s=80
    )
    
    clean_title = column.replace('_', ' ').title()
    plt.title(f"Loan Amount vs Annual Income by {clean_title}", fontsize=12, fontweight='bold')
    plt.xlabel("Loan Amount")
    plt.ylabel("Annual Income")
    plt.grid(True, linestyle='--', alpha=0.2)
    plt.legend(title=clean_title, loc="upper left")

plt.tight_layout()
plt.savefig("images/scatter_loan_amount_vs_income.png", dpi=150, bbox_inches="tight")
plt.show()
```

</details>

### 5️⃣ Correlation Heatmap

The correlation matrix reveals linear relationships between all numerical features. 
`loan_amount`, `luxury_assets_value`, `residential_assets_value`, `commercial_assets_value`, 
and `bank_asset_value` show strong positive correlations with each other and with 
`income_annum` — suggesting that wealthier applicants tend to request larger loans 
and hold more assets across all categories. `cibil_score`, `loan_term`, and 
`no_of_dependents` show near-zero correlation with other features, indicating they 
contribute independent predictive signal to the model.

![Correlation Heatmap](images/correlation_heatmap.png)

<details>
<summary>📂 View Code</summary>

```python
sns.set_style("white")

num_df = df.select_dtypes(include="number")

corr = num_df.corr()

plt.figure(figsize=(10,9))

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="mako",
    linewidths=0.5,
    square=True,
    cbar_kws={"shrink": 0.8}
)

plt.title("Correlation Matrix", fontsize=14, weight="bold")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
```

</details>

## 🤖 Modeling & Prediction

Three classification models were trained and evaluated on the preprocessed dataset 
to predict loan approval outcomes. Each model was benchmarked against the same 
train/test split to ensure a fair comparison.

---

### 1️⃣ Logistic Regression

A linear baseline classifier used to establish a performance benchmark. Despite its 
simplicity, Logistic Regression provides interpretable coefficients and works well 
when features have been properly scaled — making it a reliable starting point before 
moving to more complex models.

![Logistic Regression Confusion Matrix](images/lr_confusion_matrix.png)

<details>
<summary>📂 View Code</summary>

```python
# paste your Logistic Regression code here
```

</details>

---

### 2️⃣ XGBoost

A gradient boosted tree model that handles non-linear relationships and feature 
interactions effectively. XGBoost is robust to outliers and performs well on 
structured/tabular data — making it a strong candidate for financial prediction tasks 
like loan approval where feature relationships are complex.

![XGBoost Confusion Matrix](images/xgb_confusion_matrix.png)
![XGBoost Feature Importance](images/xgb_feature_importance.png)

<details>
<summary>📂 View Code</summary>

```python
# paste your XGBoost code here
```

</details>

---

### 3️⃣ LightGBM

A fast, memory-efficient gradient boosting framework that uses leaf-wise tree growth 
for higher accuracy. LightGBM excels on large datasets and handles categorical 
features natively — making it particularly well suited to this loan approval dataset 
with its mix of numerical and categorical inputs.

![LightGBM Confusion Matrix](images/lgbm_confusion_matrix.png)
![LightGBM Feature Importance](images/lgbm_feature_importance.png)

<details>
<summary>📂 View Code</summary>

```python
# paste your LightGBM code here
```

</details>

---

### 📊 Model Evaluation

Each model was assessed using the following metrics to give a comprehensive view 
of predictive performance beyond simple accuracy:

| Metric | Purpose |
|--------|---------|
| **Accuracy Score** | Overall percentage of correct predictions |
| **Confusion Matrix** | Breakdown of True/False Positives and Negatives |
| **Classification Report** | Precision, Recall, and F1-Score per class |
| **ROC Curve** | Trade-off between sensitivity and specificity |
| **Feature Importance** | Which features drove each model's predictions |

![ROC Curve Comparison](images/roc_curve.png)

<details>
<summary>📂 View Code</summary>

```python
# paste your evaluation code here
```

</details>

## 🤖 Modeling & Prediction

### ⚙️ Data Preparation & Preprocessing

Before training, the dataset is cleaned and split into features and target. 
Whitespace is stripped from string columns, `loan_status` is encoded as binary 
(Approved = 1, Rejected = 0), and an 80/20 stratified train/test split is applied 
to preserve class balance. Numerical features are scaled using `StandardScaler` and 
categorical features are one-hot encoded using `OneHotEncoder` — all handled 
seamlessly via `ColumnTransformer`.

<details>
<summary>📂 View Code</summary>

```python
# Strip whitespace from string columns
df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

# Features and target
X = df.drop(columns=["loan_id", "loan_status"])
y = df["loan_status"].map({"Approved": 1, "Rejected": 0})

# Train/test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=70, stratify=y)

# Preprocessing pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric_features = [
    "no_of_dependents", "income_annum", "loan_amount",
    "loan_term", "cibil_score", "residential_assets_value",
    "commercial_assets_value", "luxury_assets_value", "bank_asset_value"
]
categorical_features = ["education", "self_employed"]

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(drop="first"), categorical_features)
])

X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed  = preprocessor.transform(X_test)
```

</details>

---

### 1️⃣ Model Training

Three classification models are benchmarked on the same train/test split to 
ensure a fair comparison. `LogisticRegression` serves as a linear baseline, 
while `XGBClassifier` and `LGBMClassifier` bring gradient boosting power to 
capture complex, non-linear patterns in the data.

<details>
<summary>📂 View Code</summary>

```python
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "LightGBM": LGBMClassifier(verbose=-1, random_state=42)
}
```

</details>

---

### 2️⃣ Accuracy Scores & Confusion Matrices

Each model is evaluated on the held-out test set. Confusion matrices reveal how 
well each model distinguishes between approved and rejected applicants — showing 
the exact count of True Positives, True Negatives, False Positives, and False 
Negatives. XGBoost and LightGBM significantly outperform Logistic Regression, 
with fewer misclassifications across both classes.

![Confusion Matrices](images/confusion_matrices.png)

<details>
<summary>📂 View Code</summary>

```python
from sklearn.metrics import accuracy_score, confusion_matrix

accuracies = {}
conf_matrices = {}

for name, model in models.items():
    model.fit(X_train_transformed, y_train)
    y_pred = model.predict(X_test_transformed)
    accuracies[name] = accuracy_score(y_test, y_pred)
    conf_matrices[name] = confusion_matrix(y_test, y_pred)

print("\n" + "="*40)
print(f"{'MODEL':<25} | {'ACCURACY':<10}")
print("-"*40)
for name, acc in accuracies.items():
    print(f"{name:<25} | {acc:.4f}")
print("="*40)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
custom_cm_palette = sns.light_palette("#005F73", as_cmap=True)

for i, (name, matrix) in enumerate(conf_matrices.items()):
    sns.heatmap(matrix, annot=True, fmt='d', cmap=custom_cm_palette,
                ax=axes[i], cbar=False)
    axes[i].set_title(f"Confusion Matrix: {name}", fontsize=14, fontweight='bold')
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")
    axes[i].set_xticklabels(['Rejected', 'Approved'])
    axes[i].set_yticklabels(['Rejected', 'Approved'])

plt.tight_layout()
plt.savefig("images/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()
```

</details>

## ⚙️ Data Preprocessing

Before training, the raw data goes through a structured preprocessing pipeline 
to ensure all features are in the right format and scale for machine learning.

The target column `loan_status` is binary encoded (Approved = 1, Rejected = 0) 
and the dataset is split into an 80/20 stratified train/test split — preserving 
the original class ratio across both sets. Numerical features are standardized 
using `StandardScaler` and categorical features are one-hot encoded using 
`OneHotEncoder`, both applied through a single `ColumnTransformer` pipeline.

<details>
<summary>📂 View Code</summary>

```python
# Strip whitespace from string columns
df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

# Features and target
X = df.drop(columns=["loan_id", "loan_status"])
y = df["loan_status"].map({"Approved": 1, "Rejected": 0})

# Train/test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=70, stratify=y)

# Preprocessing pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric_features = [
    "no_of_dependents", "income_annum", "loan_amount",
    "loan_term", "cibil_score", "residential_assets_value",
    "commercial_assets_value", "luxury_assets_value", "bank_asset_value"
]
categorical_features = ["education", "self_employed"]

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(drop="first"), categorical_features)
])

X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed  = preprocessor.transform(X_test)
```

</details>

---

## 🤖 Models Benchmarked

Three classification models are trained and evaluated on the same train/test 
split for a fair comparison. Each model brings a different approach — from 
linear decision boundaries to powerful gradient boosting ensembles.

| Model | Type | Key Parameters |
|-------|------|----------------|
| **Logistic Regression** | Linear Classifier | `max_iter=1000`, `random_state=42` |
| **XGBoost** | Gradient Boosted Trees | `eval_metric='logloss'`, `random_state=42` |
| **LightGBM** | Gradient Boosted Trees | `verbose=-1`, `random_state=42` |

<details>
<summary>📂 View Code</summary>

```python
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    ),
    "LightGBM": LGBMClassifier(
        verbose=-1,
        random_state=42
    )
}
```

</details>

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading, cleaning, and manipulation |
| `numpy` | Numerical operations and array handling |
| `matplotlib` | Base plotting and figure management |
| `seaborn` | Statistical visualizations (countplots, heatmaps, scatter plots) |
| `scikit-learn` | Preprocessing, train/test split, Logistic Regression, and evaluation metrics |
| `xgboost` | XGBoost gradient boosted classifier |
| `lightgbm` | LightGBM fast gradient boosted classifier |

---

## 🔍 Key Insights from EDA

- **CIBIL score** is the strongest individual predictor — applicants with higher 
  credit scores are significantly more likely to be approved
- **Asset values** (residential, commercial, luxury, and bank) are strongly 
  correlated with each other and with `income_annum`, suggesting wealthier 
  applicants hold assets across multiple categories
- **Loan amount** scales closely with income — applicants tend to request amounts 
  proportional to their earnings regardless of education or employment type
- **Education and self-employment** show relatively balanced distributions, 
  indicating neither group is significantly disadvantaged in approval rates
- **Loan term and number of dependents** show near-zero correlation with other 
  features, meaning they contribute independent predictive signal to the model
- **Negative residential asset values** exist in the dataset (min = -100,000), 
  flagging potential data quality issues worth monitoring in production