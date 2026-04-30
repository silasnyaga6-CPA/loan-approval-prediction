# Machine Learning Project  | Loan Approval Prediction using Python | End-to-End ML Project



\## 📌 Project Overview

Financial institutions process thousands of loan applications every year. This project builds a robust, automated ML pipeline to predict whether a loan will be Approved or Rejected based on applicant financial profiles and asset information.





\## 🗂️ Project Structures

Machine learning project-Loan approval prediction/

│

├── load datasets/

│   └── loan\_approval\_dataset.csv       # Raw dataset

│

├── Loan\_Approval\_Analytics.ipynb       # Main analysis notebook

├── ML\_project details.ipynb            # Project planning \& documentation

├── loan\_approval\_prediction.pkl        # Saved model (after training)

└── README.md                           # Project documentation







\## 🔄 ML Pipeline Workflow



| Step | Phase | Description | Key Functions |

|------|-------|-------------|---------------|

| 01 | \*\*Data Ingestion \& Cleaning\*\* | Importing the dataset, handling invisible whitespaces, and standardizing column names | `.read\_csv()`, `.str.replace()`, `.strip()` |

| 02 | \*\*Exploratory Data Analysis\*\* | Automated distribution checks (Countplots \& Histograms) and identifying key correlations | `sns.countplot()`, `sns.heatmap()` |

| 03 | \*\*Data Preprocessing\*\* | Encoding categorical variables and standardizing numerical features | `ColumnTransformer()`, `OneHotEncoder()` |

| 04 | \*\*Model Training \& Evaluation\*\* | Benchmarking Logistic Regression, XGBoost, and LightGBM with Confusion Matrices | `accuracy\_score()`, `confusion\_matrix()` |



\## 📊 Dataset Description



\*\*Source:\*\* `loan\_approval\_dataset.csv`  

\*\*Records:\*\* 4,269 loan applications



| Column | Type | Description |

|--------|------|-------------|

| `loan\_id` | int | Unique loan identifier |

| `no\_of\_dependents` | int | Number of dependents (0–5) |

| `education` | categorical | Graduate / Not Graduate |

| `self\_employed` | categorical | Yes / No |

| `income\_annum` | float | Annual income of applicant |

| `loan\_amount` | float | Requested loan amount |

| `loan\_term` | int | Loan term in years (2–20) |

| `cibil\_score` | int | Credit score (300–900) |

| `residential\_assets\_value` | float | Value of residential assets |

| `commercial\_assets\_value` | float | Value of commercial assets |

| `luxury\_assets\_value` | float | Value of luxury assets |

| `bank\_asset\_value` | float | Value of bank assets |

| `loan\_status` | categorical | \*\*Target\*\* — Approved / Rejected |



\### 📈 Statistical Summary



| Statistic | loan\_id | no\_of\_dependents | income\_annum | loan\_amount | loan\_term | cibil\_score | residential\_assets\_value | commercial\_assets\_value | luxury\_assets\_value | bank\_asset\_value |

|-----------|---------|-----------------|--------------|-------------|-----------|-------------|--------------------------|------------------------|-------------------|-----------------|

| count | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 | 4269.00 |

| mean | 2135.00 | 2.50 | 5,059,123.92 | 15,133,450.46 | 10.90 | 599.94 | 7,472,616.54 | 4,973,155.31 | 15,126,305.93 | 4,976,692.43 |

| std | 1232.50 | 1.70 | 2,806,839.83 | 9,043,362.98 | 5.71 | 172.43 | 6,503,636.59 | 4,388,966.09 | 9,103,753.67 | 3,250,185.31 |

| min | 1.00 | 0.00 | 200,000.00 | 300,000.00 | 2.00 | 300.00 | -100,000.00 | 0.00 | 300,000.00 | 0.00 |

| 25% | 1068.00 | 1.00 | 2,700,000.00 | 7,700,000.00 | 6.00 | 453.00 | 2,200,000.00 | 1,300,000.00 | 7,500,000.00 | 2,300,000.00 |

| 50% | 2135.00 | 3.00 | 5,100,000.00 | 14,500,000.00 | 10.00 | 600.00 | 5,600,000.00 | 3,700,000.00 | 14,600,000.00 | 4,600,000.00 |

| 75% | 3202.00 | 4.00 | 7,500,000.00 | 21,500,000.00 | 16.00 | 748.00 | 11,300,000.00 | 7,600,000.00 | 21,700,000.00 | 7,100,000.00 |

| max | 4269.00 | 5.00 | 9,900,000.00 | 39,500,000.00 | 20.00 | 900.00 | 29,100,000.00 | 19,400,000.00 | 39,200,000.00 | 14,700,000.00 |





\### 1️⃣ Categorical Feature Distributions (Countplots)



Understanding the spread of categorical features helps identify class imbalance 

and patterns in the data. Each bar is annotated with its exact count for clarity.

Key columns explored include `loan\_status`, `education`, `self\_employed`, and 

`no\_of\_dependents` — giving a quick snapshot of the applicant demographics 

and target variable balance.



!\[Countplot Distributions](images/countplot\_distributions.png)



<details>

<summary>📂 View Code</summary>



```python

sns.set\_style("darkgrid")



fig, axes = plt.subplots(3, 2, figsize=(14, 12))

axes = axes.flatten()



for i, col in enumerate(cols\_for\_count):

&#x20;   ax = sns.countplot(

&#x20;       data=df,

&#x20;       x=col,

&#x20;       ax=axes\[i],

&#x20;       palette="Set2")

&#x20;   

&#x20;   axes\[i].set\_title(f"{col} Distribution", fontsize=12, weight="bold")

&#x20;   axes\[i].tick\_params(axis='x', rotation=30)



&#x20;   for p in ax.patches:

&#x20;       height = p.get\_height()

&#x20;       ax.annotate(

&#x20;           f"{int(height)}",

&#x20;           (p.get\_x() + p.get\_width() / 2., height),

&#x20;           ha="center",

&#x20;           va="bottom",

&#x20;           fontsize=9)



if len(cols\_for\_count) < len(axes):

&#x20;   for j in range(len(cols\_for\_count), len(axes)):

&#x20;       fig.delaxes(axes\[j])



plt.tight\_layout()

plt.savefig("images/countplot\_distributions.png", dpi=150, bbox\_inches="tight")

plt.show()

```



</details>



\### 2️⃣ Numerical Feature Distributions (Histograms + KDE)



Each numerical feature is plotted as a histogram with a KDE (Kernel Density Estimate) 

curve overlay using the `cividis` color palette. This helps identify the shape, spread, 

and skewness of each variable — key indicators for understanding data behavior before 

modelling. Features like `income\_annum`, `loan\_amount`, and asset values show right-skewed 

distributions, while `cibil\_score` appears more uniformly spread across applicants.



!\[Histogram Distributions](images/histograms.png)



<details>

<summary>📂 View Code</summary>



```python

sns.set\_style("whitegrid")



fig, axes = plt.subplots(7, 2, figsize=(15, 20))

axes = axes.flatten()



palette = sns.color\_palette("cividis", n\_colors=len(cols\_for\_hist))



for i, col in enumerate(cols\_for\_hist):

&#x20;   ax = sns.histplot(

&#x20;       data=df,

&#x20;       x=col,

&#x20;       ax=axes\[i],

&#x20;       bins=20,

&#x20;       kde=True,

&#x20;       color=palette\[i])

&#x20;   

&#x20;   axes\[i].set\_title(f"{col} Distribution", fontsize=12, weight="bold")

&#x20;   axes\[i].set\_ylabel("Frequency")



if len(cols\_for\_hist) < len(axes):

&#x20;   for j in range(len(cols\_for\_hist), len(axes)):

&#x20;       fig.delaxes(axes\[j])



plt.tight\_layout()

plt.savefig("images/histograms.png", dpi=150, bbox\_inches="tight")

plt.show()

```



</details>



\### 3️⃣ Asset Values \& CIBIL Score vs Annual Income (Scatter + Regression)



Each scatter plot explores how key financial features — `cibil\_score`, 

`residential\_assets\_value`, `commercial\_assets\_value`, `luxury\_assets\_value`, 

and `bank\_asset\_value` — correlate with an applicant's annual income. Points are 

colored by `loan\_status` (Approved vs Rejected) and a red regression line captures 

the general trend. Higher CIBIL scores and asset values tend to align with approved 

loans, reinforcing their importance as predictive features.



!\[Scatter Income vs Assets](images/scatter\_income\_vs\_assets.png)



<details>

<summary>📂 View Code</summary>



```python

custom\_palette = \["#005F73", "#E9D8A6"]



plt.figure(figsize=(18, 20))

plt.subplots\_adjust(hspace=0.4, wspace=0.3)



features = \[

&#x20;   "cibil\_score", 

&#x20;   "residential\_assets\_value", 

&#x20;   "commercial\_assets\_value", 

&#x20;   "luxury\_assets\_value", 

&#x20;   "bank\_asset\_value"

]



for i, col in enumerate(features, 1):

&#x20;   plt.subplot(3, 2, i)

&#x20;   

&#x20;   sns.scatterplot(

&#x20;       x=col, 

&#x20;       y="income\_annum", 

&#x20;       hue="loan\_status", 

&#x20;       palette=custom\_palette, 

&#x20;       data=df, 

&#x20;       alpha=0.5, 

&#x20;       s=80, 

&#x20;       edgecolor="white",

&#x20;       linewidth=0.5

&#x20;   )

&#x20;   

&#x20;   sns.regplot(

&#x20;       x=col, 

&#x20;       y="income\_annum", 

&#x20;       data=df, 

&#x20;       scatter=False, 

&#x20;       color="#B22222", 

&#x20;       line\_kws={"linewidth": 4, "label": "General Trend"}

&#x20;   )

&#x20;   

&#x20;   clean\_title = col.replace('\_', ' ').title()

&#x20;   plt.title(f"Correlation: {clean\_title} vs Income", fontsize=15, fontweight='bold')

&#x20;   plt.xlabel(clean\_title, fontsize=12)

&#x20;   plt.ylabel("Annual Income", fontsize=12)

&#x20;   plt.grid(True, linestyle='--', alpha=0.2)

&#x20;   plt.legend(title="Loan Status", loc="upper left")



plt.tight\_layout(rect=\[0, 0.03, 1, 0.95])

plt.savefig("images/scatter\_income\_vs\_assets.png", dpi=150, bbox\_inches="tight")

plt.show()

```



</details>



\### 4️⃣ Loan Amount vs Annual Income (by Loan Status, Education \& Employment)



These scatter plots examine how `loan\_amount` relates to `income\_annum` across 

three different applicant segments — `loan\_status`, `education`, and `self\_employed`. 

The two-tone palette makes it easy to spot clustering patterns between groups. 

Notably, income and loan amount show a broadly positive relationship regardless 

of education level or employment type, suggesting both groups apply for similarly 

sized loans relative to their income.



!\[Scatter Loan Amount vs Income](images/scatter\_loan\_amount\_vs\_income.png)



<details>

<summary>📂 View Code</summary>



```python

custom\_palette = \["#264653", "#E76F51"]



plt.figure(figsize=(13, 9))



hue\_columns = \["loan\_status", "education", "self\_employed"]



for i, column in enumerate(hue\_columns, 1):

&#x20;   plt.subplot(2, 2, i)

&#x20;   

&#x20;   sns.scatterplot(

&#x20;       x="loan\_amount", 

&#x20;       y="income\_annum", 

&#x20;       hue=column, 

&#x20;       palette=custom\_palette, 

&#x20;       data=df,

&#x20;       alpha=0.7,

&#x20;       edgecolor="white",

&#x20;       s=80

&#x20;   )

&#x20;   

&#x20;   clean\_title = column.replace('\_', ' ').title()

&#x20;   plt.title(f"Loan Amount vs Annual Income by {clean\_title}", fontsize=12, fontweight='bold')

&#x20;   plt.xlabel("Loan Amount")

&#x20;   plt.ylabel("Annual Income")

&#x20;   plt.grid(True, linestyle='--', alpha=0.2)

&#x20;   plt.legend(title=clean\_title, loc="upper left")



plt.tight\_layout()

plt.savefig("images/scatter\_loan\_amount\_vs\_income.png", dpi=150, bbox\_inches="tight")

plt.show()

```



</details>



\### 5️⃣ Correlation Heatmap



The correlation matrix reveals linear relationships between all numerical features. 

`loan\_amount`, `luxury\_assets\_value`, `residential\_assets\_value`, `commercial\_assets\_value`, 

and `bank\_asset\_value` show strong positive correlations with each other and with 

`income\_annum` — suggesting that wealthier applicants tend to request larger loans 

and hold more assets across all categories. `cibil\_score`, `loan\_term`, and 

`no\_of\_dependents` show near-zero correlation with other features, indicating they 

contribute independent predictive signal to the model.



!\[Correlation Heatmap](images/correlation\_heatmap.png)



<details>

<summary>📂 View Code</summary>



```python

sns.set\_style("white")



num\_df = df.select\_dtypes(include="number")



corr = num\_df.corr()



plt.figure(figsize=(10,9))



sns.heatmap(

&#x20;   corr,

&#x20;   annot=True,

&#x20;   fmt=".2f",

&#x20;   cmap="mako",

&#x20;   linewidths=0.5,

&#x20;   square=True,

&#x20;   cbar\_kws={"shrink": 0.8}

)



plt.title("Correlation Matrix", fontsize=14, weight="bold")

plt.xticks(rotation=45, ha="right")

plt.yticks(rotation=0)



plt.tight\_layout()

plt.savefig("images/correlation\_heatmap.png", dpi=150, bbox\_inches="tight")

plt.show()

```



</details>



\## 🤖 Modeling \& Prediction



Three classification models were trained and evaluated on the preprocessed dataset 

to predict loan approval outcomes. Each model was benchmarked against the same 

train/test split to ensure a fair comparison.



\---



\### 1️⃣ Logistic Regression



A linear baseline classifier used to establish a performance benchmark. Despite its 

simplicity, Logistic Regression provides interpretable coefficients and works well 

when features have been properly scaled — making it a reliable starting point before 

moving to more complex models.



!\[Logistic Regression Confusion Matrix](images/lr\_confusion\_matrix.png)



<details>

<summary>📂 View Code</summary>



```python

\# paste your Logistic Regression code here

```



</details>



\---



\### 2️⃣ XGBoost



A gradient boosted tree model that handles non-linear relationships and feature 

interactions effectively. XGBoost is robust to outliers and performs well on 

structured/tabular data — making it a strong candidate for financial prediction tasks 

like loan approval where feature relationships are complex.



!\[XGBoost Confusion Matrix](images/xgb\_confusion\_matrix.png)

!\[XGBoost Feature Importance](images/xgb\_feature\_importance.png)



<details>

<summary>📂 View Code</summary>



```python

\# paste your XGBoost code here

```



</details>



\---



\### 3️⃣ LightGBM



A fast, memory-efficient gradient boosting framework that uses leaf-wise tree growth 

for higher accuracy. LightGBM excels on large datasets and handles categorical 

features natively — making it particularly well suited to this loan approval dataset 

with its mix of numerical and categorical inputs.



!\[LightGBM Confusion Matrix](images/lgbm\_confusion\_matrix.png)

!\[LightGBM Feature Importance](images/lgbm\_feature\_importance.png)



<details>

<summary>📂 View Code</summary>



```python

\# paste your LightGBM code here

```



</details>



\---



\### 📊 Model Evaluation



Each model was assessed using the following metrics to give a comprehensive view 

of predictive performance beyond simple accuracy:



| Metric | Purpose |

|--------|---------|

| \*\*Accuracy Score\*\* | Overall percentage of correct predictions |

| \*\*Confusion Matrix\*\* | Breakdown of True/False Positives and Negatives |

| \*\*Classification Report\*\* | Precision, Recall, and F1-Score per class |

| \*\*ROC Curve\*\* | Trade-off between sensitivity and specificity |

| \*\*Feature Importance\*\* | Which features drove each model's predictions |



!\[ROC Curve Comparison](images/roc\_curve.png)



<details>

<summary>📂 View Code</summary>



```python

\# paste your evaluation code here

```



</details>



\## 🤖 Modeling \& Prediction



\### ⚙️ Data Preparation \& Preprocessing



Before training, the dataset is cleaned and split into features and target. 

Whitespace is stripped from string columns, `loan\_status` is encoded as binary 

(Approved = 1, Rejected = 0), and an 80/20 stratified train/test split is applied 

to preserve class balance. Numerical features are scaled using `StandardScaler` and 

categorical features are one-hot encoded using `OneHotEncoder` — all handled 

seamlessly via `ColumnTransformer`.



<details>

<summary>📂 View Code</summary>



```python

\# Strip whitespace from string columns

df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)



\# Features and target

X = df.drop(columns=\["loan\_id", "loan\_status"])

y = df\["loan\_status"].map({"Approved": 1, "Rejected": 0})



\# Train/test split

from sklearn.model\_selection import train\_test\_split

X\_train, X\_test, y\_train, y\_test = train\_test\_split(

&#x20;   X, y, test\_size=0.2, random\_state=70, stratify=y)



\# Preprocessing pipeline

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import StandardScaler, OneHotEncoder



numeric\_features = \[

&#x20;   "no\_of\_dependents", "income\_annum", "loan\_amount",

&#x20;   "loan\_term", "cibil\_score", "residential\_assets\_value",

&#x20;   "commercial\_assets\_value", "luxury\_assets\_value", "bank\_asset\_value"

]

categorical\_features = \["education", "self\_employed"]



preprocessor = ColumnTransformer(transformers=\[

&#x20;   ("num", StandardScaler(), numeric\_features),

&#x20;   ("cat", OneHotEncoder(drop="first"), categorical\_features)

])



X\_train\_transformed = preprocessor.fit\_transform(X\_train)

X\_test\_transformed  = preprocessor.transform(X\_test)

```



</details>



\---



\### 1️⃣ Model Training



Three classification models are benchmarked on the same train/test split to 

ensure a fair comparison. `LogisticRegression` serves as a linear baseline, 

while `XGBClassifier` and `LGBMClassifier` bring gradient boosting power to 

capture complex, non-linear patterns in the data.



<details>

<summary>📂 View Code</summary>



```python

from sklearn.linear\_model import LogisticRegression

from xgboost import XGBClassifier

from lightgbm import LGBMClassifier



models = {

&#x20;   "Logistic Regression": LogisticRegression(max\_iter=1000, random\_state=42),

&#x20;   "XGBoost": XGBClassifier(use\_label\_encoder=False, eval\_metric='logloss', random\_state=42),

&#x20;   "LightGBM": LGBMClassifier(verbose=-1, random\_state=42)

}

```



</details>



\---



\### 2️⃣ Accuracy Scores \& Confusion Matrices



Each model is evaluated on the held-out test set. Confusion matrices reveal how 

well each model distinguishes between approved and rejected applicants — showing 

the exact count of True Positives, True Negatives, False Positives, and False 

Negatives. XGBoost and LightGBM significantly outperform Logistic Regression, 

with fewer misclassifications across both classes.



!\[Confusion Matrices](images/confusion\_matrices.png)



<details>

<summary>📂 View Code</summary>



```python

from sklearn.metrics import accuracy\_score, confusion\_matrix



accuracies = {}

conf\_matrices = {}



for name, model in models.items():

&#x20;   model.fit(X\_train\_transformed, y\_train)

&#x20;   y\_pred = model.predict(X\_test\_transformed)

&#x20;   accuracies\[name] = accuracy\_score(y\_test, y\_pred)

&#x20;   conf\_matrices\[name] = confusion\_matrix(y\_test, y\_pred)



print("\\n" + "="\*40)

print(f"{'MODEL':<25} | {'ACCURACY':<10}")

print("-"\*40)

for name, acc in accuracies.items():

&#x20;   print(f"{name:<25} | {acc:.4f}")

print("="\*40)



fig, axes = plt.subplots(1, 3, figsize=(20, 6))

custom\_cm\_palette = sns.light\_palette("#005F73", as\_cmap=True)



for i, (name, matrix) in enumerate(conf\_matrices.items()):

&#x20;   sns.heatmap(matrix, annot=True, fmt='d', cmap=custom\_cm\_palette,

&#x20;               ax=axes\[i], cbar=False)

&#x20;   axes\[i].set\_title(f"Confusion Matrix: {name}", fontsize=14, fontweight='bold')

&#x20;   axes\[i].set\_xlabel("Predicted")

&#x20;   axes\[i].set\_ylabel("Actual")

&#x20;   axes\[i].set\_xticklabels(\['Rejected', 'Approved'])

&#x20;   axes\[i].set\_yticklabels(\['Rejected', 'Approved'])



plt.tight\_layout()

plt.savefig("images/confusion\_matrices.png", dpi=150, bbox\_inches="tight")

plt.show()

```



</details>



\## ⚙️ Data Preprocessing



Before training, the raw data goes through a structured preprocessing pipeline 

to ensure all features are in the right format and scale for machine learning.



The target column `loan\_status` is binary encoded (Approved = 1, Rejected = 0) 

and the dataset is split into an 80/20 stratified train/test split — preserving 

the original class ratio across both sets. Numerical features are standardized 

using `StandardScaler` and categorical features are one-hot encoded using 

`OneHotEncoder`, both applied through a single `ColumnTransformer` pipeline.



<details>

<summary>📂 View Code</summary>



```python

\# Strip whitespace from string columns

df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)



\# Features and target

X = df.drop(columns=\["loan\_id", "loan\_status"])

y = df\["loan\_status"].map({"Approved": 1, "Rejected": 0})



\# Train/test split

from sklearn.model\_selection import train\_test\_split

X\_train, X\_test, y\_train, y\_test = train\_test\_split(

&#x20;   X, y, test\_size=0.2, random\_state=70, stratify=y)



\# Preprocessing pipeline

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import StandardScaler, OneHotEncoder



numeric\_features = \[

&#x20;   "no\_of\_dependents", "income\_annum", "loan\_amount",

&#x20;   "loan\_term", "cibil\_score", "residential\_assets\_value",

&#x20;   "commercial\_assets\_value", "luxury\_assets\_value", "bank\_asset\_value"

]

categorical\_features = \["education", "self\_employed"]



preprocessor = ColumnTransformer(transformers=\[

&#x20;   ("num", StandardScaler(), numeric\_features),

&#x20;   ("cat", OneHotEncoder(drop="first"), categorical\_features)

])



X\_train\_transformed = preprocessor.fit\_transform(X\_train)

X\_test\_transformed  = preprocessor.transform(X\_test)

```



</details>



\---



\## 🤖 Models Benchmarked



Three classification models are trained and evaluated on the same train/test 

split for a fair comparison. Each model brings a different approach — from 

linear decision boundaries to powerful gradient boosting ensembles.



| Model | Type | Key Parameters |

|-------|------|----------------|

| \*\*Logistic Regression\*\* | Linear Classifier | `max\_iter=1000`, `random\_state=42` |

| \*\*XGBoost\*\* | Gradient Boosted Trees | `eval\_metric='logloss'`, `random\_state=42` |

| \*\*LightGBM\*\* | Gradient Boosted Trees | `verbose=-1`, `random\_state=42` |



<details>

<summary>📂 View Code</summary>



```python

from sklearn.linear\_model import LogisticRegression

from xgboost import XGBClassifier

from lightgbm import LGBMClassifier



models = {

&#x20;   "Logistic Regression": LogisticRegression(

&#x20;       max\_iter=1000,

&#x20;       random\_state=42

&#x20;   ),

&#x20;   "XGBoost": XGBClassifier(

&#x20;       use\_label\_encoder=False,

&#x20;       eval\_metric='logloss',

&#x20;       random\_state=42

&#x20;   ),

&#x20;   "LightGBM": LGBMClassifier(

&#x20;       verbose=-1,

&#x20;       random\_state=42

&#x20;   )

}

```



</details>



\---



\## 🛠️ Tech Stack



| Library | Purpose |

|---------|---------|

| `pandas` | Data loading, cleaning, and manipulation |

| `numpy` | Numerical operations and array handling |

| `matplotlib` | Base plotting and figure management |

| `seaborn` | Statistical visualizations (countplots, heatmaps, scatter plots) |

| `scikit-learn` | Preprocessing, train/test split, Logistic Regression, and evaluation metrics |

| `xgboost` | XGBoost gradient boosted classifier |

| `lightgbm` | LightGBM fast gradient boosted classifier |



\---



\## 🔍 Key Insights from EDA



\- \*\*CIBIL score\*\* is the strongest individual predictor — applicants with higher 

&#x20; credit scores are significantly more likely to be approved

\- \*\*Asset values\*\* (residential, commercial, luxury, and bank) are strongly 

&#x20; correlated with each other and with `income\_annum`, suggesting wealthier 

&#x20; applicants hold assets across multiple categories

\- \*\*Loan amount\*\* scales closely with income — applicants tend to request amounts 

&#x20; proportional to their earnings regardless of education or employment type

\- \*\*Education and self-employment\*\* show relatively balanced distributions, 

&#x20; indicating neither group is significantly disadvantaged in approval rates

\- \*\*Loan term and number of dependents\*\* show near-zero correlation with other 

&#x20; features, meaning they contribute independent predictive signal to the model

\- \*\*Negative residential asset values\*\* exist in the dataset (min = -100,000), 

&#x20; flagging potential data quality issues worth monitoring in production



\## 👨‍💻 Author

&#x20;CPA Silas Nyaga Micheni  

Data Analyst | Machine Learning Enthusiast|FP\&A

