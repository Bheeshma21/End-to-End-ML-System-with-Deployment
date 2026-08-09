# 📊 End-to-End ML System with Deployment

An end-to-end **Customer Churn Prediction** machine learning system built with Python and Scikit-learn. The project covers the complete ML workflow — from data exploration and preprocessing to model comparison, hyperparameter tuning, evaluation, model persistence, and deployment using Streamlit.

---

## 🚀 Project Overview

Customer churn is an important business problem where companies need to identify customers who are likely to leave their service.

This project uses the **Telco Customer Churn dataset** to build a machine learning model that predicts whether a customer is likely to churn.

The complete workflow includes:

* 📥 Data loading and exploration
* 🔍 Exploratory Data Analysis (EDA)
* 🧹 Data preprocessing
* 🔄 Categorical feature encoding
* ⚖️ Feature scaling
* 📊 Model comparison
* 🎯 Hyperparameter tuning with GridSearchCV
* 📈 Model evaluation using Accuracy and ROC-AUC
* 💾 Model serialization using Joblib
* 🌐 Streamlit application generation
* 🔮 Real-time churn prediction

---

## 🎯 Objective

The main objective is to develop a machine learning system that can:

1. Analyze customer characteristics and service usage.
2. Identify patterns associated with customer churn.
3. Compare multiple classification algorithms.
4. Select and optimize the best-performing model.
5. Predict churn probability for new customers.
6. Provide a simple interface for real-time predictions.

---

## 📂 Dataset

The project uses the **Telco Customer Churn** dataset.

**Dataset size:**

* 7,043 customers
* 21 columns

### Important Features

The dataset contains customer demographic, service, contract, and billing information.

Examples include:

* `gender`
* `SeniorCitizen`
* `Partner`
* `Dependents`
* `tenure`
* `PhoneService`
* `MultipleLines`
* `InternetService`
* `OnlineSecurity`
* `OnlineBackup`
* `DeviceProtection`
* `TechSupport`
* `StreamingTV`
* `StreamingMovies`
* `Contract`
* `PaperlessBilling`
* `PaymentMethod`
* `MonthlyCharges`
* `TotalCharges`

### Target

`Churn`

* `Yes` → Customer churned
* `No` → Customer did not churn

The dataset contains:

* **5,174 No Churn customers**
* **1,869 Churn customers**

---

## 🛠️ Tech Stack

### Programming Language

* Python

### Machine Learning

* Scikit-learn
* Logistic Regression
* Random Forest
* Gradient Boosting
* GridSearchCV

### Data Processing

* Pandas
* NumPy
* Label Encoding
* StandardScaler
* SimpleImputer

### Visualization

* Matplotlib
* Seaborn

### Model Persistence

* Joblib

### Deployment

* Streamlit

---

## 🔄 ML Pipeline

```text
Raw Telco Customer Data
          │
          ▼
   Data Exploration
          │
          ▼
   Data Preprocessing
          │
          ├── Missing Value Handling
          ├── Categorical Encoding
          └── Feature Scaling
          │
          ▼
     Train / Test Split
          │
          ▼
   Model Comparison
          │
          ├── Logistic Regression
          ├── Random Forest
          └── Gradient Boosting
          │
          ▼
   Cross-Validation
          │
          ▼
   GridSearchCV Tuning
          │
          ▼
  Best Gradient Boosting
          │
          ▼
     Model Evaluation
          │
          ▼
      Joblib Model
          │
          ▼
   Streamlit Application
          │
          ▼
   Real-Time Prediction
```

---

## 🤖 Models Implemented

Three classification algorithms were compared:

### 1. Logistic Regression

Used as a baseline classification model for predicting customer churn.

### 2. Random Forest

An ensemble tree-based model used to capture nonlinear relationships between customer characteristics and churn.

### 3. Gradient Boosting

A boosting-based ensemble model that was selected for further hyperparameter tuning based on the model comparison.

The notebook performs cross-validation to compare model performance before selecting the final model.

---

## 🎯 Hyperparameter Tuning

Gradient Boosting was optimized using `GridSearchCV`.

The parameter grid included:

```python
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1]
}
```

The search used:

* 3-fold cross-validation
* ROC-AUC as the scoring metric
* Parallel processing using `n_jobs=-1`

### Best Parameters

```text
learning_rate = 0.05
max_depth      = 3
n_estimators   = 100
```

The best cross-validation ROC-AUC was approximately:

**0.8487**

---

## 📈 Model Performance

The tuned Gradient Boosting model achieved:

| Metric               |     Result |
| -------------------- | ---------: |
| Test Accuracy        | **80.20%** |
| Test ROC-AUC         | **0.8454** |
| Cross-Validation AUC | **0.8487** |

The test results demonstrate that the model can effectively distinguish between customers who are likely to churn and those who are likely to remain.

---

## 🔎 Churn Insights

The analysis identified several important churn patterns.

### Key Business Insights

**1. Month-to-month contracts have the highest churn risk**

Customers without long-term contracts are more likely to churn.

**2. Short-tenure customers are at higher risk**

Customers in the early stages of their relationship with the company require greater retention attention.

**3. High monthly charges can increase churn risk**

Customers paying higher monthly charges without long-term contracts represent an important risk segment.

**4. Customers using multiple services tend to churn less**

Customers using bundled services showed lower churn risk.

---

## 🔍 Feature Importance

The model also provides feature-importance information to help understand the factors influencing churn.

Some of the strongest features identified include:

```text
charges_per_tenure    0.392
Contract              0.279
MonthlyCharges        0.108
```

This helps connect model predictions with business-oriented customer behavior.

---

## 🌐 Streamlit Deployment

The trained model is saved and used to generate a Streamlit application.

The application allows users to provide customer information and receive a churn prediction.

Example output:

```text
Churn Probability: 79.29%
HIGH CHURN RISK
```

or:

```text
Churn Probability: 2.67%
LOW CHURN RISK
```

The Streamlit application is generated as:

```text
churn_app.py
```

---

## 📁 Project Structure

```text
End-to-End-ML-System-with-Deployment/
│
├── End-to-End ML System with Deployment.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── churn_app.py
├── model/
│   └── churn_model.pkl
│
├── README.md
└── requirements.txt
```

> The exact generated files may vary depending on how the notebook is exported and organized.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd End-to-End-ML-System-with-Deployment
```

Install the required dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib streamlit
```

---

## ▶️ Running the Notebook

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
End-to-End ML System with Deployment.ipynb
```

Run the cells sequentially.

---

## 🚀 Running the Streamlit Application

After generating the application, run:

```bash
streamlit run churn_app.py
```

The application will open in your browser.

---

## 💡 Example Prediction Workflow

```text
Customer Information
        ↓
Data Preprocessing
        ↓
Trained Gradient Boosting Model
        ↓
Churn Probability
        ↓
Risk Classification
```

Example:

```text
Customer A
Churn Probability: 79.29%
Risk: HIGH CHURN
```

```text
Customer B
Churn Probability: 2.67%
Risk: LOW CHURN
```

---

## 📊 Business Value

This system can help businesses:

* Identify high-risk customers.
* Prioritize customer retention campaigns.
* Understand important churn drivers.
* Make data-driven retention decisions.
* Provide rapid churn-risk predictions.

---

## 🔮 Future Improvements

Possible improvements include:

* Deploying the application to Streamlit Cloud or another cloud platform.
* Adding SHAP-based model explainability.
* Building an automated ML pipeline.
* Adding experiment tracking with MLflow.
* Implementing CI/CD.
* Adding model monitoring and drift detection.
* Creating REST APIs using FastAPI.
* Integrating a customer retention recommendation system.

---

## 👨‍💻 Author

**Bheeshma Reddy**

Computer Science & Engineering

### Skills Demonstrated

```text
Python
Machine Learning
Scikit-learn
Pandas
NumPy
Data Preprocessing
Feature Engineering
Model Evaluation
Hyperparameter Tuning
GridSearchCV
Gradient Boosting
Joblib
Streamlit
Data Visualization
```

---

## 📌 Project Highlights

* Built an end-to-end customer churn prediction pipeline.
* Processed the Telco Customer Churn dataset containing **7,043 customers and 21 columns**.
* Compared Logistic Regression, Random Forest, and Gradient Boosting.
* Optimized Gradient Boosting using GridSearchCV.
* Achieved **80.20% test accuracy** and **0.8454 test ROC-AUC**.
* Identified major churn drivers using model feature importance.
* Generated a Streamlit application for real-time churn prediction.
