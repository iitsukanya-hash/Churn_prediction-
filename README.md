# 📉 Customer Churn Prediction

A production-ready end-to-end Machine Learning pipeline to predict customer churn using the Telco Customer Churn dataset. Built as a portfolio project demonstrating real-world ML engineering skills including preprocessing, model training, hyperparameter tuning, and evaluation.

---

## 🎯 Problem Statement

Customer churn is one of the most critical business problems in the telecom industry. Retaining an existing customer is significantly cheaper than acquiring a new one. This project builds a binary classifier to predict whether a customer will churn, enabling proactive retention strategies.

---

## 📁 Project Structure

```
customer_churn/
│
├── data/
│   ├── customer_churn.csv       # Raw dataset
│   ├── X_train.npy              # Preprocessed training features
│   ├── X_test.npy               # Preprocessed test features
│   ├── y_train.npy              # Training labels
│   └── y_test.npy               # Test labels
│
├── models/
│   ├── best_model.pkl           # Saved best model (XGBoost)
│   └── preprocessor.pkl        # Saved preprocessing pipeline
│
├── notebooks/
│   ├── eda.ipynb                # Exploratory Data Analysis
│   ├── output.png               # EDA visualizations
│   └── roc_curve.png            # ROC curve plot
│
├── src/
│   ├── preprocessing.py         # Data cleaning & feature engineering
│   ├── train.py                 # Model training (LR, RF, XGBoost)
│   ├── hyperparameter.py        # RandomizedSearchCV tuning
│   ├── evaluate.py              # Evaluation metrics & reports
│   └── main.py                  # Pipeline orchestrator
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 🔄 ML Pipeline

```
Raw Data → Preprocessing → Training → Hyperparameter Tuning → Evaluation
```

### Step 1: Preprocessing (`preprocessing.py`)
- Dropped irrelevant columns (`customerID`)
- Handled missing values in `TotalCharges`
- Label encoding for binary categorical features
- One-hot encoding for multi-class categorical features
- Standard scaling for numerical features
- Train/test split (80/20)

### Step 2: Training (`train.py`)
- Trained 3 baseline models with default parameters
- Evaluated using ROC-AUC on test set

| Model | Baseline AUC |
|---|---|
| Logistic Regression | 0.8359 |
| Random Forest | 0.8135 |
| XGBoost | 0.8088 |

### Step 3: Hyperparameter Tuning (`hyperparameter.py`)
- Used `RandomizedSearchCV` with `cv=3`
- Applied `scale_pos_weight` in XGBoost to handle class imbalance
- Tuned: `n_estimators`, `max_depth`, `learning_rate`

| Model | Tuned AUC |
|---|---|
| Logistic Regression | 0.8352 |
| Random Forest | 0.8325 |
| **XGBoost** | **0.8406** ✅ |

### Step 4: Evaluation (`evaluate.py`)
- Classification report with Precision, Recall, F1
- Confusion Matrix
- ROC-AUC Curve

---

## 📊 Final Model Results

**Best Model: XGBoost (AUC = 0.8406)**

```
              precision  recall  f1-score  support
no churn        0.92      0.70     0.79     1033
churn           0.50      0.82     0.62      374

accuracy                           0.73     1407
macro avg       0.71      0.76     0.70     1407
weighted avg    0.80      0.73     0.75     1407
```

### 🔍 Key Insight — Class Imbalance Handling

The dataset had significant class imbalance (1033 no-churn vs 374 churn). Initial model had churn recall of only **0.52** — missing 48% of actual churners.

**Fix applied:** `scale_pos_weight = 1033/374 ≈ 2.76` in XGBoost

**Result:**
- Churn Recall: 0.52 → **0.82** (+30%) ✅
- ROC-AUC: 0.8401 → **0.8406** ✅
- Accuracy tradeoff: 0.80 → 0.73 (acceptable — business cost of missing a churner >> false alarm cost)

---

## ⚙️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.13 | Core language |
| Scikit-learn | ML models, preprocessing, evaluation |
| XGBoost | Best performing classifier |
| Pandas / NumPy | Data manipulation |
| Matplotlib | Visualization |
| Joblib | Model serialization |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/iitsukanya-hash/Churn_prediction.git
cd Churn_prediction
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the full pipeline
```bash
cd src
python main.py
```

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
xgboost
matplotlib
joblib
```

---

## 💡 What I Learned

- End-to-end ML pipeline design with modular code structure
- Handling class imbalance using `scale_pos_weight`
- Precision-Recall tradeoff in business context
- Hyperparameter tuning with `RandomizedSearchCV`
- Model serialization and reusability with `joblib`

---

## 🙋 About

**sukanya saha** — PhD Scholar transitioning into Data Science & AI/ML Engineering.  
Background in green hydrogen synthesis (photocatalysis & electrocatalysis), now applying ML to real-world problems.

📧 Connect on [LinkedIn](www.linkedin.com/in/sukanya-saha-921a20295) 
🐙 More projects on [GitHub](https://github.com/iitsukanya-hash)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).