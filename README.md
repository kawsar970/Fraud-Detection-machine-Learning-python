# Fraud-Detection-machine-Learning-python

#dataset
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud


A machine learning classification project that identifies fraudulent credit card transactions using transaction timing, anonymized PCA features (`V1`–`V28`), and transaction amounts.

## Project Overview
Financial fraud datasets are heavily imbalanced, meaning standard accuracy can be misleading. This project explores the dataset, addresses class imbalance using random undersampling, and compares a baseline model against an ensemble classifier using fraud-focused evaluation metrics.

## Dataset
- **Source:** Credit Card Transactions dataset (`creditcard.csv`)
- **Subset Analyzed:** 45,646 initial rows and 31 columns (`Time`, `V1`–`V28`, `Amount`, `Class`), with 196 duplicate rows removed prior to modeling.
- **Target (`Class`):** `0.0` for non-fraudulent transactions and `1.0` for fraudulent transactions.

## Workflow & Iterations
1. **Data Exploration & Cleaning:** Checked dimensions, column types, missing values, duplicates, `Amount` and `Time` ranges, summary statistics, and feature correlations.
2. **Train/Test Split & Scaling:** Split the data with stratification (`random_state=42`) and standardized numerical features.
3. **Version 1 (Baseline):** Applied 1:1 random undersampling (`106` fraud and `106` non-fraud training samples) with `LogisticRegression`.
4. **Version 2 (Improved):** Applied `RandomUnderSampler(sampling_strategy=0.1)` (`1,060` non-fraud and `106` fraud training samples) with `RandomForestClassifier`.

## Results (Version 2 — Test Set)
- **Accuracy:** `0.9984`
- **Precision:** `0.6875`
- **Recall:** `0.9167`
- **F1-Score:** `0.7857`
- **ROC-AUC:** `0.9918`

## Repository Structure
```text
├── notebooks/
│   └── credit_card_fraud_detection.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

## How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `notebooks/credit_card_fraud_detection.ipynb` in Jupyter Notebook or Google Colab and run the cells in order.
