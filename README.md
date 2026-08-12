# Customer Churn Prediction

An end-to-end machine learning pipeline that predicts customer churn for a telecom company using a deep neural network built in PyTorch.

## Overview

Customer churn is one of the costliest problems in telecom — acquiring a new customer costs far more than retaining an existing one. This project builds a complete pipeline to identify at-risk customers so retention teams can act before they leave.

## What It Does

- **Data Cleaning & EDA** — handles missing values, type mismatches, and explores churn patterns across demographics, contracts, and usage.
- **Feature Engineering** — creates business-driven features like customer lifecycle stage, service bundle score, and revenue-per-month.
- **Model Training** — a deep neural network (PyTorch) with batch normalization, dropout, and weighted loss to handle class imbalance.
- **Evaluation** — precision, recall, F1, ROC-AUC, and confusion matrix analysis, achieving **0.835 AUC**.
- **Production Readiness** — model serialization (TorchScript), probability calibration, confidence-based risk scoring, and a data-drift monitoring framework.
- **Business Layer** — a retention system that maps predictions to risk tiers and suggested intervention actions.

## Tech Stack

Python · PyTorch · scikit-learn · Pandas · NumPy · Matplotlib · Seaborn

## Dataset

[Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Results

| Metric | Score |
|--------|-------|
| AUC-ROC | 0.835 |

## Structure

```
Customer_Churn_Prediction.ipynb   # Full pipeline: EDA → Feature Engineering → Model → Deployment
```
