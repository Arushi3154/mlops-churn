# 🚀 End-to-End MLOps Pipeline: Telco Churn Prediction

[![CI/CD Pipeline](https://github.com/Arushi3154/mlops-churn/actions/workflows/train-deploy.yml/badge.svg)](https://github.com/Arushi3154/mlops-churn/actions)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.103.1-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking_%26_Registry-0194E2.svg?logo=mlflow)](https://mlflow.org/)

This repository contains a fully automated, production-ready Machine Learning pipeline designed to predict customer churn. Rather than just a static Jupyter Notebook, this project implements a complete MLOps lifecycle—from data versioning and experiment tracking to real-time API serving and continuous integration.

## 🏗️ Architecture & Tech Stack

* **Data Generation & Processing:** Synthetic Telco data generated using `pandas` and `scikit-learn`.
* **Data Version Control (DVC):** Raw and processed datasets are tracked and isolated from the codebase.
* **Experiment Tracking (MLflow):** Hyperparameters, evaluation metrics (Accuracy, F1, ROC-AUC), and model artifacts are automatically logged.
* **Model Registry:** The best-performing `GradientBoostingClassifier` is dynamically loaded from the MLflow registry for inference.
* **Real-Time Serving (FastAPI):** A live REST API endpoint that accepts customer data and returns churn probabilities.
* **CI/CD (GitHub Actions):** Automated workflows that test the code, train the model, and verify the API on every push to the `main` branch.

## 📂 Project Structure

```text
mlops-churn/
├── .github/workflows/       # CI/CD Pipeline configuration (train-deploy.yml)
├── app/
│   └── main.py              # FastAPI real-time serving application
├── data/                    # Local data storage (Tracked via DVC)
├── src/
│   ├── data_prep.py         # Synthetic data generation and preprocessing
│   └── train.py             # Model training and MLflow logging
├── .dvc/                    # Data Version Control configurations
├── params.yaml              # Hyperparameter configuration
├── requirements.txt         # Project dependencies
└── README.md
