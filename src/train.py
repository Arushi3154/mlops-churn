import pandas as pd
import yaml
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def load_params(params_path="params.yaml"):
    with open(params_path, "r") as f:
        return yaml.safe_load(f)["train"]

def main():
    params = load_params()
    
    # Load the DVC-tracked data
    df = pd.read_csv("data/raw/train.csv")
    X = df.drop("Churn", axis=1)
    y = df["Churn"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=params["random_state"]
    )
    
    # Track with MLflow
    mlflow.set_experiment("churn-prediction")
    
    with mlflow.start_run():
        mlflow.log_params(params)
        
        model = GradientBoostingClassifier(**params)
        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "f1": f1_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, probs)
        }
        mlflow.log_metrics(metrics)
        
        # Save model to MLflow registry
        mlflow.sklearn.log_model(model, "model", registered_model_name="ChurnClassifier")
        print(f"Model logged! ROC_AUC: {metrics['roc_auc']:.4f}")

if __name__ == "__main__":
    main()