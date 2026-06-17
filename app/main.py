from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.sklearn
import pandas as pd

app = FastAPI(title="Churn Prediction API")

# Pull the latest model straight from the local MLflow registry
model = mlflow.sklearn.load_model("models:/ChurnClassifier/latest")

# Define the exact data structure the API expects
class CustomerData(BaseModel):
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    Contract: int
    InternetService: int

@app.post("/predict")
def predict(data: CustomerData):
    # Convert the incoming JSON data into a pandas DataFrame
    df = pd.DataFrame([data.model_dump()])
    
    # Generate the prediction
    prob = model.predict_proba(df)[0][1]
    
    return {
        "churn_probability": round(float(prob), 4), 
        "prediction": int(prob > 0.5)
    }