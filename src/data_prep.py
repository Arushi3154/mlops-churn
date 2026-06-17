import pandas as pd
import numpy as np
import os

os.makedirs("data/raw", exist_ok=True)
np.random.seed(42)

n = 1500
data = {
    "tenure": np.random.randint(1, 72, n),
    "MonthlyCharges": np.random.uniform(20, 120, n),
    "TotalCharges": np.random.uniform(20, 8000, n),
    "Contract": np.random.choice([0, 1, 2], n), 
    "InternetService": np.random.choice([0, 1, 2], n), 
    "Churn": np.random.choice([0, 1], n, p=[0.73, 0.27])
}

df = pd.DataFrame(data)
df.to_csv("data/raw/train.csv", index=False)
print("Synthetic Telco Churn dataset created at data/raw/train.csv")