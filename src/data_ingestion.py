import pandas as pd
import os

RAW_PATH = "data/raw/telco_customer_churn_data.csv"
PROCESSED_PATH = "data/processed/data.csv"

def ingest_data():

    df = pd.read_csv(RAW_PATH)

    print("Dataset loaded")
    print(df.shape)

    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(PROCESSED_PATH, index=False)

    print("Data saved to processed folder")

if __name__ == "__main__":
    ingest_data()