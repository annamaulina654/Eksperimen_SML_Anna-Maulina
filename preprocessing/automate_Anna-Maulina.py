import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler


def preprocess_data(input_path, output_path):
    """
    Melakukan preprocessing dataset Telco Customer Churn
    """

    # Load dataset
    df = pd.read_csv(input_path)

    # Drop customerID
    df.drop(
        "customerID",
        axis=1,
        inplace=True
    )

    # Fix TotalCharges
    df["TotalCharges"] = (
        df["TotalCharges"]
        .replace(" ", np.nan)
    )

    # Convert numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"]
    )

    # Missing value handling
    df["TotalCharges"] = (
        df["TotalCharges"]
        .fillna(
            df["TotalCharges"].median()
        )
    )

    # One Hot Encoding
    df = pd.get_dummies(
        df,
        drop_first=True,
        dtype=int
    )

    # Scaling
    scaler = StandardScaler()

    numeric_cols = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    df[numeric_cols] = (
        scaler.fit_transform(
            df[numeric_cols]
        )
    )

    # Save processed data
    df.to_csv(
        output_path,
        index=False
    )

    print("Preprocessing berhasil.")
    print("Shape akhir:", df.shape)

    return df


if __name__ == "__main__":

    preprocess_data(
        "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "data/processed/telco_churn_processed.csv"
    )