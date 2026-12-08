import sys
import pickle
import getpass
from pathlib import Path

import pandas as pd
import mysql.connector


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "random_forest_fraud_model.pkl"

THRESHOLD = 0.24
BATCH_SIZE = 5000


def load_model():
    print("Loading trained fraud detection model...")

    with open(MODEL_PATH, "rb") as file:
        model_bundle = pickle.load(file)

    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    features = model_bundle["features"]
    threshold = model_bundle.get("threshold", THRESHOLD)

    print("Model loaded successfully!")

    return model, scaler, features, threshold


def connect_mysql():
    password = getpass.getpass("Enter your fraud_app password: ")

    connection = mysql.connector.connect(
        host="localhost",
        port=3306,
        user="fraud_app",
        password=password,
        database="fraud_detection_db"
    )

    print("Connected to MySQL successfully!")

    return connection


def fetch_transactions(connection, features):
    print("\nFetching transactions from MySQL...")

    columns = ", ".join(f"`{column}`" for column in features)

    query = f"""
        SELECT t.transaction_id, {", ".join("t.`" + c + "`" for c in features)}
        FROM transactions t
        LEFT JOIN fraud_predictions p
            ON t.transaction_id = p.transaction_id
        WHERE p.transaction_id IS NULL
    """

    df = pd.read_sql(query, connection)

    print(f"Transactions available for prediction: {len(df)}")

    return df


def generate_predictions(df, model, scaler, features, threshold):
    print("\nGenerating fraud predictions...")

    if df.empty:
        return df

    X = df[features].copy()

    # Apply the same preprocessing used during model training.
    scaled_values = scaler.transform(X[["Time", "Amount"]])

    X.loc[:, ["Time", "Amount"]] = scaled_values

    probabilities = model.predict_proba(X)[:, 1]

    df["fraud_probability"] = probabilities
    df["predicted_class"] = (probabilities >= threshold).astype(int)

    # Risk level follows the model's classification result.
    df["risk_level"] = df["predicted_class"].map({
        0: "Low",
        1: "High"
    })

    print("Predictions generated successfully!")

    return df


def save_predictions(connection, df):
    if df.empty:
        print("\nNo new transactions to process.")
        return

    cursor = connection.cursor()

    query = """
        INSERT INTO fraud_predictions
        (transaction_id, fraud_probability, predicted_class, risk_level)
        VALUES (%s, %s, %s, %s)
    """

    records = list(
        df[
            [
                "transaction_id",
                "fraud_probability",
                "predicted_class",
                "risk_level"
            ]
        ].itertuples(index=False, name=None)
    )

    print("\nSaving predictions to MySQL...")

    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start:start + BATCH_SIZE]

        cursor.executemany(query, batch)
        connection.commit()

        print(
            f"Saved {min(start + BATCH_SIZE, len(records))} "
            f"/ {len(records)} predictions"
        )

    cursor.execute("SELECT COUNT(*) FROM fraud_predictions")
    total = cursor.fetchone()[0]

    print("\nPrediction loading completed!")
    print(f"Total predictions in MySQL: {total}")

    cursor.close()


def main():
    connection = None

    try:
        model, scaler, features, threshold = load_model()

        connection = connect_mysql()

        df = fetch_transactions(connection, features)

        if not df.empty:
            df = generate_predictions(
                df, model, scaler, features, threshold
            )

            save_predictions(connection, df)
        else:
            print("\nAll transactions already have predictions.")

    except Exception as error:
        print(f"\nError: {error}")
        raise

    finally:
        if connection and connection.is_connected():
            connection.close()
            print("\nMySQL connection closed.")


if __name__ == "__main__":
    main()