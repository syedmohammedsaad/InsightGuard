import pandas as pd
from pathlib import Path


def extract_data():

    # Locate project directory
    project_dir = Path(__file__).resolve().parent.parent

    # CSV dataset path
    file_path = project_dir / "dataset" / "creditcard.csv"

    print("Starting data extraction...")

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    # Read CSV file
    df = pd.read_csv(file_path)

    print("Data extraction completed successfully!")
    print(f"Total records extracted: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    return df


if __name__ == "__main__":

    data = extract_data()

    print("\nDataset Preview:")
    print(data.head())

    print("\nDataset Information:")
    print(data.info())