import pandas as pd


EXPECTED_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount", "Class"]
)


def transform_data(df):

    print("\nStarting data transformation...")

    df = df.copy()

    # 1. Validate columns
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError("Dataset columns do not match the expected structure.")

    print("Column validation: PASSED")

    # 2. Check missing values
    missing_count = df.isnull().sum().sum()

    print(f"Missing values: {missing_count}")

    if missing_count > 0:
        raise ValueError("Missing values detected. Review the source dataset.")

    # 3. Check duplicate records
    duplicate_count = df.duplicated().sum()

    print(f"Duplicate records found: {duplicate_count}")

    # Preserve original dataset.
    # Do not silently delete transactions.
    if duplicate_count > 0:
        print("Duplicate records require review.")

    # 4. Validate data types
    numeric_columns = EXPECTED_COLUMNS

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="raise")

    print("Data type validation: PASSED")

    # 5. Validate transaction amounts
    if (df["Amount"] < 0).any():
        raise ValueError("Negative transaction amounts detected.")

    print("Transaction amount validation: PASSED")

    # 6. Validate fraud labels
    if not df["Class"].isin([0, 1]).all():
        raise ValueError("Invalid fraud labels detected.")

    print("Fraud label validation: PASSED")

    # 7. Check infinite values
    if not df.select_dtypes(include="number").map(
        lambda x: abs(x) == float("inf")
    ).sum().sum() == 0:
        raise ValueError("Infinite values detected.")

    print("Infinite value validation: PASSED")

    print("\nTransformation completed successfully!")
    print(f"Total records: {len(df)}")

    return df


if __name__ == "__main__":

    from extract import extract_data

    raw_data = extract_data()

    cleaned_data = transform_data(raw_data)

    print("\nTransformed Dataset Preview:")
    print(cleaned_data.head())

    print("\nFraud Distribution:")
    print(cleaned_data["Class"].value_counts())