import mysql.connector
from getpass import getpass


def load_data(df):
    connection = None
    cursor = None

    try:
        print("\nStarting ETL Load stage...")

        password = getpass("Enter your MySQL password: ")

        connection = mysql.connector.connect(
            host="localhost",
            port=3306,
            user="fraud_app",
            password=password,
            database="fraud_detection_db"
        )

        cursor = connection.cursor()

        print("Connected to MySQL successfully!")

        # Check existing transaction records
        cursor.execute("SELECT COUNT(*) FROM transactions")
        existing_count = cursor.fetchone()[0]

        source_count = len(df)

        print(f"Records in source dataset: {source_count}")
        print(f"Records already in MySQL: {existing_count}")

        # Prevent duplicate loading
        if existing_count == source_count:
            print("\nETL LOAD VALIDATION: PASSED")
            print("Dataset is already loaded in MySQL.")
            print("No duplicate records inserted.")
        else:
            raise ValueError(
                "Source and database record counts do not match. "
                "Manual review is required before loading."
            )

        print("\nETL Load stage completed successfully!")

    except Exception as error:
        print(f"\nETL Load failed: {error}")
        raise

    finally:
        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()
            print("MySQL connection closed.")


if __name__ == "__main__":
    from extract import extract_data
    from transform import transform_data

    raw_data = extract_data()
    cleaned_data = transform_data(raw_data)

    load_data(cleaned_data)