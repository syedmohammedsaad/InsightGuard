import mysql.connector
from getpass import getpass

try:
    connection = mysql.connector.connect(
        host="localhost",
        port=3306,
        user="fraud_app",
        password=getpass("Enter your MySQL password: "),
        database="fraud_detection_db"
    )

    print("SUCCESS: Python connected to MySQL!")

    cursor = connection.cursor()
    cursor.execute("SELECT COUNT(*) FROM transactions")

    print("Total transactions:", cursor.fetchone()[0])

    cursor.close()
    connection.close()

except mysql.connector.Error as error:
    print("CONNECTION FAILED:", error)