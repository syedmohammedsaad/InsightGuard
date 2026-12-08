
import os
import re
from pathlib import Path

import pandas as pd
import sqlglot
from sqlglot import exp
from dotenv import load_dotenv
from google import genai
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_NAME = os.getenv("DB_NAME", "fraud_detection_db")
DB_USER = os.getenv("DB_USER", "fraud_readonly")
DB_PASSWORD = os.getenv("DB_PASSWORD")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

if not DB_PASSWORD:
    raise ValueError("DB_PASSWORD missing in .env")


# --------------------------------------------------
# 2. INITIALIZE GEMINI
# --------------------------------------------------

client = genai.Client(api_key=GEMINI_API_KEY)

MODEL_NAME = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 3. MYSQL CONNECTION
# --------------------------------------------------

database_url = URL.create(
    drivername="mysql+pymysql",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME
)

engine = create_engine(
    database_url,
    pool_pre_ping=True,
    connect_args={"connect_timeout": 10}
)


# --------------------------------------------------
# 4. DATABASE SCHEMA
# --------------------------------------------------

DATABASE_SCHEMA = """
Database: fraud_detection_db

Tables:

1. transactions
- transaction_id
- Time
- V1 through V28
- Amount
- Class

Class:
0 = Legitimate transaction
1 = Actual fraudulent transaction

2. fraud_predictions
- prediction_id
- transaction_id
- fraud_probability
- predicted_class
- risk_level
- prediction_timestamp

3. vw_fraud_summary
- total_transactions
- legitimate_transactions
- fraudulent_transactions
- fraud_percentage
- total_transaction_amount
- fraudulent_transaction_amount

4. vw_prediction_summary
- total_predictions
- predicted_legitimate
- predicted_fraud
- average_fraud_probability

5. vw_confusion_matrix
- true_positives
- true_negatives
- false_positives
- false_negatives

6. vw_model_metrics
- accuracy
- precision_score
- recall_score
- f1_score
"""


# --------------------------------------------------
# 5. GENERATE SQL USING GEMINI
# --------------------------------------------------

def generate_sql(question):

    prompt = f"""
You are an expert MySQL analyst.

Convert the user's question into one MySQL SELECT query.

DATABASE SCHEMA:
{DATABASE_SCHEMA}

RULES:
1. Generate only SELECT statements.
2. Never generate INSERT, UPDATE, DELETE or DROP.
3. Never use multiple SQL statements.
4. Use only the listed tables and views.
5. Use correct MySQL syntax.
6. Return only SQL without Markdown.
7. Limit large result sets to 100 rows.
8. Do not invent database columns.

USER QUESTION:
{question}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text.strip()


# --------------------------------------------------
# 6. VALIDATE SQL QUERY
# --------------------------------------------------

def validate_sql(query):

    query = query.strip()

    # Remove Markdown formatting if present
    query = re.sub(r"^```(?:sql)?\s*", "", query, flags=re.IGNORECASE)
    query = re.sub(r"\s*```$", "", query)

    # Reject comments and multiple statements
    if "--" in query or "/*" in query or "*/" in query:
        raise ValueError("SQL comments are not allowed.")

    if ";" in query.rstrip(";"):
        raise ValueError("Multiple SQL statements are not allowed.")

    try:
        parsed = sqlglot.parse(query, read="mysql")

        if len(parsed) != 1 or parsed[0] is None:
            raise ValueError("Invalid SQL query.")

        tree = parsed[0]

        if not isinstance(tree, exp.Select):
            raise ValueError("Only SELECT queries are permitted.")

        # Reject SELECT INTO and locking queries
        if tree.args.get("into") or tree.args.get("locks"):
            raise ValueError("SELECT INTO and locking queries are not allowed.")

        # Allow only approved database tables and views
        allowed_tables = {
            "transactions",
            "fraud_predictions",
            "vw_fraud_summary",
            "vw_prediction_summary",
            "vw_confusion_matrix",
            "vw_model_metrics"
        }

        for table in tree.find_all(exp.Table):
            if table.name.lower() not in allowed_tables:
                raise ValueError(
                    f"Table not permitted: {table.name}"
                )

            if table.db or table.catalog:
                raise ValueError("Qualified table references are not allowed.")

        return tree.sql(dialect="mysql")

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(f"SQL validation failed: {error}")


# --------------------------------------------------
# 7. EXECUTE SAFE SQL
# --------------------------------------------------
def execute_sql(query):
    safe_query = validate_sql(query)

    with engine.connect() as connection:
        result = pd.read_sql_query(
            text(safe_query),
            connection
        )

    return result

# --------------------------------------------------
# 8. COMPLETE AI QUERY FUNCTION
# --------------------------------------------------

def ask_database(question):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    sql_query = generate_sql(question)

    safe_query = validate_sql(sql_query)

    result = execute_sql(safe_query)

    return {
        "question": question,
        "sql": safe_query,
        "result": result
    }
