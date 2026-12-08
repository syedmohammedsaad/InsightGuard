from ai_sql import ask_database

question = "How many transactions are in the database?"

try:
    response = ask_database(question)

    print("\nUSER QUESTION:")
    print(response["question"])

    print("\nAI-GENERATED SQL:")
    print(response["sql"])

    print("\nDATABASE RESULT:")
    print(response["result"])

except Exception as error:
    print("\nTEST FAILED:")
    print(error)