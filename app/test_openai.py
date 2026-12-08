import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Locate main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Get Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Initialize Gemini
client = genai.Client(api_key=api_key)

try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Say: Gemini AI connection successful!"
    )

    print("SUCCESS: Gemini API connected!")
    print("AI Response:", response.text)

except Exception as error:
    print("Gemini connection failed:")
    print(error)