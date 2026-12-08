# InsightGuard

AI-powered financial fraud and data analytics Streamlit application.

## Run locally

1. Install Python 3.10–3.12 (recommended for package compatibility).
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your Gemini API key.
5. Start the app from the project root:

   ```bash
   streamlit run app/app.py
   ```

6. Upload your own CSV dataset in the app.

## Deploy to Streamlit Community Cloud

- Push this project to a GitHub repository.
- In Streamlit Community Cloud, select the repository, branch `main`, and app file `app/app.py`.
- Add the following under the app's Secrets settings:

   ```toml
   GEMINI_API_KEY = "your-key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```

Never commit `.env`, Streamlit secrets, API keys, passwords, private datasets, or trained model artifacts to a public repository.

## Data and model artifacts

Datasets and serialized model files are intentionally excluded from this deployment bundle. Upload a CSV through the app when it runs. Model artifacts can be recreated by training from the uploaded dataset.

## Current application scope

This package preserves the submitted Streamlit application, SQL helper, ETL scripts, SQL examples, and project images. It does not include private data or locally stored model binaries.
