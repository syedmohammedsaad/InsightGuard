"""
AI-Powered Financial Fraud & Data Analytics Platform
Dynamic CSV analytics, supervised ML, explainability, and Gemini SQL assistant.

Run:
    streamlit run app/app.py

Required packages:
    streamlit pandas numpy plotly scikit-learn shap matplotlib
    google-genai python-dotenv sqlglot joblib openpyxl
"""

import io
import os
import re
import sqlite3
import hashlib
import warnings
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_absolute_error,
    mean_squared_error, r2_score
)

warnings.filterwarnings("ignore", category=FutureWarning)

# Gemini 2.5 Flash was retired on 20 October 2026.
# Automatically replace old .env values so existing setups keep working.
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
LEGACY_GEMINI_MODELS = {
    "gemini-2.5-flash", "gemini-2.5-flash-lite",
    "gemini-2.0-flash", "gemini-2.0-flash-lite",
}

def get_gemini_model():
    configured = os.getenv("GEMINI_MODEL", "").strip()
    if not configured or configured in LEGACY_GEMINI_MODELS:
        return GEMINI_DEFAULT_MODEL
    return configured

# ---------------------------------------------------------------------
# PAGE CONFIG + THEME
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="InsightGuard | AI Data & Fraud Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""
<style>
:root { color-scheme: light; }
.block-container {max-width: 1500px; padding: 1.35rem 2rem 3rem;}
[data-testid="stAppViewContainer"] {background: #f5f7fb;}
[data-testid="stHeader"] {background: rgba(245,247,251,.9);}
.hero {
  padding: 1.35rem 1.6rem; border-radius: 18px;
  background: linear-gradient(120deg,#10243d 0%,#174b68 55%,#167d83 100%);
  color: white; margin-bottom: 1rem;
}
.hero h1 {color:white; margin:0; font-size:2rem; letter-spacing:-.5px;}
.hero p {color:#d8e8f1; margin:.4rem 0 0 0; font-size:1rem;}
.section-card {
  background:white; border:1px solid #e6ebf2; border-radius:14px;
  padding:1rem 1.1rem; margin:.3rem 0 .8rem 0;
}
div[data-testid="stMetric"] {
  background:white; border:1px solid #e6ebf2; padding:14px 16px;
  border-radius:13px; box-shadow:0 2px 8px rgba(20,40,70,.035);
}
div.stButton > button, div.stDownloadButton > button {
  border-radius:9px; font-weight:600; min-height:2.5rem;
}
[data-testid="stDataFrame"] {border:1px solid #e6ebf2; border-radius:10px;}
[data-testid="stChatMessage"] {border:1px solid #e6ebf2; border-radius:13px;}
.small-muted {color:#64748b; font-size:.88rem;}
[data-testid="stSidebar"] {background:#eef3f8;}

/* Responsive foundation: desktop, tablet and phone */
html, body, [data-testid="stAppViewContainer"] {max-width:100%; overflow-x:hidden;}
[data-testid="stMainBlockContainer"] {width:100%; min-width:0;}
[data-testid="stHorizontalBlock"] {flex-wrap:wrap; gap:.75rem;}
[data-testid="stHorizontalBlock"] > [data-testid="column"] {min-width:0;}
[data-testid="stDataFrame"], [data-testid="stTable"] {max-width:100%; overflow-x:auto;}
[data-testid="stPlotlyChart"] {width:100%; min-width:0;}
[data-testid="stTabs"] [role="tablist"] {gap:.25rem; overflow-x:auto; flex-wrap:nowrap;}
[data-testid="stTabs"] button[role="tab"] {white-space:nowrap; flex:0 0 auto;}
[data-testid="stSidebar"] {max-width:min(20rem, 85vw);}

@media (max-width: 900px) {
  .block-container {padding:1rem 1rem 2rem;}
  .hero {padding:1.1rem 1.2rem;}
  .hero h1 {font-size:1.7rem;}
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {flex:1 1 calc(50% - .75rem) !important; width:calc(50% - .75rem) !important;}
}
@media (max-width: 600px) {
  .block-container {padding:.7rem .65rem 1.5rem;}
  .hero {padding:1rem; border-radius:13px;}
  .hero h1 {font-size:1.4rem;}
  .hero p {font-size:.88rem; line-height:1.4;}
  [data-testid="stHorizontalBlock"] {gap:.45rem;}
  [data-testid="stHorizontalBlock"] > [data-testid="column"] {flex:1 1 100% !important; width:100% !important; min-width:100% !important;}
  div[data-testid="stMetric"] {padding:10px 12px;}
  [data-testid="stTabs"] button[role="tab"] {padding:.45rem .6rem; font-size:.82rem;}
  [data-testid="stDataFrame"] {font-size:.78rem;}
  div.stButton > button, div.stDownloadButton > button {width:100%; min-height:2.7rem; white-space:normal;}
  [data-testid="stPlotlyChart"] {overflow-x:auto;}
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🛡️ InsightGuard</h1>
  <p>AI-powered data analytics, fraud detection, predictive modelling and explainable insights</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def human_bytes(size):
    if size < 1024:
        return f"{size} B"
    if size < 1024**2:
        return f"{size/1024:.1f} KB"
    return f"{size/1024**2:.1f} MB"


def clean_frame(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # Make duplicate column names unique for SQL and dataframe operations.
    seen, new_cols = {}, []
    for col in df.columns:
        count = seen.get(col, 0)
        seen[col] = count + 1
        new_cols.append(col if count == 0 else f"{col}_{count}")
    df.columns = new_cols
    return df


def dataset_fingerprint(df):
    sample = df.head(100).to_csv(index=False).encode("utf-8", errors="replace")
    meta = f"{df.shape}|{list(df.columns)}|{str(df.dtypes.tolist())}".encode()
    return hashlib.sha256(meta + sample).hexdigest()


def restore_model_for_dataset(model_store, fingerprint):
    """Find and restore a model artifact matching the currently uploaded dataset."""
    preferred = Path(model_store) / f"insightguard_model_{fingerprint}.joblib"
    candidates = [preferred] if preferred.exists() else sorted(
        Path(model_store).glob("insightguard_model_*.joblib"),
        key=lambda item: item.stat().st_mtime,
        reverse=True
    )
    for artifact in candidates:
        try:
            payload = joblib.load(artifact)
            if isinstance(payload, dict) and payload.get("fingerprint") == fingerprint:
                return payload, artifact
        except Exception:
            continue
    return None, None


def profile_data(df):
    return pd.DataFrame({
        "Column": df.columns,
        "Data Type": [str(x) for x in df.dtypes],
        "Non-null": [int(df[c].notna().sum()) for c in df.columns],
        "Missing": [int(df[c].isna().sum()) for c in df.columns],
        "Missing %": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
        "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })


def split_column_types(df, target):
    features = [c for c in df.columns if c != target]
    numeric = [
        c for c in features
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical


def build_preprocessor(numeric_cols, categorical_cols):
    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", numeric_pipe, numeric_cols))
    if categorical_cols:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=50))
        ])
        transformers.append(("categorical", categorical_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_feature_names(preprocessor, numeric_cols, categorical_cols):
    names = list(numeric_cols)
    if categorical_cols:
        encoder = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
        try:
            names.extend(encoder.get_feature_names_out(categorical_cols).tolist())
        except Exception:
            names.extend([f"{c}_encoded" for c in categorical_cols])
    return names


def is_classification_target(y):
    if not (pd.api.types.is_numeric_dtype(y) and y.nunique(dropna=True) > 20):
        return True
    return False


def safe_sql_query(question, df):
    """Ask Gemini for SELECT SQL over the current uploaded dataframe in SQLite."""
    try:
        from dotenv import load_dotenv
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "AI dependencies are missing. Install google-genai and python-dotenv."
        ) from exc

    project_dir = Path(__file__).resolve().parent.parent
    load_dotenv(project_dir / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured. Add it to .env locally or Streamlit Secrets when deployed.")

    schema_lines = []
    for col in df.columns:
        schema_lines.append(f'- "{col}" ({df[col].dtype})')
    schema = "\n".join(schema_lines)

    client = genai.Client(api_key=api_key)
    prompt = f"""
You convert questions into SQLite SELECT queries for the CURRENT uploaded dataset.
Table name: uploaded_data
Columns:
{schema}

Rules:
- Return only one SQLite SELECT query, no markdown and no explanation.
- Use only table uploaded_data and the listed columns.
- Quote column names with double quotes when needed.
- Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH, or multiple statements.
- Do not assume columns that are not listed.
- Add LIMIT 100 for row-level results; aggregate results may return one/few rows.
- If the question cannot be answered from these columns, return SELECT 'Not enough columns in this dataset' AS message.

Question: {question}
"""
    response = client.models.generate_content(
        model=get_gemini_model(),
        contents=prompt
    )
    raw = (response.text or "").strip()
    raw = re.sub(r"^```(?:sql)?\s*|\s*```$", "", raw, flags=re.I).strip()
    if ";" in raw.rstrip(";"):
        raise ValueError("AI returned multiple SQL statements; request was blocked.")
    query = raw.rstrip(";").strip()
    if not re.match(r"(?is)^select\b", query):
        raise ValueError("Only SELECT queries are permitted.")
    forbidden = re.compile(
        r"\b(insert|update|delete|drop|alter|create|replace|pragma|attach|detach|vacuum|"
        r"reindex|analyze|load_extension|readfile|writefile)\b", re.I
    )
    if forbidden.search(query):
        raise ValueError("The generated SQL contained a prohibited operation.")
    if re.search(r"\b(uploaded_data)\b", query, re.I) is None and "Not enough columns" not in query:
        raise ValueError("The query did not reference the uploaded dataset.")
    # Restrict the query to a single read-only SELECT and a bounded output.
    if not re.search(r"\blimit\s+\d+\b", query, re.I) and not re.search(r"\b(group\s+by|count\s*\(|sum\s*\(|avg\s*\(|min\s*\(|max\s*\()", query, re.I):
        query += " LIMIT 100"
    return query


@st.cache_resource(show_spinner="Preparing fast SQL workspace…", max_entries=4)
def get_sqlite_connection(fingerprint, _df):
    """Build the in-memory SQLite table once per dataset, not once per question."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    _df.to_sql("uploaded_data", conn, index=False, if_exists="replace", chunksize=10000)
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-64000")
    conn.commit()
    return conn


def run_dataset_sql(df, query, fingerprint=None):
    """Execute one read-only SELECT against a cached SQLite copy of the dataset."""
    if fingerprint is None:
        fingerprint = dataset_fingerprint(df)
    conn = get_sqlite_connection(fingerprint, df)
    # SQLite authorizer blocks writes and schema changes even if SQL validation misses one.
    denied = {
        sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
        sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_TABLE,
        sqlite3.SQLITE_CREATE_TEMP_INDEX, sqlite3.SQLITE_CREATE_TEMP_TABLE,
        sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_TABLE,
        sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH,
    }
    def authorizer(action, arg1, arg2, db_name, trigger):
        return sqlite3.SQLITE_DENY if action in denied else sqlite3.SQLITE_OK
    conn.set_authorizer(authorizer)
    try:
        return pd.read_sql_query(query, conn)
    finally:
        conn.set_authorizer(None)


def explain_result(question, query, result):
    from dotenv import load_dotenv
    from google import genai
    project_dir = Path(__file__).resolve().parent.parent
    load_dotenv(project_dir / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            key = None
    if not key:
        return "The SQL result is shown above. Add GEMINI_API_KEY to enable natural-language explanations."
    client = genai.Client(api_key=key)
    data_text = result.head(25).to_json(orient="records", force_ascii=False)
    prompt = f"""
Explain this dataset query result to a business user in clear, concise language.
Use only facts present in the query result. Do not invent causes.
If the target/label is not known to represent verified fraud, do not call it confirmed fraud.
Question: {question}
SQL: {query}
Result: {data_text}
Give a direct answer and up to 2 useful observations.
"""
    response = client.models.generate_content(
        model=get_gemini_model(),
        contents=prompt
    )
    return response.text or "The query completed successfully."


# ---------------------------------------------------------------------
# SIDEBAR: WORKSPACE SETTINGS
# ---------------------------------------------------------------------

with st.sidebar:
    st.markdown("## Workspace")
    st.markdown("**1 · Data**")
    uploaded_file = st.file_uploader(
        "Upload any CSV dataset",
        type=["csv"],
        help="The platform profiles any tabular CSV. Supervised ML requires a target column."
    )
    st.markdown("---")
    st.markdown("**2 · Analysis**")
    st.caption("Explore data quality, distributions, relationships and AI-assisted queries.")
    st.markdown("---")
    st.markdown("**3 · Modelling**")
    st.caption("Train a model when your dataset contains a suitable target column.")
    st.markdown("---")
    st.markdown("**Privacy & execution**")
    st.caption(
        "Uploaded data is processed in this Streamlit session. AI questions send "
        "the column names and your question to Gemini; query results are sent for "
        "plain-language explanations. Avoid uploading confidential data unless "
        "your organization's policies permit this."
    )

if uploaded_file is None:
    st.info("Upload a CSV file from the left panel to begin.")
    st.markdown("### Platform workflow")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("01", "Upload", "Any tabular CSV")
    c2.metric("02", "Explore", "Quality & patterns")
    c3.metric("03", "Predict", "Train with a target")
    c4.metric("04", "Explain", "AI + SHAP")
    st.stop()

# ---------------------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------------------

try:
    raw_df = pd.read_csv(uploaded_file, low_memory=False)
    df = clean_frame(raw_df)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

if df.empty or len(df.columns) < 1:
    st.error("The uploaded dataset is empty.")
    st.stop()

# Remove completely empty rows/columns only; do not silently remove duplicates.
empty_cols = [c for c in df.columns if df[c].isna().all()]
if empty_cols:
    df = df.drop(columns=empty_cols)

fingerprint = dataset_fingerprint(df)
if st.session_state.get("dataset_fingerprint") != fingerprint:
    st.session_state["dataset_fingerprint"] = fingerprint
    st.session_state["trained_model"] = None
    st.session_state["model_fingerprint"] = None
    st.session_state["ai_history"] = []
    st.session_state["shap_cache"] = {}
    st.session_state["shap_result"] = None

# Restore a previously trained model for this exact dataset after app reruns,
# browser refreshes, or Streamlit restarts.
model_store = Path(__file__).resolve().parent.parent / "models"
model_store.mkdir(parents=True, exist_ok=True)
model_artifact = model_store / f"insightguard_model_{fingerprint}.joblib"
if not st.session_state.get("trained_model"):
    restored_model, restored_path = restore_model_for_dataset(model_store, fingerprint)
    if restored_model is not None:
        st.session_state["trained_model"] = restored_model
        st.session_state["model_fingerprint"] = fingerprint
        st.session_state["model_restore_path"] = str(restored_path)

# Normalize common text null tokens.
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)

# ---------------------------------------------------------------------
# EXECUTIVE OVERVIEW
# ---------------------------------------------------------------------

st.subheader("Dataset overview")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Records", f"{len(df):,}")
m2.metric("Columns", f"{len(df.columns):,}")
m3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
m4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
m5.metric("File size", human_bytes(uploaded_file.size))

st.caption(
    f"Dataset: **{uploaded_file.name}** · "
    f"{len(df):,} rows × {len(df.columns):,} columns"
)

# ---------------------------------------------------------------------
# HIERARCHICAL NAVIGATION
# ---------------------------------------------------------------------

tab_overview, tab_explore, tab_ai, tab_model, tab_shap, tab_reports = st.tabs([
    "① Overview",
    "② Explore Data",
    "③ AI Analyst",
    "④ Predictive Modelling",
    "⑤ Explainable AI (SHAP)",
    "⑥ Reports"
])

# ---------------------------------------------------------------------
# TAB 1: OVERVIEW
# ---------------------------------------------------------------------

with tab_overview:
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### Data preview")
        st.dataframe(df.head(12), use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Data quality")
        quality = profile_data(df)
        st.dataframe(
            quality[["Column", "Data Type", "Missing %", "Unique Values"]],
            use_container_width=True, hide_index=True, height=390
        )
    st.markdown("#### Numeric summary")
    numeric_df = df.select_dtypes(include=np.number)
    if not numeric_df.empty:
        st.dataframe(numeric_df.describe().T.round(3), use_container_width=True)
    else:
        st.info("No numeric columns were detected.")

# ---------------------------------------------------------------------
# TAB 2: EXPLORE DATA
# ---------------------------------------------------------------------

with tab_explore:
    st.markdown("#### Data quality and profiling")
    profile = profile_data(df)
    st.dataframe(profile, use_container_width=True, hide_index=True)

    numeric_cols_all = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols_all = [c for c in df.columns if c not in numeric_cols_all]

    st.markdown("#### Column distribution")
    available_cols = df.columns.tolist()
    default_col = numeric_cols_all[0] if numeric_cols_all else available_cols[0]
    chosen_col = st.selectbox(
        "Choose a column to visualize", available_cols,
        index=available_cols.index(default_col), key="distribution_col"
    )
    series = df[chosen_col].dropna()
    if series.empty:
        st.warning("This column contains no non-missing values.")
    elif pd.api.types.is_numeric_dtype(series):
        fig = px.histogram(
            df, x=chosen_col, nbins=40, marginal="box",
            title=f"Distribution of {chosen_col}", template="plotly_white"
        )
        fig.update_layout(height=390)
        st.plotly_chart(fig, use_container_width=True)
    else:
        counts = series.astype(str).value_counts().head(20).reset_index()
        counts.columns = [chosen_col, "Count"]
        fig = px.bar(
            counts, x="Count", y=chosen_col, orientation="h",
            title=f"Top values in {chosen_col}", template="plotly_white"
        )
        fig.update_layout(height=390, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Correlation analysis")
    if len(numeric_cols_all) >= 2:
        corr = df[numeric_cols_all].corr(numeric_only=True)
        fig_corr = px.imshow(
            corr, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Numeric feature correlation"
        )
        fig_corr.update_layout(height=min(750, 280 + 25 * len(corr)))
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("At least two numeric columns are needed for correlation analysis.")

    with st.expander("Advanced data checks"):
        st.write("Duplicate rows:", int(df.duplicated().sum()))
        st.write("Infinite numeric values:")
        if numeric_cols_all:
            inf_counts = pd.Series({
                c: int(np.isinf(pd.to_numeric(df[c], errors="coerce")).sum())
                for c in numeric_cols_all
            }, name="Infinite values")
            st.dataframe(inf_counts.to_frame(), use_container_width=True)
        st.write("Potential identifier columns:")
        id_cols = [
            c for c in df.columns
            if re.search(r"(^id$|_id$|transaction.?id|customer.?id|account.?id)", c, re.I)
        ]
        st.write(id_cols if id_cols else "No obvious identifier column detected.")

# ---------------------------------------------------------------------
# TAB 3: AI ANALYST - SQL ON THE CURRENT UPLOADED DATASET
# ---------------------------------------------------------------------

with tab_ai:
    st.markdown("#### Ask questions about this dataset")
    st.caption(
        "Questions are converted into read-only SQL against your current uploaded CSV. "
        "No fixed credit-card schema is assumed."
    )
    examples = [
        "How many records are in this dataset?",
        "Show the top 10 rows sorted by the first numeric column.",
        "Which columns have the most missing values?",
        "Show the average of the numeric columns.",
        "Show the top 10 records by transaction amount.",
        "Count records by fraud class and calculate the fraud percentage.",
        "Find duplicate transaction IDs.",
        "Show missing-value counts for every column."
    ]
    ex_cols = st.columns(2)
    clicked_example = None
    for i, ex in enumerate(examples):
        if ex_cols[i % 2].button(ex, key=f"example_{i}", use_container_width=True):
            clicked_example = ex

    if "ai_history" not in st.session_state:
        st.session_state["ai_history"] = []

    for item in st.session_state["ai_history"]:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item.get("sql"):
                with st.expander("View generated SQL"):
                    st.code(item["sql"], language="sql")
            if item.get("table") is not None:
                st.dataframe(item["table"], use_container_width=True, hide_index=True)

    with st.expander("⚡ SQL Workbench — run your own read-only SQL", expanded=False):
        st.caption("The dataset is loaded into SQLite once per upload. Use SELECT statements only. Results are capped at 5,000 rows.")
        manual_sql = st.text_area(
            "SQL query", value='SELECT COUNT(*) AS total_records FROM uploaded_data',
            height=110, key="manual_sql_query"
        )
        if st.button("Run SQL query", key="run_manual_sql", type="secondary"):
            try:
                q = manual_sql.strip().rstrip(";")
                if not re.match(r"(?is)^select\b", q):
                    raise ValueError("Only SELECT statements are allowed.")
                if ";" in q:
                    raise ValueError("Only one SQL statement is allowed.")
                if re.search(r"(?i)\b(insert|update|delete|drop|alter|create|pragma|attach|detach|vacuum|replace)\b", q):
                    raise ValueError("The query contains a prohibited SQL operation.")
                if not re.search(r"(?i)\blimit\s+\d+\b", q):
                    q += " LIMIT 5000"
                with st.spinner("Running cached SQLite query…"):
                    manual_result = run_dataset_sql(df, q, fingerprint)
                st.session_state["manual_sql_result"] = manual_result
                st.session_state["manual_sql_executed"] = q
            except Exception as exc:
                st.error(f"SQL query failed: {exc}")
        if st.session_state.get("manual_sql_result") is not None:
            st.code(st.session_state.get("manual_sql_executed", ""), language="sql")
            st.dataframe(st.session_state["manual_sql_result"], use_container_width=True, hide_index=True)
            st.download_button(
                "Download SQL result (CSV)",
                st.session_state["manual_sql_result"].to_csv(index=False).encode("utf-8"),
                "sql_query_result.csv", "text/csv", key="download_manual_sql_result"
            )

    prompt = st.chat_input("Ask anything about the uploaded dataset...")
    current_question = clicked_example or prompt

    if current_question:
        st.session_state["ai_history"].append({
            "role": "user", "content": current_question
        })
        try:
            with st.spinner("Gemini is analyzing your question..."):
                generated_sql = safe_sql_query(current_question, df)
                result = run_dataset_sql(df, generated_sql, fingerprint)
                explanation = explain_result(
                    current_question, generated_sql, result
                )
            st.session_state["ai_history"].append({
                "role": "assistant",
                "content": explanation,
                "sql": generated_sql,
                "table": result
            })
        except Exception as exc:
            st.session_state["ai_history"].append({
                "role": "assistant",
                "content": f"Unable to answer this question: {exc}"
            })
        st.rerun()

    if st.session_state["ai_history"]:
        if st.button("Clear AI conversation"):
            st.session_state["ai_history"] = []
            st.rerun()

# ---------------------------------------------------------------------
# TAB 4: DYNAMIC SUPERVISED MACHINE LEARNING
# ---------------------------------------------------------------------

with tab_model:
    st.markdown("#### Train a model on your dataset")
    st.caption(
        "Select the column you want to predict. The platform detects numeric and "
        "categorical features, imputes missing values and encodes categories."
    )

    target_candidates = [
        c for c in df.columns
        if 2 <= df[c].nunique(dropna=True) <= min(max(20, int(len(df) * 0.2)), 100)
    ]
    suggested_target = next(
        (c for c in ["Class", "class", "Fraud", "fraud", "target", "Target", "label", "Label"]
         if c in df.columns),
        target_candidates[0] if target_candidates else df.columns[-1]
    )

    target_col = st.selectbox(
        "Target column (what should the model predict?)",
        df.columns.tolist(),
        index=df.columns.get_loc(suggested_target),
        key="ml_target"
    )
    task = st.radio(
        "Problem type",
        ["Auto-detect", "Classification", "Regression"],
        horizontal=True,
        help="Auto-detect treats low-cardinality targets as classification."
    )

    model_options = st.columns(3)
    test_size = model_options[0].selectbox(
        "Test data proportion", [0.2, 0.25, 0.3], index=0
    )
    n_estimators = model_options[1].select_slider(
        "Number of trees", options=[50, 75, 100, 150], value=100,
        help="100 trees is a balanced default for the free cloud environment."
    )
    max_rows = model_options[2].selectbox(
        "Training row limit", [25000, 10000, 50000, 100000, "Use all rows"],
        index=0, format_func=lambda value: f"{value:,} rows" if isinstance(value, int) else value,
        help="25,000 rows is recommended to keep memory use within Streamlit Cloud limits."
    )

    excluded_features = st.multiselect(
        "Exclude identifier / leakage columns (optional)",
        [c for c in df.columns if c != target_col],
        default=[
            c for c in df.columns if c != target_col
            and re.search(r"(^id$|_id$|transaction.?id|customer.?id)", c, re.I)
        ]
    )

    if st.button("Train predictive model", type="primary", use_container_width=True):
        try:
            # Select row indices before copying data. This avoids making a full
            # second copy of a large uploaded dataset during model training.
            valid_target_index = df.index[df[target_col].notna()]
            if max_rows != "Use all rows" and len(valid_target_index) > int(max_rows):
                rng = np.random.RandomState(42)
                selected_positions = rng.choice(
                    len(valid_target_index), size=int(max_rows), replace=False
                )
                selected_index = valid_target_index.take(selected_positions)
            else:
                selected_index = valid_target_index
            train_df = df.loc[selected_index].copy()
            y_raw = train_df[target_col]
            x_cols = [
                c for c in train_df.columns
                if c != target_col and c not in excluded_features
            ]
            if not x_cols:
                raise ValueError("No input feature columns remain after exclusions.")

            # Drop columns that are entirely empty or constant.
            x_cols = [
                c for c in x_cols
                if train_df[c].notna().any() and train_df[c].nunique(dropna=True) > 1
            ]
            if not x_cols:
                raise ValueError("No useful feature columns were found.")

            is_class = (
                is_classification_target(y_raw)
                if task == "Auto-detect" else task == "Classification"
            )

            if is_class:
                if y_raw.nunique() < 2:
                    raise ValueError("Classification requires at least two target classes.")
                if y_raw.nunique() > 50:
                    raise ValueError(
                        "The target has more than 50 unique classes. "
                        "Choose Regression or select a suitable target."
                    )
                label_encoder = LabelEncoder()
                y = label_encoder.fit_transform(y_raw.astype(str))
                stratify = y if pd.Series(y).value_counts().min() >= 2 else None
                model_kind = "classification"
            else:
                y = pd.to_numeric(y_raw, errors="coerce")
                valid = y.notna()
                train_df = train_df.loc[valid]
                y = y.loc[valid].astype(float)
                x_cols = [
                    c for c in x_cols if c in train_df.columns
                ]
                stratify = None
                label_encoder = None
                model_kind = "regression"

            X = train_df[x_cols].copy()
            num_cols, cat_cols = split_column_types(X.assign(**{target_col: y}), target_col)
            preprocessor = build_preprocessor(num_cols, cat_cols)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=stratify
            )

            estimator = (
                RandomForestClassifier(
                    n_estimators=n_estimators, random_state=42,
                    class_weight="balanced_subsample", n_jobs=1,
                    min_samples_leaf=2, max_depth=20
                )
                if is_class else
                RandomForestRegressor(
                    n_estimators=n_estimators, random_state=42,
                    n_jobs=1, min_samples_leaf=2, max_depth=20
                )
            )

            with st.spinner("Training and evaluating the model..."):
                X_train_t = preprocessor.fit_transform(X_train)
                X_test_t = preprocessor.transform(X_test)
                estimator.fit(X_train_t, y_train)
                predictions = estimator.predict(X_test_t)

            if is_class:
                metrics = {
                    "Accuracy": accuracy_score(y_test, predictions),
                    "Precision (weighted)": precision_score(
                        y_test, predictions, average="weighted", zero_division=0
                    ),
                    "Recall (weighted)": recall_score(
                        y_test, predictions, average="weighted", zero_division=0
                    ),
                    "F1 (weighted)": f1_score(
                        y_test, predictions, average="weighted", zero_division=0
                    )
                }
            else:
                metrics = {
                    "MAE": mean_absolute_error(y_test, predictions),
                    "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
                    "R²": r2_score(y_test, predictions)
                }

            st.session_state["trained_model"] = {
                "preprocessor": preprocessor,
                "estimator": estimator,
                "target": target_col,
                "features": x_cols,
                "numeric": num_cols,
                "categorical": cat_cols,
                "classification": is_class,
                "label_encoder": label_encoder,
                "metrics": metrics,
                "X_test": X_test.reset_index(drop=True),
                "y_test": np.asarray(y_test),
                "predictions": np.asarray(predictions),
                "predict_proba": (
                    estimator.predict_proba(X_test_t)
                    if is_class and hasattr(estimator, "predict_proba") else None
                ),
                "class_labels": (
                    label_encoder.classes_.tolist() if is_class else None
                ),
                "feature_names": make_feature_names(preprocessor, num_cols, cat_cols),
                "fingerprint": fingerprint,
                "model_kind": model_kind
            }
            # Persist model + held-out test data so the separate SHAP tab can
            # retrieve the same trained model after reruns or server restarts.
            saved_successfully = False
            try:
                joblib.dump(st.session_state["trained_model"], model_artifact, compress=3)
                st.session_state["model_fingerprint"] = fingerprint
                saved_successfully = True
            except Exception as save_error:
                st.warning(f"Model trained, but could not be saved for later sessions: {save_error}")
            st.session_state["shap_result"] = None
            if saved_successfully:
                st.success("Model training completed and saved for this dataset.")
            else:
                st.success("Model training completed. Keep this browser session open to use SHAP.")
        except Exception as exc:
            st.error(f"Model training failed: {exc}")

    trained = st.session_state.get("trained_model")
    if trained and trained.get("fingerprint") == fingerprint:
        st.markdown("#### Model performance")
        metric_cols = st.columns(len(trained["metrics"]))
        for col, (name, value) in zip(metric_cols, trained["metrics"].items()):
            fmt = f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)
            col.metric(name, fmt)

        # Build a row-level prediction table that retains the original test features.
        actual_values = np.asarray(trained["y_test"])
        predicted_values = np.asarray(trained["predictions"])
        if trained["classification"] and trained["label_encoder"] is not None:
            le = trained["label_encoder"]
            actual_display = le.inverse_transform(actual_values.astype(int))
            predicted_display = le.inverse_transform(predicted_values.astype(int))
        else:
            actual_display = actual_values
            predicted_display = predicted_values

        pred_df = trained["X_test"].copy().reset_index(drop=True)
        pred_df.insert(0, "Actual", actual_display)
        pred_df.insert(1, "Predicted", predicted_display)
        pred_df.insert(
            2, "Prediction Status",
            np.where(
                np.asarray(actual_display).astype(str) ==
                np.asarray(predicted_display).astype(str),
                "Correct", "Incorrect"
            )
        )

        if trained["classification"] and trained.get("predict_proba") is not None:
            labels = trained.get("class_labels") or []
            probability_matrix = np.asarray(trained["predict_proba"])
            for class_idx, class_label in enumerate(labels):
                pred_df[f"Probability — {class_label}"] = probability_matrix[:, class_idx]

        st.markdown("#### Test-set transaction predictions")
        st.caption(
            "These are model predictions for the held-out test dataset. "
            "They are not automatically written back to your source CSV or database."
        )
        st.dataframe(
            pred_df.head(100),
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "Download all test-set predictions",
            data=pred_df.to_csv(index=False).encode("utf-8"),
            file_name="test_set_predictions.csv",
            mime="text/csv",
            key="download_all_test_predictions"
        )

        # Fraud / alert investigation: TP, FP, FN and TN with filters and exports.
        if trained["classification"] and trained.get("class_labels"):
            class_labels = trained["class_labels"]
            label_text = [str(x).strip().lower() for x in class_labels]
            likely_positive = next(
                (class_labels[i] for i, label in enumerate(label_text)
                 if label in {"1", "fraud", "fraudulent", "yes", "true", "positive", "anomaly", "alert"}
                 or "fraud" in label or "anomaly" in label),
                class_labels[-1]
            )
            positive_label = st.selectbox(
                "Positive class to investigate (fraud / alert class)", class_labels,
                index=class_labels.index(likely_positive), key="positive_class_for_rows"
            )
            probability_matrix = trained.get("predict_proba")
            labels = trained.get("class_labels") or []
            positive_idx = labels.index(positive_label)
            threshold = 0.50
            if probability_matrix is not None and len(class_labels) == 2:
                threshold = st.slider(
                    "Fraud alert threshold", min_value=0.05, max_value=0.95,
                    value=0.50, step=0.05,
                    help="Lower thresholds flag more transactions; higher thresholds reduce alerts but may miss fraud.",
                    key="fraud_threshold"
                )
                probs = np.asarray(probability_matrix)[:, positive_idx]
                other_label = next(x for x in class_labels if x != positive_label)
                adjusted_display = np.where(probs >= threshold, positive_label, other_label)
                pred_df["Predicted"] = adjusted_display
                pred_df["Prediction Status"] = np.where(
                    np.asarray(actual_display).astype(str) == np.asarray(adjusted_display).astype(str),
                    "Correct", "Incorrect"
                )
                pred_df[f"Probability — {positive_label}"] = probs
                st.caption(f"The fraud rows and confusion matrix below use the selected threshold ({threshold:.2f}).")
            else:
                probs = (np.asarray(probability_matrix)[:, positive_idx]
                         if probability_matrix is not None else None)
                adjusted_display = np.asarray(predicted_display)

            actual_positive = np.asarray(actual_display).astype(str) == str(positive_label)
            predicted_positive = np.asarray(adjusted_display).astype(str) == str(positive_label)
            categories = np.select(
                [actual_positive & predicted_positive,
                 ~actual_positive & predicted_positive,
                 actual_positive & ~predicted_positive],
                ["True Positive — correctly detected", "False Positive — false alarm",
                 "False Negative — missed positive"],
                default="True Negative — correctly cleared"
            )
            pred_df["Fraud Review Category"] = categories
            tp = int(np.sum(actual_positive & predicted_positive))
            fp = int(np.sum(~actual_positive & predicted_positive))
            fn = int(np.sum(actual_positive & ~predicted_positive))
            tn = int(np.sum(~actual_positive & ~predicted_positive))
            precision_pos = tp / (tp + fp) if tp + fp else 0.0
            recall_pos = tp / (tp + fn) if tp + fn else 0.0
            specificity = tn / (tn + fp) if tn + fp else 0.0
            # Dedicated executive-style fraud investigation dashboard.
            total_alerts = tp + fp
            false_alarm_rate = fp / (fp + tn) if fp + tn else 0.0
            fraud_detection_rate = recall_pos
            investigation_summary = pd.DataFrame([
                {"Metric": "Total fraud alerts", "Value": total_alerts},
                {"Metric": "Confirmed fraud (true positives)", "Value": tp},
                {"Metric": "False alarms (false positives)", "Value": fp},
                {"Metric": "Missed fraud (false negatives)", "Value": fn},
                {"Metric": "Fraud detection rate / Recall", "Value": fraud_detection_rate},
                {"Metric": "False alarm rate", "Value": false_alarm_rate},
                {"Metric": "True negatives", "Value": tn},
                {"Metric": "Fraud precision", "Value": precision_pos},
                {"Metric": "Specificity", "Value": specificity},
                {"Metric": "Alert threshold", "Value": threshold},
                {"Metric": "Positive class", "Value": str(positive_label)},
                {"Metric": "Test-set transactions", "Value": len(pred_df)},
            ])

            st.markdown("### 🚨 Fraud Investigation Dashboard")
            st.caption(
                "Operational view of model alerts on the held-out test set. "
                "Confirmed fraud means a true positive in this labelled test data; alerts require real-world review."
            )
            # Use two KPI cards per row so the dashboard remains readable on
            # narrow laptop windows and tablets; phone CSS stacks these cards.
            dash1, dash2 = st.columns(2)
            dash1.metric("Total fraud alerts", f"{total_alerts:,}", help="True positives + false positives.")
            dash2.metric("Confirmed fraud", f"{tp:,}", help="Fraud cases correctly flagged by the model.")
            dash3, dash4 = st.columns(2)
            dash3.metric("False alarms", f"{fp:,}", help="Genuine transactions incorrectly flagged.")
            dash4.metric("Missed fraud", f"{fn:,}", help="Actual fraud cases not flagged by the model.")
            dash5, dash6 = st.columns(2)
            dash5.metric("Fraud detection rate (Recall)", f"{fraud_detection_rate:.2%}", help="TP / (TP + FN).")
            dash6.metric("False alarm rate", f"{false_alarm_rate:.2%}", help="FP / (FP + TN).")
            st.metric("Alert precision", f"{precision_pos:.2%}", help="TP / (TP + FP).")

            # Download an audit-friendly workbook with summary and drill-down sheets.
            report_buffer = io.BytesIO()
            try:
                with pd.ExcelWriter(report_buffer, engine="openpyxl") as writer:
                    investigation_summary.to_excel(writer, sheet_name="Dashboard Summary", index=False)
                    pred_df.to_excel(writer, sheet_name="All Test Predictions", index=False)
                    pred_df[pred_df["Fraud Review Category"] == "True Positive — correctly detected"].to_excel(
                        writer, sheet_name="Confirmed Fraud", index=False)
                    pred_df[pred_df["Fraud Review Category"] == "False Positive — false alarm"].to_excel(
                        writer, sheet_name="False Alarms", index=False)
                    pred_df[pred_df["Fraud Review Category"] == "False Negative — missed positive"].to_excel(
                        writer, sheet_name="Missed Fraud", index=False)
                    pred_df[pred_df["Fraud Review Category"] == "True Negative — correctly cleared"].to_excel(
                        writer, sheet_name="True Negatives", index=False)
                report_buffer.seek(0)
                st.download_button(
                    "📥 Download complete fraud investigation report (Excel)",
                    data=report_buffer.getvalue(),
                    file_name="InsightGuard_Fraud_Investigation_Report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="download_fraud_dashboard_excel_report"
                )
            except Exception as report_error:
                st.warning(f"Excel report could not be created: {report_error}. Use the CSV report downloads below.")

            with st.expander("View investigation KPI definitions", expanded=False):
                st.markdown(
                    "- **Total fraud alerts:** True positives + false positives.\n"
                    "- **Confirmed fraud:** True positives in the labelled test set.\n"
                    "- **False alarms:** False positives.\n"
                    "- **Missed fraud:** False negatives.\n"
                    "- **Fraud detection rate (Recall):** TP / (TP + FN).\n"
                    "- **False alarm rate:** FP / (FP + TN)."
                )

            st.markdown("#### Fraud investigation summary")
            a, b, c, d = st.columns(4)
            a.metric("True positives", f"{tp:,}", help="Actual positive transactions correctly flagged.")
            b.metric("False positives", f"{fp:,}", help="Non-fraud transactions incorrectly flagged.")
            c.metric("False negatives", f"{fn:,}", help="Actual positive transactions missed by the model.")
            d.metric("True negatives", f"{tn:,}", help="Non-fraud transactions correctly cleared.")
            a, b, c = st.columns(3)
            a.metric("Fraud precision", f"{precision_pos:.1%}")
            b.metric("Fraud recall", f"{recall_pos:.1%}")
            c.metric("Specificity", f"{specificity:.1%}")
            st.caption("Precision = share of alerts that are actual positives. Recall = share of actual positives detected. Specificity = share of negatives correctly cleared.")

            st.markdown("#### Investigate prediction categories")
            category_options = [
                "All categories", "True Positive — correctly detected",
                "False Positive — false alarm", "False Negative — missed positive",
                "True Negative — correctly cleared"
            ]
            selected_category = st.selectbox(
                "Filter transactions", category_options, key="fraud_category_filter"
            )
            search_text = st.text_input(
                "Search visible transaction values (optional)", key="fraud_rows_search"
            )
            filtered_rows = pred_df.copy()
            if selected_category != "All categories":
                filtered_rows = filtered_rows[filtered_rows["Fraud Review Category"] == selected_category]
            if search_text.strip():
                mask = filtered_rows.astype(str).apply(
                    lambda col: col.str.contains(search_text, case=False, na=False)
                ).any(axis=1)
                filtered_rows = filtered_rows[mask]
            st.write(f"Showing **{len(filtered_rows):,}** matching rows out of **{len(pred_df):,}** test records.")
            st.dataframe(filtered_rows, use_container_width=True, hide_index=True, height=430)
            st.download_button(
                "Download filtered investigation rows",
                filtered_rows.to_csv(index=False).encode("utf-8"),
                "fraud_investigation_filtered_rows.csv", "text/csv",
                key="download_filtered_investigation_rows"
            )
            st.download_button(
                "Download complete fraud investigation report",
                pred_df.to_csv(index=False).encode("utf-8"),
                "fraud_investigation_full_report.csv", "text/csv",
                key="download_full_investigation_rows"
            )
            st.markdown("#### Predicted positive / alert transactions")
            positive_rows = pred_df.loc[predicted_positive].copy()
            st.metric("Transactions flagged at selected threshold", f"{len(positive_rows):,}")
            if positive_rows.empty:
                st.info("No transactions were flagged at this threshold. Try lowering the threshold or reviewing model features.")
            else:
                st.dataframe(positive_rows, use_container_width=True, hide_index=True, height=350)
                st.download_button(
                    f"Download predicted {positive_label} transactions",
                    positive_rows.to_csv(index=False).encode("utf-8"),
                    "predicted_positive_transactions.csv", "text/csv",
                    key="download_predicted_positive_rows"
                )

        if trained["classification"]:
            cm_actual = np.asarray(actual_display).astype(str)
            cm_predicted = np.asarray(pred_df["Predicted"]).astype(str) if "pred_df" in locals() else np.asarray(predicted_display).astype(str)
            cm_labels = sorted(set(cm_actual) | set(cm_predicted))
            cm = confusion_matrix(cm_actual, cm_predicted, labels=cm_labels)
            fig_cm = px.imshow(
                cm, text_auto=True, aspect="auto",
                title="Confusion matrix", labels={"x": "Predicted", "y": "Actual"},
                x=cm_labels, y=cm_labels
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        # Feature importance
        try:
            importances = trained["estimator"].feature_importances_
            imp = pd.DataFrame({
                "Feature": trained["feature_names"],
                "Importance": importances
            }).sort_values("Importance", ascending=False).head(20)
            fig_imp = px.bar(
                imp.sort_values("Importance"),
                x="Importance", y="Feature", orientation="h",
                title="Top feature importance", template="plotly_white"
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        except Exception:
            st.info("Feature importance is not available for this model.")

with tab_shap:
    try:
        trained = st.session_state.get("trained_model")
        # Re-check disk when SHAP is opened; useful after session resets or refreshes.
        if not trained or trained.get("fingerprint") != fingerprint:
            restored_model, restored_path = restore_model_for_dataset(model_store, fingerprint)
            if restored_model is not None:
                st.session_state["trained_model"] = restored_model
                st.session_state["model_fingerprint"] = fingerprint
                st.session_state["model_restore_path"] = str(restored_path)
                trained = restored_model

        if not trained or trained.get("fingerprint") != fingerprint:
            st.warning("A saved model for this exact dataset was not found.")
            st.caption(f"Current dataset fingerprint: {fingerprint[:16]}…")
            st.caption(f"Model storage folder: {model_store}")
            st.info("Return to Predictive Modelling and train the model using this same uploaded CSV. Keep the same dataset selected when opening SHAP.")
            available_artifacts = list(model_store.glob("insightguard_model_*.joblib"))
            if available_artifacts:
                st.caption(f"Found {len(available_artifacts)} saved model file(s), but none match this dataset.")
            else:
                st.caption("No saved model files were found in the model storage folder.")
        else:
            class_labels_for_shap = trained.get("class_labels") or []
            positive_candidates = {"1", "fraud", "fraudulent", "yes", "true", "positive", "alert"}
            positive_matches = [i for i, label in enumerate(class_labels_for_shap) if str(label).strip().lower() in positive_candidates]
            positive_idx = positive_matches[0] if positive_matches else (len(class_labels_for_shap) - 1 if class_labels_for_shap else 0)
            st.markdown("#### Explainable AI — SHAP")
            st.caption(
                "Global explanations show patterns across a sample of test records. "
                "Local explanations show why the model made one selected prediction. "
                "Calculations are on demand and cached for faster repeat viewing."
            )

            import shap
            import matplotlib.pyplot as plt

            @st.cache_data(show_spinner=False, max_entries=4)
            def cached_shap_analysis(_estimator, matrix_values, feature_names, is_classifier, class_index):
                """Calculate SHAP on a bounded sample; cache arrays, not matplotlib figures."""
                matrix = np.asarray(matrix_values, dtype=np.float32)
                explainer = shap.TreeExplainer(_estimator)
                raw = explainer.shap_values(matrix, check_additivity=False)

                if isinstance(raw, list):
                    chosen = min(class_index, len(raw) - 1)
                    values = np.asarray(raw[chosen])
                    expected = np.asarray(explainer.expected_value).reshape(-1)
                    base_value = float(expected[min(chosen, len(expected) - 1)])
                else:
                    raw_array = np.asarray(raw)
                    if raw_array.ndim == 3:
                        # SHAP newer API: samples x features x classes
                        chosen = min(class_index, raw_array.shape[2] - 1)
                        values = raw_array[:, :, chosen]
                        expected = np.asarray(explainer.expected_value).reshape(-1)
                        base_value = float(expected[min(chosen, len(expected) - 1)])
                    elif raw_array.ndim == 2:
                        values = raw_array
                        expected = np.asarray(explainer.expected_value).reshape(-1)
                        base_value = float(expected[0])
                    else:
                        raise ValueError(f"Unsupported SHAP output dimensions: {raw_array.shape}")
                return values, base_value, matrix

            max_shap_rows = min(120, len(trained["X_test"]))
            shap_sample = trained["X_test"].sample(
                n=max_shap_rows, random_state=42
            )
            selected_test_row = st.number_input(
                "Select test record number for local explanation",
                min_value=1,
                max_value=max(1, len(trained["X_test"])),
                value=1,
                step=1,
                key="shap_test_row_number"
            )

            shap_col1, shap_col2 = st.columns([1, 1])
            with shap_col1:
                shap_sample_size = st.selectbox(
                    "Global SHAP sample size",
                    [50, 100, 120],
                    index=1,
                    help="A smaller sample is faster. The sample is capped by the test-set size.",
                    key="shap_sample_size"
                )
            with shap_col2:
                st.metric("Features explained", len(trained["feature_names"]))
                st.metric("Records in test set", f"{len(trained['X_test']):,}")

            run_shap = st.button(
                "⚡ Generate SHAP insights",
                type="primary",
                use_container_width=True,
                key="run_full_shap"
            )

            if run_shap:
                try:
                    row_local = trained["X_test"].iloc[[int(selected_test_row) - 1]]
                    local_transformed = trained["preprocessor"].transform(row_local)
                    local_dense = (
                        local_transformed.toarray()
                        if hasattr(local_transformed, "toarray")
                        else np.asarray(local_transformed)
                    )

                    global_sample = trained["X_test"].sample(
                        n=min(int(shap_sample_size), len(trained["X_test"])),
                        random_state=42
                    )
                    global_transformed = trained["preprocessor"].transform(global_sample)
                    global_dense = (
                        global_transformed.toarray()
                        if hasattr(global_transformed, "toarray")
                        else np.asarray(global_transformed)
                    )

                    combined = np.vstack([global_dense, local_dense]).astype(np.float32)
                    class_index = (positive_idx if trained["classification"] and "positive_idx" in locals() else 1) if trained["classification"] else 0

                    with st.spinner(
                        "Calculating SHAP values for a limited sample. "
                        "The first run may take a little longer..."
                    ):
                        shap_values, base_value, shap_data = cached_shap_analysis(
                            trained["estimator"],
                            combined,
                            tuple(trained["feature_names"]),
                            trained["classification"],
                            class_index
                        )

                    global_count = len(global_dense)
                    global_values = shap_values[:global_count]
                    local_values = shap_values[-1]
                    feature_names = list(trained["feature_names"])

                    # Keep the arrays and row selection in session state so tabs/reruns
                    # do not force a new SHAP calculation.
                    st.session_state["shap_result"] = {
                        "fingerprint": fingerprint,
                        "values": global_values,
                        "local_values": local_values,
                        "base_value": base_value,
                        "global_data": shap_data[:global_count],
                        "local_data": shap_data[-1],
                        "feature_names": feature_names,
                        "row_number": int(selected_test_row),
                        "classification": trained["classification"]
                    }
                    st.success("SHAP analysis completed.")
                except Exception as exc:
                    st.error(f"SHAP analysis failed: {exc}")

            shap_result = st.session_state.get("shap_result")
            if shap_result and shap_result.get("fingerprint") == fingerprint:
                values = shap_result["values"]
                local_values = shap_result["local_values"]
                base_value = shap_result["base_value"]
                global_data = shap_result["global_data"]
                local_data = shap_result["local_data"]
                names = shap_result["feature_names"]

                global_exp = shap.Explanation(
                    values=values,
                    base_values=np.full(len(values), base_value),
                    data=global_data,
                    feature_names=names
                )
                local_exp = shap.Explanation(
                    values=local_values,
                    base_values=base_value,
                    data=local_data,
                    feature_names=names
                )

                shap_tabs = st.tabs([
                    "Global importance",
                    "Summary / impact",
                    "Selected record",
                    "Contribution details"
                ])

                with shap_tabs[0]:
                    st.markdown("**Global feature importance**")
                    st.caption("Mean absolute SHAP value across the sampled test records.")
                    plt.figure()
                    shap.plots.bar(global_exp, max_display=15, show=False)
                    fig = plt.gcf()
                    st.pyplot(fig, use_container_width=True, clear_figure=True)
                    plt.close(fig)

                    mean_abs = np.abs(values).mean(axis=0)
                    importance_df = pd.DataFrame({
                        "Feature": names,
                        "Mean |SHAP|": mean_abs
                    }).sort_values("Mean |SHAP|", ascending=False).head(20)
                    st.dataframe(
                        importance_df.round(6),
                        use_container_width=True,
                        hide_index=True
                    )

                with shap_tabs[1]:
                    st.markdown("**SHAP summary plot**")
                    st.caption(
                        "Each point represents a sampled transaction. Position shows "
                        "impact direction and colour represents feature value."
                    )
                    plt.figure()
                    shap.plots.beeswarm(global_exp, max_display=15, show=False)
                    fig = plt.gcf()
                    st.pyplot(fig, use_container_width=True, clear_figure=True)
                    plt.close(fig)

                    st.markdown("**Top feature impact distribution**")
                    top_idx = int(np.argmax(np.abs(values).mean(axis=0)))
                    top_feature = names[top_idx]
                    impact_df = pd.DataFrame({
                        "Feature value": global_data[:, top_idx],
                        "SHAP impact": values[:, top_idx]
                    })
                    fig_impact = px.scatter(
                        impact_df,
                        x="Feature value",
                        y="SHAP impact",
                        title=f"Impact distribution — {top_feature}",
                        template="plotly_white",
                        opacity=0.65
                    )
                    fig_impact.update_layout(height=360)
                    st.plotly_chart(fig_impact, use_container_width=True)

                with shap_tabs[2]:
                    st.markdown(
                        f"**Local explanation for test record #{shap_result['row_number']}**"
                    )
                    st.caption(
                        "Positive SHAP values push the model output higher; negative "
                        "values push it lower. For classification, the explained output "
                        "is the selected class score."
                    )
                    plt.figure()
                    shap.plots.waterfall(local_exp, max_display=15, show=False)
                    fig = plt.gcf()
                    st.pyplot(fig, use_container_width=True, clear_figure=True)
                    plt.close(fig)

                    local_df = pd.DataFrame({
                        "Feature": names,
                        "Feature value": local_data,
                        "SHAP value": local_values,
                        "Absolute impact": np.abs(local_values)
                    }).sort_values("Absolute impact", ascending=False)

                    positive = local_df[local_df["SHAP value"] > 0].head(3)
                    negative = local_df[local_df["SHAP value"] < 0].head(3)
                    cpos, cneg = st.columns(2)
                    with cpos:
                        st.markdown("**Largest upward contributions**")
                        if positive.empty:
                            st.write("No positive contributions in the displayed top features.")
                        else:
                            for _, item in positive.iterrows():
                                st.write(
                                    f"• **{item['Feature']}**: "
                                    f"+{item['SHAP value']:.5f}"
                                )
                    with cneg:
                        st.markdown("**Largest downward contributions**")
                        if negative.empty:
                            st.write("No negative contributions in the displayed top features.")
                        else:
                            for _, item in negative.iterrows():
                                st.write(
                                    f"• **{item['Feature']}**: "
                                    f"{item['SHAP value']:.5f}"
                                )

                    st.info(
                        "Interpretation: this is an explanation of the model's output, "
                        "not proof of fraud or a causal explanation."
                    )

                with shap_tabs[3]:
                    st.markdown("**Detailed feature contribution table**")
                    st.dataframe(
                        local_df[[
                            "Feature", "Feature value", "SHAP value", "Absolute impact"
                        ]].round(6),
                        use_container_width=True,
                        hide_index=True
                    )
                    st.download_button(
                        "Download selected-record SHAP contributions",
                        data=local_df.to_csv(index=False).encode("utf-8"),
                        file_name="shap_local_contributions.csv",
                        mime="text/csv"
                    )




    except Exception as shap_error:
        st.error(f"SHAP section encountered an error: {shap_error}")
        st.info("Your dataset, trained model, and Reports tab remain available. You can still download the reports below.")

# ---------------------------------------------------------------------
# TAB 6: REPORTS & DOWNLOADS
# ---------------------------------------------------------------------

with tab_reports:
    st.markdown("#### Export your analysis")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download cleaned dataset (CSV)",
        data=csv_bytes,
        file_name="dataset_export.csv",
        mime="text/csv",
        use_container_width=True
    )

    profile = profile_data(df)
    profile_bytes = profile.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download data quality report (CSV)",
        data=profile_bytes,
        file_name="data_quality_report.csv",
        mime="text/csv",
        use_container_width=True
    )

    trained = st.session_state.get("trained_model")
    if trained and trained.get("fingerprint") == fingerprint:
        metrics_df = pd.DataFrame(
            list(trained["metrics"].items()),
            columns=["Metric", "Value"]
        )
        metrics_bytes = metrics_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download model metrics (CSV)",
            data=metrics_bytes,
            file_name="model_performance_metrics.csv",
            mime="text/csv",
            use_container_width=True
        )

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#718096;font-size:.85rem;'>"
    "InsightGuard · Dynamic data analytics · Predictive modelling · Explainable AI"
    "</div>",
    unsafe_allow_html=True
)
