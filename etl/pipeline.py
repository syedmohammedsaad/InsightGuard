import logging
import time
from pathlib import Path

from extract import extract_data
from transform import transform_data
from load import load_data


# ==========================================
# PROJECT PATHS AND LOGGING CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

LOG_DIR = PROJECT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "etl_pipeline.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ],
    force=True
)


# ==========================================
# MAIN ETL PIPELINE
# ==========================================

def run_pipeline():

    start_time = time.time()

    logging.info("========================================")
    logging.info("AI-POWERED FINANCIAL FRAUD DETECTION")
    logging.info("ETL PIPELINE EXECUTION STARTED")
    logging.info("========================================")

    try:

        # STEP 1: EXTRACT

        logging.info("STEP 1: DATA EXTRACTION STARTED")

        raw_data = extract_data()

        logging.info(
            "Extraction completed successfully: %s records",
            len(raw_data)
        )


        # STEP 2: TRANSFORM

        logging.info("STEP 2: DATA TRANSFORMATION STARTED")

        transformed_data = transform_data(raw_data)

        logging.info(
            "Transformation completed successfully: %s records",
            len(transformed_data)
        )


        # STEP 3: LOAD

        logging.info("STEP 3: DATA LOADING STARTED")

        load_data(transformed_data)

        logging.info("Data loading and validation completed successfully")


        # EXECUTION SUMMARY

        execution_time = round(time.time() - start_time, 2)

        logging.info("========================================")
        logging.info("ETL PIPELINE EXECUTION COMPLETED")
        logging.info("Total records processed: %s", len(transformed_data))
        logging.info("Execution time: %s seconds", execution_time)
        logging.info("Pipeline status: SUCCESS")
        logging.info("Log file: %s", LOG_FILE)
        logging.info("========================================")


    except Exception:

        logging.exception("ETL PIPELINE EXECUTION FAILED")

        raise


# ==========================================
# EXECUTION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    run_pipeline()
