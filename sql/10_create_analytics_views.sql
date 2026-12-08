USE fraud_detection_db;

CREATE OR REPLACE VIEW vw_fraud_summary AS

SELECT
    COUNT(*) AS total_transactions,

    SUM(CASE WHEN Class = 0 THEN 1 ELSE 0 END)
        AS legitimate_transactions,

    SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END)
        AS fraudulent_transactions,

    ROUND(
        SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS fraud_percentage,

    ROUND(SUM(Amount), 2) AS total_transaction_amount,

    ROUND(
        SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END), 2
    ) AS fraudulent_transaction_amount

FROM transactions;