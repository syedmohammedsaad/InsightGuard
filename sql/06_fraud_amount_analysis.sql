-- Fraud Amount Analysis

USE fraud_detection_db;

SELECT
    Class,
    CASE
        WHEN Class = 1 THEN 'Fraudulent'
        ELSE 'Legitimate'
    END AS transaction_type,

    COUNT(*) AS total_transactions,

    ROUND(SUM(Amount), 2) AS total_amount,

    ROUND(AVG(Amount), 2) AS average_amount,

    ROUND(MAX(Amount), 2) AS maximum_amount

FROM transactions

GROUP BY Class

ORDER BY Class;