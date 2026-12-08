-- AI-POWERED FINANCIAL FRAUD DETECTION
-- SQL ANALYTICS
-- Transaction Distribution

USE fraud_detection_db;

SELECT
    predicted_class,
    COUNT(*) AS total_transactions,
    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM fraud_predictions),
        2
    ) AS percentage
FROM fraud_predictions
GROUP BY predicted_class
ORDER BY predicted_class;
