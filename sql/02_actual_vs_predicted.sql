-- Actual Fraud vs Predicted Fraud

USE fraud_detection_db;

SELECT
    t.Class AS actual_class,
    p.predicted_class,
    COUNT(*) AS total_transactions
FROM transactions t
JOIN fraud_predictions p
    ON t.transaction_id = p.transaction_id
GROUP BY
    t.Class,
    p.predicted_class
ORDER BY
    t.Class,
    p.predicted_class;