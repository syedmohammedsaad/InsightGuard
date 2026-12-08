-- High-Risk Transaction Analysis

USE fraud_detection_db;

SELECT
    t.transaction_id,
    t.Time,
    t.Amount,
    p.fraud_probability,
    p.predicted_class,
    p.risk_level,
    p.prediction_timestamp

FROM transactions t

JOIN fraud_predictions p
    ON t.transaction_id = p.transaction_id

WHERE p.predicted_class = 1

ORDER BY p.fraud_probability DESC

LIMIT 100;