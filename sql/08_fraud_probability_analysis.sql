USE fraud_detection_db;

SELECT
    CASE
        WHEN fraud_probability < 0.25 THEN '0 - 25%'
        WHEN fraud_probability < 0.50 THEN '25 - 50%'
        WHEN fraud_probability < 0.75 THEN '50 - 75%'
        ELSE '75 - 100%'
    END AS probability_range,

    COUNT(*) AS total_transactions,

    SUM(
        CASE WHEN predicted_class = 1 THEN 1 ELSE 0 END
    ) AS predicted_fraud,

    SUM(
        CASE WHEN predicted_class = 0 THEN 1 ELSE 0 END
    ) AS predicted_legitimate

FROM fraud_predictions

GROUP BY probability_range

ORDER BY MIN(fraud_probability);