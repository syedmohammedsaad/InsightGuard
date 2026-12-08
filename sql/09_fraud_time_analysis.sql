USE fraud_detection_db;

SELECT
    FLOOR(Time / 3600) AS time_hour,

    COUNT(*) AS total_transactions,

    SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END)
        AS actual_fraud,

    ROUND(
        SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS fraud_percentage

FROM transactions

GROUP BY FLOOR(Time / 3600)

ORDER BY time_hour;