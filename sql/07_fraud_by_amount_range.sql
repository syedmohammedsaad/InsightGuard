USE fraud_detection_db;

SELECT
    CASE
        WHEN Amount < 50 THEN 'Below 50'
        WHEN Amount < 100 THEN '50 - 99'
        WHEN Amount < 500 THEN '100 - 499'
        WHEN Amount < 1000 THEN '500 - 999'
        ELSE '1000 and above'
    END AS amount_range,

    COUNT(*) AS total_transactions,

    SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END)
        AS fraudulent_transactions,

    ROUND(
        SUM(CASE WHEN Class = 1 THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS fraud_percentage

FROM transactions

GROUP BY amount_range

ORDER BY MIN(Amount);