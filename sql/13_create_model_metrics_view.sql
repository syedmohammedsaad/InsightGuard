USE fraud_detection_db;

CREATE OR REPLACE VIEW vw_model_metrics AS

SELECT
    ROUND(
        (TP + TN) * 100.0 / (TP + TN + FP + FN), 2
    ) AS accuracy,

    ROUND(
        TP * 100.0 / (TP + FP), 2
    ) AS precision_score,

    ROUND(
        TP * 100.0 / (TP + FN), 2
    ) AS recall_score,

    ROUND(
        2.0 * TP / (2 * TP + FP + FN) * 100, 2
    ) AS f1_score

FROM (
    SELECT
        SUM(CASE WHEN t.Class = 1 AND p.predicted_class = 1
            THEN 1 ELSE 0 END) AS TP,

        SUM(CASE WHEN t.Class = 0 AND p.predicted_class = 0
            THEN 1 ELSE 0 END) AS TN,

        SUM(CASE WHEN t.Class = 0 AND p.predicted_class = 1
            THEN 1 ELSE 0 END) AS FP,

        SUM(CASE WHEN t.Class = 1 AND p.predicted_class = 0
            THEN 1 ELSE 0 END) AS FN

    FROM transactions t
    JOIN fraud_predictions p
        ON t.transaction_id = p.transaction_id
) AS metrics;