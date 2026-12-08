USE fraud_detection_db;

CREATE OR REPLACE VIEW vw_confusion_matrix AS

SELECT
    SUM(CASE
        WHEN t.Class = 1 AND p.predicted_class = 1
        THEN 1 ELSE 0
    END) AS true_positive,

    SUM(CASE
        WHEN t.Class = 0 AND p.predicted_class = 0
        THEN 1 ELSE 0
    END) AS true_negative,

    SUM(CASE
        WHEN t.Class = 0 AND p.predicted_class = 1
        THEN 1 ELSE 0
    END) AS false_positive,

    SUM(CASE
        WHEN t.Class = 1 AND p.predicted_class = 0
        THEN 1 ELSE 0
    END) AS false_negative

FROM transactions t

JOIN fraud_predictions p
    ON t.transaction_id = p.transaction_id;