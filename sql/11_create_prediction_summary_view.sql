USE fraud_detection_db;

CREATE OR REPLACE VIEW vw_prediction_summary AS

SELECT
    COUNT(*) AS total_predictions,

    SUM(CASE
        WHEN predicted_class = 0 THEN 1 ELSE 0
    END) AS predicted_legitimate,

    SUM(CASE
        WHEN predicted_class = 1 THEN 1 ELSE 0
    END) AS predicted_fraud,

    ROUND(AVG(fraud_probability) * 100, 2)
        AS average_fraud_probability

FROM fraud_predictions;