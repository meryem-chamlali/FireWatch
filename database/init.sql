CREATE TABLE IF NOT EXISTS predictions (
    cell_id           TEXT NOT NULL,
    country           TEXT NOT NULL,
    latitude          DOUBLE PRECISION,
    longitude         DOUBLE PRECISION,
    week_start        DATE NOT NULL,
    target_week_start DATE NOT NULL,
    detections_count  INTEGER,
    score             DOUBLE PRECISION NOT NULL,
    prediction        INTEGER NOT NULL,
    threshold         DOUBLE PRECISION NOT NULL,
    model_version     TEXT NOT NULL,
    batch_id          BIGINT NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE OR REPLACE VIEW latest_predictions AS
SELECT DISTINCT ON (cell_id, target_week_start) *
FROM predictions
ORDER BY cell_id, target_week_start, created_at DESC;