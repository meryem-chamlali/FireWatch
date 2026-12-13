"""Voie chaude : Kafka -> Structured Streaming -> modèle Spark ML -> PostgreSQL."""
import json
import math
import os
from datetime import timedelta

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, StringType,
                               StructField, StructType)

# ============================================================
# 1. CONFIGURATION
# ============================================================
BASE = os.getenv("FIREWATCH_BASE", "hdfs://namenode:9000")
MODEL_VERSION = os.getenv("MODEL_VERSION", "balanced_v1")
MODEL_PATH = f"{BASE}/models/firewatch_best_{MODEL_VERSION}"
STREAM_PATH = f"{BASE}/stream/detections"
CHECKPOINT = f"{BASE}/checkpoints/firewatch-predict"
LIVE_START = "2025-01-01"          # avant : historique HDFS ; après : flux
TOPIC = "firms.live"
JDBC_URL = "jdbc:postgresql://postgres:5432/firewatch"
JDBC_PROPS = {"user": "firewatch", "password": "firewatch",
              "driver": "org.postgresql.Driver"}

SCHEMA = StructType([
    StructField("event_id", StringType()),
    StructField("country", StringType()),
    StructField("latitude", DoubleType()),
    StructField("longitude", DoubleType()),
    StructField("acq_date", StringType()),
    StructField("confidence", StringType()),
    StructField("frp", DoubleType()),
    StructField("type", IntegerType()),
])

# Mêmes variables que train_model.py
NUM = [
    "detections_count", "high_conf_detections", "nh_detections", "frp_mean", "frp_max",
    "week_of_year", "month_sin", "month_cos", "history_weeks_available",
    "detections_prev_week", "detections_lag_2", "detections_lag_3", "detections_lag_4",
    "high_conf_prev_week", "high_conf_lag_2", "high_conf_lag_3", "high_conf_lag_4",
    "frp_mean_prev_week", "frp_max_prev_week", "detections_2weeks", "detections_sum_4w",
    "high_conf_sum_4w", "avg_frp_4w", "max_frp_4w", "active_weeks_4w",
    "detections_sum_8w", "high_conf_ratio",
]

# Mêmes filtres que prepare_ml_data.py
WEST, SOUTH, EAST, NORTH = -9.7, 35.9, 4.6, 44.0


# ============================================================
# 2. PREPARATION DES DETECTIONS (comme dans le batch)
# ============================================================
def preparer_detections(df):
    """Filtre les détections et les affecte à une cellule de 25 km."""
    df = (df
          .withColumn("acq_date", F.to_date("acq_date"))
          .withColumn("conf", F.lower(F.trim("confidence")))
          .filter(F.upper("country").isin("SPAIN", "PORTUGAL")
                  & (F.col("type").cast("int") == 0)
                  & F.col("longitude").between(WEST, EAST)
                  & F.col("latitude").between(SOUTH, NORTH)
                  & F.col("conf").isin("l", "n", "h")))

    schema = StructType([StructField("x", DoubleType()), StructField("y", DoubleType())])

    def projeter(lon, lat):
        from pyproj import Transformer
        global _tr
        if "_tr" not in globals():
            _tr = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
        x, y = _tr.transform(float(lon), float(lat))
        return float(x), float(y)

    return (df
            .withColumn("p", F.udf(projeter, schema)("longitude", "latitude"))
            .withColumn("cell_id", F.concat_ws(
                "_",
                F.floor(F.col("p.x") / 25000).cast("long").cast("string"),
                F.floor(F.col("p.y") / 25000).cast("long").cast("string")))
            .select("event_id", "cell_id", "acq_date", "conf", "frp")
            .withColumn("week_start", F.to_date(F.date_trunc("week", "acq_date"))))


# ============================================================
# 3. VARIABLES (mêmes calculs que feature_engineering.py)
# ============================================================
def calculer_variables(spark, detections, cells, semaines_touchees):
    debut = min(semaines_touchees) - timedelta(days=7 * 8)
    fin = max(semaines_touchees)
    nb = (fin - debut).days // 7 + 1
    calendrier = spark.createDataFrame(
        [(debut + timedelta(days=7 * i),) for i in range(nb)], "week_start date")

    hebdo = (detections.filter(F.col("week_start").between(debut, fin))
             .groupBy("cell_id", "week_start")
             .agg(F.count("*").alias("detections_count"),
                  F.sum((F.col("conf") == "h").cast("int")).alias("high_conf_detections"),
                  F.sum(F.col("conf").isin("n", "h").cast("int")).alias("nh_detections"),
                  F.avg("frp").alias("frp_mean"),
                  F.max("frp").alias("frp_max")))

    base = (cells.crossJoin(calendrier)
            .join(hebdo, ["cell_id", "week_start"], "left")
            .fillna(0, subset=["detections_count", "high_conf_detections",
                               "nh_detections", "frp_mean", "frp_max"]))

    w = Window.partitionBy("cell_id").orderBy("week_start")
    base = (base
            .withColumn("month", F.month("week_start"))
            .withColumn("week_of_year", F.weekofyear("week_start"))
            .withColumn("season", F.when(F.col("month").isin(12, 1, 2), "winter")
                        .when(F.col("month").isin(3, 4, 5), "spring")
                        .when(F.col("month").isin(6, 7, 8), "summer")
                        .otherwise("autumn"))
            .withColumn("month_sin", F.sin(2 * math.pi * F.col("month") / 12))
            .withColumn("month_cos", F.cos(2 * math.pi * F.col("month") / 12))
            .withColumn("history_weeks_available",
                        F.least(F.row_number().over(w) - 1, F.lit(4))))

    for i, nom in enumerate(["detections_prev_week", "detections_lag_2",
                             "detections_lag_3", "detections_lag_4"], start=1):
        base = base.withColumn(nom, F.coalesce(F.lag("detections_count", i).over(w), F.lit(0)))
    for i, nom in enumerate(["high_conf_prev_week", "high_conf_lag_2",
                             "high_conf_lag_3", "high_conf_lag_4"], start=1):
        base = base.withColumn(nom, F.coalesce(F.lag("high_conf_detections", i).over(w), F.lit(0)))

    w2, w4, w8 = w.rowsBetween(-1, 0), w.rowsBetween(-3, 0), w.rowsBetween(-7, 0)
    base = (base
            .withColumn("frp_mean_prev_week", F.lag("frp_mean", 1).over(w))
            .withColumn("frp_max_prev_week", F.lag("frp_max", 1).over(w))
            .withColumn("detections_2weeks", F.sum("detections_count").over(w2))
            .withColumn("detections_sum_4w", F.sum("detections_count").over(w4))
            .withColumn("high_conf_sum_4w", F.sum("high_conf_detections").over(w4))
            .withColumn("avg_frp_4w", F.avg("frp_mean").over(w4))
            .withColumn("max_frp_4w", F.max("frp_max").over(w4))
            .withColumn("active_weeks_4w",
                        F.sum((F.col("detections_count") > 0).cast("int")).over(w4))
            .withColumn("detections_sum_8w", F.sum("detections_count").over(w8))
            .withColumn("high_conf_ratio",
                        F.when(F.col("detections_count") > 0,
                               F.col("high_conf_detections") / F.col("detections_count"))
                        .otherwise(0.0)))

    for c in NUM:
        base = base.withColumn(c, F.col(c).cast("double"))
    return base.filter(F.col("week_start").isin(semaines_touchees))


def charger_cellules(spark):
    """Catalogue des cellules du batch, avec latitude/longitude pour la carte."""
    from pyproj import Transformer
    inverse = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    lignes = (spark.read.parquet(f"{BASE}/processed/ml/base")
              .select("cell_id", "country", "cell_center_x_m", "cell_center_y_m")
              .distinct().collect())
    donnees = []
    for r in lignes:
        lon, lat = inverse.transform(r["cell_center_x_m"], r["cell_center_y_m"])
        donnees.append((r["cell_id"], r["country"], float(lat), float(lon)))
    return spark.createDataFrame(
        donnees, "cell_id string, country string, latitude double, longitude double")


def predire(model, seuil, variables, batch_id):
    return (model.transform(variables)
            .withColumn("score", vector_to_array("probability")[1])
            .select(
                "cell_id", "country", "latitude", "longitude", "week_start",
                F.date_add("week_start", 7).alias("target_week_start"),
                F.col("detections_count").cast("int").alias("detections_count"),
                "score",
                (F.col("score") >= seuil).cast("int").alias("prediction"),
                F.lit(float(seuil)).alias("threshold"),
                F.lit(MODEL_VERSION).alias("model_version"),
                F.lit(int(batch_id)).cast("long").alias("batch_id")))


# ============================================================
# 4. PROGRAMME PRINCIPAL
# ============================================================
def main():
    spark = (SparkSession.builder.appName("FireWatch-Streaming-Predict")
             .config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    # Chargés UNE fois au démarrage : modèle, seuil, cellules, historique
    model = PipelineModel.load(MODEL_PATH)
    meta = json.loads(spark.read.text(f"{MODEL_PATH}_metadata").first()[0])
    seuil = meta["threshold"]
    cells = charger_cellules(spark).cache()
    historique = preparer_detections(
        spark.read.parquet(f"{BASE}/processed/clean/detections")
    ).filter(F.col("acq_date") < F.to_date(F.lit(LIVE_START))).cache()
    print(f"Modèle chargé ({meta['model']}), seuil = {seuil:.2f}")

    def traiter_lot(lot, batch_id):
        lot = (lot.filter(F.col("event_id").isNotNull())
                  .filter(F.to_date("acq_date") >= F.to_date(F.lit(LIVE_START))))
        if not lot.take(1):
            return
        # 1) archiver le lot (réécrit à l'identique en cas de reprise)
        lot.write.mode("overwrite").parquet(f"{STREAM_PATH}/batch_id={batch_id}")

        # 2) semaines touchées par ce lot
        semaines = [r["week_start"] for r in
                    preparer_detections(lot).select("week_start").distinct().collect()]
        if not semaines:
            return

        # 3) historique + tout le flux déjà reçu
        flux = preparer_detections(
            spark.read.schema(SCHEMA).parquet(STREAM_PATH).select(SCHEMA.fieldNames())
        ).filter(F.col("acq_date") >= F.to_date(F.lit(LIVE_START)))
        detections = historique.unionByName(flux).dropDuplicates(["event_id"])

        # 4) variables, prédiction, écriture
        variables = calculer_variables(spark, detections, cells, semaines)
        resultat = predire(model, seuil, variables, batch_id).cache()
        resultat.write.jdbc(JDBC_URL, "predictions", mode="append", properties=JDBC_PROPS)
        alertes = resultat.filter("prediction = 1").count()
        print(f"Lot {batch_id} : semaines {[str(s) for s in sorted(semaines)]}, "
              f"{resultat.count()} prédictions, {alertes} alertes")
        resultat.unpersist()

    evenements = (spark.readStream.format("kafka")
                  .option("kafka.bootstrap.servers", "kafka:29092")
                  .option("subscribe", TOPIC)
                  .option("startingOffsets", "earliest")
                  .option("maxOffsetsPerTrigger", "5000")
                  .load()
                  .select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("d"))
                  .select("d.*"))

    (evenements.writeStream
     .foreachBatch(traiter_lot)
     .option("checkpointLocation", CHECKPOINT)
     .trigger(processingTime="20 seconds")
     .start()
     .awaitTermination())


if __name__ == "__main__":
    main()