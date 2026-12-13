# -*- coding: utf-8 -*-
"""
FireWatch - prepare_ml_data.py (v2) : base cellule x semaine + cible.

Problemes de la version precedente et corrections :
  1. Cible trop rare (0,18 % de positifs) : elle ne retenait que confidence = 'h'.
     -> cible = au moins une detection de type 0 de confiance NOMINALE OU HAUTE
        la semaine suivante (reglable : LABEL_MIN_LEVEL = 1 nominale, 2 haute).
  2. Les detections de type 1 et 2 (volcans, sources statiques) etaient lues
     puis agregees. -> seul le type 0 (feu de vegetation) est conserve.
  3. Iles Canaries incluses (a plus de 1000 km, regime different).
     -> detections hors boite iberique exclues.
  4. Catalogue de cellules construit a partir des detections (une cellule sans
     detection n'existait pas, et la cible depend de l'annee de test).
     -> si GRID_PATH existe (grid_cells_25km.csv du collecteur), TOUTES les
        cellules terrestres sont utilisees ; sinon repli sur les detections.
  5. Nouveaux comptages : nh_detections (nominale ou haute), conserves
     avec detections_count et high_conf_detections pour le feature engineering.

Compatible Python 3.8 (image Spark du cluster).
"""
from __future__ import print_function

import os
from datetime import timedelta

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, StructField, StructType
from pyspark.sql.functions import udf

# ============================================================
# 1. CONFIGURATION (modifiable par variables d'environnement)
# ============================================================
BASE = os.getenv("FIREWATCH_BASE", "hdfs://namenode:9000")
INPUT_PATH = os.getenv("INPUT_PATH", BASE + "/processed/clean/detections")
OUTPUT_PATH = os.getenv("OUTPUT_PATH", BASE + "/processed/ml/base")
GRID_PATH = os.getenv("GRID_PATH", BASE + "/reference/grid_cells_25km.csv")

COUNTRIES = ["SPAIN", "PORTUGAL"]
TARGET_TYPE = 0                                   # feu de vegetation presume
LABEL_MIN_LEVEL = int(os.getenv("LABEL_MIN_LEVEL", "1"))   # 1 = nominale+haute, 2 = haute seule
# Boite iberique + Baleares (exclut Canaries, Madere, Acores)
WEST, SOUTH, EAST, NORTH = -9.7, 35.9, 4.6, 44.0

GRID_SIZE_METERS = 25000
SOURCE_CRS, TARGET_CRS = "EPSG:4326", "EPSG:3035"

spark = SparkSession.builder.appName("FireWatch-Prepare-ML-Data-v2").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print("\n" + "=" * 75)
print(" FIREWATCH - PREPARATION DES DONNEES ML (v2)")
print("=" * 75)

# ============================================================
# 2. LECTURE ET NETTOYAGE
# ============================================================
print("\n[1/8] Lecture des detections nettoyees...")
df = spark.read.parquet(INPUT_PATH)

required = ["acq_date", "latitude", "longitude", "country", "type", "confidence"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError("Colonnes obligatoires absentes : %s" % missing)
if "frp" not in df.columns:
    df = df.withColumn("frp", F.lit(None).cast("double"))

conf = F.lower(F.trim(F.col("confidence").cast("string")))
conf_num = conf.cast("double")                      # produits MODIS (0-100)
level = (
    F.when(conf.isin("h", "high"), 2)
    .when(conf.isin("n", "nominal"), 1)
    .when(conf.isin("l", "low"), 0)
    .when(conf_num >= 80, 2)
    .when(conf_num >= 30, 1)
    .when(conf_num.isNotNull(), 0)
)

df = (
    df.withColumn("acq_date", F.to_date("acq_date"))
    .withColumn("latitude", F.col("latitude").cast("double"))
    .withColumn("longitude", F.col("longitude").cast("double"))
    .withColumn("country", F.upper(F.trim(F.col("country"))))
    .withColumn("type", F.col("type").cast("int"))
    .withColumn("frp", F.col("frp").cast("double"))
    .withColumn("confidence_level", level)
)

n_all = df.count()
df = df.filter(
    F.col("acq_date").isNotNull()
    & F.col("country").isin(COUNTRIES)
    & F.col("longitude").between(WEST, EAST)
    & F.col("latitude").between(SOUTH, NORTH)       # exclut les Canaries
    & (F.col("type") == TARGET_TYPE)                # exclut types 1, 2, 3
    & F.col("confidence_level").isNotNull()
)
n_kept = df.count()
if n_kept == 0:
    raise ValueError("Aucune detection valide apres filtrage.")
print("Detections lues : {:,} | conservees (type 0, Iberie) : {:,}".format(n_all, n_kept))

print("\nDetections conservees par annee (a comparer avec tes CSV bruts) :")
df.groupBy(F.year("acq_date").alias("annee")).count().orderBy("annee").show(20)
print("Repartition par niveau de confiance (0 faible, 1 nominale, 2 haute) :")
df.groupBy("confidence_level").count().orderBy("confidence_level").show()

# ============================================================
# 3. SEMAINES COMPLETES
# ============================================================
print("[2/8] Determination des semaines completes...")
st = df.agg(F.min("acq_date").alias("a"), F.max("acq_date").alias("b")).first()
min_date, max_date = st["a"], st["b"]
first_monday = min_date - timedelta(days=min_date.weekday())
first_week = first_monday if min_date == first_monday else first_monday + timedelta(days=7)
last_monday = max_date - timedelta(days=max_date.weekday())
last_target_week = last_monday if max_date.weekday() == 6 else last_monday - timedelta(days=7)
last_source_week = last_target_week - timedelta(days=7)
if last_source_week < first_week:
    raise ValueError("Periode insuffisante.")
print("Premiere semaine : %s | derniere source : %s | derniere cible : %s"
      % (first_week, last_source_week, last_target_week))

# ============================================================
# 4. PROJECTION + GRILLE 25 KM
# ============================================================
print("\n[3/8] Projection EPSG:4326 -> EPSG:3035...")
_tr = None


def project_coordinates(lon, lat):
    global _tr
    if lon is None or lat is None:
        return None
    try:
        if _tr is None:
            from pyproj import Transformer
            _tr = Transformer.from_crs(SOURCE_CRS, TARGET_CRS, always_xy=True)
        x, y = _tr.transform(float(lon), float(lat))
        return (float(x), float(y))
    except Exception:
        return None


proj_udf = udf(project_coordinates, StructType([
    StructField("x_m", DoubleType(), True), StructField("y_m", DoubleType(), True)]))

df = (
    df.withColumn("p", proj_udf("longitude", "latitude"))
    .withColumn("x_m", F.col("p.x_m")).withColumn("y_m", F.col("p.y_m")).drop("p")
    .filter(F.col("x_m").isNotNull() & F.col("y_m").isNotNull())
    .withColumn("grid_x", F.floor(F.col("x_m") / F.lit(GRID_SIZE_METERS)).cast("long"))
    .withColumn("grid_y", F.floor(F.col("y_m") / F.lit(GRID_SIZE_METERS)).cast("long"))
    .withColumn("cell_id", F.concat_ws("_", F.col("grid_x").cast("string"), F.col("grid_y").cast("string")))
)

# ============================================================
# 5. CATALOGUE DES CELLULES
# ============================================================
print("\n[4/8] Catalogue des cellules...")
use_grid = False
try:
    g = spark.read.option("header", True).csv(GRID_PATH)
    cells = (
        g.select(
            F.col("cell_id"),
            F.col("grid_x").cast("long").alias("grid_x"),
            F.col("grid_y").cast("long").alias("grid_y"),
            F.upper(F.trim(F.col("country"))).alias("country"),
        )
    )
    if cells.count() > 0:
        use_grid = True
        print("Grille terrestre complete lue : %s" % GRID_PATH)
except Exception as exc:
    print("Grille %s absente (%s) -> repli sur les detections." % (GRID_PATH, str(exc).split("\n")[0][:80]))

if not use_grid:
    cc = df.groupBy("cell_id", "grid_x", "grid_y", "country").agg(F.count("*").alias("n"))
    w = Window.partitionBy("cell_id").orderBy(F.desc("n"), F.asc("country"))
    cells = (cc.withColumn("r", F.row_number().over(w)).filter("r = 1")
             .select("cell_id", "grid_x", "grid_y", "country"))

cells = cells.withColumn("cell_center_x_m", (F.col("grid_x") + F.lit(0.5)) * GRID_SIZE_METERS) \
             .withColumn("cell_center_y_m", (F.col("grid_y") + F.lit(0.5)) * GRID_SIZE_METERS)
cell_count = cells.count()
print("Nombre de cellules : {:,}".format(cell_count))
cells.groupBy("country").count().orderBy("country").show()

# Detections hors catalogue (mer, hors grille) : comptees puis ignorees
outside = df.join(cells.select("cell_id"), "cell_id", "left_anti").count()
print("Detections hors cellules du catalogue (ignorees) : {:,}".format(outside))

# ============================================================
# 6. AGREGATION HEBDOMADAIRE
# ============================================================
print("\n[5/8] Agregation hebdomadaire...")
weekly = (
    df.withColumn("week_start", F.to_date(F.date_trunc("week", F.col("acq_date"))))
    .filter((F.col("week_start") >= F.lit(first_week)) & (F.col("week_start") <= F.lit(last_target_week)))
    .groupBy("cell_id", "week_start")
    .agg(
        F.count("*").alias("detections_count"),
        F.sum(F.when(F.col("confidence_level") == 2, 1).otherwise(0)).alias("high_conf_detections"),
        F.sum(F.when(F.col("confidence_level") >= 1, 1).otherwise(0)).alias("nh_detections"),
        F.avg("frp").alias("frp_mean"),
        F.max("frp").alias("frp_max"),
    )
)

weeks = []
cur = first_week
while cur <= last_target_week:
    weeks.append((cur,))
    cur += timedelta(days=7)
calendar = spark.createDataFrame(weeks, StructType([StructField("week_start", DateType(), False)]))

base = (
    cells.crossJoin(calendar)
    .join(weekly, ["cell_id", "week_start"], "left")
    .fillna(0, subset=["detections_count", "high_conf_detections", "nh_detections", "frp_mean", "frp_max"])
)
print("Cellules x semaines attendues : {:,} x {:,}".format(cell_count, len(weeks)))

# ============================================================
# 7. CIBLE : detection (type 0, confiance >= LABEL_MIN_LEVEL) la semaine suivante
# ============================================================
print("\n[6/8] Creation de la cible (niveau minimal = %d)..." % LABEL_MIN_LEVEL)
base = base.withColumn(
    "label_count",
    F.col("high_conf_detections") if LABEL_MIN_LEVEL >= 2 else F.col("nh_detections"),
)
tw = Window.partitionBy("cell_id").orderBy("week_start")
base = (
    base.withColumn("next_label_count", F.lead("label_count", 1).over(tw))
    .withColumn("target_week_start", F.lead("week_start", 1).over(tw))
    .filter(F.col("target_week_start").isNotNull())
    .withColumn("cible", F.when(F.col("next_label_count") > 0, 1).otherwise(0).cast("int"))
    .withColumn("target_year", F.year("target_week_start"))
    .drop("next_label_count", "label_count")
    .select("cell_id", "week_start", "grid_x", "grid_y", "cell_center_x_m", "cell_center_y_m",
            "country", "target_week_start", "detections_count", "high_conf_detections",
            "nh_detections", "frp_mean", "frp_max", "cible", "target_year")
    .cache()
)

# ============================================================
# 8. VALIDATION + SAUVEGARDE
# ============================================================
print("\n[7/8] Validation...")
total = base.count()
bad_h = base.filter(F.datediff("target_week_start", "week_start") != 7).count()
bad_c = base.filter((F.col("high_conf_detections") > F.col("nh_detections"))
                    | (F.col("nh_detections") > F.col("detections_count"))).count()
dups = base.groupBy("cell_id", "week_start").count().filter("count > 1").count()
if bad_h or bad_c or dups:
    raise ValueError("Validation echouee : horizon=%d comptages=%d doublons=%d" % (bad_h, bad_c, dups))

dist = {r["cible"]: r["count"] for r in base.groupBy("cible").count().collect()}
pos, neg = dist.get(1, 0), dist.get(0, 0)
print("Lignes : {:,} | positifs : {:,} | negatifs : {:,} | taux positif : {:.3f} %".format(
    total, pos, neg, 100.0 * pos / total))
print("\nPositifs par annee cible (il faut en avoir assez dans validation 2024 et test 2025) :")
(base.groupBy("target_year").agg(F.count("*").alias("lignes"), F.sum("cible").alias("positifs"),
                                 F.round(100 * F.avg("cible"), 3).alias("taux_pct"))
 .orderBy("target_year").show())
print("Positifs par pays :")
base.groupBy("country").agg(F.sum("cible").alias("positifs"), F.count("*").alias("lignes")).show()

print("[8/8] Sauvegarde dans HDFS...")
base.write.mode("overwrite").partitionBy("target_year").parquet(OUTPUT_PATH)
print("\nPREPARATION ML TERMINEE : %s" % OUTPUT_PATH)
base.unpersist()
spark.stop()