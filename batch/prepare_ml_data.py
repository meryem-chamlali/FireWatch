from datetime import timedelta
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, DoubleType
from pyspark.sql.window import Window
from pyspark.sql.functions import udf
from pyspark import StorageLevel

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = "hdfs://namenode:9000/processed/clean/detections"
OUTPUT_PATH = "hdfs://namenode:9000/processed/ml/base"

GRID_SIZE_M = 25000

# Types terrestres utilisés dans le catalogue des cellules
ALLOWED_TYPES = [0, 1, 2]

# Définition de la cible
TARGET_TYPE = 0
TARGET_CONFIDENCE = "h"

COUNTRIES = ["spain", "portugal"]

SOURCE_CRS = "EPSG:4326"
TARGET_CRS = "EPSG:3035"


# ============================================================
# 2. PROJECTION GEOGRAPHIQUE AVEC PYPROJ
# ============================================================

try:
    from pyproj import Transformer
except ImportError:
    raise ImportError(
        "pyproj est absent de l'environnement Python Spark. "
        "Installez-le sur les workers et le driver."
    )

# Le transformateur est initialisé à la demande dans chaque
# processus Python worker.
_worker_transformer = None


def project_to_epsg3035(longitude, latitude):

    global _worker_transformer

    if longitude is None or latitude is None:
        return None

    try:
        if _worker_transformer is None:
            _worker_transformer = Transformer.from_crs(
                SOURCE_CRS,
                TARGET_CRS,
                always_xy=True
            )

        x, y = _worker_transformer.transform(
            float(longitude),
            float(latitude)
        )

        if not (
            float("-inf") < x < float("inf")
            and float("-inf") < y < float("inf")
        ):
            return None

        return (float(x), float(y))

    except Exception:
        return None


projection_schema = StructType([
    StructField("x_m", DoubleType(), True),
    StructField("y_m", DoubleType(), True)
])

project_udf = udf(
    project_to_epsg3035,
    projection_schema
)


# ============================================================
# 3. INITIALISATION SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("FireWatch-Prepare-ML-Data")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

base_df = None


try:

    # ========================================================
    # 4. LECTURE ET FILTRAGE DES DONNEES
    # ========================================================

    print("\n========== 1. LECTURE DES DONNEES ==========")

    df = spark.read.parquet(INPUT_PATH)

    df = (
        df
        .withColumn("acq_date", F.to_date("acq_date"))
        .withColumn("country", F.lower(F.trim("country")))
        .withColumn("confidence", F.lower(F.trim("confidence")))
        .withColumn("type", F.col("type").cast("int"))
        .withColumn("latitude", F.col("latitude").cast("double"))
        .withColumn("longitude", F.col("longitude").cast("double"))
        .withColumn("frp", F.col("frp").cast("double"))
    )

    # Pays autorisés et dates valides
    df = df.filter(
        F.col("country").isin(COUNTRIES)
        & F.col("acq_date").isNotNull()
    )

    # Coordonnées géographiques valides
    df = df.filter(
        F.col("latitude").between(-90, 90)
        & F.col("longitude").between(-180, 180)
    )

    total_rows = df.count()

    print(f"Nombre total de lignes : {total_rows:,}")

    if total_rows == 0:
        raise ValueError("Aucune donnée disponible après filtrage.")

    # ========================================================
    # 5. CALENDRIER HEBDOMADAIRE
    # ========================================================

    print("\n========== 2. CALENDRIER HEBDOMADAIRE ==========")

    date_bounds = df.agg(
        F.min("acq_date").alias("min_date"),
        F.max("acq_date").alias("max_date")
    ).first()

    min_date = date_bounds["min_date"]
    max_acq_date = date_bounds["max_date"]

    # Lundi de la première semaine
    min_week = (
        spark.createDataFrame([(min_date,)], ["d"])
        .select(
            F.date_trunc("week", "d").cast("date").alias("week_start")
        )
        .first()["week_start"]
    )

    # Si les donnees commencent en milieu de semaine,
    # on exclut cette premiere semaine partielle.
    if min_date != min_week:
        first_source_week = min_week + timedelta(days=7)
    else:
        first_source_week = min_week

    print("Premiere semaine source complete : {}".format(first_source_week))

    # Spark dayofweek : dimanche = 1, lundi = 2, ..., samedi = 7.
    # Si la dernière date est un dimanche, sa semaine est complète.
    # Sinon, la dernière semaine complète est la semaine précédente.

    max_week_info = (
        spark.createDataFrame([(max_acq_date,)], ["d"])
        .select(
            F.date_trunc("week", "d").cast("date").alias("current_week"),
            F.dayofweek("d").alias("day_number")
        )
        .first()
    )

    current_week = max_week_info["current_week"]
    day_number = max_week_info["day_number"]

    if day_number == 1:
        last_complete_target_monday = current_week
    else:
        last_complete_target_monday = (
            spark.createDataFrame([(current_week,)], ["d"])
            .select(
                F.date_sub("d", 7).alias("last_week")
            )
            .first()["last_week"]
        )

    # Une semaine source doit précéder la semaine cible de 7 jours.
    # Hypothèse : la couverture des fichiers est continue jusqu'à max_acq_date.
    # Le calendrier seul ne permet pas de détecter des journées/fichiers absents.
    last_source_monday = (
        spark.createDataFrame(
            [(last_complete_target_monday,)],
            ["d"]
        )
        .select(F.date_sub("d", 7).alias("last_source_week"))
        .first()["last_source_week"]
    )

    if last_source_monday < first_source_week:
        raise ValueError(
            "Période insuffisante pour construire les semaines source/cible."
        )

    weeks = (
        spark.createDataFrame(
            [(first_source_week, last_source_monday)],
            ["min_week", "max_week"]
        )
        .select(
            F.explode(
                F.sequence(
                    F.col("min_week"),
                    F.col("max_week"),
                    F.expr("INTERVAL 7 DAYS")
                )
            ).alias("week_start")
        )
        .withColumn(
            "target_week_start",
            F.date_add("week_start", 7)
        )
    )

    number_of_weeks = weeks.count()

    # Vérifier que le calendrier généré respecte exactement
    # les bornes source calculées plus haut.
    calendar_bounds = weeks.agg(
        F.min("week_start").alias("first_week"),
        F.max("week_start").alias("last_week")
    ).first()

    if (
        calendar_bounds["first_week"] != first_source_week
        or calendar_bounds["last_week"] != last_source_monday
    ):
        raise ValueError(
            "Bornes du calendrier source incorrectes : "
            f"{calendar_bounds['first_week']} - "
            f"{calendar_bounds['last_week']}"
        )

    print(f"Première semaine source : {first_source_week}")
    print(f"Dernière semaine source : {last_source_monday}")
    print(
        f"Dernière semaine cible complète : "
        f"{last_complete_target_monday}"
    )
    print(f"Nombre de semaines source : {number_of_weeks}")

    # ========================================================
    # 6. PROJECTION DES DETECTIONS TERRESTRES
    # ========================================================

    print("\n========== 3. PROJECTION ET GRILLE ==========")

    terrestrial_points = df.filter(
        F.col("type").isin(ALLOWED_TYPES)
    )

    terrestrial_points = (
        terrestrial_points
        .withColumn(
            "projected",
            project_udf("longitude", "latitude")
        )
        .withColumn("x_m", F.col("projected.x_m"))
        .withColumn("y_m", F.col("projected.y_m"))
        .drop("projected")
        .filter(
            F.col("x_m").isNotNull()
            & F.col("y_m").isNotNull()
        )
    )

    # Création des cellules de 25 km
    terrestrial_points = (
        terrestrial_points
        .withColumn(
            "grid_x",
            F.floor(F.col("x_m") / GRID_SIZE_M).cast("long")
        )
        .withColumn(
            "grid_y",
            F.floor(F.col("y_m") / GRID_SIZE_M).cast("long")
        )
        .withColumn(
            "cell_id",
            F.concat_ws(
                "_",
                F.col("grid_x").cast("string"),
                F.col("grid_y").cast("string")
            )
        )
        .withColumn(
            "cell_center_x_m",
            (F.col("grid_x") + F.lit(0.5)) * GRID_SIZE_M
        )
        .withColumn(
            "cell_center_y_m",
            (F.col("grid_y") + F.lit(0.5)) * GRID_SIZE_M
        )
    )

    # ========================================================
    # 7. CATALOGUE DES CELLULES
    # ========================================================

    print("\n========== 4. CATALOGUE DES CELLULES ==========")

    # Une seule attribution de pays par cellule :
    # pays ayant le plus de détections de types 0, 1 et 2.

    country_counts = (
        terrestrial_points
        .groupBy("cell_id", "country")
        .count()
    )

    country_window = (
        Window
        .partitionBy("cell_id")
        .orderBy(
            F.desc("count"),
            F.asc("country")
        )
    )

    cell_country = (
        country_counts
        .withColumn(
            "rank",
            F.row_number().over(country_window)
        )
        .filter(F.col("rank") == 1)
        .select("cell_id", "country")
    )

    cell_coordinates = (
        terrestrial_points
        .groupBy("cell_id")
        .agg(
            F.first("grid_x").alias("grid_x"),
            F.first("grid_y").alias("grid_y"),
            F.first("cell_center_x_m").alias("cell_center_x_m"),
            F.first("cell_center_y_m").alias("cell_center_y_m")
        )
    )

    cell_catalog = (
        cell_coordinates
        .join(cell_country, on="cell_id", how="inner")
    )

    number_of_cells = cell_catalog.count()

    print(f"Nombre de cellules terrestres : {number_of_cells:,}")

    if number_of_cells == 0:
        raise ValueError("Aucune cellule terrestre construite.")

    # ========================================================
    # 8. AGREGATION HEBDOMADAIRE DES FEUX
    # ========================================================

    print("\n========== 5. AGREGATION HEBDOMADAIRE ==========")

    # La cible et les indicateurs de feu utilisent uniquement
    # les détections de type 0.

    fire_points = terrestrial_points.filter(
        F.col("type") == TARGET_TYPE
    )

    fire_points = (
        fire_points
        .withColumn(
            "week_start",
            F.date_trunc("week", "acq_date").cast("date")
        )
        .withColumn(
            "is_high_confidence",
            F.when(
                F.col("confidence") == TARGET_CONFIDENCE,
                1
            ).otherwise(0)
        )
    )

    weekly_aggregates = (
        fire_points
        .groupBy("cell_id", "week_start")
        .agg(
            F.count("*").alias("detections_count"),
            F.sum("is_high_confidence").alias("high_conf_detections"),
            F.avg("frp").alias("frp_mean"),
            F.max("frp").alias("frp_max")
        )
    )

    print("Agrégations hebdomadaires calculées.")

    # ========================================================
    # 9. CONSTRUCTION CELLULE x SEMAINE
    # ========================================================

    print("\n========== 6. BASE CELLULE-SEMAINE ==========")

    cell_weeks = cell_catalog.crossJoin(
        F.broadcast(weeks)
    )

    base_df = (
        cell_weeks
        .join(
            weekly_aggregates,
            on=["cell_id", "week_start"],
            how="left"
        )
        .withColumn(
            "detections_count",
            F.coalesce(
                F.col("detections_count"),
                F.lit(0)
            ).cast("long")
        )
        .withColumn(
            "high_conf_detections",
            F.coalesce(
                F.col("high_conf_detections"),
                F.lit(0)
            ).cast("long")
        )
    )

    # Aucune détection : FRP = 0.
    # Détections présentes mais FRP manquant : conserver NULL.

    base_df = (
        base_df
        .withColumn(
            "frp_mean",
            F.when(
                F.col("detections_count") == 0,
                F.lit(0.0)
            ).otherwise(F.col("frp_mean"))
        )
        .withColumn(
            "frp_max",
            F.when(
                F.col("detections_count") == 0,
                F.lit(0.0)
            ).otherwise(F.col("frp_max"))
        )
    )

    # ========================================================
    # 10. CREATION DE LA CIBLE
    # ========================================================

    print("\n========== 7. CREATION DE LA CIBLE ==========")

    target_window = (
        Window
        .partitionBy("cell_id")
        .orderBy("week_start")
    )

    base_df = (
        base_df
        .withColumn(
            "next_high_conf_detections",
            F.lead("high_conf_detections", 1).over(target_window)
        )
        .withColumn(
            "target_week_start",
            F.lead("week_start", 1).over(target_window)
        )
    )

    # Exclure les semaines sans semaine cible
    base_df = base_df.filter(
        F.col("target_week_start").isNotNull()
        & F.col("next_high_conf_detections").isNotNull()
    )

    base_df = (
        base_df
        .withColumn(
            "label",
            F.when(
                F.col("next_high_conf_detections") > 0,
                1
            ).otherwise(0).cast("int")
        )
        .withColumn(
            "target_year",
            F.year("target_week_start")
        )
        .drop("next_high_conf_detections")
    )

    # ========================================================
    # 11. VALIDATIONS
    # ========================================================

    print("\n========== 8. VALIDATIONS ==========")

    base_df = base_df.persist(StorageLevel.MEMORY_AND_DISK)

    total_examples = base_df.count()

    if total_examples == 0:
        raise ValueError("Le dataset ML est vide.")

    invalid_labels = base_df.filter(
        F.col("label").isNull()
        | (~F.col("label").isin(0, 1))
    ).count()

    invalid_horizon = base_df.filter(
        F.datediff(
            "target_week_start",
            "week_start"
        ) != 7
    ).count()

    incomplete_targets = base_df.filter(
        F.date_add("target_week_start", 6) > F.lit(max_acq_date)
    ).count()

    null_features = base_df.filter(
        F.col("detections_count").isNull()
        | F.col("high_conf_detections").isNull()
    ).count()

    if invalid_labels > 0:
        raise ValueError(f"Labels invalides : {invalid_labels}")

    if invalid_horizon > 0:
        raise ValueError(f"Horizons incorrects : {invalid_horizon}")

    if incomplete_targets > 0:
        raise ValueError(
            f"Semaines cibles incomplètes : {incomplete_targets}"
        )

    if null_features > 0:
        raise ValueError(
            f"Valeurs nulles dans les comptes : {null_features}"
        )

    print(f"Nombre total d'exemples : {total_examples:,}")
    print(f"Labels invalides : {invalid_labels}")
    print(f"Horizons incorrects : {invalid_horizon}")
    print(f"Semaines cibles incomplètes : {incomplete_targets}")
    print(f"Lignes avec comptes nuls : {null_features}")

    # ========================================================
    # 12. DISTRIBUTION DES LABELS
    # ========================================================

    print("\n========== 9. DISTRIBUTION DES LABELS ==========")

    base_df.groupBy("label").count().orderBy("label").show()

    print("\nDistribution par pays :")

    (
        base_df
        .groupBy("country", "label")
        .count()
        .orderBy("country", "label")
        .show()
    )

    print("\nDistribution par année cible :")

    (
        base_df
        .groupBy("target_year")
        .count()
        .orderBy("target_year")
        .show()
    )

    # ========================================================
    # 13. APERCU ET SCHEMA
    # ========================================================

    print("\n========== 10. APERCU DU DATASET ==========")

    base_df.select(
        "cell_id",
        "grid_x",
        "grid_y",
        "country",
        "week_start",
        "target_week_start",
        "detections_count",
        "high_conf_detections",
        "frp_mean",
        "frp_max",
        "label"
    ).show(20, truncate=False)

    print("\nSchéma final :")
    base_df.printSchema()

    # ========================================================
    # 14. SAUVEGARDE HDFS
    # ========================================================

    print("\n========== 11. SAUVEGARDE HDFS ==========")

    (
        base_df
        .write
        .mode("overwrite")
        .partitionBy("target_year", "country")
        .option("compression", "snappy")
        .parquet(OUTPUT_PATH)
    )

    print("\nDataset ML sauvegardé avec succès.")
    print(f"Chemin : {OUTPUT_PATH}")
    print(f"Nombre final d'exemples : {total_examples:,}")
    print(f"Nombre de cellules : {number_of_cells:,}")

finally:

    if base_df is not None:
        base_df.unpersist()

    spark.stop()

    print("\nSpark arrêté.")
