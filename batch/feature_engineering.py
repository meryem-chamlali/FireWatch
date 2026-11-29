from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = "hdfs://namenode:9000/processed/ml/base"
OUTPUT_PATH = "hdfs://namenode:9000/processed/ml/features"


# ============================================================
# 2. INITIALISATION SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("FireWatch-Feature-Engineering")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:

    # ========================================================
    # 3. LECTURE DE LA BASE ML
    # ========================================================

    print("\n========== 1. LECTURE DE LA BASE ML ==========")

    df = spark.read.parquet(INPUT_PATH)

    required_columns = [
        "cell_id",
        "country",
        "week_start",
        "target_week_start",
        "target_year",
        "detections_count",
        "high_conf_detections",
        "frp_mean",
        "frp_max",
        "label"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes dans la base ML : {missing_columns}"
        )

    df = (
        df
        .withColumn("week_start", F.to_date("week_start"))
        .withColumn("target_week_start", F.to_date("target_week_start"))
        .withColumn("target_year", F.col("target_year").cast("int"))
        .withColumn("country", F.lower(F.trim(F.col("country"))))
        .withColumn("detections_count", F.col("detections_count").cast("double"))
        .withColumn(
            "high_conf_detections",
            F.col("high_conf_detections").cast("double")
        )
        .withColumn("frp_mean", F.col("frp_mean").cast("double"))
        .withColumn("frp_max", F.col("frp_max").cast("double"))
        .withColumn("label", F.col("label").cast("int"))
    )

    total_rows = df.count()

    print(f"Nombre de lignes : {total_rows:,}")

    if total_rows == 0:
        raise ValueError("La base ML est vide.")

    # Vérifier que les colonnes essentielles ne sont pas nulles.
    invalid_keys = df.filter(
        F.col("cell_id").isNull()
        | F.col("country").isNull()
        | F.col("week_start").isNull()
        | F.col("target_week_start").isNull()
        | F.col("target_year").isNull()
        | F.col("detections_count").isNull()
        | F.col("high_conf_detections").isNull()
        | F.col("label").isNull()
    ).count()

    if invalid_keys > 0:
        raise ValueError(
            f"Lignes avec des clés ou variables essentielles nulles : {invalid_keys}"
        )

    # Une seule ligne doit exister par cellule et semaine.
    duplicate_cell_weeks = (
        df.groupBy("cell_id", "week_start")
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    if duplicate_cell_weeks > 0:
        raise ValueError(
            f"Combinaisons cellule-semaine dupliquées : {duplicate_cell_weeks}"
        )

    # ========================================================
    # 4. VARIABLES TEMPORELLES
    # ========================================================

    print("\n========== 2. VARIABLES TEMPORELLES ==========")

    df = (
        df
        .withColumn("month", F.month("week_start"))
        .withColumn("year", F.year("week_start"))
        .withColumn("quarter", F.quarter("week_start"))
        .withColumn("week_of_year", F.weekofyear("week_start"))
        .withColumn(
            "season",
            F.when(F.col("month").isin(12, 1, 2), "winter")
             .when(F.col("month").isin(3, 4, 5), "spring")
             .when(F.col("month").isin(6, 7, 8), "summer")
             .otherwise("autumn")
        )
    )

    # Encodage cyclique du mois : décembre et janvier
    # sont ainsi représentés comme des mois proches.
    df = (
        df
        .withColumn(
            "month_sin",
            F.sin(
                2 * F.lit(3.141592653589793)
                * F.col("month") / F.lit(12.0)
            )
        )
        .withColumn(
            "month_cos",
            F.cos(
                2 * F.lit(3.141592653589793)
                * F.col("month") / F.lit(12.0)
            )
        )
    )

    # ========================================================
    # 5. GESTION DES VALEURS FRP MANQUANTES
    # ========================================================

    print("\n========== 3. GESTION DES VALEURS MANQUANTES ==========")

    # frp_missing permet de distinguer :
    # - une semaine avec détections mais FRP moyen absent ;
    # - une semaine sans détection.
    df = (
        df
        .withColumn(
            "frp_missing",
            F.when(
                (F.col("detections_count") > 0)
                & F.col("frp_mean").isNull(),
                1
            ).otherwise(0)
        )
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
    # 6. FENÊTRES TEMPORELLES
    # ========================================================

    print("\n========== 4. CONSTRUCTION DES HISTORIQUES ==========")

    window_spec = (
        Window
        .partitionBy("cell_id")
        .orderBy("week_start")
    )

    # La semaine actuelle est incluse dans les fenêtres.
    # La semaine actuelle est terminée au moment où l'on prédit
    # la semaine suivante : ces variables ne créent donc pas de fuite.
    window_2w = window_spec.rowsBetween(-1, 0)
    window_4w = window_spec.rowsBetween(-3, 0)
    window_8w = window_spec.rowsBetween(-7, 0)

    # ========================================================
    # 7. VARIABLES LAG
    # ========================================================

    print("\n========== 5. VARIABLES LAG ==========")

    # Historique des détections et de la confiance élevée.
    for i in range(1, 5):
        df = df.withColumn(
            f"detections_lag_{i}",
            F.lag("detections_count", i).over(window_spec)
        )

        df = df.withColumn(
            f"high_conf_lag_{i}",
            F.lag("high_conf_detections", i).over(window_spec)
        )

    # FRP moyen et maximal de la semaine précédente.
    df = (
        df
        .withColumn(
            "frp_mean_prev_week",
            F.lag("frp_mean", 1).over(window_spec)
        )
        .withColumn(
            "frp_max_prev_week",
            F.lag("frp_max", 1).over(window_spec)
        )
    )

    # Alias explicites correspondant aux noms du plan de features.
    df = (
        df
        .withColumn("detections_prev_week", F.col("detections_lag_1"))
        .withColumn("high_conf_prev_week", F.col("high_conf_lag_1"))
    )

    # Les cellules sans historique avant le début de la période
    # reçoivent zéro pour les variables de comptage et FRP.
    lag_columns = (
        [f"detections_lag_{i}" for i in range(1, 5)]
        + [f"high_conf_lag_{i}" for i in range(1, 5)]
        + [
            "frp_mean_prev_week",
            "frp_max_prev_week",
            "detections_prev_week",
            "high_conf_prev_week"
        ]
    )

    for column in lag_columns:
        df = df.withColumn(
            column,
            F.coalesce(F.col(column), F.lit(0.0))
        )

    # ========================================================
    # 8. VARIABLES SUR 2, 4 ET 8 SEMAINES
    # ========================================================

    print("\n========== 6. INDICATEURS SUR 2, 4 ET 8 SEMAINES ==========")

    df = (
        df
        # Deux semaines : semaine précédente + semaine actuelle.
        .withColumn(
            "detections_2weeks",
            F.sum("detections_count").over(window_2w)
        )
        # Quatre semaines : semaine actuelle incluse.
        .withColumn(
            "detections_sum_4w",
            F.sum("detections_count").over(window_4w)
        )
        .withColumn(
            "high_conf_sum_4w",
            F.sum("high_conf_detections").over(window_4w)
        )
        .withColumn(
            "avg_frp_4w",
            F.avg("frp_mean").over(window_4w)
        )
        .withColumn(
            "max_frp_4w",
            F.max("frp_max").over(window_4w)
        )
        .withColumn(
            "active_weeks_4w",
            F.sum(
                F.when(F.col("detections_count") > 0, 1)
                 .otherwise(0)
            ).over(window_4w)
        )
        # Huit semaines : semaine actuelle incluse.
        .withColumn(
            "detections_sum_8w",
            F.sum("detections_count").over(window_8w)
        )
    )

    # Alias explicite pour correspondre au tableau de conception.
    df = df.withColumn(
        "detections_4weeks",
        F.col("detections_sum_4w")
    )

    df = df.withColumn(
        "high_conf_4weeks",
        F.col("high_conf_sum_4w")
    )

    # ========================================================
    # 9. AUTRES VARIABLES
    # ========================================================

    print("\n========== 7. AUTRES VARIABLES ==========")

    df = (
        df
        .withColumn(
            "high_conf_ratio",
            F.when(
                F.col("detections_count") > 0,
                F.col("high_conf_detections")
                / F.col("detections_count")
            ).otherwise(0.0)
        )
        .withColumn(
            "has_detection",
            F.when(F.col("detections_count") > 0, 1).otherwise(0)
        )
    )

    # ========================================================
    # 10. VALIDATIONS
    # ========================================================

    print("\n========== 8. VALIDATIONS ==========")

    total_examples = df.count()

    invalid_horizon = df.filter(
        F.datediff(
            "target_week_start",
            "week_start"
        ) != 7
    ).count()

    invalid_ratio = df.filter(
        (F.col("high_conf_ratio") < 0)
        | (F.col("high_conf_ratio") > 1)
    ).count()

    invalid_labels = df.filter(
        F.col("label").isNull()
        | (~F.col("label").isin(0, 1))
    ).count()

    null_features = df.filter(
        F.col("detections_prev_week").isNull()
        | F.col("high_conf_prev_week").isNull()
        | F.col("frp_mean_prev_week").isNull()
        | F.col("frp_max_prev_week").isNull()
        | F.col("detections_2weeks").isNull()
        | F.col("detections_4weeks").isNull()
        | F.col("high_conf_4weeks").isNull()
        | F.col("season").isNull()
    ).count()

    if invalid_horizon > 0:
        raise ValueError(f"Horizons incorrects : {invalid_horizon}")

    if invalid_ratio > 0:
        raise ValueError(f"Ratios incorrects : {invalid_ratio}")

    if invalid_labels > 0:
        raise ValueError(f"Labels invalides : {invalid_labels}")

    if null_features > 0:
        raise ValueError(
            f"Valeurs nulles dans les nouvelles features : {null_features}"
        )

    print(f"Nombre d'exemples : {total_examples:,}")
    print(f"Horizons incorrects : {invalid_horizon}")
    print(f"Ratios incorrects : {invalid_ratio}")
    print(f"Labels invalides : {invalid_labels}")
    print(f"Lignes avec nouvelles features nulles : {null_features}")

    print("\nDistribution des labels :")
    df.groupBy("label").count().orderBy("label").show()

    # ========================================================
    # 11. APERCU
    # ========================================================

    print("\n========== 9. APERCU DES FEATURES ==========")

    df.select(
        "cell_id",
        "country",
        "week_start",
        "target_week_start",
        "month",
        "season",
        "detections_count",
        "high_conf_detections",
        "detections_prev_week",
        "high_conf_prev_week",
        "frp_mean_prev_week",
        "frp_max_prev_week",
        "detections_2weeks",
        "detections_4weeks",
        "high_conf_4weeks",
        "detections_sum_8w",
        "avg_frp_4w",
        "max_frp_4w",
        "high_conf_ratio",
        "label"
    ).show(20, truncate=False)

    print("\nSchéma final :")
    df.printSchema()

    # ========================================================
    # 12. SAUVEGARDE HDFS
    # ========================================================

    print("\n========== 10. SAUVEGARDE DES FEATURES ==========")

    (
        df.write
        .mode("overwrite")
        .option("compression", "snappy")
        .partitionBy("target_year", "country")
        .parquet(OUTPUT_PATH)
    )

    print("\nFeature Engineering terminé avec succès.")
    print(f"Chemin : {OUTPUT_PATH}")
    print(f"Nombre final de lignes : {total_examples:,}")

finally:
    spark.stop()
    print("\nSpark arrêté.")
