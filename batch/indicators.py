from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    avg,
    max,
    min,
    sum as spark_sum,
    year,
    month,
    quarter,
    to_date,
    lower,
    trim,
    when,
    corr,
    round,
    floor,
    date_trunc,
    percentile_approx
)
from pyspark import StorageLevel


# ============================================================
# 1. INITIALISATION DE SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("FireWatch-Batch-Indicators")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# 2. CHEMINS HDFS
# ============================================================

input_path = "hdfs://namenode:9000/processed/clean/detections"

output_base = "hdfs://namenode:9000/processed/indicators"

df = None


# ============================================================
# 3. FONCTION COMMUNE POUR ENREGISTRER LES INDICATEURS
# ============================================================

def save_indicator(dataframe, indicator_name, preview_rows=20):

    """
    Enregistre un indicateur dans HDFS au format Parquet Snappy.

    - Met temporairement le résultat en cache.
    - Affiche un aperçu.
    - Enregistre le résultat dans HDFS.
    - Libère le cache après utilisation.
    """

    output_path = f"{output_base}/{indicator_name}"

    cached_df = dataframe.persist(StorageLevel.MEMORY_AND_DISK)

    try:

        print(f"\n--- {indicator_name.upper()} ---")

        # Affichage limité pour éviter de surcharger les logs
        cached_df.limit(preview_rows).show(
            preview_rows,
            truncate=False
        )

        # Enregistrement dans HDFS
        (
            cached_df.write
            .mode("overwrite")
            .option("compression", "snappy")
            .parquet(output_path)
        )

        print(f"Résultat enregistré : {output_path}")

    finally:

        cached_df.unpersist()


try:

    # ========================================================
    # 4. LECTURE DES DONNEES NETTOYEES
    # ========================================================

    print("\n========== FIREWATCH : ANALYSE DES INDICATEURS ==========")

    df = spark.read.parquet(input_path)

    df = (
        df
        .withColumn(
            "acq_date",
            to_date(col("acq_date"), "yyyy-MM-dd")
        )
        .withColumn(
            "confidence",
            lower(trim(col("confidence")))
        )
        .withColumn(
            "daynight",
            lower(trim(col("daynight")))
        )
        .withColumn(
            "country",
            lower(trim(col("country")))
        )
        .cache()
    )

    total = df.count()

    print(f"\nNombre total de détections : {total}")


    # ========================================================
    # A. REPARTITION PAR PAYS ET PAR ANNEE
    # ========================================================

    country_year = (
        df
        .groupBy("country", "year")
        .agg(
            count("*").alias("total_detections"),

            round(
                avg("frp"), 2
            ).alias("average_frp"),

            round(
                max("frp"), 2
            ).alias("max_frp"),

            round(
                avg("bright_ti4"), 2
            ).alias("average_bright_ti4"),

            round(
                avg("bright_ti5"), 2
            ).alias("average_bright_ti5")
        )
    )

    save_indicator(
        country_year,
        "country_year",
        30
    )


    # ========================================================
    # B. EVOLUTION MENSUELLE
    # ========================================================

    monthly = (
        df
        .filter(col("acq_date").isNotNull())
        .groupBy(
            "country",
            year("acq_date").alias("year"),
            month("acq_date").alias("month")
        )
        .agg(
            count("*").alias("total_detections"),

            round(
                avg("frp"), 2
            ).alias("average_frp")
        )
    )

    save_indicator(
        monthly,
        "monthly",
        50
    )


    # ========================================================
    # C. ANALYSE SAISONNIERE GLOBALE
    # ========================================================

    seasonal = (
        df
        .filter(col("acq_date").isNotNull())
        .withColumn(
            "season",
            when(
                month("acq_date").isin(3, 4, 5),
                "Spring"
            )
            .when(
                month("acq_date").isin(6, 7, 8),
                "Summer"
            )
            .when(
                month("acq_date").isin(9, 10, 11),
                "Autumn"
            )
            .otherwise("Winter")
        )
        .groupBy("country", "season")
        .agg(
            count("*").alias("total_detections"),

            round(
                avg("frp"), 2
            ).alias("average_frp"),

            round(
                max("frp"), 2
            ).alias("max_frp")
        )
    )

    save_indicator(
        seasonal,
        "seasonal",
        20
    )


    # ========================================================
    # D. STATISTIQUES FRP PAR PAYS
    # ========================================================

    frp_stats = (
        df
        .groupBy("country")
        .agg(
            count("*").alias("total_detections"),

            count("frp").alias("detections_with_frp"),

            round(
                avg("frp"), 2
            ).alias("average_frp"),

            round(
                min("frp"), 2
            ).alias("min_frp"),

            round(
                max("frp"), 2
            ).alias("max_frp")
        )
    )

    save_indicator(
        frp_stats,
        "frp_stats",
        20
    )


    # ========================================================
    # E. REPARTITION DES NIVEAUX DE CONFIANCE
    # ========================================================

    confidence_stats = (
        df
        .groupBy("country", "confidence")
        .agg(
            count("*").alias("total_detections")
        )
    )

    save_indicator(
        confidence_stats,
        "confidence",
        20
    )


    # ========================================================
    # F. REPARTITION JOUR / NUIT
    # ========================================================

    daynight_stats = (
        df
        .groupBy("country", "daynight")
        .agg(
            count("*").alias("total_detections")
        )
    )

    save_indicator(
        daynight_stats,
        "daynight",
        20
    )


    # ========================================================
    # G. REPARTITION SELON LE TYPE DE DETECTION
    # ========================================================

    type_stats = (
        df
        .groupBy("country", "type")
        .agg(
            count("*").alias("total_detections")
        )
    )

    save_indicator(
        type_stats,
        "type",
        20
    )


    # ========================================================
    # H. CORRELATIONS ENTRE VARIABLES THERMIQUES
    # ========================================================

    correlations = df.select(
        corr(
            "frp",
            "bright_ti4"
        ).alias("corr_frp_bright_ti4"),

        corr(
            "frp",
            "bright_ti5"
        ).alias("corr_frp_bright_ti5"),

        corr(
            "bright_ti4",
            "bright_ti5"
        ).alias("corr_bright_ti4_bright_ti5")
    )

    save_indicator(
        correlations,
        "correlations",
        10
    )


    # ========================================================
    # I. ANALYSE DES DETECTIONS FRP EXTREMES
    # ========================================================

    extreme_stats = (
        df
        .groupBy("country", "is_frp_extreme")
        .agg(
            count("*").alias("total_detections")
        )
    )

    save_indicator(
        extreme_stats,
        "extreme_frp",
        20
    )


    # ========================================================
    # J. EVOLUTION ANNUELLE GLOBALE
    # ========================================================

    annual_global = (
        df
        .groupBy("year")
        .agg(
            count("*").alias("total_detections"),

            round(
                avg("frp"), 2
            ).alias("average_frp"),

            round(
                avg("bright_ti4"), 2
            ).alias("average_bright_ti4")
        )
    )

    save_indicator(
        annual_global,
        "annual_global",
        20
    )


    # ========================================================
    # K. ANALYSE GEOGRAPHIQUE EXPLORATOIRE
    # ========================================================

    # Grille approximative de 1 degré.
    # Cette grille n'est PAS la grille définitive de 25 x 25 km.

    geographic = (
        df
        .withColumn(
            "latitude_zone",
            floor(col("latitude")).cast("int")
        )
        .withColumn(
            "longitude_zone",
            floor(col("longitude")).cast("int")
        )
    )

    geographic_stats = (
        geographic
        .groupBy(
            "country",
            "latitude_zone",
            "longitude_zone"
        )
        .agg(
            count("*").alias("total_detections"),

            round(
                avg("frp"), 2
            ).alias("average_frp"),

            round(
                max("frp"), 2
            ).alias("max_frp")
        )
    )

    save_indicator(
        geographic_stats,
        "geographic",
        30
    )


    # ========================================================
    # L. REPARTITION TRIMESTRIELLE
    # ========================================================

    quarterly = (
        df
        .filter(col("acq_date").isNotNull())
        .groupBy(
            "country",
            year("acq_date").alias("year"),
            quarter("acq_date").alias("quarter")
        )
        .agg(
            count("*").alias("total_detections"),

            round(
                avg("frp"), 2
            ).alias("average_frp")
        )
    )

    save_indicator(
        quarterly,
        "quarterly",
        50
    )


    # ========================================================
    # M. DETECTIONS DE CONFIANCE ELEVEE PAR PAYS ET ANNEE
    # ========================================================

    high_confidence_year = (
        df
        .groupBy("country", "year")
        .agg(
            count("*").alias("total_detections"),

            spark_sum(
                when(
                    col("confidence") == "h",
                    1
                ).otherwise(0)
            ).alias("high_confidence_detections")
        )
        .withColumn(
            "high_confidence_percentage",
            round(
                col("high_confidence_detections")
                / col("total_detections") * 100,
                2
            )
        )
    )

    save_indicator(
        high_confidence_year,
        "high_confidence_year",
        30
    )


    # ========================================================
    # N. ANALYSE SAISONNIERE PAR ANNEE
    # ========================================================

    seasonal_year = (
        df
        .filter(col("acq_date").isNotNull())
        .withColumn(
            "month_number",
            month("acq_date")
        )
        .withColumn(
            "season",
            when(
                col("month_number").isin(3, 4, 5),
                "Spring"
            )
            .when(
                col("month_number").isin(6, 7, 8),
                "Summer"
            )
            .when(
                col("month_number").isin(9, 10, 11),
                "Autumn"
            )
            .otherwise("Winter")
        )
        # Décembre est rattaché à l'hiver de l'année suivante.
        .withColumn(
            "season_year",
            when(
                col("month_number") == 12,
                year("acq_date") + 1
            ).otherwise(year("acq_date"))
        )
        .groupBy(
            "country",
            "season_year",
            "season"
        )
        .agg(
            count("*").alias("total_detections"),

            round(
                avg("frp"), 2
            ).alias("average_frp")
        )
    )

    save_indicator(
        seasonal_year,
        "seasonal_year",
        50
    )


    # ========================================================
    # O. EVOLUTION HEBDOMADAIRE
    # ========================================================

    weekly = (
        df
        .filter(col("acq_date").isNotNull())
        .withColumn(
            "week_start",
            date_trunc("week", col("acq_date"))
        )
        .groupBy(
            "country",
            "week_start"
        )
        .agg(
            count("*").alias("total_detections"),

            spark_sum(
                when(
                    col("confidence") == "h",
                    1
                ).otherwise(0)
            ).alias("high_confidence_detections"),

            round(
                avg("frp"), 2
            ).alias("average_frp"),

            round(
                max("frp"), 2
            ).alias("max_frp")
        )
    )

    save_indicator(
        weekly,
        "weekly",
        50
    )


    # ========================================================
    # P. TAUX DE DETECTIONS DE CONFIANCE ELEVEE
    # ========================================================

    confidence_rate = (
        df
        .groupBy("country")
        .agg(
            count("*").alias("total_detections"),

            spark_sum(
                when(
                    col("confidence") == "h",
                    1
                ).otherwise(0)
            ).alias("high_confidence_detections")
        )
        .withColumn(
            "high_confidence_percentage",
            round(
                col("high_confidence_detections")
                / col("total_detections") * 100,
                2
            )
        )
    )

    save_indicator(
        confidence_rate,
        "confidence_rate",
        20
    )


    # ========================================================
    # Q. DISTRIBUTION STATISTIQUE DU FRP
    # ========================================================

    frp_distribution = (
        df
        .groupBy("country")
        .agg(
            round(
                percentile_approx(
                    "frp", 0.50, 10000
                ), 2
            ).alias("frp_median"),

            round(
                percentile_approx(
                    "frp", 0.75, 10000
                ), 2
            ).alias("frp_p75"),

            round(
                percentile_approx(
                    "frp", 0.90, 10000
                ), 2
            ).alias("frp_p90"),

            round(
                percentile_approx(
                    "frp", 0.95, 10000
                ), 2
            ).alias("frp_p95"),

            round(
                percentile_approx(
                    "frp", 0.99, 10000
                ), 2
            ).alias("frp_p99")
        )
    )

    save_indicator(
        frp_distribution,
        "frp_distribution",
        20
    )


    # ========================================================
    # 5. BILAN FINAL
    # ========================================================

    print("\n================================================")
    print("FIREWATCH : ANALYSE DES INDICATEURS TERMINEE !")
    print("================================================")

    print(f"Nombre total de détections : {total}")

    print(f"Répertoire des résultats : {output_base}")

    print("Format : Parquet Snappy")

    print("Nombre d'indicateurs : 17")

    print("================================================")


finally:

    if df is not None:
        df.unpersist()

    spark.stop()
