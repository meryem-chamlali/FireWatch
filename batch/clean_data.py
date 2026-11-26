from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    lit,
    lower,
    trim,
    to_date,
    percentile_approx,
    isnan,
    when,
    coalesce
)

# ============================================================
# 1. INITIALISATION DE SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("FireWatch-Batch-Cleaning")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# ============================================================
# 2. CHEMINS HDFS
# ============================================================

input_path = "hdfs://namenode:9000/raw/detections"

output_path = "hdfs://namenode:9000/processed/clean/detections"

try:

    # ========================================================
    # 3. LECTURE DES DONNEES BRUTES
    # ========================================================

    df = spark.read.parquet(input_path)

    # Normalisation des types et des valeurs textuelles
    df = (
        df
        .withColumn("event_id", trim(col("event_id").cast("string")))
        .withColumn("country", lower(trim(col("country").cast("string"))))
        .withColumn("year", col("year").cast("int"))
        .withColumn("latitude", col("latitude").cast("double"))
        .withColumn("longitude", col("longitude").cast("double"))
        .withColumn("frp", col("frp").cast("double"))
        .withColumn("bright_ti4", col("bright_ti4").cast("double"))
        .withColumn("bright_ti5", col("bright_ti5").cast("double"))
    ).cache()

    total_before = df.count()

    print("\n========== AVANT NETTOYAGE ==========")
    print(f"Nombre total de lignes : {total_before}")

    # ========================================================
    # 4. IDENTIFIANTS MANQUANTS
    # ========================================================

    missing_ids = df.filter(
        col("event_id").isNull() | (col("event_id") == "")
    ).count()

    df_clean = df.filter(
        col("event_id").isNotNull() & (col("event_id") != "")
    )

    print(f"Identifiants manquants : {missing_ids}")

    # ========================================================
    # 5. SUPPRESSION DES DOUBLONS
    # ========================================================

    before_dedup = df_clean.count()

    df_clean = df_clean.dropDuplicates(["event_id"])

    after_dedup = df_clean.count()

    duplicates_removed = before_dedup - after_dedup

    print(f"Doublons supprimés : {duplicates_removed}")

    # ========================================================
    # 6. VERIFICATION DES COORDONNEES
    # ========================================================

    invalid_coordinates = df_clean.filter(
        col("latitude").isNull()
        | col("longitude").isNull()
        | isnan(col("latitude"))
        | isnan(col("longitude"))
        | (col("latitude") < -90)
        | (col("latitude") > 90)
        | (col("longitude") < -180)
        | (col("longitude") > 180)
        | (col("latitude") == float("inf"))
        | (col("latitude") == float("-inf"))
        | (col("longitude") == float("inf"))
        | (col("longitude") == float("-inf"))
    ).count()

    df_clean = df_clean.filter(
        col("latitude").isNotNull()
        & col("longitude").isNotNull()
        & (~isnan(col("latitude")))
        & (~isnan(col("longitude")))
        & col("latitude").between(-90, 90)
        & col("longitude").between(-180, 180)
        & (col("latitude") != float("inf"))
        & (col("latitude") != float("-inf"))
        & (col("longitude") != float("inf"))
        & (col("longitude") != float("-inf"))
    )

    print(f"Coordonnées invalides : {invalid_coordinates}")

    # ========================================================
    # 7. VERIFICATION DES PAYS ET DES ANNEES
    # ========================================================

    invalid_year_country = df_clean.filter(
        col("year").isNull()
        | (~col("year").between(2019, 2025))
        | col("country").isNull()
        | (~col("country").isin("spain", "portugal"))
    ).count()

    df_clean = df_clean.filter(
        col("year").between(2019, 2025)
        & col("country").isin("spain", "portugal")
    )

    print(f"Années ou pays invalides : {invalid_year_country}")

    # ========================================================
    # 8. COHERENCE GEOGRAPHIQUE PAR PAYS
    # ========================================================

    # Enveloppes géographiques larges pour inclure les territoires
    # insulaires : Canaries, Baléares, Açores et Madère.
    # Ces limites sont des contrôles approximatifs.

    geographic_valid = (
        when(
            col("country") == "spain",
            col("latitude").between(27, 44)
            & col("longitude").between(-19.5, 5)
        )
        .when(
            col("country") == "portugal",
            col("latitude").between(30, 43)
            & col("longitude").between(-32, -6)
        )
        .otherwise(lit(False))
    )

    country_coordinate_errors = df_clean.filter(
        ~coalesce(geographic_valid, lit(False))
    ).count()

    df_clean = df_clean.filter(
        coalesce(geographic_valid, lit(False))
    )

    print(
        "Coordonnées incohérentes avec le pays : "
        f"{country_coordinate_errors}"
    )

    # ========================================================
    # 9. VERIFICATION DE LA FRP
    # ========================================================

    missing_frp = df_clean.filter(
        col("frp").isNull() | isnan(col("frp"))
    ).count()

    invalid_frp = df_clean.filter(
        (col("frp") < 0)
        | (col("frp") == float("inf"))
        | (col("frp") == float("-inf"))
        | isnan(col("frp"))
    ).count()

    print(f"Valeurs FRP manquantes : {missing_frp}")
    print(f"Valeurs FRP négatives ou invalides : {invalid_frp}")

    # Les FRP manquantes sont conservées.
    # Les FRP négatives, NaN et infinies sont supprimées.

    df_clean = df_clean.filter(
        col("frp").isNull()
        | (
            (~isnan(col("frp")))
            & (col("frp") >= 0)
            & (col("frp") != float("inf"))
            & (col("frp") != float("-inf"))
        )
    )

    # ========================================================
    # 10. DETECTION ET MARQUAGE DES VALEURS EXTREMES DE FRP
    # ========================================================

    # Calcul du 99e percentile séparément pour chaque pays.
    # Les FRP manquantes ne participent pas au calcul.

    frp_by_country = (
        df_clean
        .filter(col("frp").isNotNull())
        .groupBy("country")
        .agg(
            percentile_approx("frp", 0.99, 10000)
            .alias("frp_p99")
        )
    )

    print("\n========== SEUILS FRP PAR PAYS ==========")
    frp_by_country.show(truncate=False)

    # Associer le seuil de chaque pays à ses détections.
    df_clean = df_clean.join(
        frp_by_country,
        on="country",
        how="left"
    )

    # Ajouter une colonne pour identifier les FRP extrêmes.
    # Aucune valeur extrême n'est supprimée.

    df_clean = df_clean.withColumn(
        "is_frp_extreme",
        when(
            col("frp").isNull(),
            lit(None).cast("boolean")
        ).otherwise(
            col("frp") > col("frp_p99")
        )
    )

    extreme_frp = df_clean.filter(
        col("is_frp_extreme") == True
    ).count()

    print(f"Valeurs FRP extrêmes détectées : {extreme_frp}")

    # Supprimer la colonne technique des seuils.
    df_clean = df_clean.drop("frp_p99")

    # ========================================================
    # 11. VERIFICATION DES DATES
    # ========================================================

    df_clean = df_clean.withColumn(
        "__parsed_date",
        to_date(col("acq_date").cast("string"), "yyyy-MM-dd")
    )

    invalid_dates = df_clean.filter(
        col("__parsed_date").isNull()
        | (
            col("year")
            != col("__parsed_date").substr(1, 4).cast("int")
        )
    ).count()

    print(f"Dates invalides ou années incohérentes : {invalid_dates}")

    df_clean = df_clean.filter(
        col("__parsed_date").isNotNull()
        & (
            col("year")
            == col("__parsed_date").substr(1, 4).cast("int")
        )
    )

    df_clean = df_clean.drop("__parsed_date")

    # ========================================================
    # 12. VERIFICATION DE L'HEURE D'ACQUISITION
    # ========================================================

    df_clean = df_clean.withColumn(
        "__acq_time_num",
        col("acq_time").cast("int")
    )

    invalid_times = df_clean.filter(
        col("acq_time").isNotNull()
        & (
            col("__acq_time_num").isNull()
            | (~col("__acq_time_num").between(0, 2359))
            | ((col("__acq_time_num") % 100) >= 60)
        )
    ).count()

    print(f"Heures invalides : {invalid_times}")

    # Les heures manquantes sont conservées.
    # Les heures renseignées mais invalides sont supprimées.

    df_clean = df_clean.filter(
        col("acq_time").isNull()
        | (
            col("__acq_time_num").isNotNull()
            & col("__acq_time_num").between(0, 2359)
            & ((col("__acq_time_num") % 100) < 60)
        )
    )

    df_clean = df_clean.drop("__acq_time_num")

    # ========================================================
    # 13. VERIFICATION DES TEMPERATURES
    # ========================================================

    missing_ti4 = df_clean.filter(
        col("bright_ti4").isNull() | isnan(col("bright_ti4"))
    ).count()

    missing_ti5 = df_clean.filter(
        col("bright_ti5").isNull() | isnan(col("bright_ti5"))
    ).count()

    invalid_ti4 = df_clean.filter(
        (col("bright_ti4") <= 0)
        | (col("bright_ti4") == float("inf"))
        | (col("bright_ti4") == float("-inf"))
    ).count()

    invalid_ti5 = df_clean.filter(
        (col("bright_ti5") <= 0)
        | (col("bright_ti5") == float("inf"))
        | (col("bright_ti5") == float("-inf"))
    ).count()

    print(f"Bright_ti4 manquantes : {missing_ti4}")
    print(f"Bright_ti5 manquantes : {missing_ti5}")
    print(f"Bright_ti4 invalides : {invalid_ti4}")
    print(f"Bright_ti5 invalides : {invalid_ti5}")

    # Les températures manquantes sont conservées.
    # Les valeurs non positives, NaN et infinies deviennent NULL.

    df_clean = (
        df_clean
        .withColumn(
            "bright_ti4",
            when(
                col("bright_ti4").isNull()
                | isnan(col("bright_ti4"))
                | (col("bright_ti4") <= 0)
                | (col("bright_ti4") == float("inf"))
                | (col("bright_ti4") == float("-inf")),
                lit(None).cast("double")
            ).otherwise(col("bright_ti4"))
        )
        .withColumn(
            "bright_ti5",
            when(
                col("bright_ti5").isNull()
                | isnan(col("bright_ti5"))
                | (col("bright_ti5") <= 0)
                | (col("bright_ti5") == float("inf"))
                | (col("bright_ti5") == float("-inf")),
                lit(None).cast("double")
            ).otherwise(col("bright_ti5"))
        )
    )

    # ========================================================
    # 14. CONTROLE FINAL
    # ========================================================

    df_clean = df_clean.cache()

    total_after = df_clean.count()

    duplicate_ids = (
        df_clean
        .groupBy("event_id")
        .agg(count("*").alias("nb"))
        .filter(col("nb") > 1)
        .count()
    )

    print("\n========== BILAN FINAL ==========")

    print(f"Lignes avant nettoyage : {total_before}")
    print(f"Lignes après nettoyage : {total_after}")
    print(f"Lignes supprimées : {total_before - total_after}")
    print(f"Identifiants encore dupliqués : {duplicate_ids}")

    print("\nLes valeurs FRP extrêmes sont conservées et marquées.")
    print("Les valeurs manquantes conservées seront traitées")
    print("ultérieurement lors de la préparation du dataset ML.")

    # ========================================================
    # 15. ENREGISTREMENT DANS HDFS
    # ========================================================

    (
        df_clean.write
        .mode("overwrite")
        .format("parquet")
        .option("compression", "snappy")
        .partitionBy("year", "country")
        .save(output_path)
    )

    print("\n========== NETTOYAGE TERMINE ==========")
    print(f"Données enregistrées dans : {output_path}")
    print("Les données originales dans HDFS Raw sont conservées.")

    df_clean.unpersist()
    df.unpersist()

finally:

    spark.stop()
