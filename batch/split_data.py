from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = "hdfs://namenode:9000/processed/ml/features"

TRAIN_PATH = "hdfs://namenode:9000/processed/ml/splits/train"
VALIDATION_PATH = "hdfs://namenode:9000/processed/ml/splits/validation"
TEST_PATH = "hdfs://namenode:9000/processed/ml/splits/test"

TRAIN_YEARS = list(range(2019, 2024))
VALIDATION_YEARS = [2024]
TEST_YEARS = [2025]

# ============================================================
# 2. INITIALISATION DE SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("FireWatch-Temporal-Data-Splitting")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:

    print("\n==============================================")
    print(" FIREWATCH - TEMPORAL DATA SPLITTING")
    print("==============================================\n")

    # ========================================================
    # 3. LECTURE DES DONNEES
    # ========================================================

    df = spark.read.parquet(INPUT_PATH)

    total_initial = df.count()

    print("Nombre de lignes initial :", total_initial)

    required_columns = [
        "cell_id",
        "week_start",
        "target_week_start",
        "target_year",
        "country",
        "label"
    ]

    missing_columns = [
        c for c in required_columns
        if c not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {missing_columns}"
        )

    df = (
        df
        .withColumn(
            "target_year",
            F.col("target_year").cast("integer")
        )
        .withColumn(
            "week_start",
            F.to_date("week_start")
        )
        .withColumn(
            "target_week_start",
            F.to_date("target_week_start")
        )
        .withColumn(
            "label",
            F.col("label").cast("integer")
        )
    )

    # ========================================================
    # 4. VALIDATION DES DONNEES
    # ========================================================

    # Vérifier les valeurs nulles

    invalid_nulls = df.filter(
        F.col("cell_id").isNull() |
        F.col("week_start").isNull() |
        F.col("target_week_start").isNull() |
        F.col("target_year").isNull() |
        F.col("country").isNull() |
        F.col("label").isNull()
    ).count()

    if invalid_nulls > 0:
        raise ValueError(
            f"{invalid_nulls} lignes contiennent des valeurs nulles."
        )

    # Vérifier la cohérence des dates

    invalid_dates = df.filter(
        (F.year("target_week_start") != F.col("target_year")) |
        (F.col("target_week_start") != F.date_add("week_start", 7))
    ).count()

    if invalid_dates > 0:
        raise ValueError(
            f"{invalid_dates} lignes ont des dates incohérentes."
        )

    # Vérifier les labels binaires

    invalid_labels = df.filter(
        ~F.col("label").isin(0, 1)
    ).count()

    if invalid_labels > 0:
        raise ValueError(
            f"{invalid_labels} labels invalides."
        )

    # Vérifier les doublons

    duplicates = (
        df.groupBy("cell_id", "week_start")
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    if duplicates > 0:
        raise ValueError(
            f"{duplicates} doublons détectés."
        )

    print("\nVérifications des données réussies.")

    # ========================================================
    # 5. VERIFICATION DES ANNEES
    # ========================================================

    available_years = sorted(
        row["target_year"]
        for row in df.select("target_year")
        .distinct()
        .collect()
    )

    print("\nAnnées disponibles :", available_years)

    expected_years = (
        TRAIN_YEARS +
        VALIDATION_YEARS +
        TEST_YEARS
    )

    unexpected_years = [
        year for year in available_years
        if year not in expected_years
    ]

    if unexpected_years:
        raise ValueError(
            f"Années non prévues : {unexpected_years}"
        )

    missing_years = [
        year for year in expected_years
        if year not in available_years
    ]

    if missing_years:
        raise ValueError(
            f"Années attendues absentes : {missing_years}"
        )

    # ========================================================
    # 6. DECOUPAGE CHRONOLOGIQUE
    # ========================================================

    train_df = df.filter(
        F.col("target_year").isin(TRAIN_YEARS)
    )

    validation_df = df.filter(
        F.col("target_year").isin(VALIDATION_YEARS)
    )

    test_df = df.filter(
        F.col("target_year").isin(TEST_YEARS)
    )

    # ========================================================
    # 7. VERIFICATION DES TROIS ENSEMBLES
    # ========================================================

    train_count = train_df.count()
    validation_count = validation_df.count()
    test_count = test_df.count()

    print("\n==============================================")
    print(" RESULTAT DU DECOUPAGE")
    print("==============================================")

    print(f"Train (2019-2023) : {train_count}")
    print(f"Validation (2024) : {validation_count}")
    print(f"Test (2025)       : {test_count}")

    if min(train_count, validation_count, test_count) == 0:
        raise ValueError(
            "Un des trois jeux de données est vide."
        )

    total_split = (
        train_count +
        validation_count +
        test_count
    )

    if total_split != total_initial:
        raise ValueError(
            "Certaines lignes ne sont pas incluses "
            "dans les trois ensembles."
        )

    # Vérification des bornes temporelles

    print("\nPériodes de chaque ensemble :")

    for name, dataset in [
        ("TRAIN", train_df),
        ("VALIDATION", validation_df),
        ("TEST", test_df)
    ]:

        dataset.select(
            F.min("target_week_start").alias("date_min"),
            F.max("target_week_start").alias("date_max")
        ).show()

    # ========================================================
    # 8. DISTRIBUTION DES LABELS
    # ========================================================

    for name, dataset in [
        ("TRAIN", train_df),
        ("VALIDATION", validation_df),
        ("TEST", test_df)
    ]:

        print(f"\nDistribution des labels - {name} :")

        distribution = (
            dataset
            .groupBy("label")
            .count()
            .orderBy("label")
        )

        distribution.show()

        total = dataset.count()

        distribution.withColumn(
            "percentage",
            F.round(100 * F.col("count") / F.lit(total), 2)
        ).show()

    # ========================================================
    # 9. ENREGISTREMENT DANS HDFS
    # ========================================================

    print("\nEnregistrement des données dans HDFS...")

    (
        train_df.write
        .mode("overwrite")
        .partitionBy("target_year", "country")
        .parquet(TRAIN_PATH)
    )

    (
        validation_df.write
        .mode("overwrite")
        .partitionBy("target_year", "country")
        .parquet(VALIDATION_PATH)
    )

    (
        test_df.write
        .mode("overwrite")
        .partitionBy("target_year", "country")
        .parquet(TEST_PATH)
    )

    # ========================================================
    # 10. VERIFICATION DES FICHIERS ENREGISTRES
    # ========================================================

    train_saved = spark.read.parquet(TRAIN_PATH)
    validation_saved = spark.read.parquet(VALIDATION_PATH)
    test_saved = spark.read.parquet(TEST_PATH)

    if train_saved.count() != train_count:
        raise ValueError("Erreur lors de la sauvegarde du train.")

    if validation_saved.count() != validation_count:
        raise ValueError("Erreur lors de la sauvegarde de la validation.")

    if test_saved.count() != test_count:
        raise ValueError("Erreur lors de la sauvegarde du test.")

    # ========================================================
    # 11. BILAN FINAL
    # ========================================================

    print("\n==============================================")
    print(" DECOUPAGE TERMINE AVEC SUCCES")
    print("==============================================")

    print("Train      :", TRAIN_PATH)
    print("Validation :", VALIDATION_PATH)
    print("Test       :", TEST_PATH)

    print("\nNombre total initial :", total_initial)
    print("Nombre total séparé  :", total_split)

    print("\nToutes les données ont été sauvegardées et vérifiées.")

finally:

    spark.stop()

    print("\nSpark arrêté correctement.")
