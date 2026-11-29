from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = "hdfs://namenode:9000/processed/ml/base"
OUTPUT_PATH = "hdfs://namenode:9000/processed/ml/features"

# ============================================================
# 2. INITIALISATION DE SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("FireWatch-Feature-Engineering")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\n==============================================")
print(" FIREWATCH - FEATURE ENGINEERING")
print("==============================================\n")

# ============================================================
# 3. LECTURE DES DONNEES
# ============================================================

df = spark.read.parquet(INPUT_PATH)

print("Nombre de lignes initial :", df.count())

print("\nColonnes disponibles :")
df.printSchema()

# ============================================================
# 4. VERIFICATION DES COLONNES
# ============================================================

required_columns = [
    "cell_id",
    "week_start",
    "target_week_start",
    "target_year",
    "country",
    "detections_count",
    "high_conf_detections",
    "frp_mean",
    "frp_max",
    "label"
]

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes dans les donnees : {missing_columns}"
    )

# ============================================================
# 5. VERIFICATION DES DONNEES
# ============================================================

# Conversion des dates si nécessaire
df = (
    df
    .withColumn("week_start", F.to_date("week_start"))
    .withColumn("target_week_start", F.to_date("target_week_start"))
)

# Vérification des valeurs essentielles nulles
essential_columns = [
    "cell_id",
    "week_start",
    "target_week_start",
    "country",
    "detections_count",
    "high_conf_detections",
    "label"
]

for column in essential_columns:
    null_count = df.filter(F.col(column).isNull()).count()

    if null_count > 0:
        raise ValueError(
            f"La colonne {column} contient {null_count} valeurs nulles."
        )

# Vérification des doublons par cellule et semaine
duplicates = (
    df.groupBy("cell_id", "week_start")
    .count()
    .filter(F.col("count") > 1)
)

duplicate_count = duplicates.count()

if duplicate_count > 0:
    raise ValueError(
        f"{duplicate_count} doublons détectés pour cell_id et week_start."
    )

# Vérification de l'horizon de prédiction
invalid_horizon = df.filter(
    F.col("target_week_start") != F.date_add("week_start", 7)
).count()

if invalid_horizon > 0:
    raise ValueError(
        f"{invalid_horizon} lignes ont un horizon de prédiction incorrect."
    )

# Vérification des valeurs négatives
invalid_counts = df.filter(
    (F.col("detections_count") < 0) |
    (F.col("high_conf_detections") < 0) |
    (F.col("high_conf_detections") > F.col("detections_count"))
).count()

if invalid_counts > 0:
    raise ValueError(
        f"{invalid_counts} lignes contiennent des comptages invalides."
    )

# Vérification des labels
invalid_labels = df.filter(
    ~F.col("label").isin(0, 1)
).count()

if invalid_labels > 0:
    raise ValueError(
        f"{invalid_labels} labels invalides détectés."
    )

print("\nVérifications initiales réussies.")

# ============================================================
# 6. PREPARATION DES VARIABLES DE BASE
# ============================================================

df = (
    df
    .withColumn(
        "detections_count",
        F.col("detections_count").cast("double")
    )
    .withColumn(
        "high_conf_detections",
        F.col("high_conf_detections").cast("double")
    )
    .withColumn(
        "frp_mean",
        F.col("frp_mean").cast("double")
    )
    .withColumn(
        "frp_max",
        F.col("frp_max").cast("double")
    )
    .withColumn(
        "label",
        F.col("label").cast("integer")
    )
)

# FRP = 0 uniquement lorsqu'il n'y a aucune détection.
# Si des détections existent mais que la FRP est manquante,
# on conserve la valeur NULL.

df = (
    df
    .withColumn(
        "frp_mean",
        F.when(
            F.col("detections_count") == 0,
            0.0
        ).otherwise(F.col("frp_mean"))
    )
    .withColumn(
        "frp_max",
        F.when(
            F.col("detections_count") == 0,
            0.0
        ).otherwise(F.col("frp_max"))
    )
)

# Indicateur de FRP manquante pour la semaine courante
df = df.withColumn(
    "frp_missing",
    F.when(
        (F.col("detections_count") > 0) &
        (F.col("frp_mean").isNull()),
        1
    ).otherwise(0)
)

# ============================================================
# 7. VARIABLES TEMPORELLES
# ============================================================

df = (
    df
    .withColumn("month", F.month("week_start"))
    .withColumn("year", F.year("week_start"))
    .withColumn("quarter", F.quarter("week_start"))
    .withColumn("week_of_year", F.weekofyear("week_start"))
)

# Saison
df = df.withColumn(
    "season",
    F.when(F.col("month").isin(12, 1, 2), "winter")
     .when(F.col("month").isin(3, 4, 5), "spring")
     .when(F.col("month").isin(6, 7, 8), "summer")
     .otherwise("autumn")
)

# Variables cycliques pour représenter le caractère périodique du mois
df = (
    df
    .withColumn(
        "month_sin",
        F.sin(2 * F.lit(3.141592653589793) * F.col("month") / 12)
    )
    .withColumn(
        "month_cos",
        F.cos(2 * F.lit(3.141592653589793) * F.col("month") / 12)
    )
)

print("\nVariables temporelles créées.")

# ============================================================
# 8. DEFINITION DES FENETRES TEMPORELLES
# ============================================================

window_cell = (
    Window
    .partitionBy("cell_id")
    .orderBy("week_start")
)

window_2w = window_cell.rowsBetween(-1, 0)

window_4w = window_cell.rowsBetween(-3, 0)

window_8w = window_cell.rowsBetween(-7, 0)

# ============================================================
# 9. DISPONIBILITE DE L'HISTORIQUE
# ============================================================

# Nombre de semaines précédentes réellement disponibles.
# La valeur est plafonnée à 4 car nous utilisons des lags de 1 à 4.

df = df.withColumn(
    "history_weeks_available",
    F.least(
        F.row_number().over(window_cell) - 1,
        F.lit(4)
    )
)

# ============================================================
# 10. VARIABLES RETARDEES (LAGS)
# ============================================================

# Les lags représentent les informations des semaines précédentes.
# Ils ne doivent jamais utiliser les données des semaines futures.

df = (
    df
    .withColumn(
        "detections_prev_week",
        F.lag("detections_count", 1).over(window_cell)
    )
    .withColumn(
        "detections_lag_2",
        F.lag("detections_count", 2).over(window_cell)
    )
    .withColumn(
        "detections_lag_3",
        F.lag("detections_count", 3).over(window_cell)
    )
    .withColumn(
        "detections_lag_4",
        F.lag("detections_count", 4).over(window_cell)
    )
    .withColumn(
        "high_conf_prev_week",
        F.lag("high_conf_detections", 1).over(window_cell)
    )
    .withColumn(
        "high_conf_lag_2",
        F.lag("high_conf_detections", 2).over(window_cell)
    )
    .withColumn(
        "high_conf_lag_3",
        F.lag("high_conf_detections", 3).over(window_cell)
    )
    .withColumn(
        "high_conf_lag_4",
        F.lag("high_conf_detections", 4).over(window_cell)
    )
    .withColumn(
        "frp_mean_prev_week",
        F.lag("frp_mean", 1).over(window_cell)
    )
    .withColumn(
        "frp_max_prev_week",
        F.lag("frp_max", 1).over(window_cell)
    )
)

# Remplacement des lags manquants par zéro.
# history_weeks_available permet de distinguer l'absence
# d'historique d'une semaine réellement sans détection.

lag_columns = [
    "detections_prev_week",
    "detections_lag_2",
    "detections_lag_3",
    "detections_lag_4",
    "high_conf_prev_week",
    "high_conf_lag_2",
    "high_conf_lag_3",
    "high_conf_lag_4"
]

for column in lag_columns:
    df = df.withColumn(
        column,
        F.coalesce(F.col(column), F.lit(0.0))
    )

print("\nVariables retardées créées.")

# ============================================================
# 11. VARIABLES GLISSANTES (ROLLING WINDOWS)
# ============================================================

# ---------- Fenêtre de 2 semaines ----------

df = df.withColumn(
    "detections_2weeks",
    F.sum("detections_count").over(window_2w)
)

# ---------- Fenêtre de 4 semaines ----------

df = (
    df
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
    .withColumn(
        "frp_missing_4w",
        F.sum("frp_missing").over(window_4w)
    )
)

# ---------- Fenêtre de 8 semaines ----------

df = df.withColumn(
    "detections_sum_8w",
    F.sum("detections_count").over(window_8w)
)

# ============================================================
# 12. VARIABLES COMPLEMENTAIRES
# ============================================================

# Rapport entre les détections de confiance élevée
# et le nombre total de détections de la semaine.

df = df.withColumn(
    "high_conf_ratio",
    F.when(
        F.col("detections_count") > 0,
        F.col("high_conf_detections") /
        F.col("detections_count")
    ).otherwise(0.0)
)

# Indique si la cellule a enregistré au moins une détection.

df = df.withColumn(
    "has_detection",
    F.when(F.col("detections_count") > 0, 1)
     .otherwise(0)
)

# ============================================================
# 13. VALIDATION DES VARIABLES CREEES
# ============================================================

feature_columns = [
    "month",
    "year",
    "quarter",
    "week_of_year",
    "month_sin",
    "month_cos",
    "history_weeks_available",
    "detections_prev_week",
    "detections_lag_2",
    "detections_lag_3",
    "detections_lag_4",
    "high_conf_prev_week",
    "high_conf_lag_2",
    "high_conf_lag_3",
    "high_conf_lag_4",
    "detections_2weeks",
    "detections_sum_4w",
    "high_conf_sum_4w",
    "active_weeks_4w",
    "frp_missing_4w",
    "detections_sum_8w",
    "high_conf_ratio",
    "has_detection"
]

# Vérification des valeurs nulles dans les variables
# qui doivent obligatoirement être renseignées.

for column in feature_columns:
    null_count = df.filter(F.col(column).isNull()).count()

    if null_count > 0:
        raise ValueError(
            f"La variable {column} contient {null_count} valeurs nulles."
        )

# Les variables FRP glissantes peuvent rester nulles :
# cela indique que la FRP n'était pas disponible pour
# les détections concernées dans la fenêtre.

print("\nValidation des variables terminée.")

# ============================================================
# 14. VERIFICATION DE LA DISTRIBUTION DES LABELS
# ============================================================

print("\nDistribution des labels :")

(
    df.groupBy("label")
    .count()
    .orderBy("label")
    .show()
)

# ============================================================
# 15. STATISTIQUES DES VARIABLES CREEES
# ============================================================

print("\nStatistiques descriptives des principales variables :")

df.select(
    "detections_count",
    "high_conf_detections",
    "detections_prev_week",
    "detections_sum_4w",
    "high_conf_sum_4w",
    "detections_sum_8w",
    "high_conf_ratio",
    "history_weeks_available"
).describe().show()

# ============================================================
# 16. ENREGISTREMENT DANS HDFS
# ============================================================

(
    df.write
    .mode("overwrite")
    .partitionBy("target_year", "country")
    .parquet(OUTPUT_PATH)
)

print("\n==============================================")
print(" FEATURE ENGINEERING TERMINE AVEC SUCCES")
print("==============================================")

print("Nombre final de lignes :", df.count())
print("Nombre de variables :", len(df.columns))
print("Chemin de sortie :", OUTPUT_PATH)

# ============================================================
# 17. AFFICHAGE D'UN APERCU
# ============================================================

print("\nAperçu des données finales :")

df.select(
    "cell_id",
    "week_start",
    "target_week_start",
    "country",
    "detections_count",
    "detections_prev_week",
    "detections_sum_4w",
    "high_conf_sum_4w",
    "avg_frp_4w",
    "high_conf_ratio",
    "history_weeks_available",
    "label"
).show(10, truncate=False)

spark.stop()

print("\nSpark arrêté correctement.")
