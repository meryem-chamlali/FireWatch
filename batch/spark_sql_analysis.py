# -*- coding: utf-8 -*-
"""
FireWatch - Analyse batch avec Spark SQL (équivalent du TP1 pour notre projet).

Ce script lit les détections archivées dans HDFS et fait, dans l'ordre :
  1. Lecture et contrôle du schéma (brut et nettoyé)
  2. Isolation des REJETS : lignes du brut absentes du nettoyé, avec la raison du rejet
  3. Même agrégation en DataFrame ET en SQL, puis comparaison des deux résultats
  4. Jointure LEFT avec une petite table de référence (mois -> saison)
  5. Plan d'exécution (explain), cache, et mesure de durée
  6. Une erreur d'analyse volontaire, pour l'observer
  7. Écriture : Parquet dans HDFS + tables dans PostgreSQL

Lancement : voir les commandes données avec ce fichier.
"""
import os
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.utils import AnalysisException

# ============================================================
# 0. CONFIGURATION
# ============================================================
BASE = os.getenv("FIREWATCH_BASE", "hdfs://namenode:9000")
RAW_PATH = BASE + "/raw/detections"
CLEAN_PATH = BASE + "/processed/clean/detections"
OUT_BASE = BASE + "/processed/sql_analysis"

WRITE_PG = os.getenv("WRITE_PG", "1") == "1"
JDBC_URL = "jdbc:postgresql://postgres:5432/firewatch"
JDBC_PROPS = {"user": "firewatch", "password": "firewatch",
              "driver": "org.postgresql.Driver"}

spark = (SparkSession.builder
         .appName("FireWatch-SQL-Analysis")
         .config("spark.sql.shuffle.partitions", "8")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")


def titre(texte):
    print("\n" + "=" * 62)
    print(" " + texte)
    print("=" * 62)


try:
    # ========================================================
    # 1. LECTURE ET SCHEMA
    # ========================================================
    titre("1. LECTURE ET SCHEMA")

    raw = spark.read.parquet(RAW_PATH)
    clean = spark.read.parquet(CLEAN_PATH)

    print("--- Schéma du brut (/raw/detections) ---")
    raw.printSchema()
    print("--- Schéma du nettoyé (/processed/clean/detections) ---")
    clean.printSchema()

    n_raw = raw.count()
    n_raw_ids = raw.select("event_id").distinct().count()
    n_clean = clean.count()
    print("Lignes brutes          :", n_raw)
    print("Identifiants distincts :", n_raw_ids)
    print("Lignes nettoyées       :", n_clean)

    # ========================================================
    # 2. ISOLER LES REJETS (on ne les supprime pas en silence)
    # ========================================================
    titre("2. REJETS DU NETTOYAGE")

    # On rejoue les mêmes conversions que clean_data.py sur le brut dédoublonné.
    brut = (raw
            .withColumn("event_id", F.trim(F.col("event_id").cast("string")))
            .withColumn("country", F.lower(F.trim(F.col("country").cast("string"))))
            .withColumn("year", F.col("year").cast("int"))
            .withColumn("latitude", F.col("latitude").cast("double"))
            .withColumn("longitude", F.col("longitude").cast("double"))
            .withColumn("frp", F.col("frp").cast("double"))
            .dropDuplicates(["event_id"]))

    # Un rejet = une ligne du brut dont l'identifiant n'existe pas dans le nettoyé.
    # left_anti : on garde les lignes de gauche SANS correspondance à droite.
    rejets = brut.join(clean.select("event_id"), "event_id", "left_anti")

    lat, lon, frp = F.col("latitude"), F.col("longitude"), F.col("frp")
    date_ok = F.to_date(F.col("acq_date").cast("string"), "yyyy-MM-dd")
    heure = F.col("acq_time").cast("int")
    geo_ok = (F.when(F.col("country") == "spain",
                     lat.between(27, 44) & lon.between(-19.5, 5))
               .when(F.col("country") == "portugal",
                     lat.between(30, 43) & lon.between(-32, -6))
               .otherwise(F.lit(False)))

    # Les raisons sont testées dans l'ordre : la première qui s'applique est retenue.
    raison = (
        F.when(F.col("event_id").isNull() | (F.col("event_id") == ""), "id_manquant")
         .when(lat.isNull() | lon.isNull() | F.isnan(lat) | F.isnan(lon)
               | ~lat.between(-90, 90) | ~lon.between(-180, 180),
               "coordonnees_invalides")
         .when(F.col("year").isNull() | ~F.col("year").between(2019, 2025)
               | ~F.col("country").isin("spain", "portugal"),
               "annee_ou_pays_invalide")
         .when(~F.coalesce(geo_ok, F.lit(False)), "coordonnees_hors_pays")
         .when(frp.isNotNull() & (F.isnan(frp) | (frp < 0)), "frp_invalide")
         .when(date_ok.isNull()
               | (F.col("year") != F.substring(F.col("acq_date").cast("string"), 1, 4).cast("int")),
               "date_invalide")
         .when(F.col("acq_time").isNotNull()
               & (heure.isNull() | ~heure.between(0, 2359) | ((heure % 100) >= 60)),
               "heure_invalide")
         .otherwise("autre"))

    rejets = rejets.withColumn("raison_rejet", raison).cache()
    n_rejets = rejets.count()
    n_doublons = n_raw - n_raw_ids

    print("Doublons exacts d'identifiant (non comptés comme rejets) :", n_doublons)
    print("Lignes rejetées (identifiants distincts)                 :", n_rejets)
    print("Contrôle : distincts - nettoyées - rejetées =", n_raw_ids - n_clean - n_rejets,
          "(0 si tout est expliqué)")
    resume_rejets = (rejets.groupBy("raison_rejet").count()
                     .withColumnRenamed("count", "nb_lignes")
                     .orderBy(F.desc("nb_lignes")))
    resume_rejets.show(truncate=False)

    # ========================================================
    # 3. MEME AGREGATION EN DATAFRAME ET EN SQL
    # ========================================================
    titre("3. DATAFRAME vs SQL : MEME RESULTAT ?")

    detections = clean.withColumn("acq_date", F.to_date("acq_date"))
    detections.createOrReplaceTempView("detections")   # vue : pas de copie des données

    stats_df = (detections.groupBy("country", "year", F.month("acq_date").alias("mois"))
                .agg(F.count("*").alias("nb_detections"),
                     F.round(F.avg("frp"), 2).alias("frp_moyenne"),
                     F.round(F.max("frp"), 2).alias("frp_max"),
                     F.sum(F.when(F.lower("confidence") == "h", 1).otherwise(0))
                      .alias("nb_haute_confiance")))

    requete = """
        SELECT country, year, month(acq_date) AS mois,
               COUNT(*) AS nb_detections,
               ROUND(AVG(frp), 2) AS frp_moyenne,
               ROUND(MAX(frp), 2) AS frp_max,
               SUM(CASE WHEN lower(confidence) = 'h' THEN 1 ELSE 0 END) AS nb_haute_confiance
        FROM detections
        GROUP BY country, year, month(acq_date)
    """
    stats_sql = spark.sql(requete)

    # exceptAll garde les doublons : les deux différences doivent être vides.
    d1 = stats_df.exceptAll(stats_sql).count()
    d2 = stats_sql.exceptAll(stats_df).count()
    print("Lignes DataFrame :", stats_df.count(), "| Lignes SQL :", stats_sql.count())
    print("Différences DataFrame - SQL :", d1, "| SQL - DataFrame :", d2)
    print("Résultats identiques :", d1 == 0 and d2 == 0)

    # ========================================================
    # 4. JOINTURE LEFT AVEC UNE TABLE DE REFERENCE
    # ========================================================
    titre("4. JOINTURE : MOIS -> SAISON")

    saisons = spark.createDataFrame(
        [(12, "hiver"), (1, "hiver"), (2, "hiver"),
         (3, "printemps"), (4, "printemps"), (5, "printemps"),
         (6, "ete"), (7, "ete"), (8, "ete"),
         (9, "automne"), (10, "automne"), (11, "automne")],
        "mois INT, saison STRING")

    # LEFT : on garde toutes les lignes de stats même si le mois n'avait pas de saison.
    stats = stats_df.join(saisons, "mois", "left")
    print("Lignes avant jointure :", stats_df.count(), "| après :", stats.count(),
          "(doit être égal : une saison par mois)")
    print("Lignes sans saison    :", stats.filter(F.col("saison").isNull()).count())
    stats = stats.select("country", "year", "mois", "saison", "nb_detections",
                         "frp_moyenne", "frp_max", "nb_haute_confiance")

    print("\nDétections par pays et par saison (toutes années) :")
    (stats.groupBy("country", "saison")
          .agg(F.sum("nb_detections").alias("nb_detections"))
          .orderBy("country", F.desc("nb_detections")).show())

    # ========================================================
    # 5. PLAN D'EXECUTION, CACHE ET DUREES
    # ========================================================
    titre("5. EXPLAIN, CACHE ET DUREES")

    print("--- Plan de la requête SQL ---")
    stats_sql.explain("formatted")

    def duree(df):
        t0 = time.time()
        df.groupBy("country").count().collect()
        return time.time() - t0

    sans_cache = duree(detections)
    detections.cache()
    detections.count()                      # première action : remplit le cache
    avec_cache = duree(detections)
    print("Durée sans cache : %.2f s | avec cache : %.2f s" % (sans_cache, avec_cache))
    print("Niveau de stockage :", detections.storageLevel)
    print("Remarque : une seule mesure ne prouve rien (démarrage JVM, caches système).")
    detections.unpersist()

    # ========================================================
    # 6. ERREUR D'ANALYSE VOLONTAIRE
    # ========================================================
    titre("6. ERREUR VOLONTAIRE : COLONNE INEXISTANTE")
    try:
        detections.select("country", "frpp").show(3)
    except AnalysisException as e:
        print("AnalysisException attendue :", str(e).split("\n")[0][:160])
        print("Le nom 'frpp' est une simple chaîne pour Python : c'est Spark qui")
        print("vérifie le schéma. La colonne s'appelle 'frp'.")

    # ========================================================
    # 7. ECRITURE : HDFS (Parquet) ET POSTGRESQL
    # ========================================================
    titre("7. ECRITURE")

    qualite = spark.createDataFrame(
        [("lignes_brutes", n_raw), ("identifiants_distincts", n_raw_ids),
         ("doublons_identifiant", n_doublons), ("lignes_nettoyees", n_clean),
         ("lignes_rejetees", n_rejets)],
        "indicateur STRING, valeur LONG")

    rejets.write.mode("overwrite").parquet(OUT_BASE + "/rejets")
    stats.write.mode("overwrite").parquet(OUT_BASE + "/stats_mensuelles")
    resume_rejets.write.mode("overwrite").parquet(OUT_BASE + "/resume_rejets")
    qualite.write.mode("overwrite").parquet(OUT_BASE + "/qualite")
    print("Parquet écrit dans :", OUT_BASE)

    if WRITE_PG:
        # overwrite : la table est recréée à chaque exécution du batch.
        stats.write.jdbc(JDBC_URL, "batch_stats_mensuelles", mode="overwrite",
                         properties=JDBC_PROPS)
        resume_rejets.write.jdbc(JDBC_URL, "batch_rejets_resume", mode="overwrite",
                                 properties=JDBC_PROPS)
        qualite.write.jdbc(JDBC_URL, "batch_qualite", mode="overwrite",
                           properties=JDBC_PROPS)
        print("PostgreSQL : batch_stats_mensuelles, batch_rejets_resume, batch_qualite")
    else:
        print("WRITE_PG=0 : écriture PostgreSQL ignorée.")

    rejets.unpersist()
    titre("TERMINE")

finally:
    spark.stop()