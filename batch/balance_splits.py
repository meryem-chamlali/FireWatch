# -*- coding: utf-8 -*-
"""
FireWatch - equilibrage des jeux d'entrainement/validation/test a ~45 % de positifs.

POURQUOI ICI ET PAS DANS prepare_ml_data.py :
  feature_engineering.py calcule des lags et des fenetres glissantes semaine apres semaine.
  Si on supprimait des lignes avant, les semaines manquantes fausseraient ces variables.
  L'equilibrage se fait donc APRES le feature engineering, sur les jeux deja decoupes.

Methode : on garde TOUS les positifs et un echantillon deterministe (hash de cell_id + week_start)
des negatifs, pour que positifs / total = TARGET_RATE (0,45 par defaut), dans chaque jeu.

Entree  : /processed/ml/splits/{train,validation,test}
Sortie  : /processed/ml/splits_balanced/{train,validation,test}
"""
from __future__ import print_function

import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE = os.getenv("FIREWATCH_BASE", "hdfs://namenode:9000")
IN_DIR = os.getenv("IN_DIR", BASE + "/processed/ml/splits")
OUT_DIR = os.getenv("OUT_DIR", BASE + "/processed/ml/splits_balanced")
TARGET_RATE = float(os.getenv("TARGET_RATE", "0.45"))
LABEL = "cible"

spark = SparkSession.builder.appName("FireWatch-Balance-Splits").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print("\n" + "=" * 60)
print(" EQUILIBRAGE A {:.0f} % DE POSITIFS".format(100 * TARGET_RATE))
print("=" * 60)

for name in ("train", "validation", "test"):
    df = spark.read.parquet("%s/%s" % (IN_DIR, name))
    pos = df.filter(F.col(LABEL) == 1).count()
    neg = df.filter(F.col(LABEL) == 0).count()
    if pos == 0:
        raise ValueError("%s : aucun positif" % name)
    keep_neg = int(pos * (1.0 - TARGET_RATE) / TARGET_RATE)
    frac = min(1.0, keep_neg / float(neg))
    # tirage deterministe, reproductible : hash(cell_id, week_start) normalise dans [0, 1)
    u = (F.abs(F.hash("cell_id", "week_start")) % F.lit(1000000)) / F.lit(1000000.0)
    out = df.filter((F.col(LABEL) == 1) | (u < F.lit(frac)))
    out.write.mode("overwrite").parquet("%s/%s" % (OUT_DIR, name))
    n_pos = out.filter(F.col(LABEL) == 1).count()
    n_tot = out.count()
    print("{:<11} avant : {:>8,} lignes ({:.2f} % pos) | apres : {:>7,} lignes ({:.2f} % pos)".format(
        name, pos + neg, 100.0 * pos / (pos + neg), n_tot, 100.0 * n_pos / n_tot))

print("\nSortie : %s" % OUT_DIR)
spark.stop()