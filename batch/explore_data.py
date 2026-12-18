import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # génération d'images sans écran
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col, sum as spark_sum, when


# ==========================================================
# 1. INITIALISATION DE SPARK
# ==========================================================

spark = (
    SparkSession.builder
    .appName("FireWatch-Batch-Exploration")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

input_path = os.environ.get("INPUT_PATH", "hdfs://namenode:9000/raw/detections")

# Dossier de sauvegarde des graphiques
output_dir = Path(os.environ.get("OUTPUT_DIR", "docs/analyse_descriptive"))
output_dir.mkdir(parents=True, exist_ok=True)

# Style commun à tous les graphiques : sobre, une couleur principale
NAVY, GREY, RED = "#1F4E79", "#9CA3AF", "#B03A2E"
plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": plt.cycler(color=[NAVY, GREY, "#5B8DB8", "#D1D5DB"]),
    "font.size": 11,
})

MOIS = ["Janv.", "Févr.", "Mars", "Avr.", "Mai", "Juin",
        "Juil.", "Août", "Sept.", "Oct.", "Nov.", "Déc."]
TYPES = {
    0: "Feu de végétation (0)",
    1: "Volcan actif (1)",
    2: "Source terrestre statique (2)",
    3: "Source en mer (3)",
}

df = None

try:

    # ======================================================
    # 2. LECTURE DES DONNEES DEPUIS HDFS
    # ======================================================

    df = spark.read.parquet(input_path).cache()

    print("\n========== EXPLORATION FIREWATCH ==========")

    # ======================================================
    # 3. NOMBRE TOTAL D'EVENEMENTS
    # ======================================================

    total = df.count()

    print(f"\nNombre total d'evenements : {total}")

    # ======================================================
    # 4. AFFICHAGE DES EXEMPLES
    # ======================================================

    print("\nExemples de donnees :")
    df.show(10, truncate=False)

    # ======================================================
    # 5. STRUCTURE DES DONNEES
    # ======================================================

    print("\nStructure des donnees :")
    df.printSchema()

    # ======================================================
    # 6. STATISTIQUES DESCRIPTIVES
    # ======================================================

    print("\nStatistiques descriptives :")

    df.select(
        "latitude",
        "longitude",
        "bright_ti4",
        "bright_ti5",
        "frp"
    ).describe().show()

    # ======================================================
    # 7. VERIFICATION DES VALEURS MANQUANTES
    # ======================================================

    print("\nValeurs manquantes :")

    missing = df.select([
        spark_sum(
            when(col(c).isNull(), 1).otherwise(0)
        ).alias(c)
        for c in df.columns
    ])

    missing.show(truncate=False)

    missing_pd = missing.toPandas().iloc[0]
    missing_pd = missing_pd[missing_pd > 0].sort_values(
        ascending=False
    )

    # ======================================================
    # 8. EVENEMENTS PAR PAYS
    # ======================================================

    print("\nEvenements par pays :")

    country_counts = (
        df.groupBy("country")
        .count()
        .orderBy("country")
    )

    country_counts.show()

    country_pd = country_counts.toPandas()

    # ======================================================
    # 9. EVENEMENTS PAR ANNEE ET PAR PAYS
    # ======================================================

    print("\nEvenements par annee et pays :")

    yearly_counts = (
        df.groupBy("year", "country")
        .count()
        .orderBy("year", "country")
    )

    yearly_counts.show(30, truncate=False)

    yearly_pd = yearly_counts.toPandas()

    yearly_pivot = yearly_pd.pivot_table(
        index="year",
        columns="country",
        values="count",
        aggfunc="sum",
        fill_value=0
    ).sort_index()

    # ======================================================
    # 10. VERIFICATION DES IDENTIFIANTS ET DES DOUBLONS
    # ======================================================

    print("\nVerification des identifiants nuls :")

    null_ids = df.filter(
        col("event_id").isNull()
    ).count()

    print(f"Nombre d'identifiants nuls : {null_ids}")

    print("\nVerification des doublons par event_id :")

    duplicates = (
        df.filter(col("event_id").isNotNull())
        .groupBy("event_id")
        .count()
        .filter(col("count") > 1)
    )

    duplicate_ids = duplicates.count()

    print(
        f"Nombre d'identifiants dupliques : {duplicate_ids}"
    )

    if duplicate_ids > 0:

        print("\nExemples de doublons :")
        duplicates.show(10, truncate=False)

        duplicate_rows = (
            duplicates
            .agg(
                spark_sum(col("count") - 1)
                .alias("duplicate_rows")
            )
            .first()["duplicate_rows"]
        )

        print(
            "Nombre total de lignes dupliquees en surplus :",
            duplicate_rows
        )

    else:
        print("Aucun doublon detecte.")

    print("\nFrequence des doublons :")

    duplicates.groupBy("count") \
        .count() \
        .orderBy("count") \
        .show()

    # ======================================================
    # 11. VERIFICATION DES COORDONNEES ET DU FRP
    # ======================================================

    print("\nVerification des donnees invalides :")

    invalid = df.filter(
        col("latitude").isNull() |
        col("longitude").isNull() |
        col("frp").isNull() |
        (col("latitude") < -90) |
        (col("latitude") > 90) |
        (col("longitude") < -180) |
        (col("longitude") > 180) |
        (col("frp") < 0)
    )

    invalid_count = invalid.count()

    print(
        "Nombre de lignes avec des coordonnees "
        "ou valeurs FRP invalides :",
        invalid_count
    )

    if invalid_count > 0:
        print("\nExemples de donnees invalides :")
        invalid.show(10, truncate=False)

    # ======================================================
    # 12. VERIFICATION DES ANNEES ET DES PAYS
    # ======================================================

    print("\nVerification des annees et des pays :")

    unexpected = df.filter(
        (~col("year").between(2019, 2025)) |
        (~col("country").isin("spain", "portugal")) |
        col("year").isNull() |
        col("country").isNull()
    )

    unexpected_count = unexpected.count()

    print(
        "Nombre de lignes avec une annee "
        "ou un pays inattendu :",
        unexpected_count
    )

    if unexpected_count > 0:
        unexpected.show(10, truncate=False)

    # ======================================================
    # 13. PREPARATION DES DONNEES POUR LES GRAPHIQUES
    # ======================================================

    print("\nPreparation des visualisations...")

    frp_sample = (
        df.filter(
            col("frp").isNotNull() & (col("frp") >= 0)
        )
        .select("frp")
        .sample(False, 0.10, seed=42)
        .limit(20000)
        .toPandas()
    )

    if frp_sample.empty:
        frp_sample = (
            df.filter(
                col("frp").isNotNull() & (col("frp") >= 0)
            )
            .select("frp")
            .limit(20000)
            .toPandas()
        )

    # ------------------------------------------------------
    # 13b. DONNEES DES NOUVELLES VISUALISATIONS
    # ------------------------------------------------------

    dated = df.withColumn("acq_date", F.to_date("acq_date"))

    # Saisonnalité : détections par mois et par année
    monthly_pivot = (
        dated.groupBy("year", F.month("acq_date").alias("mois"))
        .count()
        .toPandas()
        .pivot_table(index="mois", columns="year", values="count",
                     aggfunc="sum", fill_value=0)
        .reindex(range(1, 13), fill_value=0)
    )

    # Évolution hebdomadaire
    weekly_pd = (
        dated.groupBy(F.date_trunc("week", "acq_date").alias("semaine"))
        .count()
        .orderBy("semaine")
        .toPandas()
    )

    # Niveau de confiance (l = faible, n = nominale, h = haute)
    confidence_pd = (
        df.withColumn("niveau", F.lower(F.trim(col("confidence"))))
        .groupBy("niveau").count().toPandas()
        .set_index("niveau")["count"]
        .reindex(["l", "n", "h"], fill_value=0)
    )

    # Type de source détectée
    type_pd = (
        df.groupBy("type").count().orderBy("type").toPandas()
    )

    # Carte de densité : échantillon de positions
    fraction = min(1.0, 60000.0 / max(total, 1))
    # Péninsule ibérique et Baléares (îles atlantiques exclues pour la lisibilité)
    map_sample = (
        df.select("longitude", "latitude")
        .dropna()
        .filter(col("longitude").between(-10, 5) & col("latitude").between(35.5, 44.5))
        .sample(False, fraction, seed=42)
        .limit(60000)
        .toPandas()
    )

    # FRP par pays
    frp_country = (
        df.filter(col("frp").isNotNull() & (col("frp") > 0))
        .select("country", "frp")
        .sample(False, min(1.0, 40000.0 / max(total, 1)), seed=42)
        .limit(40000)
        .toPandas()
    )

    # ======================================================
    # 14. FONCTION GRAPHIQUE : EVENEMENTS PAR PAYS
    # ======================================================

    def plot_country(ax):

        if not country_pd.empty:
            ax.bar(
                country_pd["country"].astype(str),
                country_pd["count"]
            )

            ax.set_title("Nombre de detections par pays")
            ax.set_xlabel("Pays")
            ax.set_ylabel("Nombre de detections")
            ax.grid(axis="y", alpha=0.3)

        else:
            ax.text(
                0.5, 0.5, "Aucune donnee disponible",
                ha="center", va="center"
            )

    # ======================================================
    # 15. FONCTION GRAPHIQUE : EVOLUTION ANNUELLE
    # ======================================================

    def plot_yearly(ax):

        if not yearly_pivot.empty:
            yearly_pivot.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title("Evolution annuelle des detections")
            ax.set_xlabel("Annee")
            ax.set_ylabel("Nombre de detections")
            ax.tick_params(axis="x", rotation=45)
            ax.legend(title="Pays")
            ax.grid(axis="y", alpha=0.3)

        else:
            ax.text(
                0.5, 0.5, "Aucune donnee disponible",
                ha="center", va="center"
            )

    # ======================================================
    # 16. FONCTION GRAPHIQUE : VALEURS MANQUANTES
    # ======================================================

    def plot_missing(ax):

        if not missing_pd.empty:
            missing_pd.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title("Valeurs manquantes par variable")
            ax.set_xlabel("Variables")
            ax.set_ylabel("Nombre de valeurs manquantes")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(axis="y", alpha=0.3)

        else:
            ax.text(
                0.5, 0.5,
                "Aucune valeur manquante detectee",
                ha="center", va="center"
            )

            ax.set_title("Valeurs manquantes")

    # ======================================================
    # 17. FONCTION GRAPHIQUE : DISTRIBUTION FRP
    # ======================================================

    def plot_frp(ax):

        if not frp_sample.empty:
            ax.hist(
                frp_sample["frp"],
                bins=40
            )

            ax.set_title("Distribution de la puissance radiative FRP")
            ax.set_xlabel("FRP (MW)")
            ax.set_ylabel("Frequence")
            ax.grid(axis="y", alpha=0.3)

        else:
            ax.text(
                0.5, 0.5, "Aucune donnee FRP disponible",
                ha="center", va="center"
            )

    # ======================================================
    # 17b. NOUVELLES FONCTIONS GRAPHIQUES
    # ======================================================

    def plot_monthly(ax):
        """Une courbe par année : les feux se concentrent en été."""
        years = list(monthly_pivot.columns)
        colors = plt.cm.Blues(np.linspace(0.35, 1.0, max(len(years), 1)))
        for color, year in zip(colors, years):
            ax.plot(range(1, 13), monthly_pivot[year].values,
                    marker="o", markersize=4, color=color, label=str(year))
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(MOIS, rotation=45)
        ax.set_title("Saisonnalité : détections par mois")
        ax.set_ylabel("Nombre de détections")
        ax.legend(title="Année", ncol=2, fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    def plot_weekly(ax):
        ax.plot(pd.to_datetime(weekly_pd["semaine"]), weekly_pd["count"],
                color=NAVY, linewidth=1.4)
        ax.set_title("Évolution hebdomadaire des détections (2019-2025)")
        ax.set_ylabel("Détections par semaine")
        ax.grid(axis="y", alpha=0.3)

    def plot_confidence(ax):
        labels = ["Faible (l)", "Nominale (n)", "Haute (h)"]
        values = confidence_pd.values
        bars = ax.bar(labels, values, color=[GREY, "#5B8DB8", NAVY])
        share = values / max(values.sum(), 1)
        for bar, s in zip(bars, share):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{s:.1%}", ha="center", va="bottom", fontsize=10)
        ax.set_title("Niveau de confiance des détections")
        ax.set_ylabel("Nombre de détections")
        ax.grid(axis="y", alpha=0.3)

    def plot_types(ax):
        labels = [TYPES.get(int(t), f"Type {t}") for t in type_pd["type"]]
        ax.barh(labels[::-1], type_pd["count"].values[::-1], color=NAVY)
        ax.set_title("Type de source détectée")
        ax.set_xlabel("Nombre de détections")
        ax.grid(axis="x", alpha=0.3)

    def plot_density(ax):
        if map_sample.empty:
            ax.text(0.5, 0.5, "Aucune donnée", ha="center", va="center")
            return
        hb = ax.hexbin(map_sample["longitude"], map_sample["latitude"],
                       gridsize=70, bins="log", mincnt=1, cmap="Reds")
        ax.figure.colorbar(hb, ax=ax, label="Détections (échelle logarithmique)")
        ax.set_aspect(1 / np.cos(np.deg2rad(map_sample["latitude"].mean())))
        ax.set_title("Où se concentrent les détections (péninsule ibérique et Baléares)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

    def plot_frp_country(ax):
        groups = [(p, g["frp"].values) for p, g in frp_country.groupby("country")]
        if not groups:
            ax.text(0.5, 0.5, "Aucune donnée", ha="center", va="center")
            return
        box = ax.boxplot([g for _, g in groups], showfliers=False, patch_artist=True)
        for patch in box["boxes"]:
            patch.set_facecolor("#C7D6E6")
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([p.capitalize() for p, _ in groups])
        ax.set_yscale("log")
        ax.set_title("Puissance des feux (FRP) selon le pays")
        ax.set_ylabel("FRP (MW, échelle logarithmique)")
        ax.grid(axis="y", alpha=0.3)

    # ======================================================
    # 18. SAUVEGARDE DES GRAPHIQUES INDIVIDUELS
    # ======================================================

    print("\nGeneration des graphiques...")

    charts = [
        (
            "01_detections_par_pays.png",
            plot_country,
            (8, 5)
        ),
        (
            "02_evolution_annuelle.png",
            plot_yearly,
            (9, 5)
        ),
        (
            "03_valeurs_manquantes.png",
            plot_missing,
            (9, 5)
        ),
        (
            "04_distribution_frp.png",
            plot_frp,
            (8, 5)
        ),
        ("05_saisonnalite_mensuelle.png", plot_monthly, (10, 5)),
        ("06_evolution_hebdomadaire.png", plot_weekly, (11, 4.5)),
        ("07_niveau_de_confiance.png", plot_confidence, (8, 5)),
        ("08_type_de_source.png", plot_types, (9, 4.5)),
        ("09_carte_de_densite.png", plot_density, (9, 7)),
        ("10_frp_par_pays.png", plot_frp_country, (7, 5)),
    ]

    for filename, plot_function, size in charts:

        fig, ax = plt.subplots(figsize=size)

        plot_function(ax)

        fig.tight_layout()

        fig.savefig(
            output_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Image generee : {filename}")

    # ======================================================
    # 19. IMAGES GLOBALES DE SYNTHESE
    # ======================================================

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    fig.suptitle(
        "FIREWATCH - ANALYSE DESCRIPTIVE DES DETECTIONS",
        fontsize=17,
        fontweight="bold"
    )

    plot_country(axes[0, 0])
    plot_yearly(axes[0, 1])
    plot_missing(axes[1, 0])
    plot_frp(axes[1, 1])

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    summary_path = (
        output_dir / "synthese_analyse_descriptive.png"
    )

    fig.savefig(
        summary_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Deuxième synthèse : saisonnalité, confiance, types, FRP
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("FIREWATCH - SAISONNALITE ET QUALITE DES DETECTIONS",
                 fontsize=17, fontweight="bold")
    plot_monthly(axes[0, 0])
    plot_confidence(axes[0, 1])
    plot_types(axes[1, 0])
    plot_frp_country(axes[1, 1])
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_dir / "synthese_saisonnalite_qualite.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ======================================================
    # 20. RESULTATS FINAUX
    # ======================================================

    print("\n========== RESULTATS DES VISUALISATIONS ==========")

    print(f"\nDossier de sortie : {output_dir.resolve()}")

    for image_path in sorted(output_dir.glob("*.png")):
        print(f"- {image_path.name}")

    print("\nImage globale de synthese :")
    print(summary_path.resolve())

    print("\n==========================================")
    print("Exploration des donnees terminee !")
    print("Aucune donnee n'a ete supprimee de HDFS Raw.")

finally:

    # ======================================================
    # 21. LIBERATION DES RESSOURCES
    # ======================================================

    if df is not None:
        df.unpersist()

    spark.stop()
