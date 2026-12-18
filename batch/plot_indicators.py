import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from pyspark.sql import SparkSession


INDICATORS = os.environ.get("INDICATORS_PATH", "hdfs://namenode:9000/processed/indicators")
output_dir = Path(os.environ.get("OUTPUT_DIR", "docs/Indicateurs"))
output_dir.mkdir(parents=True, exist_ok=True)

NAVY, GREY, BLUE, RED = "#1F4E79", "#9CA3AF", "#5B8DB8", "#B03A2E"
COUNTRY_COLORS = {"spain": NAVY, "portugal": GREY}
COUNTRY_NAMES = {"spain": "Espagne", "portugal": "Portugal"}
SEASONS = {"Winter": "Hiver", "Spring": "Printemps", "Summer": "Été", "Autumn": "Automne"}
MOIS = ["Janv.", "Févr.", "Mars", "Avr.", "Mai", "Juin",
        "Juil.", "Août", "Sept.", "Oct.", "Nov.", "Déc."]

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": plt.cycler(color=[NAVY, GREY, BLUE]),
    "font.size": 11,
})

spark = SparkSession.builder.appName("FireWatch-Indicators-Plots").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


def load(name):
    """Lit un indicateur et le renvoie en pandas (None s'il est absent)."""
    try:
        df = spark.read.parquet(f"{INDICATORS}/{name}").toPandas()
    except Exception as error:
        print(f"  ! Indicateur '{name}' introuvable : {str(error).splitlines()[0][:80]}")
        return None
    if "country" in df.columns:
        df["country"] = df["country"].astype(str).str.lower()
    return df


def countries(df):
    return sorted(df["country"].unique())


def name_of(c):
    return COUNTRY_NAMES.get(c, c.capitalize())



def chart_country_year(ax):
    df = load("country_year")
    p = df.pivot_table(index="year", columns="country", values="total_detections", aggfunc="sum")
    colors = [COUNTRY_COLORS.get(c, NAVY) for c in p.columns]
    p = p.rename(columns=name_of)
    p.plot(kind="bar", ax=ax, color=colors)
    ax.set_title("Détections par année et par pays")
    ax.set_xlabel("Année")
    ax.set_ylabel("Nombre de détections")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="")
    ax.grid(axis="y", alpha=0.3)


def chart_calendar(ax):
    df = load("monthly")
    p = (df.groupby(["year", "month"])["total_detections"].sum()
           .unstack("month").reindex(columns=range(1, 13), fill_value=0).sort_index())
    im = ax.imshow(p.values, cmap="Reds", aspect="auto")
    ax.set_xticks(range(12))
    ax.set_xticklabels(MOIS, rotation=45)
    ax.set_yticks(range(len(p.index)))
    ax.set_yticklabels(p.index.astype(int))
    top = p.values.max()
    for i in range(p.shape[0]):
        for j in range(12):
            v = p.values[i, j]
            ax.text(j, i, f"{int(v):,}".replace(",", " "), ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 * top else "#1F2933")
    ax.figure.colorbar(im, ax=ax, label="Détections")
    ax.set_title("Calendrier des détections (année × mois)")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def chart_season(ax):
    df = load("seasonal")
    order = ["Winter", "Spring", "Summer", "Autumn"]
    p = (df.pivot_table(index="season", columns="country", values="total_detections", aggfunc="sum")
           .reindex(order))
    p.index = [SEASONS[s] for s in p.index]
    colors = [COUNTRY_COLORS.get(c, NAVY) for c in p.columns]
    p = p.rename(columns=name_of)
    p.plot(kind="bar", stacked=True, ax=ax, color=colors)
    ax.set_title("Détections par saison")
    ax.set_xlabel("")
    ax.set_ylabel("Nombre de détections")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="")
    ax.grid(axis="y", alpha=0.3)


def chart_weekly(ax):
    df = load("weekly")
    df["week_start"] = pd.to_datetime(df["week_start"])
    total = df.groupby("week_start")["total_detections"].sum().sort_index()
    ax.plot(total.index, total.values, color=GREY, linewidth=0.9, label="Par semaine")
    ax.plot(total.index, total.rolling(4, min_periods=1).mean().values, color=NAVY,
            linewidth=2, label="Moyenne sur 4 semaines")
    ax.set_title("Évolution hebdomadaire des détections")
    ax.set_ylabel("Détections")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)


def chart_confidence(ax):
    df = load("confidence")
    df["confidence"] = df["confidence"].astype(str).str.lower()
    p = df.pivot_table(index="country", columns="confidence", values="total_detections", aggfunc="sum",
                       fill_value=0)
    p = p.reindex(columns=[c for c in ["l", "n", "h"] if c in p.columns])
    share = p.div(p.sum(axis=1), axis=0) * 100
    labels = {"l": "Faible", "n": "Nominale", "h": "Haute"}
    colors = {"l": GREY, "n": BLUE, "h": NAVY}
    left = np.zeros(len(share))
    names = [name_of(c) for c in share.index]
    for col in share.columns:
        ax.barh(names, share[col].values, left=left, color=colors[col], label=labels[col])
        for i, v in enumerate(share[col].values):
            if v > 4:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=10)
        left += share[col].values
    ax.set_title("Niveau de confiance des détections")
    ax.set_xlabel("Part des détections (%)")
    ax.set_xlim(0, 100)
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.45))


def chart_confidence_year(ax):
    df = load("high_confidence_year")
    for c in countries(df):
        d = df[df["country"] == c].sort_values("year")
        ax.plot(d["year"], d["high_confidence_percentage"], marker="o", color=COUNTRY_COLORS.get(c, NAVY),
                label=name_of(c))
    ax.set_title("Part des détections à confiance élevée, par année")
    ax.set_ylabel("Part (%)")
    ax.set_xlabel("Année")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)


def chart_daynight(ax):
    df = load("daynight")
    df["daynight"] = df["daynight"].astype(str).str.upper()      # d/n ou D/N
    p = df.pivot_table(index="country", columns="daynight", values="total_detections", aggfunc="sum", fill_value=0)
    share = p.div(p.sum(axis=1), axis=0) * 100
    names = [name_of(c) for c in share.index]
    left = np.zeros(len(share))
    for col, label, color in [("D", "Jour", "#E5B567"), ("N", "Nuit", NAVY)]:
        if col in share.columns:
            ax.barh(names, share[col].values, left=left, color=color, label=label)
            for i, v in enumerate(share[col].values):
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center",
                        color="white" if col == "N" else "#1F2933")
            left += share[col].values
    ax.set_title("Détections de jour et de nuit")
    ax.set_xlabel("Part des détections (%)")
    ax.set_xlim(0, 100)
    ax.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.45))


def chart_frp_percentiles(ax):
    df = load("frp_distribution").set_index("country")
    cols = [("frp_median", "Médiane"), ("frp_p90", "90e centile"), ("frp_p99", "99e centile")]
    x = np.arange(len(cols))
    width = 0.8 / max(len(df), 1)
    for k, (c, row) in enumerate(df.iterrows()):
        ax.bar(x + k * width, [row[col] for col, _ in cols], width, color=COUNTRY_COLORS.get(c, NAVY),
               label=name_of(c))
    ax.set_xticks(x + width * (len(df) - 1) / 2)
    ax.set_xticklabels([lab for _, lab in cols])
    ax.set_yscale("log")
    ax.set_title("Puissance des feux (FRP) : valeurs typiques et extrêmes")
    ax.set_ylabel("FRP (MW, échelle logarithmique)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)


def chart_correlations(ax):
    df = load("correlations")
    row = df.iloc[0]
    items = [("corr_frp_bright_ti4", "FRP et température TI4"),
             ("corr_frp_bright_ti5", "FRP et température TI5"),
             ("corr_bright_ti4_bright_ti5", "Température TI4 et TI5")]
    items = [(c, l) for c, l in items if c in df.columns]
    values = [float(row[c]) for c, _ in items]
    ax.barh([l for _, l in items][::-1], values[::-1], color=NAVY)
    for i, v in enumerate(values[::-1]):
        ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:.2f}", va="center",
                ha="left" if v >= 0 else "right")
    ax.set_xlim(-1, 1)
    ax.axvline(0, color="#1F2933", linewidth=0.8)
    ax.set_title("Corrélations entre les mesures satellite")
    ax.set_xlabel("Coefficient de corrélation (de -1 à 1)")
    ax.grid(axis="x", alpha=0.3)


def chart_geographic(ax):
    df = load("geographic")
    df = df[df["longitude_zone"].between(-10, 5) & df["latitude_zone"].between(35, 44)]
    d = df.groupby(["latitude_zone", "longitude_zone"], as_index=False)["total_detections"].sum()
    sc = ax.scatter(d["longitude_zone"] + 0.5, d["latitude_zone"] + 0.5, c=d["total_detections"],
                    s=320, marker="s", cmap="Reds", norm=LogNorm(vmin=max(d["total_detections"].min(), 1)))
    ax.figure.colorbar(sc, ax=ax, label="Détections (échelle logarithmique)")
    ax.set_aspect(1 / np.cos(np.deg2rad(40)))
    ax.set_title("Détections par carré de 1° (péninsule ibérique et Baléares)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")


def chart_annual(ax):
    df = load("annual_global").sort_values("year")
    ax.bar(df["year"].astype(str), df["total_detections"], color=NAVY)
    ax.set_ylabel("Nombre de détections")
    ax.set_title("Détections et puissance moyenne des feux par année")
    ax.grid(axis="y", alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(df["year"].astype(str), df["average_frp"], color=RED, marker="o", label="FRP moyenne")
    ax2.set_ylabel("FRP moyenne (MW)", color=RED)
    ax2.spines["right"].set_visible(True)
    ax2.set_ylim(0, df["average_frp"].max() * 1.3)


CHARTS = [
    ("01_detections_par_annee_et_pays.png", chart_country_year, (9, 5)),
    ("02_calendrier_des_detections.png", chart_calendar, (11, 5.5)),
    ("03_detections_par_saison.png", chart_season, (8, 5)),
    ("04_evolution_hebdomadaire.png", chart_weekly, (11, 4.5)),
    ("05_niveau_de_confiance.png", chart_confidence, (9, 4)),
    ("06_confiance_elevee_par_annee.png", chart_confidence_year, (9, 5)),
    ("07_jour_et_nuit.png", chart_daynight, (9, 3.8)),
    ("08_distribution_frp.png", chart_frp_percentiles, (8, 5)),
    ("09_correlations.png", chart_correlations, (9, 4)),
    ("10_carte_des_detections.png", chart_geographic, (9, 7)),
    ("11_evolution_annuelle.png", chart_annual, (9, 5)),
]




print("\n========== FIREWATCH : VISUALISATION DES INDICATEURS ==========")
print(f"Lecture : {INDICATORS}")

done = []
for filename, function, size in CHARTS:
    fig, ax = plt.subplots(figsize=size)
    try:
        function(ax)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
        done.append(filename)
        print(f"Image générée : {filename}")
    except Exception as error:                      # un indicateur manquant n'arrête pas le reste
        print(f"Image ignorée : {filename} ({type(error).__name__}: {str(error)[:80]})")
    finally:
        plt.close(fig)

print(f"\nDossier de sortie : {output_dir.resolve()}")
print(f"{len(done)} images sur {len(CHARTS)}")
spark.stop()
