import io
import re
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from database import query

# CONFIGURATION


st.set_page_config(page_title="FireWatch", layout="wide")

st.markdown("""
<style>
    .block-container { padding-top: 2.2rem; max-width: 1200px; }
    h1 { font-size: 1.7rem; font-weight: 600; }
    h2, h3 { font-weight: 600; }
    [data-testid="stSidebar"] .stCaption { color: #6b7280; }
</style>
""", unsafe_allow_html=True)

NAVY, GREY = "#1F4E79", "#9CA3AF"
REFRESH = "15s"          # actualisation automatique des pages de suivi
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
        "août", "septembre", "octobre", "novembre", "décembre"]
PAYS = {"SPAIN": "Espagne", "PORTUGAL": "Portugal"}

ERRORS = []


_GRILLES = {
    "ES": dict(lon0=-10.0, lat0=35.5, nx=150, ny=90,
        names=["Andalousie", "Aragon", "Asturies", "Baléares", "Cantabrie", "Castille-La Manche", "Castille-et-León", "Catalogne", "Communauté valencienne", "Estrémadure", "Galice", "La Rioja", "Madrid", "Murcie", "Navarre", "Pays basque"],
        rle=(
            "A96N20D34A96N20D34A95N20D35A95N20D35A94N20D36A93N21D36A93N20D37A92N21D37A91N21D38A91N21D"
            "38A90N21D39A89N22D39A88N22D40A87N23D40A86N23D41A86N23D41A85N24D41A85N23D42A84N24D42A82N2"
            "4I1D43A81N23I3D43A80N21I6D43A80N19I8D43A80N12I15D43A78N13I16D43A34J1A1J5A35F1N13I18D42A2"
            "2J1A4J3A2J9A2J1A31F3N12I18D42A14J31A31F3N11I18D42A9J35A31F7N1F2N4I19D42A5J40A10F11A2F1A5"
            "F11N4I19D42J46A7F32N5I17D43J48A3F35N4I17D43J50F41I16D43J51F40I16D43J51F37I19D43J50F1J1F3"
            "5I20D43J52F36I18D44J53F35I18D44J53F33I22D42J50F35I25D40J49F36I26D39J48F38I26D38K1J47F39I"
            "26D37K3J44F41I26D36K4J42F16M1F25I3B1I23D35K6J40F18M2F20I3B4I23D34K8J38G5F11M7F17B8I20H2D"
            "34K9J23G1J11G2J1G5F1G1M3F3M9F15B12I11H10D33K11J20G4J4G17M12F15B14I10H12D31K13J16G8J1G19M"
            "11F15B14I9H16D28K15J13G29M10F16B14I7H20D26K18J8G32M8F19B11I7H23D24K20G39M7F19B13I1B3H26D"
            "22K21G39M5F19B19H29D18K22G39M5F18B19H32D15K23G40M3F16B20H36D12K24G40M1F10G4B1F1B22H37D10"
            "K26G40F7G5B26H38D8K27G51B26H40D6K29G51B24H42D4K31G49B24H44D2K31G50B22H47K31G51B22H46K30G"
            "52B24H44K30G49L2B2O3B20H44K30G41L1G1L2G4L2O6B20H43K30G39L14O3B21H43K32G37L12O5B21H43K33G"
            "36L11O7B21H42K32G37L8O10B20H43K29G40L4P3O12B20H42K30G41P3G1P2O13B17H43K31G39P1G3P3O14B15"
            "H44K31G28E3G7P9O14B13H45K31C5G22E2G10P8O16B10H46K30C6G1C2G1C5G8E2G1E6G7P11O15B9H46K30C1K"
            "1C17G3E11G2E1G2P13O14B9H46K29C24E13P16O14B7H47K29C26E13P15O13B7H47K29C26E13P15O13B7H47K3"
            "0C25E14P15O12B7H47K30C25E14P16O12B5H48K30C25E14P16O12B5H48K29C26E14P16O12B5H48K29C26E13P"
            "18O11B5H48K29C26E13P18O12B4H48K30C25E13P19O11B4H48K30C25E14P18O11B4H48K30C25E14P18O12B3H"
            "48K30C25E14P19O11B3H48")),
    "PT": dict(lon0=-10.0, lat0=36.5, nx=40, ny=60,
        names=["Aveiro", "Beja", "Braga", "Bragança", "Castelo Branco", "Coimbra", "Faro", "Guarda", "Leiria", "Lisboa", "Portalegre", "Porto", "Santarém", "Setúbal", "Viana do Castelo", "Vila Real", "Viseu", "Évora"],
        rle=(
            "G278B2G36B4G18B2G13B7G12B9G10B9G7B19G3B11N5B35N9B31N15B25N17B23J1N15B24J2N15B23J3N16B3R4"
            "B2R1B11J4N13R13B10J5N12R13B10J7N7R17B9J7N7R15K11J9N6R13K12J10M8R8K14J11M6R4K3R1K15J12M5K"
            "23I2J9M6K23I5J3I1J2M7K22I10M10K20I11M9K9E11I13M7K1M1K5E13I13M5E1M2E3K1E15I13M2I1M2E22I17"
            "E23I19E21I11F7I1F2E17H2I5F17E10H8I3F19H1E8H9I2F13A1F1Q2F3H3E2H13I1F12A4Q4F1H18F11A6Q6H17"
            "F8A9Q7H16F5A12Q7H14D2F2A15Q7H1Q1H10D4A19Q8H7D6L15A3Q9H3D10L21Q6D13L21P5D14O3L16C1P7D13O7"
            "L6C8P6D13O10C12P6D12O15C5P8D12O16C3P9D12O19P9D12O20P7D13O20P6D14O21P5D14O22P3D15O22P3D15"
            "O23P2D15")),
}


def _decoder(grille):
    cases = []
    for lettre, nombre in re.findall(r"([A-Z])(\d+)", grille["rle"]):
        cases += [ord(lettre) - 65] * int(nombre)
    return cases


_CASES = {pays: _decoder(g) for pays, g in _GRILLES.items()}


@lru_cache(maxsize=None)
def region_of(country, latitude, longitude):
    """Région (Espagne) ou district (Portugal) d'une zone, d'après ses coordonnées."""
    cle = "PT" if str(country).upper().startswith("PORT") else "ES"
    g = _GRILLES[cle]
    i = int((longitude - g["lon0"]) // 0.1)
    j = int((latitude - g["lat0"]) // 0.1)
    if 0 <= i < g["nx"] and 0 <= j < g["ny"]:
        return g["names"][_CASES[cle][j * g["nx"] + i]]
    return "Autre"



# DONNEES


@st.cache_data(ttl=10, show_spinner=False)
def _run(sql, params_items):
    return query(sql, dict(params_items))


def data(sql, optional=False, **params):
    try:
        return _run(sql, tuple(sorted(params.items())))
    except Exception as error:
        if not optional:
            ERRORS.append(str(error).splitlines()[0][:200])
        return pd.DataFrame()


COLS = ("cell_id, country, latitude, longitude, week_start, target_week_start, "
        "detections_count, score, prediction, threshold, model_version, created_at")


def decorate(df):
    """Ajoute les colonnes lisibles : pays, région, zone, indice de risque."""
    df["Pays"] = df["country"].map(PAYS).fillna(df["country"])
    df["Région"] = [region_of(c, round(la, 3), round(lo, 3))
                    for c, la, lo in zip(df["country"], df["latitude"], df["longitude"])]
    df["Zone"] = [f"{abs(la):.1f}° {'N' if la >= 0 else 'S'}, {abs(lo):.1f}° {'E' if lo >= 0 else 'O'}"
                  for la, lo in zip(df["latitude"], df["longitude"])]
    df["Indice de risque"] = (df["score"] * 100).round(0)
    return df


def get_weeks():
    df = data("SELECT DISTINCT target_week_start AS w FROM latest_predictions ORDER BY w DESC")
    return df["w"].tolist() if not df.empty else []


def get_week(week):
    df = data(f"SELECT {COLS} FROM latest_predictions WHERE target_week_start = :w", w=week)
    return decorate(df) if not df.empty else df


def get_trend():
    return data("""SELECT target_week_start AS semaine, country, COUNT(*) AS zones,
                          SUM(prediction) AS alertes
                   FROM latest_predictions GROUP BY target_week_start, country
                   ORDER BY target_week_start""")


def get_observed():
    """Chaque prévision rapprochée de ce qui s'est passé la semaine prévue."""
    return data("""SELECT p.cell_id, p.country, p.latitude, p.longitude, p.week_start,
                          p.detections_count AS avant, p.score, p.prediction,
                          o.detections_count AS apres
                   FROM latest_predictions p
                   JOIN latest_predictions o ON o.cell_id = p.cell_id
                                            AND o.week_start = p.target_week_start""")


def get_last_update():
    df = data("SELECT MAX(created_at) AS last_at FROM predictions")
    return df["last_at"].iloc[0] if not df.empty else None


def week_label(w):
    d = pd.to_datetime(str(w)[:10])
    return f"Semaine du {d.day} {MOIS[d.month - 1]} {d.year}"


def month_label(ym):
    return f"{MOIS[int(ym[5:7]) - 1].capitalize()} {ym[:4]}"


def age_text(ts):
    if ts is None or pd.isna(ts):
        return "inconnue"
    s = int((pd.Timestamp.now(tz="UTC") - pd.to_datetime(ts, utc=True)).total_seconds())
    if s < 90:
        return f"il y a {max(s, 0)} s"
    if s < 5400:
        return f"il y a {s // 60} min"
    return f"il y a {s // 3600} h"


def clean(fig, height=340):
    fig.update_layout(template="simple_white", height=height, font=dict(size=13),
                      margin=dict(l=10, r=10, t=20, b=10), legend_title_text="")
    return fig


def risk_map(df, height=560):
    d = df.dropna(subset=["latitude", "longitude"]).copy()
    d["Statut"] = np.where(d["prediction"] == 1, "Alerte", "Pas d'alerte")
    d["taille"] = np.where(d["prediction"] == 1, 13, 6)
    fig = px.scatter_map(
        d, lat="latitude", lon="longitude", color="Indice de risque", size="taille",
        size_max=13, color_continuous_scale="Reds", range_color=(0, 100),
        hover_name="Zone",
        hover_data={"Région": True, "Pays": True, "Indice de risque": True, "Statut": True,
                    "latitude": False, "longitude": False, "taille": False},
        zoom=4.6, center=dict(lat=39.8, lon=-3.5), height=height)
    fig.update_layout(map_style="carto-positron", margin=dict(l=0, r=0, t=0, b=0))
    return fig


def region_table(df):
    """Une ligne par région : zones suivies, alertes, part en alerte, indice moyen."""
    t = (df.groupby(["Région", "Pays"], as_index=False)
           .agg(zones=("cell_id", "count"), alertes=("prediction", "sum"),
                indice=("Indice de risque", "mean")))
    t["part"] = t["alertes"] / t["zones"]
    return t


def live(fn):
    """Recharge automatiquement le contenu de la page."""
    return st.fragment(run_every=REFRESH)(fn)


# ==========================================
# FILTRES (menu de gauche, sous la navigation)


weeks = get_weeks()
with st.sidebar:
    st.markdown("**FireWatch**")
    st.caption("Prévision hebdomadaire des départs de feu en Espagne et au Portugal")
    st.divider()
    st.markdown("**Filtres**")
    week = (st.selectbox("Semaine prévue", weeks, format_func=week_label)
            if weeks else None)
    country = st.selectbox("Pays", ["Tous les pays", "Espagne", "Portugal"])
    st.divider()
    st.caption(f"Dernière prédiction : {age_text(get_last_update())}")


def current():
    if week is None:
        return pd.DataFrame()
    df = get_week(week)
    if country != "Tous les pays" and not df.empty:
        df = df[df["Pays"] == country]
    return df


def footer():
    if ERRORS:
        st.error("Impossible de lire la base de données : " + ERRORS[0])
    ERRORS.clear()


def no_data():
    st.info("Aucune prévision disponible pour le moment.")
    footer()


PROGRESS = st.column_config.ProgressColumn("Indice de risque", min_value=0, max_value=100, format="%d")



# PAGES DE SUIVI


def _synthese():
    st.title("Synthèse de la semaine")
    df = current()
    if df.empty:
        return no_data()
    st.caption(f"{week_label(week)} · {country}")

    prev = [w for w in weeks if str(w) < str(week)]
    alertes = int(df["prediction"].sum())
    delta = None
    if prev:
        before = get_week(prev[0])
        if country != "Tous les pays" and not before.empty:
            before = before[before["Pays"] == country]
        if not before.empty:
            delta = alertes - int(before["prediction"].sum())

    a, b, c = st.columns(3)
    a.metric("Zones suivies", f"{len(df):,}".replace(",", " "), help="Carrés de 25 km de côté")
    b.metric("Zones en alerte", alertes, delta=delta, delta_color="off",
             help="Variation par rapport à la semaine précédente")
    c.metric("Part des zones en alerte", f"{alertes / len(df):.0%}")

    st.subheader("Zones les plus exposées")
    st.caption("Classées par indice de risque (0 = très faible, 100 = très élevé).")
    top = df.sort_values("score", ascending=False).head(10).rename(
        columns={"detections_count": "Détections la semaine précédente"})
    st.dataframe(top[["Zone", "Région", "Indice de risque", "Détections la semaine précédente"]],
                 hide_index=True, width="stretch", column_config={"Indice de risque": PROGRESS})

    st.subheader("Évolution du nombre de zones en alerte")
    trend = get_trend()
    if not trend.empty:
        trend["Pays"] = trend["country"].map(PAYS)
        if country != "Tous les pays":
            trend = trend[trend["Pays"] == country]
        trend = trend.groupby("semaine", as_index=False)["alertes"].sum()
        trend["semaine"] = pd.to_datetime(trend["semaine"])
        fig = px.bar(trend, x="semaine", y="alertes", color_discrete_sequence=[NAVY],
                     labels={"semaine": "Semaine prévue", "alertes": "Zones en alerte"})
        st.plotly_chart(clean(fig, 300), width="stretch")
    footer()


def _carte():
    st.title("Carte des zones à risque")
    df = current()
    if df.empty:
        return no_data()
    st.caption(f"{week_label(week)} · {country}. Plus la couleur est foncée, plus le risque est élevé.")
    default = int(round(float(df["threshold"].iloc[0]) * 100))
    seuil = st.slider("Seuil d'alerte (indice de risque)", 5, 95, default,
                      help="Une zone est en alerte si son indice atteint ce seuil. "
                           "Un seuil bas détecte plus de feux mais déclenche plus de fausses alertes.")
    df = df.assign(prediction=(df["Indice de risque"] >= seuil).astype(int))
    st.write(f"**{int(df['prediction'].sum())} zones en alerte** sur {len(df)} au seuil de {seuil}.")
    st.plotly_chart(risk_map(df, 620), width="stretch")
    footer()


def _regions():
    st.title("Classement des régions les plus exposées")
    df = current()
    if df.empty:
        return no_data()
    st.caption(f"{week_label(week)} · {country}. Régions d'Espagne et districts du Portugal.")
    critere = st.selectbox("Classer par", ["Part des zones en alerte", "Nombre de zones en alerte",
                                           "Indice de risque moyen"])
    colonne = {"Part des zones en alerte": "part", "Nombre de zones en alerte": "alertes",
               "Indice de risque moyen": "indice"}[critere]
    t = region_table(df).sort_values(colonne, ascending=False).reset_index(drop=True)
    t.insert(0, "Rang", t.index + 1)

    top = t.head(10).iloc[::-1]
    fig = px.bar(top, x=colonne, y="Région", orientation="h", color_discrete_sequence=[NAVY],
                 labels={"part": "Part des zones en alerte", "alertes": "Zones en alerte",
                         "indice": "Indice de risque moyen", "Région": ""})
    if colonne == "part":
        fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(clean(fig, 380), width="stretch")
    st.caption("Les 10 premières régions. La part d'alerte permet de comparer des régions de tailles différentes.")

    st.dataframe(
        t.rename(columns={"zones": "Zones suivies", "alertes": "Zones en alerte",
                          "part": "Part en alerte", "indice": "Indice moyen"}),
        hide_index=True, width="stretch",
        column_config={"Part en alerte": st.column_config.ProgressColumn(
                           "Part en alerte", min_value=0, max_value=1, format="percent"),
                       "Indice moyen": st.column_config.NumberColumn("Indice moyen", format="%.0f")})
    footer()


def _alertes():
    st.title("Liste des zones")
    df = current()
    if df.empty:
        return no_data()
    st.caption(f"{week_label(week)} · {country}")
    only = st.toggle("Afficher uniquement les zones en alerte", value=True)
    if only:
        df = df[df["prediction"] == 1]
    df = df.sort_values("score", ascending=False).rename(
        columns={"detections_count": "Détections la semaine précédente"})
    shown = df[["Zone", "Région", "Pays", "Indice de risque", "Détections la semaine précédente"]]
    st.write(f"**{len(shown)} zones**")
    st.dataframe(shown, hide_index=True, width="stretch", column_config={"Indice de risque": PROGRESS})
    st.download_button("Télécharger le tableau (CSV)", shown.to_csv(index=False).encode("utf-8"),
                       file_name="zones_a_risque.csv", mime="text/csv")
    footer()



# PAGES D'ANALYSE


def _historique():
    st.title("Historique des détections")
    st.caption("Détections satellite 2019–2025 : à quelle période et dans quelle zone les feux se produisent.")
    h = data("SELECT * FROM batch_stats_mensuelles", optional=True)
    if h.empty:
        st.info("Les statistiques historiques ne sont pas encore disponibles dans la base.")
        return footer()
    h["Pays"] = h["country"].map(PAYS).fillna(h["country"])
    if country != "Tous les pays":
        h = h[h["Pays"] == country]

    st.subheader("Détections par mois")
    m = h.groupby(["year", "mois"], as_index=False)["nb_detections"].sum()
    m["Année"] = m["year"].astype(str)
    fig = px.line(m, x="mois", y="nb_detections", color="Année",
                  color_discrete_sequence=px.colors.sequential.Blues[2:],
                  labels={"mois": "Mois", "nb_detections": "Détections"})
    fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)),
                     ticktext=[x[:3] + "." for x in MOIS])
    st.plotly_chart(clean(fig, 360), width="stretch")
    st.caption("Chaque courbe est une année ; les années récentes sont plus foncées.")

    left, right = st.columns(2)
    with left:
        st.subheader("Par saison")
        if "saison" in h.columns:
            s = h.groupby("saison", as_index=False)["nb_detections"].sum()
            s = s.sort_values("nb_detections", ascending=False)
            st.plotly_chart(clean(px.bar(s, x="saison", y="nb_detections", color_discrete_sequence=[NAVY],
                                         labels={"saison": "", "nb_detections": "Détections"}), 280),
                            width="stretch")
    with right:
        st.subheader("Par pays")
        p = h.groupby("Pays", as_index=False)["nb_detections"].sum()
        st.plotly_chart(clean(px.bar(p, x="Pays", y="nb_detections", color_discrete_sequence=[NAVY],
                                     labels={"Pays": "", "nb_detections": "Détections"}), 280),
                        width="stretch")
    footer()


def _facteurs():
    st.title("Facteurs associés au risque")
    st.caption("Ce qui distingue, dans les données observées, les zones où un feu a été détecté la semaine "
               "suivante. Ce sont des associations statistiques, pas des causes.")
    o = get_observed()
    if o.empty:
        st.info("Pas encore assez de semaines prévues puis observées pour cette analyse.")
        return footer()
    o["Pays"] = o["country"].map(PAYS).fillna(o["country"])
    if country != "Tous les pays":
        o = o[o["Pays"] == country]
    o = o.assign(feu=(o["apres"] > 0).astype(int),
                 mois=pd.to_datetime(o["week_start"].astype(str).str[:10]).dt.month)
    st.write(f"Analyse sur **{len(o):,}** observations (zone × semaine). "
             f"En moyenne, **{o['feu'].mean():.0%}** des zones ont un feu détecté la semaine suivante."
             .replace(",", " "))

    st.subheader("Activité de la semaine précédente")
    classes = [(-1, 0, "Aucune détection"), (0, 4, "1 à 4"), (4, 19, "5 à 19"), (19, 10**9, "20 et plus")]
    o["Activité"] = pd.cut(o["avant"], [c[0] for c in classes] + [classes[-1][1]],
                           labels=[c[2] for c in classes])
    act = o.groupby("Activité", observed=True, as_index=False).agg(
        part=("feu", "mean"), observations=("feu", "count"))
    fig = px.bar(act, x="Activité", y="part", color_discrete_sequence=[NAVY],
                 labels={"part": "Zones avec un feu la semaine suivante", "Activité": "Détections la semaine précédente"})
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(clean(fig, 320), width="stretch")
    if len(act) >= 2:
        bas, haut = act.iloc[0], act.iloc[-1]
        st.write(f"Une zone classée « {haut['Activité'].lower()} » a **{haut['part']:.0%}** de chances de voir "
                 f"un feu la semaine suivante, contre **{bas['part']:.0%}** pour « {bas['Activité'].lower()} ».")

    left, right = st.columns(2)
    with left:
        st.subheader("Selon le mois")
        mm = o.groupby("mois", as_index=False)["feu"].mean()
        mm["Mois"] = mm["mois"].map(lambda i: MOIS[i - 1][:4] + ".")
        fig = px.bar(mm, x="Mois", y="feu", color_discrete_sequence=[NAVY],
                     labels={"feu": "Zones avec un feu", "Mois": ""})
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(clean(fig, 300), width="stretch")
    with right:
        st.subheader("Selon la région")
        rr = o.assign(Région=[region_of(c, round(la, 3), round(lo, 3))
                              for c, la, lo in zip(o["country"], o["latitude"], o["longitude"])])
        rr = rr.groupby("Région", as_index=False).agg(part=("feu", "mean"), n=("feu", "count"))
        rr = rr[rr["n"] >= 30].sort_values("part", ascending=False).head(8).iloc[::-1]
        fig = px.bar(rr, x="part", y="Région", orientation="h", color_discrete_sequence=[NAVY],
                     labels={"part": "Zones avec un feu", "Région": ""})
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(clean(fig, 300), width="stretch")

    

    footer()


# RAPPORTS PERIODIQUES


def _latin(texte):
    return str(texte).replace("’", "'").encode("latin-1", "replace").decode("latin-1")


def build_report(kind, period):
    """Construit le rapport PDF et renvoie (contenu, nom de fichier)."""
    from fpdf import FPDF

    if kind == "Hebdomadaire":
        frames = [get_week(period)]
        titre = f"Rapport hebdomadaire - {week_label(period).lower()}"
        nom = f"rapport_hebdomadaire_{str(period)[:10]}.pdf"
    else:
        cibles = [w for w in weeks if str(w)[:7] == period]
        frames = [get_week(w) for w in sorted(cibles, key=str)]
        titre = f"Rapport mensuel - {month_label(period).lower()}"
        nom = f"rapport_mensuel_{period}.pdf"
    frames = [f for f in frames if not f.empty]
    if not frames:
        return None, nom
    df = pd.concat(frames)
    par_semaine = (df.groupby("target_week_start")
                     .agg(zones=("cell_id", "count"), alertes=("prediction", "sum")).reset_index())

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 17)
    pdf.cell(0, 10, _latin(titre), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, _latin(f"FireWatch - Espagne et Portugal - édité le {date.today():%d/%m/%Y}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    def titre_section(texte):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, _latin(texte), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)

    def tableau(colonnes, lignes, largeurs):
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(235, 238, 242)
        for c, w in zip(colonnes, largeurs):
            pdf.cell(w, 7, _latin(c), border=1, fill=True)
        pdf.ln()
        pdf.set_font("Helvetica", "", 9)
        for ligne in lignes:
            for v, w in zip(ligne, largeurs):
                pdf.cell(w, 6.5, _latin(v), border=1)
            pdf.ln()
        pdf.set_font("Helvetica", "", 10)

    titre_section("Chiffres clés")
    zones = int(par_semaine["zones"].iloc[-1])
    alertes_tot = int(par_semaine["alertes"].sum())
    if kind == "Hebdomadaire":
        precedent = [w for w in weeks if str(w) < str(period)]
        variation = ""
        if precedent:
            avant = get_week(precedent[0])
            if not avant.empty:
                d = alertes_tot - int(avant["prediction"].sum())
                variation = f" ({d:+d} par rapport à la semaine précédente)"
        pdf.multi_cell(0, 6, _latin(f"- Zones suivies : {zones}\n- Zones en alerte : {alertes_tot}{variation}\n"
                                    f"- Part des zones en alerte : {alertes_tot / zones:.0%}"))
    else:
        moyenne = par_semaine["alertes"].mean()
        pdf.multi_cell(0, 6, _latin(
            f"- Semaines couvertes : {len(par_semaine)}\n- Zones suivies : {zones}\n"
            f"- Zones en alerte, en moyenne par semaine : {moyenne:.0f}\n"
            f"- Semaine la plus chargée : {str(par_semaine.loc[par_semaine['alertes'].idxmax(), 'target_week_start'])[:10]} "
            f"({int(par_semaine['alertes'].max())} zones en alerte)"))
        titre_section("Zones en alerte par semaine")
        tableau(["Semaine prévue", "Zones suivies", "Zones en alerte"],
                [[str(r.target_week_start)[:10], int(r.zones), int(r.alertes)] for r in par_semaine.itertuples()],
                [60, 40, 40])

    titre_section("Régions les plus exposées")
    reg = region_table(df).sort_values(["part", "alertes"], ascending=False).head(8)
    tableau(["Région", "Pays", "Zones en alerte", "Part en alerte"],
            [[r.Région, r.Pays, int(r.alertes), f"{r.part:.0%}"] for r in reg.itertuples()],
            [60, 30, 45, 40])

    titre_section("Zones les plus exposées")
    zon = (df.groupby(["Zone", "Région"], as_index=False)["Indice de risque"].mean()
             .sort_values("Indice de risque", ascending=False).head(10))
    tableau(["Zone", "Région", "Indice de risque"],
            [[r.Zone, r.Région, f"{r._3:.0f}"] for r in zon.itertuples()], [55, 65, 40])

    pdf.ln(5)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 4.5, _latin(
        "Lecture : une zone est un carré de 25 km de côté. L'indice de risque va de 0 (très faible) à "
        "100 (très élevé) ; une zone est en alerte lorsque son indice atteint le seuil du modèle. "
        "Les prévisions sont des estimations statistiques à utiliser comme aide à la décision."))
    return bytes(pdf.output()), nom


def rapports():
    st.title("Rapports périodiques")
    st.caption("Générez un document PDF à partager : synthèse de la semaine ou bilan du mois.")
    if not weeks:
        return no_data()
    try:
        import fpdf  
    except ImportError:
        st.warning("La génération de PDF nécessite la bibliothèque fpdf2 : pip install fpdf2")
        return
    kind = st.radio("Type de rapport", ["Hebdomadaire", "Mensuel"], horizontal=True)
    if kind == "Hebdomadaire":
        period = st.selectbox("Semaine", weeks, format_func=week_label, key="rapport_semaine")
    else:
        mois = sorted({str(w)[:7] for w in weeks}, reverse=True)
        period = st.selectbox("Mois", mois, format_func=month_label, key="rapport_mois")
    if st.button("Générer le rapport", type="primary"):
        contenu, nom = build_report(kind, period)
        if contenu is None:
            st.warning("Aucune donnée pour cette période.")
        else:
            st.session_state["rapport"] = (contenu, nom)
    if "rapport" in st.session_state:
        contenu, nom = st.session_state["rapport"]
        st.success(f"Rapport prêt : {nom}")
        st.download_button("Télécharger le PDF", contenu, file_name=nom, mime="application/pdf")
    footer()


# NAVIGATION (menu de gauche)


def synthese(): live(_synthese)()
def carte(): live(_carte)()
def regions(): live(_regions)()
def alertes(): live(_alertes)()
def historique(): live(_historique)()
def facteurs(): live(_facteurs)()


pages = st.navigation({
    "Suivi hebdomadaire": [
        st.Page(synthese, title="Synthèse", url_path="synthese", default=True),
        st.Page(carte, title="Carte des risques", url_path="carte"),
        st.Page(regions, title="Classement des régions", url_path="regions"),
        st.Page(alertes, title="Liste des zones", url_path="zones"),
    ],
    "Analyse": [
        st.Page(historique, title="Historique", url_path="historique"),
        st.Page(facteurs, title="Facteurs de risque", url_path="facteurs"),
    ],
    "Rapports": [
        st.Page(rapports, title="Rapports périodiques", url_path="rapports"),
    ],
})
pages.run()
