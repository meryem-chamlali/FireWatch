
import streamlit as st
import pandas as pd
import plotly.express as px

from sqlalchemy import text
from database import get_engine

# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FireWatch | Intelligence",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# STYLE
# ==========================================

st.markdown("""
<style>
    .stApp {
        background-color: #0b1220;
        color: #f1f5f9;
    }

    [data-testid="stSidebar"] {
        background-color: #111c2e;
    }

    [data-testid="stMetric"] {
        background-color: #172438;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #26364d;
    }

    [data-testid="stMetricLabel"] {
        color: #a8b5c7;
    }

    h1, h2, h3 {
        color: #f8fafc;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# DATABASE
# ==========================================

@st.cache_data(ttl=30)
def load_table(table):
    allowed = {
        "predictions",
        "batch_stats_mensuelles",
        "batch_qualite",
        "batch_rejets_resume"
    }

    if table not in allowed:
        return pd.DataFrame()

    try:
        with get_engine().connect() as conn:
            return pd.read_sql(
                text(f'SELECT * FROM "{table}"'),
                conn
            )
    except Exception:
        return pd.DataFrame()


# ==========================================
# LOAD DATA
# ==========================================

predictions = load_table("predictions")
history = load_table("batch_stats_mensuelles")
quality = load_table("batch_qualite")


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.title("🔥 FireWatch")

    st.caption("WILDFIRE INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Vue générale",
            "Analyse historique",
            "Carte des risques",
            "Prédictions",
            "Performance ML"
        ]
    )

    st.divider()

    st.markdown("### Zone surveillée")
    st.caption("Espagne 🇪🇸")
    st.caption("Portugal 🇵🇹")

    st.divider()

    st.caption("Machine Learning")
    st.success("Random Forest")
    st.caption("Version : balanced_v1")

    if st.button("Actualiser les données"):
        st.cache_data.clear()
        st.rerun()


# ==========================================
# HEADER
# ==========================================

st.title("🔥 FireWatch")
st.markdown(
    "### Wildfire Detection & Prediction Platform"
)

st.caption(
    "Surveillance historique et prédiction des risques "
    "d'incendies en Espagne et au Portugal."
)

st.divider()


# ==========================================
# PAGE 1 : OVERVIEW
# ==========================================

if page == "Vue générale":

    total_detections = (
        int(history["nb_detections"].sum())
        if "nb_detections" in history.columns
        else 0
    )

    total_predictions = len(predictions)

    alerts = (
        int((predictions["prediction"] == 1).sum())
        if "prediction" in predictions.columns
        else 0
    )

    cells = (
        predictions["cell_id"].nunique()
        if "cell_id" in predictions.columns
        else 0
    )

    # KPI
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Détections historiques",
        f"{total_detections:,}"
    )

    c2.metric(
        "Prédictions réalisées",
        f"{total_predictions:,}"
    )

    c3.metric(
        "Alertes positives",
        f"{alerts:,}"
    )

    c4.metric(
        "Cellules prédites",
        f"{cells:,}"
    )

    st.write("")

    # HISTORICAL CHART
    left, right = st.columns([1.6, 1])

    with left:
        st.subheader("📊 Évolution historique")

        required = {"year", "mois", "nb_detections"}

        if required.issubset(history.columns) and not history.empty:

            monthly = (
                history.groupby(["year", "mois"], as_index=False)
                ["nb_detections"].sum()
            )

            monthly["periode"] = (
                monthly["year"].astype(str)
                + "-"
                + monthly["mois"].astype(str).str.zfill(2)
            )

            monthly = monthly.sort_values(["year", "mois"])

            fig = px.line(
                monthly,
                x="periode",
                y="nb_detections",
                markers=True,
                labels={
                    "periode": "Période",
                    "nb_detections": "Nombre de détections"
                }
            )

            fig.update_traces(line_color="#f97316")

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1220",
                plot_bgcolor="#111c2e",
                margin=dict(l=10, r=10, t=20, b=10)
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info(
                "Aucune donnée historique mensuelle disponible. "
                "Exécute d'abord l'analyse batch."
            )

    with right:
        st.subheader("🌍 Répartition par pays")

        if (
            not history.empty
            and {"country", "nb_detections"}.issubset(history.columns)
        ):
            countries = (
                history.groupby("country", as_index=False)
                ["nb_detections"].sum()
            )

            fig = px.pie(
                countries,
                names="country",
                values="nb_detections",
                hole=0.55
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1220",
                margin=dict(l=5, r=5, t=20, b=5)
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Données par pays indisponibles.")

    st.divider()

    # MAP
    st.subheader("📍 Localisation des prédictions")

    map_cols = {"latitude", "longitude", "prediction"}

    if not predictions.empty and map_cols.issubset(
        predictions.columns
    ):
        map_df = predictions.dropna(
            subset=["latitude", "longitude"]
        ).copy()

        if not map_df.empty:

            map_df["Statut"] = map_df["prediction"].map({
                0: "Négative",
                1: "Positive"
            })

            fig = px.scatter_map(
                map_df,
                lat="latitude",
                lon="longitude",
                color="Statut",
                hover_name="country",
                hover_data=["cell_id", "score"],
                color_discrete_map={
                    "Positive": "#ef4444",
                    "Négative": "#22c55e"
                },
                zoom=4,
                height=480
            )

            fig.update_layout(
                map_style="carto-darkmatter",
                margin=dict(l=0, r=0, t=0, b=0)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("Aucune coordonnée géographique disponible.")
    else:
        st.info(
            "La carte sera disponible lorsque les prédictions "
            "seront enregistrées dans PostgreSQL."
        )

    st.divider()

    # LAST PREDICTIONS
    st.subheader("🚨 Dernières prédictions")

    if not predictions.empty:
        display_columns = [
            col for col in [
                "cell_id",
                "country",
                "week_start",
                "target_week_start",
                "score",
                "prediction",
                "model_version"
            ]
            if col in predictions.columns
        ]

        if "created_at" in predictions.columns:
            predictions = predictions.sort_values(
                "created_at", ascending=False
            )

        st.dataframe(
            predictions[display_columns].head(10),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "Aucune prédiction enregistrée pour le moment."
        )


# ==========================================
# PAGE 2 : HISTORICAL ANALYSIS
# ==========================================

elif page == "Analyse historique":

    st.header("📊 Analyse historique des incendies")

    if history.empty:
        st.warning("Aucune donnée batch disponible.")
    else:
        if "country" in history.columns:
            countries = ["Tous"] + sorted(
                history["country"].dropna().unique().tolist()
            )

            selected = st.selectbox(
                "Filtrer par pays",
                countries
            )

            df = history.copy()

            if selected != "Tous":
                df = df[df["country"] == selected]

        else:
            df = history.copy()

        if "saison" in df.columns and "nb_detections" in df.columns:
            seasonal = (
                df.groupby("saison", as_index=False)
                ["nb_detections"].sum()
            )

            fig = px.bar(
                seasonal,
                x="saison",
                y="nb_detections",
                color="saison",
                title="Détections par saison"
            )

            fig.update_layout(template="plotly_dark")

            st.plotly_chart(fig, use_container_width=True)

        if "frp_moyenne" in df.columns:
            st.metric(
                "FRP moyenne",
                f"{df['frp_moyenne'].mean():.2f}"
            )

        st.dataframe(df, use_container_width=True)


# ==========================================
# PAGE 3 : RISK MAP
# ==========================================

elif page == "Carte des risques":

    st.header("🗺️ Carte géographique des risques")

    if (
        not predictions.empty
        and {"latitude", "longitude", "prediction"}.issubset(
            predictions.columns
        )
    ):
        map_df = predictions.dropna(
            subset=["latitude", "longitude"]
        ).copy()

        map_df["Statut"] = map_df["prediction"].map({
            0: "Négative",
            1: "Positive"
        })

        fig = px.scatter_map(
            map_df,
            lat="latitude",
            lon="longitude",
            color="Statut",
            hover_data=["cell_id", "country", "score"],
            color_discrete_map={
                "Positive": "#ef4444",
                "Négative": "#22c55e"
            },
            zoom=4,
            height=650
        )

        fig.update_layout(map_style="carto-darkmatter")

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning(
            "La carte nécessite des prédictions contenant "
            "latitude et longitude."
        )


# ==========================================
# PAGE 4 : PREDICTIONS
# ==========================================

elif page == "Prédictions":

    st.header("🚨 Suivi des prédictions")

    if predictions.empty:
        st.info("Aucune prédiction disponible.")
    else:
        if "prediction" in predictions.columns:
            positive = predictions[
                predictions["prediction"] == 1
            ]

            st.metric("Prédictions positives", len(positive))

            st.dataframe(
                positive.sort_values(
                    "created_at",
                    ascending=False
                ) if "created_at" in positive.columns
                else positive,
                use_container_width=True
            )

        st.subheader("Toutes les prédictions")

        st.dataframe(
            predictions,
            use_container_width=True
        )


# ==========================================
# PAGE 5 : ML PERFORMANCE
# ==========================================

elif page == "Performance ML":

    import json
    from pathlib import Path

    st.header("🧠 Performance du modèle")

    result_path = (
        Path(__file__).resolve().parent.parent
        / "rapport_ml"
        / "resultats_balanced_v1.json"
    )

    if result_path.exists():

        with open(result_path, "r", encoding="utf-8") as f:
            results = json.load(f)

        test = results["test"]

        a, b, c, d = st.columns(4)

        a.metric("Precision", f"{test['precision']:.2%}")
        b.metric("Recall", f"{test['recall']:.2%}")
        c.metric("F1-score", f"{test['f1']:.3f}")
        d.metric("PR-AUC", f"{test['pr_auc']:.3f}")

        st.subheader("Comparaison des modèles")

        comparison = pd.DataFrame(results["comparison"]).T

        comparison.index.name = "Modèle"

        st.dataframe(
            comparison[
                ["precision", "recall", "f1", "pr_auc", "roc_auc"]
            ].style.format("{:.3f}"),
            use_container_width=True
        )

        st.caption(
            f"Modèle final : {results['model']} | "
            f"Version : {results['version']} | "
            f"Seuil : {results['threshold']:.2f}"
        )

    else:
        st.warning("Fichier de résultats ML introuvable.")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "FireWatch | Big Data Pipeline | "
    "Kafka • Spark • HDFS • PostgreSQL • Machine Learning"
)
