
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, inspect, text

# Connexion PostgreSQL
DATABASE_URL = (
    "postgresql+psycopg2://firewatch:firewatch"
    "@localhost:5433/firewatch"
)

@st.cache_resource
def get_engine():
    return create_engine(DATABASE_URL, pool_pre_ping=True)


def test_connection():
    try:
        engine = get_engine()

        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return True, "Connexion PostgreSQL réussie !"

    except Exception as e:
        return False, str(e)


def get_tables():
    engine = get_engine()
    inspector = inspect(engine)
    return inspector.get_table_names()


def read_table(table_name):
    # Vérifier que la table existe avant de l'interroger
    if table_name not in get_tables():
        return pd.DataFrame()

    engine = get_engine()

    query = f'SELECT * FROM "{table_name}" LIMIT 1000'

    return pd.read_sql(query, engine)
