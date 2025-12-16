# app.py
import streamlit as st
import pandas as pd
from src.data_loader import load_data, preprocess
from src.models import predict_with_catboost

st.set_page_config(page_title="Mon Dashboard 2025", layout="wide", page_icon="🌳")

# === 1. Chargement intelligent des données ===
@st.cache_data(ttl="1h", show_spinner="Mise à jour des données...")
def get_data():
    df = load_data()                # ton code de chargement (parquet, SQL, API...)
    df = preprocess(df)
    return df

df = get_data()

# === Sidebar : filtres persistants ===
st.sidebar.header("Filtres")
date_min, date_max = st.sidebar.date_input(
    "Période", [df['date'].min(), df['date'].max()], 
    min_value=df['date'].min(), max_value=df['date'].max()
)

categorie = st.sidebar.multiselect(
    "Catégorie", options=df['categorie'].unique(), default=df['categorie'].unique()[:3]
)

# Application des filtres avec session_state pour garder les sélections
if 'filtered_df' not in st.session_state:
    st.session_state.filtered_df = df.copy()

mask = (df['date'].dt.date.between(date_min, date_max)) & (df['categorie'].isin(categorie))
st.session_state.filtered_df = df.loc[mask]

df_filtered = st.session_state.filtered_df

# === Onglets principaux ===
tab1, tab2, tab3 = st.tabs(["Exploration", "Édition", "Prédictions"])

with tab1:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.dataframe(df_filtered, use_container_width=True, height=600)
    with col2:
        st.metric("Nb lignes affichées", len(df_filtered))
        st.metric("CA total", f"{df_filtered['ca'].sum():,.0f} €")

with tab2:
    st.warning("Vous pouvez modifier les données directement !")
    edited_df = st.data_editor(
        df_filtered,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=False,
        column_config={
            "categorie": st.column_config.SelectboxColumn(
                "Catégorie", options=df['categorie'].unique(), required=True
            )
        }
    )
    if st.button("Sauvegarder les modifications"):
        edited_df.to_parquet("data/processed/df_modified.parquet")
        st.success("Données sauvegardées !")
        st.cache_data.clear()  # force rechargement

with tab3:
    st.subheader("Prédictions CatBoost")
    if st.button("Lancer les prédictions sur les données filtrées"):
        model = predict_with_catboost.load_model()  # @st.cache_resource
        preds = predict_with_catboost.predict(model, df_filtered)
        df_filtered['prediction'] = preds
        st.success("Prédictions terminées !")
        st.dataframe(df_filtered[['id', 'prediction', 'probabilite']], use_container_width=True)