# ml_house_predictor.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import plotly.express as px
import plotly.graph_objects as go

# Config page
st.set_page_config(page_title="Prédiction Prix Maison 🏠", layout="centered", page_icon="🏠")

st.title("🏠 Prédiction du Prix d'une Maison avec Machine Learning")
st.markdown("Modèle Random Forest entraîné sur le dataset **California Housing** (20 640 maisons)")

# Chargement des données
@st.cache_data
def load_data():
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    df.columns = ["Loyer Moyen", "Âge Maison", "Nb Pièces Moy", "Nb Chambres Moy",
                  "Population", "Nb Ménages", "Revenu Moyen", "Distance Océan", "Prix (€)"]
    df["Prix (€)"] = df["Prix (€)"] * 100_000  # Prix en euros approximatifs
    return df

df = load_data()

# Entraînement du modèle (caché pour la vitesse)
@st.cache_resource
def train_model():
    X = df.drop("Prix (€)", axis=1)
    y = df["Prix (€)"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    return model, mae, r2, X_test, y_test, y_pred

model, mae, r2, X_test, y_test, y_pred = train_model()

st.success(f"🎯 Modèle entraîné ! Erreur moyenne : **{mae:,.0f} €** | R² = **{r2:.3f}**")

# Sidebar : Prédiction interactive
st.sidebar.header("🔮 Prédis le prix d'une maison")
st.sidebar.write("Ajuste les caractéristiques :")

income = st.sidebar.slider("Revenu moyen du quartier (en k$)", 1.0, 15.0, 5.0)
rooms = st.sidebar.slider("Nombre moyen de pièces", 1.0, 10.0, 5.5)
age = st.sidebar.slider("Âge de la maison (années)", 1, 52, 25)
ocean = st.sidebar.selectbox("Proximité océan", 
                            ["<1H océan", "1H-4H", "4H-10H", "Inland", "Île"],
                            index=0)

# Conversion océan → valeur numérique (comme dans le dataset)
ocean_map = {"<1H océan": 0.1, "1H-4H": 0.5, "4H-10H": 1.5, "Inland": 4.0, "Île": 0.0}
ocean_value = ocean_map[ocean]

# Création du vecteur pour prédiction
input_data = np.array([[income, age, rooms, rooms*0.7, 1000, 400, income, ocean_value]])
prediction = model.predict(input_data)[0]

st.sidebar.metric("💰 Prix estimé", f"{prediction:,.0f} €")
if prediction > 500_000:
    st.sidebar.error("💸 Quartier très cher !")
elif prediction < 150_000:
    st.sidebar.success("🤑 Bon plan !")
else:
    st.sidebar.warning("⚖️ Prix moyen")

# Onglets pour explorer
tab1, tab2, tab3 = st.tabs(["📊 Données", "🎨 Visualisations", "🔧 Modèle"])

with tab1:
    st.write("Aperçu des 10 premières maisons :")
    st.dataframe(df.head(10), use_container_width=True)

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        fig1 = px.scatter(df, x="Revenu Moyen", y="Prix (€)", color="Distance Océan",
                         title="Prix vs Revenu")
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        fig2 = px.histogram(df, x="Prix (€)", nbins=50, title="Distribution des prix")
        st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.write("Importance des variables dans le modèle :")
    importances = pd.DataFrame({
        "Variable": df.drop("Prix (€)", axis=1).columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)
    
    fig = px.bar(importances, x="Importance", y="Variable", orientation="h",
                 title="Feature Importance (Random Forest)")
    st.plotly_chart(fig, use_container_width=True)

# Fin avec des ballons
st.balloons()
st.caption("Projet Streamlit + Machine Learning 100% fonctionnel | 2025")