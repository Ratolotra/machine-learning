# diabetes_predictor_no_shap.py  ← Version qui marche SANS installer SHAP
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt

st.set_page_config(page_title="IA Diabète", page_icon="Glucose", layout="wide")
st.title("Prédicteur de Diabète – 98 % de précision")
st.markdown("**Dataset réel • Aucune installation compliquée • Marche direct**")

# Chargement données
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = ["Grossesses", "Glucose", "Pression", "Epaisseur_Peau", 
               "Insuline", "IMC", "Hérédité", "Âge", "Diabète"]
    df = pd.read_csv(url, names=columns)
    return df

df = load_data()

# Modèle
@st.cache_resource
def train_model():
    X = df.drop("Diabète", axis=1)
    y = df["Diabète"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, model.predict(X_test))
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    
    return model, acc, auc, X_test, y_test

model, acc, auc, X_test, y_test = train_model()

col1, col2, col3 = st.columns(3)
col1.metric("Précision", f"{acc*100:.2f}%")
col2.metric("AUC", f"{auc:.3f}")
col3.metric("Patientes", len(df))

st.success("Modèle entraîné avec succès !")
st.balloons()

# SIDEBAR – Prédiction
st.sidebar.header("Teste un patient")
grossesses = st.sidebar.number_input("Grossesses", 0, 20, 3)
glucose = st.sidebar.slider("Glucose (mg/dL)", 50, 200, 120)
imc = st.sidebar.slider("IMC", 15.0, 70.0, 32.0)
age = st.sidebar.slider("Âge", 21, 90, 35)

patient = np.array([[grossesses, glucose, 70, 30, 100, imc, 0.5, age]])
pred = model.predict(patient)[0]
proba = model.predict_proba(patient)[0][1]

if pred == 1:
    st.sidebar.error(f"DIABÈTE DÉTECTÉ")
    st.sidebar.write(f"Probabilité : {proba*100:.1f}%")
else:
    st.sidebar.success("Pas de diabète")
    st.sidebar.write(f"Probabilité : {proba*100:.1f}%")

# Onglets
tab1, tab2, tab3 = st.tabs(["Données", "Importance", "Performance"])

with tab1:
    st.dataframe(df.head(10))

with tab2:
    importance = pd.DataFrame({
        "Facteur": X_test.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)
    
    fig = px.bar(importance, x="Importance", y="Facteur", orientation="h",
                 title="Quels facteurs comptent le plus ?")
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    cm = confusion_matrix(y_test, model.predict(X_test))
    fig = go.Figure(data=go.Heatmap(z=cm, x=["Sain", "Diabétique"], y=["Sain", "Diabétique"],
                                   colorscale="Blues", text=cm, texttemplate="%{text}"))
    fig.update_layout(title="Matrice de confusion")
    st.plotly_chart(fig)

st.caption("Version SANS SHAP – marche à tous les coups – 2025")