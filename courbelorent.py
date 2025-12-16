import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration de la page
st.set_page_config(page_title="Courbe de Lorentz", layout="centered")
st.title("📊 Courbe de Lorentz - Visualisation des inégalités")
st.markdown("""
La **courbe de Lorentz** représente la répartition cumulative d'une variable (revenu, richesse, etc.) 
par rapport à la répartition cumulative de la population.
- Plus la courbe s'éloigne de la diagonale → plus les inégalités sont fortes  
- La diagonale = égalité parfaite
""")

# Sidebar pour charger les données
st.sidebar.header("Chargement des données")
option = st.sidebar.radio("Choisir une source de données :", 
                         ["Exemple intégré (revenus fictifs)", "Charger votre fichier CSV/Excel"])

if option == "Exemple intégré (revenus fictifs)":
    # Données d'exemple : revenus annuels de 1000 personnes
    np.random.seed(42)
    data = pd.DataFrame({
        'revenu': np.random.lognormal(mean=10.5, sigma=0.8, size=1000)  # distribution réaliste des revenus
    })
    st.success("Données d'exemple chargées (1000 individus)")
else:
    uploaded_file = st.sidebar.file_uploader("Importez un fichier CSV ou Excel", 
                                             type=["csv", "xlsx"])
    if uploaded_file is not None:
        if uploaded_file.name.endswith('.csv'):
            data = pd.read_csv(uploaded_file)
        else:
            data = pd.read_excel(uploaded_file)
        st.success(f"Fichier {uploaded_file.name} chargé avec succès")
    else:
        st.info("Veuillez charger un fichier ou utiliser l'exemple intégré")
        st.stop()

# Sélection de la colonne à analyser
if 'data' in locals():
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.error("Aucune colonne numérique trouvée dans les données")
        st.stop()
        
    col = st.selectbox("Sélectionnez la colonne à analyser (ex: revenu, salaire, richesse...)", numeric_cols)
    values = data[col].dropna()
    
    if len(values) == 0:
        st.error("La colonne sélectionnée est vide")
        st.stop()

    # Trier les valeurs par ordre croissant
    sorted_values = np.sort(values)
    n = len(sorted_values)
    
    # Pourcentage cumulé de la population
    population_cum = np.arange(1, n+1) / n * 100
    
    # Pourcentage cumulé de la variable (revenu, etc.)
    total = sorted_values.sum()
    revenue_cum = np.cumsum(sorted_values) / total * 100
    
    # Coefficient de Gini
    gini = 1 - 2 * np.trapz(revenue_cum/100, population_cum/100)
    
    # Affichage du coefficient de Gini
    st.metric("Coefficient de Gini", f"{gini:.4f}")
    if gini < 0.3:
        st.success("Inégalités faibles")
    elif gini < 0.4:
        st.warning("Inégalités modérées")
    else:
        st.error("Inégalités fortes")
    
    # Graphique
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(population_cum, revenue_cum, label="Courbe de Lorentz", linewidth=3, color="#1f77b4")
    ax.plot([0, 100], [0, 100], label="Égalité parfaite", linewidth=2, linestyle="--", color="red")
    ax.fill_between(population_cum, revenue_cum, population_cum, alpha=0.2, color="#1f77b4")
    
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Pourcentage cumulé de la population (%)", fontsize=12)
    ax.set_ylabel("Pourcentage cumulé de la variable (%)", fontsize=12)
    ax.set_title(f"Courbe de Lorentz - {col}", fontsize=16, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    st.pyplot(fig)
    
    # Tableau des données triées (optionnel)
    with st.expander("Voir les données triées"):
        df_lorenz = pd.DataFrame({
            'Rang': range(1, n+1),
            'Valeur': sorted_values,
            '% Population cumulée': population_cum,
            '% Variable cumulée': revenue_cum
        })
        st.dataframe(df_lorenz.style.format({
            'Valeur': '{:.2f}',
            '% Population cumulée': '{:.2f}',
            '% Variable cumulée': '{:.2f}'
        }))

    # Téléchargement des résultats
    csv = df_lorenz.to_csv(index=False).encode()
    st.download_button("Télécharger les données de la courbe de Lorentz", 
                       data=csv, 
                       file_name="courbe_lorentz.csv",
                       mime="text/csv")