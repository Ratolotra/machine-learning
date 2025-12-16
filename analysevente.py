# app.py — Nettoyeur de données interactif (VERSION CORRIGÉE 2025)
import streamlit as st
import pandas as pd
import plotly.express as px
from io import BytesIO

st.set_page_config(page_title="Nettoyeur de Données", layout="wide")
st.title("Nettoyeur de Données Interactif")
st.markdown("**Upload → Nettoie en live → Télécharge CSV ou Excel propre**")

# ========================================
# 1. Upload
# ========================================
uploaded_file = st.file_uploader(
    "Charge ton fichier (CSV, Excel, TXT)",
    type=["csv", "xlsx", "xls", "txt"]
)

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith('.txt'):
            df = pd.read_csv(uploaded_file, delimiter=None, engine='python')
        else:
            df = pd.read_excel(uploaded_file)
        st.success(f"Chargé : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    except Exception as e:
        st.error(f"Erreur de lecture : {e}")
        st.stop()

    data = df.copy()

    # ========================================
    # 2. Onglets
    # ========================================
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Aperçu", "Supprimer", "Valeurs manquantes", "Types & Texte", "Résultat & Export"])

    with tab1:
        st.subheader("Aperçu")
        st.dataframe(data.head(200), use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Lignes", data.shape[0])
        c2.metric("Colonnes", data.shape[1])
        c3.metric("Doublons", data.duplicated().sum())

    with tab2:
        st.subheader("Supprimer")
        if st.checkbox("Supprimer les doublons"):
            data = data.drop_duplicates()
            st.success("Doublons supprimés")

        cols_drop = st.multiselect("Colonnes à supprimer", data.columns)
        if st.button("Supprimer ces colonnes"):
            data = data.drop(columns=cols_drop)
            st.success(f"{len(cols_drop)} colonnes supprimées")

        seuil = st.slider("Supprimer lignes avec plus de X% de valeurs vides", 0, 100, 60)
        if st.button("Appliquer seuil"):
            thresh = int(len(data.columns) * (1 - seuil/100))
            data = data.dropna(thresh=thresh)
            st.success("Lignes trop vides supprimées")

    with tab3:
        st.subheader("Valeurs manquantes")
        if data.isna().sum().sum() > 0:
            st.dataframe(data.isna().sum().sort_values(ascending=False))

            col1, col2 = st.columns(2)
            with col1:
                num_cols = data.select_dtypes("number").columns
                if len(num_cols)>0:
                    meth = st.selectbox("Numériques", ["Moyenne", "Médiane", "0", "Supprimer"])
                    if st.button("Appliquer aux numériques"):
                        if meth == "Moyenne": data[num_cols] = data[num_cols].fillna(data[num_cols].mean())
                        elif meth == "Médiane": data[num_cols] = data[num_cols].fillna(data[num_cols].median())
                        elif meth == "0": data[num_cols] = data[num_cols].fillna(0)
                        else: data = data.dropna(subset=num_cols)
                        st.success("Numériques nettoyés")

            with col2:
                cat_cols = data.select_dtypes("object").columns
                if len(cat_cols)>0:
                    meth_cat = st.selectbox("Textes", ["Mode", "Inconnu", "Supprimer"])
                    if st.button("Appliquer aux textes"):
                        if meth_cat == "Mode":
                            for c in cat_cols:
                                data[c] = data[c].fillna(data[c].mode()[0] if not data[c].mode().empty else "Inconnu")
                        elif meth_cat == "Inconnu":
                            data[cat_cols] = data[cat_cols].fillna("Inconnu")
                        else:
                            data = data.dropna(subset=cat_cols)
                        st.success("Textes nettoyés")
        else:
            st.success("Aucune valeur manquante")

    with tab4:
        st.subheader("Nettoyage texte & conversion dates")
        for col in data.select_dtypes("object").columns:
            c1, c2 = st.columns(2)
            with c1:
                if st.checkbox(f"Nettoyer texte ({col})", key=f"clean_{col}"):
                    data[col] = data[col].str.strip().str.title()
            with c2:
                if st.checkbox(f"Convertir en date ({col})", key=f"date_{col}"):
                    data[col] = pd.to_datetime(data[col], errors='coerce')

    with tab5:
        st.subheader("Résultat final")
        st.success(f"Nettoyé : {data.shape[0]:,} lignes × {data.shape[1]} colonnes")
        st.dataframe(data.head(200), use_container_width=True)

        # Export CSV
        csv = data.to_csv(index=False).encode('utf-8')

        # Export Excel (corrigé avec BytesIO)
        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            data.to_excel(writer, index=False, sheet_name='Donnees_propres')
        excel_bytes = output.getvalue()

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                label="Télécharger en CSV",
                data=csv,
                file_name=f"donnees_propres_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
        with col2:
            st.download_button(
                label="Télécharger en Excel",
                data=excel_bytes,
                file_name=f"donnees_propres_{pd.Timestamp.now().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

else:
    st.info("En attente d’un fichier…")
    st.image("https://img.icons8.com/clouds/256/broom.png", width=200)

st.caption("Nettoyeur de données magique – 100% fonctionnel – 2025")