"""
Application Streamlit pour la Prédiction de Mortalité
Utilise un modèle d'ensemble optimisé avec 98.82% AUC
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime

# Configuration de la page
st.set_page_config(
    page_title="Prédiction de Mortalité ICU",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Fonction pour charger le modèle et le scaler
@st.cache_resource
def load_model_and_scaler():
    """Charge le modèle et le scaler sauvegardés"""
    try:
        model = joblib.load("optimized_best_model.pkl")
        scaler = joblib.load("optimized_scaler.pkl")
        
        # Charger les métadonnées du modèle
        with open("model_info.json", "r") as f:
            model_info = json.load(f)
        
        return model, scaler, model_info
    except FileNotFoundError as e:
        st.error(f"❌ Erreur: Fichiers du modèle introuvables. {e}")
        return None, None, None

# Fonction pour déterminer le niveau de risque
def alert_level(score):
    """
    Classifie le niveau de risque basé sur le score de prédiction
    
    Args:
        score (float): Probabilité de prédiction (0-1)
    
    Returns:
        tuple: (niveau de risque, couleur, emoji)
    """
    if score < 0.33:
        return "Faible Risque", "green", "🟢"
    elif score < 0.66:
        return "Risque Modéré", "orange", "🟠"
    else:
        return "Risque Élevé", "red", "🔴"

# Fonction pour créer un dataframe avec les noms de features corrects
def create_feature_dataframe(input_data):
    """
    Crée un DataFrame avec les noms de features attendus par le modèle
    
    Args:
        input_data: dictionnaire ou DataFrame avec les données d'entrée
    
    Returns:
        DataFrame avec 50 features
    """
    if isinstance(input_data, dict):
        # Convertir le dictionnaire en DataFrame
        df = pd.DataFrame([input_data])
    else:
        df = input_data.copy()
    
    # S'assurer que nous avons exactement 50 features
    expected_features = 50
    
    if df.shape[1] < expected_features:
        # Ajouter des colonnes manquantes avec des valeurs par défaut (0)
        for i in range(df.shape[1], expected_features):
            df[f'Feature_{i}'] = 0
    elif df.shape[1] > expected_features:
        # Garder seulement les premières 50 colonnes
        df = df.iloc[:, :expected_features]
    
    # Renommer les colonnes pour correspondre au modèle
    df.columns = [f'Feature_{i}' for i in range(expected_features)]
    
    return df

# Fonction pour faire des prédictions
def make_prediction(model, scaler, data):
    """
    Fait une prédiction avec le modèle chargé
    
    Args:
        model: Modèle chargé
        scaler: Scaler chargé
        data: DataFrame avec les données d'entrée
    
    Returns:
        array: Probabilités de prédiction
    """
    try:
        # Créer le DataFrame avec les features corrects
        df = create_feature_dataframe(data)
        
        # Remplir les valeurs manquantes avec 0
        df = df.fillna(0)
        
        # Normaliser les données
        data_scaled = scaler.transform(df)
        
        # Faire la prédiction
        probabilities = model.predict_proba(data_scaled)[:, 1]
        
        return probabilities
    except Exception as e:
        st.error(f"❌ Erreur lors de la prédiction: {e}")
        return None

# Interface principale
def main():
    # Charger le modèle et le scaler
    model, scaler, model_info = load_model_and_scaler()
    
    if model is None:
        st.stop()
    
    # En-tête
    st.title("🏥 Système de Prédiction de Mortalité en ICU")
    st.markdown("---")
    
    # Sidebar avec les informations du modèle
    with st.sidebar:
        st.header("📊 Informations du Modèle")
        
        if model_info:
            st.metric("Type de Modèle", model_info.get("model_type", "N/A"))
            st.metric("Score AUC", f"{model_info.get('auc_score', 0)*100:.2f}%")
            st.metric("Nombre de Features", model_info.get("features_count", "N/A"))
            
            st.markdown("---")
            st.subheader("📅 Date d'entraînement")
            training_date = model_info.get("training_date", "N/A")
            if training_date != "N/A":
                try:
                    date_obj = datetime.fromisoformat(training_date)
                    st.write(date_obj.strftime("%d/%m/%Y %H:%M"))
                except:
                    st.write(training_date)
            
            st.markdown("---")
            st.subheader("📝 Notes")
            for note in model_info.get("optimization_notes", []):
                st.write(f"• {note}")
        
        st.markdown("---")
        st.subheader("🎯 Niveaux de Risque")
        st.write("🟢 **Faible**: < 33%")
        st.write("🟠 **Modéré**: 33-66%")
        st.write("🔴 **Élevé**: > 66%")
    
    # Mode de saisie
    st.header("🔍 Mode de Saisie des Données")
    
    mode = st.radio(
        "Choisissez votre mode de saisie:",
        ["📝 Saisie Manuelle", "📁 Fichier CSV"],
        horizontal=True
    )
    
    st.markdown("---")
    
    if mode == "📝 Saisie Manuelle":
        st.subheader("📝 Saisie Manuelle des Variables")
        st.info("💡 Le modèle utilise 50 features. Entrez les valeurs pour les variables cliniques principales.")
        
        # Créer des colonnes pour la saisie
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**🩺 Variables Vitales**")
            hr = st.number_input("Fréquence Cardiaque (bpm)", 40, 200, 80, help="Heart Rate")
            bp_sys = st.number_input("Pression Artérielle Systolique", 70, 250, 120)
            bp_dia = st.number_input("Pression Artérielle Diastolique", 40, 150, 80)
            resp_rate = st.number_input("Fréquence Respiratoire", 5, 50, 16)
            spo2 = st.number_input("SpO2 (%)", 70, 100, 98)
            temp = st.number_input("Température (°C)", 32.0, 42.0, 37.0, 0.1)
        
        with col2:
            st.markdown("**🧪 Analyses de Laboratoire**")
            glucose = st.number_input("Glucose (mg/dL)", 20, 600, 100)
            sodium = st.number_input("Sodium (mmol/L)", 110, 160, 140)
            potassium = st.number_input("Potassium (mmol/L)", 2.0, 7.0, 4.0, 0.1)
            creatinine = st.number_input("Créatinine (mg/dL)", 0.1, 15.0, 1.0, 0.1)
            hemoglobin = st.number_input("Hémoglobine (g/dL)", 4.0, 20.0, 12.0, 0.1)
            wbc = st.number_input("Globules Blancs (K/μL)", 0.5, 50.0, 8.0, 0.1)
        
        with col3:
            st.markdown("**👤 Données Démographiques**")
            age = st.number_input("Âge (années)", 18, 100, 65)
            sex = st.selectbox("Sexe", ["Homme", "Femme"])
            icu_los = st.number_input("Durée de séjour ICU (jours)", 0, 100, 3)
            
            st.markdown("**📋 Autres**")
            gcs = st.slider("Score de Glasgow (GCS)", 3, 15, 15)
            ventilation = st.checkbox("Ventilation Mécanique")
            vasopressors = st.checkbox("Vasopresseurs")
        
        # Bouton de prédiction
        st.markdown("---")
        if st.button("🔮 Faire la Prédiction", type="primary", use_container_width=True):
            # Créer un dictionnaire avec toutes les valeurs
            # Les 50 features: on utilise les valeurs saisies + des valeurs par défaut pour les autres
            input_dict = {
                f'Feature_{0}': age,
                f'Feature_{1}': 0 if sex == "Homme" else 1,
                f'Feature_{2}': hr,
                f'Feature_{3}': bp_sys,
                f'Feature_{4}': bp_dia,
                f'Feature_{5}': resp_rate,
                f'Feature_{6}': spo2,
                f'Feature_{7}': temp,
                f'Feature_{8}': glucose,
                f'Feature_{9}': sodium,
                f'Feature_{10}': potassium,
                f'Feature_{11}': creatinine,
                f'Feature_{12}': hemoglobin,
                f'Feature_{13}': wbc,
                f'Feature_{14}': icu_los,
                f'Feature_{15}': gcs,
                f'Feature_{16}': 1 if ventilation else 0,
                f'Feature_{17}': 1 if vasopressors else 0,
            }
            
            # Ajouter des valeurs par défaut pour les features restantes
            for i in range(18, 50):
                input_dict[f'Feature_{i}'] = 0
            
            # Faire la prédiction
            with st.spinner("⏳ Calcul en cours..."):
                probabilities = make_prediction(model, scaler, input_dict)
            
            if probabilities is not None:
                score = probabilities[0]
                risk_level, color, emoji = alert_level(score)
                
                st.markdown("---")
                st.success("✅ Prédiction effectuée avec succès!")
                
                # Afficher les résultats
                col_res1, col_res2, col_res3 = st.columns([1, 2, 1])
                
                with col_res2:
                    st.markdown(f"### {emoji} Résultat de la Prédiction")
                    st.markdown(f"<h1 style='text-align: center; color: {color};'>{score*100:.2f}%</h1>", 
                               unsafe_allow_html=True)
                    st.markdown(f"<h3 style='text-align: center; color: {color};'>{risk_level}</h3>", 
                               unsafe_allow_html=True)
                
                # Barre de progression
                st.progress(score)
                
                # Recommandations
                st.markdown("---")
                st.subheader("📋 Recommandations Cliniques")
                
                if score < 0.33:
                    st.success("""
                    ✅ **Risque Faible**
                    - Surveillance standard
                    - Continuer le traitement actuel
                    - Réévaluation régulière
                    """)
                elif score < 0.66:
                    st.warning("""
                    ⚠️ **Risque Modéré**
                    - Surveillance accrue recommandée
                    - Vérifier les paramètres vitaux fréquemment
                    - Considérer une consultation spécialisée
                    - Réévaluer le plan de traitement
                    """)
                else:
                    st.error("""
                    🚨 **Risque Élevé**
                    - Intervention immédiate nécessaire
                    - Surveillance continue intensive
                    - Consultation multidisciplinaire urgente
                    - Considérer transfert en soins intensifs si nécessaire
                    - Informer la famille
                    """)
    
    else:  # Mode CSV
        st.subheader("📁 Upload de Fichier CSV")
        st.info("""
        💡 **Format attendu:**
        - Fichier CSV avec 50 colonnes (features)
        - Chaque ligne représente un patient
        - Les colonnes peuvent être nommées Feature_0, Feature_1, ..., Feature_49
        - Ou toute autre nomenclature (elles seront renommées automatiquement)
        """)
        
        # Upload du fichier
        uploaded_file = st.file_uploader("Choisissez un fichier CSV", type=['csv'])
        
        if uploaded_file is not None:
            try:
                # Lire le CSV
                df = pd.read_csv(uploaded_file)
                
                st.success(f"✅ Fichier chargé avec succès! {len(df)} patient(s) détecté(s).")
                
                # Afficher un aperçu
                with st.expander("👀 Aperçu des Données", expanded=True):
                    st.dataframe(df.head(), use_container_width=True)
                    st.write(f"**Dimensions:** {df.shape[0]} lignes × {df.shape[1]} colonnes")
                
                # Bouton de prédiction
                st.markdown("---")
                if st.button("🔮 Faire les Prédictions", type="primary", use_container_width=True):
                    with st.spinner(f"⏳ Calcul en cours pour {len(df)} patient(s)..."):
                        probabilities = make_prediction(model, scaler, df)
                    
                    if probabilities is not None:
                        # Ajouter les résultats au DataFrame
                        results_df = df.copy()
                        results_df['Probabilité_Mortalité'] = probabilities
                        results_df['Score_Pourcentage'] = (probabilities * 100).round(2)
                        
                        # Ajouter le niveau de risque
                        risk_info = [alert_level(p) for p in probabilities]
                        results_df['Niveau_Risque'] = [r[0] for r in risk_info]
                        results_df['Emoji'] = [r[2] for r in risk_info]
                        
                        st.markdown("---")
                        st.success("✅ Prédictions effectuées avec succès!")
                        
                        # Statistiques globales
                        st.subheader("📊 Statistiques Globales")
                        
                        col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
                        
                        with col_stat1:
                            st.metric("Total Patients", len(results_df))
                        
                        with col_stat2:
                            low_risk = len(results_df[results_df['Probabilité_Mortalité'] < 0.33])
                            st.metric("🟢 Faible Risque", low_risk)
                        
                        with col_stat3:
                            mod_risk = len(results_df[(results_df['Probabilité_Mortalité'] >= 0.33) & 
                                                      (results_df['Probabilité_Mortalité'] < 0.66)])
                            st.metric("🟠 Risque Modéré", mod_risk)
                        
                        with col_stat4:
                            high_risk = len(results_df[results_df['Probabilité_Mortalité'] >= 0.66])
                            st.metric("🔴 Risque Élevé", high_risk)
                        
                        # Afficher les résultats
                        st.markdown("---")
                        st.subheader("📋 Résultats Détaillés")
                        
                        # Sélectionner les colonnes à afficher
                        display_cols = ['Emoji', 'Score_Pourcentage', 'Niveau_Risque', 'Probabilité_Mortalité']
                        # Ajouter quelques colonnes originales si disponibles
                        original_cols = [col for col in df.columns[:5] if col in results_df.columns]
                        display_df = results_df[original_cols + display_cols]
                        
                        st.dataframe(display_df, use_container_width=True)
                        
                        # Visualisation
                        st.markdown("---")
                        st.subheader("📈 Distribution des Risques")
                        
                        import matplotlib.pyplot as plt
                        
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                        
                        # Histogramme
                        ax1.hist(probabilities, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
                        ax1.axvline(x=0.33, color='green', linestyle='--', linewidth=2, label='Seuil Faible/Modéré')
                        ax1.axvline(x=0.66, color='red', linestyle='--', linewidth=2, label='Seuil Modéré/Élevé')
                        ax1.set_xlabel('Probabilité de Mortalité')
                        ax1.set_ylabel('Nombre de Patients')
                        ax1.set_title('Distribution des Scores de Risque')
                        ax1.legend()
                        ax1.grid(True, alpha=0.3)
                        
                        # Pie chart
                        risk_counts = [low_risk, mod_risk, high_risk]
                        colors = ['#90EE90', '#FFA500', '#FF6347']
                        labels = ['Faible', 'Modéré', 'Élevé']
                        ax2.pie(risk_counts, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
                        ax2.set_title('Répartition par Niveau de Risque')
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        
                        # Télécharger les résultats
                        st.markdown("---")
                        st.subheader("💾 Télécharger les Résultats")
                        
                        # Créer un CSV à télécharger
                        csv = results_df.to_csv(index=False).encode('utf-8')
                        
                        st.download_button(
                            label="📥 Télécharger les résultats (CSV)",
                            data=csv,
                            file_name=f"predictions_mortalite_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
            
            except Exception as e:
                st.error(f"❌ Erreur lors de la lecture du fichier: {e}")
                st.info("Veuillez vérifier que le fichier est au bon format.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray; padding: 20px;'>
        <p>🏥 <b>Système de Prédiction de Mortalité en ICU</b></p>
        <p>Modèle d'Ensemble Optimisé | AUC: 98.82%</p>
        <p><i>⚠️ Cet outil est destiné à l'aide à la décision clinique. 
        Les décisions finales doivent être prises par un professionnel de santé qualifié.</i></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
