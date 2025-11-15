# 🏥 Système de Prédiction de Mortalité en ICU

Application Streamlit pour la prédiction du risque de mortalité des patients en soins intensifs (ICU) utilisant un modèle d'ensemble optimisé avec **98.82% AUC**.

## 📋 Table des Matières

- [Caractéristiques](#caractéristiques)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Format des Données](#format-des-données)
- [Architecture du Modèle](#architecture-du-modèle)
- [Interprétation des Résultats](#interprétation-des-résultats)

## ✨ Caractéristiques

### Modes de Saisie
- **📝 Saisie Manuelle** : Interface interactive pour entrer les données patient individuellement
- **📁 Upload CSV** : Traitement par lot de multiples patients

### Fonctionnalités
- ✅ Prédiction en temps réel
- 📊 Visualisations interactives
- 🎯 Classification par niveau de risque (Faible/Modéré/Élevé)
- 💾 Export des résultats en CSV
- 📈 Statistiques et analyses groupées
- 🔍 Recommandations cliniques automatisées

## 🚀 Installation

### Prérequis
- Python 3.8 ou supérieur
- pip

### Étapes d'installation

1. **Cloner ou télécharger le projet**
```bash
cd vendredi1Copie
```

2. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

3. **Vérifier la présence des fichiers du modèle**
Assurez-vous que les fichiers suivants sont présents dans le répertoire :
- `optimized_best_model.pkl` (modèle entraîné)
- `optimized_scaler.pkl` (scaler pour normalisation)
- `model_info.json` (métadonnées du modèle)

## 🎮 Utilisation

### Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvrira automatiquement dans votre navigateur à l'adresse : `http://localhost:8501`

### Mode Saisie Manuelle

1. Sélectionnez **"📝 Saisie Manuelle"**
2. Remplissez les champs requis :
   - **Variables Vitales** : Fréquence cardiaque, pression artérielle, SpO2, etc.
   - **Analyses de Laboratoire** : Glucose, sodium, créatinine, hémoglobine, etc.
   - **Données Démographiques** : Âge, sexe, durée de séjour
   - **Autres Paramètres** : Score de Glasgow, ventilation, vasopresseurs
3. Cliquez sur **"🔮 Faire la Prédiction"**
4. Consultez les résultats et recommandations

### Mode Upload CSV

1. Sélectionnez **"📁 Fichier CSV"**
2. Préparez votre fichier CSV (voir format ci-dessous)
3. Uploadez le fichier via l'interface
4. Cliquez sur **"🔮 Faire les Prédictions"**
5. Consultez les résultats, statistiques et visualisations
6. Téléchargez les résultats enrichis

## 📊 Format des Données

### Structure du CSV

Le modèle attend **50 features** (colonnes). Voici un exemple de structure :

```csv
Feature_0,Feature_1,Feature_2,...,Feature_49
65,0,80,...,0
72,1,95,...,0
```

### Correspondance des Features Principales

| Feature | Description | Plage Typique |
|---------|-------------|---------------|
| Feature_0 | Âge (années) | 18-100 |
| Feature_1 | Sexe (0=Homme, 1=Femme) | 0 ou 1 |
| Feature_2 | Fréquence Cardiaque (bpm) | 40-200 |
| Feature_3 | Pression Artérielle Systolique | 70-250 |
| Feature_4 | Pression Artérielle Diastolique | 40-150 |
| Feature_5 | Fréquence Respiratoire | 5-50 |
| Feature_6 | SpO2 (%) | 70-100 |
| Feature_7 | Température (°C) | 32-42 |
| Feature_8 | Glucose (mg/dL) | 20-600 |
| Feature_9 | Sodium (mmol/L) | 110-160 |
| Feature_10 | Potassium (mmol/L) | 2.0-7.0 |
| Feature_11 | Créatinine (mg/dL) | 0.1-15.0 |
| Feature_12 | Hémoglobine (g/dL) | 4.0-20.0 |
| Feature_13 | Globules Blancs (K/μL) | 0.5-50.0 |
| Feature_14 | Durée séjour ICU (jours) | 0-100 |
| Feature_15 | Score de Glasgow (GCS) | 3-15 |
| Feature_16 | Ventilation (0=Non, 1=Oui) | 0 ou 1 |
| Feature_17 | Vasopresseurs (0=Non, 1=Oui) | 0 ou 1 |
| Feature_18-49 | Autres features cliniques | Variables |

### Fichier d'exemple

Un fichier d'exemple `sample_input.csv` est fourni avec 4 patients exemples.

## 🧠 Architecture du Modèle

### Caractéristiques Techniques

- **Type** : Ensemble Voting Classifier
- **Composants** :
  - Gradient Boosting (optimisé)
  - Extra Trees Classifier
  - Random Forest (optimisé)
  - Neural Network (MLP)
- **Performance** : 98.82% AUC
- **Features** : 50 variables cliniques
- **Normalisation** : StandardScaler

### Pipeline de Prédiction

```
Données Patient → Normalisation (Scaler) → Modèle Ensemble → Probabilité (0-1) → Classification Risque
```

## 📈 Interprétation des Résultats

### Niveaux de Risque

| Niveau | Score | Couleur | Emoji | Signification |
|--------|-------|---------|-------|---------------|
| **Faible** | 0-33% | 🟢 Vert | 🟢 | Surveillance standard |
| **Modéré** | 33-66% | 🟠 Orange | 🟠 | Surveillance accrue |
| **Élevé** | 66-100% | 🔴 Rouge | 🔴 | Intervention urgente |

### Recommandations Cliniques

L'application génère automatiquement des recommandations selon le niveau de risque :

#### 🟢 Risque Faible (< 33%)
- Surveillance standard
- Continuer le traitement actuel
- Réévaluation régulière

#### 🟠 Risque Modéré (33-66%)
- Surveillance accrue recommandée
- Vérifier les paramètres vitaux fréquemment
- Considérer une consultation spécialisée
- Réévaluer le plan de traitement

#### 🔴 Risque Élevé (> 66%)
- Intervention immédiate nécessaire
- Surveillance continue intensive
- Consultation multidisciplinaire urgente
- Considérer transfert en soins intensifs
- Informer la famille

## 📊 Visualisations Disponibles

### Mode CSV - Analyse Groupée

1. **Statistiques Globales**
   - Nombre total de patients
   - Distribution par niveau de risque

2. **Graphiques**
   - Histogramme des scores de risque
   - Diagramme circulaire de répartition
   - Distribution des probabilités

3. **Tableau Détaillé**
   - Résultats individuels par patient
   - Scores et classifications
   - Données originales

## ⚠️ Avertissements et Limitations

### Important
- ⚠️ **Cet outil est destiné à l'aide à la décision clinique uniquement**
- ⚠️ **Les décisions finales doivent être prises par un professionnel de santé qualifié**
- ⚠️ **Ne pas utiliser comme unique critère de décision**

### Limitations
- Le modèle a été entraîné sur des données MIMIC-IV
- Les performances peuvent varier selon les populations
- Nécessite des données complètes et de qualité
- À valider dans votre contexte clinique spécifique

## 🔧 Dépannage

### L'application ne se lance pas
```bash
# Vérifier l'installation de Streamlit
pip install streamlit --upgrade

# Réinstaller les dépendances
pip install -r requirements.txt --force-reinstall
```

### Erreur "Fichiers du modèle introuvables"
Vérifiez que ces fichiers sont présents :
- `optimized_best_model.pkl`
- `optimized_scaler.pkl`
- `model_info.json`

### Erreur lors de la prédiction
- Vérifiez le format des données d'entrée
- Assurez-vous que toutes les valeurs sont numériques
- Utilisez le fichier `sample_input.csv` comme référence

## 📝 Structure des Fichiers

```
vendredi1Copie/
├── app.py                          # Application Streamlit principale
├── optimized_best_model.pkl        # Modèle entraîné
├── optimized_scaler.pkl            # Scaler pour normalisation
├── model_info.json                 # Métadonnées du modèle
├── requirements.txt                # Dépendances Python
├── sample_input.csv                # Fichier d'exemple
├── README.md                       # Ce fichier
├── model.ipynb                     # Notebook d'entraînement
└── mimic-iv-3.1/                  # Données MIMIC-IV (si disponibles)
```

## 🤝 Support

Pour toute question ou problème :
1. Vérifiez la section Dépannage
2. Consultez les logs de l'application
3. Vérifiez que toutes les dépendances sont installées

## 📄 Licence et Utilisation

- ✅ Utilisation à des fins de recherche et éducation
- ✅ Validation clinique requise avant utilisation en production
- ⚠️ Respect de la confidentialité des données patients (RGPD/HIPAA)

## 🎯 Améliorations Futures

- [ ] Ajout de fonctionnalités d'explication (SHAP values)
- [ ] Support multi-langues
- [ ] API REST pour intégration système
- [ ] Dashboard administrateur
- [ ] Historique des prédictions
- [ ] Export PDF des rapports

---

**Développé avec ❤️ pour l'amélioration des soins en ICU**

*Version : 1.0 | Date : 2025*
