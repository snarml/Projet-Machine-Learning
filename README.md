# Détection d'intrusions réseau (NIDS) par Machine Learning — UNSW-NB15

Projet du module **Advanced Machine Learning** (sujet C1 du cahier des charges), réalisé selon la démarche **CRISP-DM**.

> **Problématique :** comment distinguer automatiquement le trafic légitime des attaques, regrouper les
> comportements réseau et aider l'analyste SOC à choisir une contre-mesure ?

## Résultats principaux
| Volet | Résultat (test officiel) |
|---|---|
| A — Détection binaire (Random Forest) | **96,9 %** des attaques détectées, AUC **0,985**, 0,003 ms/flux, 17 % de fausses alertes (dérive train/test expliquée) |
| A — Multiclasse (Random Forest) | F1 macro 0,50 (Generic 0,99, Reconnaissance 0,86) |
| A — Régression (AA4) | R² 0,96 à 0,998 pour le volume de réponse normal |
| B — Clustering | K-Means k = 9 (silhouette 0,40) ; DBSCAN entraîné sur le trafic bénin : AUC 0,90 en détection d'anomalies |
| C — Recommandation | Contre-mesures MITRE ATT&CK : Precision@3 = 0,70, nDCG@5 = 0,74 |
| Déploiement | Application Streamlit, politique autoriser / vérifier / bloquer, < 1 ms/flux |

## Livrables
| Livrable | Emplacement |
|---|---|
| Notebooks commentés (un par phase/volet) | `notebooks/01_…` à `notebooks/06_…` |
| Rapport (25 pages, structuré CRISP-DM) | `reports/Rapport_Projet_NIDS.docx` (+ `.pdf`) |
| Présentation de soutenance (17 diapositives, avec notes) | `presentation/Soutenance_NIDS.pptx` (+ `.pdf`) |
| Démonstrateur | `app/app.py` (Streamlit) |
| Code réutilisable | `nids/` (préparation, recommandation, inférence) |

## Organisation du projet
```
├── data/
│   ├── raw/                 # données brutes (téléchargées, non versionnées)
│   ├── processed/           # train / val / test préparés (générés par le notebook 02)
│   └── knowledge/           # base de connaissances MITRE ATT&CK + contre-mesures (volet C)
├── notebooks/
│   ├── src/                                # sources des notebooks (format .py « percent »)
│   ├── 01_business_data_understanding.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_supervised_volet_A.ipynb
│   ├── 03b_regression_AA4.ipynb
│   ├── 04_unsupervised_volet_B.ipynb
│   ├── 05_recommendation_volet_C.ipynb
│   └── 06_deployment.ipynb
├── nids/                    # preprocessing.py, recommender.py, inference.py
├── models/                  # pipelines sauvegardés (joblib, non versionnés) + model_card.json
├── app/app.py               # application Streamlit
├── reports/                 # rapport, figures, résultats chiffrés
├── presentation/            # support de soutenance
└── tools/                   # scripts utilitaires (téléchargement, exécution des notebooks, génération)
```

## Installation et exécution
```bash
pip install -r requirements.txt
python tools/download_data.py
```
Puis exécuter les notebooks **dans l'ordre** (01 → 06) dans VS Code (extension Jupyter), ou en ligne de commande :
```bash
python tools/run_notebook.py notebooks/02_data_preparation.ipynb
```
Le notebook 03 prend environ 20 minutes (recherche d'hyperparamètres). Les fichiers de modèles (> 100 Mo) ne sont pas
versionnés : ils sont recréés par les notebooks 02 à 06.

Lancer le démonstrateur :
```bash
streamlit run app/app.py
```

Régénérer le rapport et la présentation (après exécution des notebooks) :
```bash
python reports/build_report.py
python presentation/build_presentation.py
```

## Dataset
**UNSW-NB15** (Australian Centre for Cyber Security, 2015) — découpage officiel : 175 341 flux d'apprentissage,
82 332 flux de test, 42 caractéristiques + `label` + `attack_cat` (9 catégories d'attaques).
Référence : N. Moustafa, J. Slay, *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, MilCIS 2015.
Usage académique, conformément à la licence du dataset.

## Avancement
| Phase CRISP-DM | Statut |
|---|---|
| 1. Business Understanding | ✅ |
| 2. Data Understanding | ✅ |
| 3. Data Preparation | ✅ |
| 4. Modeling (Volets A, B, C) | ✅ |
| 5. Evaluation | ✅ |
| 6. Deployment | ✅ |

## Déclaration d'usage de l'IA générative
Conformément au cahier des charges, l'usage d'outils d'IA générative pour l'aide à la programmation est déclaré.
Chaque membre de l'équipe doit pouvoir expliquer chaque choix de modélisation en soutenance.
