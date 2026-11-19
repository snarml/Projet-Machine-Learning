# %% [markdown]
# # Notebook 06 — Deployment
# **Projet NIDS — UNSW-NB15 — CRISP-DM Phase 6**
#
# Ce notebook montre comment la solution est **mise à disposition** :
# 1. les modèles sauvegardés (joblib) et leur chargement ;
# 2. une **fonction de prédiction** unique qui combine les trois volets (détection, type, anomalie, segment, contre-mesures) ;
# 3. un **seuil à deux niveaux** (autoriser / vérifier / bloquer) et la simulation de son coût ;
# 4. les performances en temps de calcul ;
# 5. le **plan de suivi et de maintenance** (dérive des données, réentraînement).
#
# Le démonstrateur interactif est l'application **Streamlit** : `streamlit run app/app.py`.

# %%
import sys, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.metrics import precision_score, recall_score, confusion_matrix

from nids.preprocessing import load_processed, split_xy, TARGETS, ATTACK_ORDER
from nids.inference import NIDSService

sns.set_theme(style="whitegrid", palette="deep")
FIG = ROOT / "reports" / "figures"; MODELS = ROOT / "models"
def savefig(name): plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
train, val, test = load_processed()

# %% [markdown]
# ## 1. Artefacts sauvegardés

# %%
for f in sorted(MODELS.glob("*")):
    if f.is_file() and f.name != ".gitkeep":
        print(f"{f.name:<32} {f.stat().st_size / 1e6:8.2f} Mo")
card = json.loads((MODELS / "model_card.json").read_text(encoding="utf-8"))
print("\nDétecteur binaire :", card["binary_model"], "| seuil :", round(card["binary_threshold"], 4))
print("Classifieur multiclasse :", card["multiclass_model"])

# %% [markdown]
# ## 2. Seuil à deux niveaux : AUTORISER / VÉRIFIER / BLOQUER
# Bloquer automatiquement un flux légitime est coûteux (service interrompu). On ajoute donc un **second seuil, plus
# élevé**, au-dessus duquel le blocage est automatique ; entre les deux, l'alerte est envoyée à un analyste.
# Le seuil de blocage est choisi **sur la validation** comme le plus petit score garantissant une **précision ≥ 99,5 %**
# (moins de 5 blocages à tort pour 1 000 blocages).

# %%
svc = NIDSService()
X_va, y_va = split_xy(val)
s_va = svc._binary_score(X_va)
cands = np.unique(np.quantile(s_va[s_va >= svc.threshold], np.linspace(0, 1, 300)))
block = next((t for t in cands if precision_score(y_va, s_va >= t) >= 0.995), cands[-1])
card["block_threshold"] = float(block)
(MODELS / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
svc = NIDSService()          # recharge avec le seuil de blocage
print(f"Seuil d'alerte (vérifier) = {svc.threshold:.4f} | seuil de blocage = {block:.4f}")

# %% [markdown]
# ## 3. La fonction de prédiction
# `NIDSService.analyze(flows)` prend des flux **bruts** (format UNSW-NB15) et applique exactement le même nettoyage et
# les mêmes transformations qu'à l'entraînement (pipelines sauvegardés) — aucune étape manuelle.

# %%
def predire(flux: pd.DataFrame, k=3):
    """Fonction de prédiction de démonstration : retourne un résumé lisible par un analyste."""
    res, recs, _ = svc.analyze(flux, k=k)
    res["top_contre_mesures"] = [" | ".join(r["nom"]) for r in recs]
    return res

exemples = pd.concat([test[test["attack_cat"] == c].sample(1, random_state=1) for c in ["Normal", "DoS", "Reconnaissance", "Exploits", "Generic"]])
out = predire(exemples.drop(columns=TARGETS))
out.insert(0, "vraie catégorie", exemples["attack_cat"].values)
out[["vraie catégorie", "score_attaque", "décision", "type_prédit", "anomalie", "segment", "top_contre_mesures"]]

# %% [markdown]
# ## 4. Simulation sur le test complet : coût de la politique à trois niveaux

# %%
X_te, y_te = split_xy(test)
t = time.time()
res_te, _, _ = svc.analyze(X_te, k=3)
dt = time.time() - t
print(f"{len(X_te)} flux analysés en {dt:.1f} s → {dt / len(X_te) * 1000:.3f} ms par flux (tous volets confondus)")
pol = pd.crosstab(res_te["décision"], test["attack_cat"]).reindex(index=["AUTORISER", "VÉRIFIER", "BLOQUER"], columns=ATTACK_ORDER).fillna(0).astype(int)
pol

# %%
C_FN, C_VERIF, C_BLOCK_FP = 10, 0.5, 5      # coûts relatifs (attaque manquée, vérification humaine, blocage à tort)
d = res_te["décision"].values; y = y_te.values
cost = {"Attaques manquées (AUTORISER une attaque)": C_FN * ((d == "AUTORISER") & (y == 1)).sum(),
        "Vérifications humaines (VÉRIFIER)": C_VERIF * (d == "VÉRIFIER").sum(),
        "Blocages à tort (BLOQUER un flux normal)": C_BLOCK_FP * ((d == "BLOQUER") & (y == 0)).sum()}
naive = {"Tout bloquer au-dessus du seuil unique": C_FN * ((~res_te['alerte']) & (y == 1)).sum() + C_BLOCK_FP * ((res_te['alerte']) & (y == 0)).sum(),
         "Tout envoyer en vérification": C_FN * ((~res_te['alerte']) & (y == 1)).sum() + C_VERIF * res_te['alerte'].sum(),
         "Politique à 3 niveaux": sum(cost.values())}
print("Décomposition du coût de la politique à 3 niveaux :", {k: round(v) for k, v in cost.items()})
pd.Series(naive).round(0).to_frame("coût total (test)")

# %%
fig, ax = plt.subplots(figsize=(12, 4.5))
(pol.div(pol.sum(axis=0), axis=1) * 100).T.plot.bar(stacked=True, ax=ax, color=["#5cb85c", "#f0ad4e", "#d9534f"])
ax.set_ylabel("% des flux"); ax.set_title("Décision du système par catégorie réelle (test)"); plt.xticks(rotation=30)
plt.tight_layout(); savefig("06_politique_decision"); plt.show()

# %% [markdown]
# ## 5. Plan de suivi et de maintenance (monitoring)
# ### 5.1 Détection de dérive des données
# En production, le trafic évolue (nouvelles applications, nouvelles attaques). On compare régulièrement la distribution
# des variables du trafic récent à celle du train avec le **test de Kolmogorov-Smirnov** et l'indice **PSI**
# (Population Stability Index : < 0,1 stable ; 0,1-0,25 à surveiller ; > 0,25 dérive forte).
# Démonstration : le « trafic récent » est ici simulé par le jeu de test.

# %%
def psi(ref, cur, bins=10):
    q = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(q) < 3: return 0.0
    r = np.histogram(ref, q)[0] / len(ref) + 1e-4; c = np.histogram(np.clip(cur, q[0], q[-1]), q)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))

num = train.select_dtypes("number").columns.drop("label")
drift = pd.DataFrame({"KS": [ks_2samp(train[c], test[c]).statistic for c in num],
                      "PSI": [psi(train[c].values, test[c].values) for c in num]}, index=num).sort_values("PSI", ascending=False)
drift["statut"] = pd.cut(drift["PSI"], [-1, 0.1, 0.25, 99], labels=["stable", "à surveiller", "dérive forte"])
print(drift["statut"].value_counts().to_dict())
drift.head(10).round(3)

# %% [markdown]
# ### 5.2 Plan de maintenance
#
# | Élément surveillé | Indicateur | Fréquence | Seuil d'action | Action |
# |---|---|---|---|---|
# | Dérive des variables | PSI / KS par variable | Quotidienne | PSI > 0,25 sur une variable importante | Analyse, réentraînement si confirmée |
# | Volume d'alertes | Nb d'alertes / heure | Temps réel | ± 3 écarts-types vs historique | Vérifier une attaque massive ou un bug de collecte |
# | Qualité de détection | Rappel et FPR sur les alertes validées par les analystes | Hebdomadaire | Rappel < 95 % ou FPR > 10 % | Réajuster le seuil sur des données récentes étiquetées |
# | Anomalies non expliquées | Flux en « démarrage à froid » (volet C) | Hebdomadaire | Hausse inhabituelle | Étudier une nouvelle famille d'attaque, enrichir la base de connaissances |
# | Modèles | Version, date, métriques (model_card.json) | À chaque mise à jour | — | Traçabilité, retour arrière possible |
# | Réentraînement | Nouveau train = ancien + flux étiquetés récents | Mensuel (ou sur alerte de dérive) | Nouveau modèle meilleur sur un test récent | Déploiement après validation (A/B ou shadow mode) |
#
# **Boucle de rétroaction :** chaque alerte « VÉRIFIER » traitée par un analyste devient une **donnée étiquetée** qui
# alimente le prochain réentraînement, et chaque contre-mesure réellement appliquée pourrait, à terme, permettre un
# **filtrage collaboratif** (historique analyste × contre-mesure) pour le volet C.
#
# **Limites à garder en tête :** dataset de laboratoire (2015), artefact TTL, attaques modernes absentes → un déploiement
# réel commencerait en **mode observation (shadow mode)**, sans blocage automatique, pour calibrer les seuils sur le trafic
# réel de l'organisation.

# %%
from nids.preprocessing import save_results
save_results("deployment", {"alert": svc.threshold, "block": float(block), "latency": dt / len(X_te) * 1000,
                            "policy": {k: {c: int(v) for c, v in row.items()} for k, row in pol.iterrows()},
                            "cost": {k: float(v) for k, v in naive.items()},
                            "drift": drift["statut"].value_counts().to_dict()})

# %% [markdown]
# ## Synthèse du déploiement
# - **Fonction de prédiction unique** (`NIDSService.analyze`) : flux brut → décision, score, type d'attaque, anomalie,
#   segment, techniques MITRE et contre-mesures, en **moins de 1 ms par flux** pour l'ensemble des volets.
# - **Politique à trois niveaux** (seuil d'alerte 0,63, seuil de blocage 0,93) : sur le test, seuls **469 flux normaux sur
#   37 000 (1,3 %)** sont bloqués à tort ; la plupart des cas ambigus partent en vérification humaine. Son coût simulé
#   (≈ 21 800) est **deux fois plus faible** que « tout bloquer au-dessus d'un seuil unique » (≈ 45 400) ou « tout vérifier » (≈ 39 000).
# - **Monitoring** : 16 variables présentent une dérive forte entre le train et le test (PSI > 0,25), ce qui confirme le
#   diagnostic du volet A et la nécessité d'un démarrage en mode observation, avec recalibrage des seuils sur le trafic réel.
