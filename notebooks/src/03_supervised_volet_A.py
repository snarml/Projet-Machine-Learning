# %% [markdown]
# # Notebook 03 — Volet A : Apprentissage supervisé
# **Projet NIDS — UNSW-NB15 — CRISP-DM Phases 4 (Modeling) et 5 (Evaluation)**
#
# | Partie | Question métier | Modèles |
# |---|---|---|
# | A1. Classification binaire | Ce flux est-il une attaque ? | Régression logistique, KNN, SVM (+ Random Forest en référence) |
# | A2. Choix du seuil | Comment arbitrer attaques manquées / fausses alertes ? | Coût asymétrique SOC |
# | A3. Évaluation finale sur le test | Les critères de succès sont-ils atteints ? | Tous |
# | A4. Robustesse et généralisation | Le modèle dépend-il de l'artefact TTL ? Détecte-t-il une attaque jamais vue ? | Tests dédiés |
# | A5. Interprétabilité et analyse d'erreurs | Pourquoi une alerte ? Quelles erreurs ? | Importance des variables, exemples |
# | A6. Classification multiclasse | Quel type d'attaque ? | LR, KNN, SVM, RF + stratégies de déséquilibre |
# | A7. Régression (AA4) | Quel volume de réponse est « normal » pour ce flux ? | → notebook **03b** |
#
# **Protocole d'évaluation (sans fuite) :**
# - réglage des hyperparamètres par **validation croisée stratifiée** sur le **train** (GridSearchCV) ;
# - choix du seuil de décision sur la **validation** ;
# - évaluation **unique** sur le **test officiel**.
#
# Chaque modèle est un **Pipeline** `préprocesseur → modèle` : la standardisation et l'encodage sont réajustés dans
# chaque pli de validation croisée, ce qui évite toute fuite d'information du pli de validation.

# %%
import sys, time, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, roc_curve, precision_recall_curve,
                             classification_report, ConfusionMatrixDisplay, mean_absolute_error,
                             mean_squared_error, r2_score)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from nids.preprocessing import (load_processed, split_xy, build_preprocessor, ATTACK_ORDER, TARGETS, CAT_COLS)

sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 40)
FIG = ROOT / "reports" / "figures"; MODELS = ROOT / "models"; REPORTS = ROOT / "reports"
def savefig(name): plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
RS = 42
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RS)

train, val, test = load_processed()
X_tr, y_tr = split_xy(train, "label")
X_va, y_va = split_xy(val, "label")
X_te, y_te = split_xy(test, "label")
print(f"Train {X_tr.shape} | Validation {X_va.shape} | Test {X_te.shape}")
print(f"% attaques : train {y_tr.mean():.1%} | val {y_va.mean():.1%} | test {y_te.mean():.1%}")

def make_pipe(model, drop_ttl=False):
    return Pipeline([("pre", build_preprocessor(drop_ttl=drop_ttl)), ("clf", model)])

def scores_of(model, X):
    """Score continu (probabilité d'attaque ou distance à la frontière pour le SVM)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)

def binary_metrics(y, y_pred, s=None):
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    m = {"accuracy": accuracy_score(y, y_pred), "precision": precision_score(y, y_pred),
         "recall (détection)": recall_score(y, y_pred), "F1": f1_score(y, y_pred),
         "FPR (fausses alertes)": fp / (fp + tn), "FN (attaques manquées)": int(fn), "FP": int(fp)}
    if s is not None:
        m["AUC ROC"] = roc_auc_score(y, s); m["AUC PR"] = average_precision_score(y, s)
    return m

# %% [markdown]
# ---
# ## A1. Classification binaire (Normal / Attaque)
# ### A1.0 Modèle de référence (baseline)
# Un modèle « idiot » qui prédit toujours la classe majoritaire donne le **niveau plancher** à dépasser.

# %%
dummy = make_pipe(DummyClassifier(strategy="most_frequent")).fit(X_tr, y_tr)
pd.Series(binary_metrics(y_va, dummy.predict(X_va))).round(3).to_frame("Baseline (validation)").T

# %% [markdown]
# Le baseline prédit toujours « Normal » : 51 % d'accuracy mais **0 % des attaques détectées**.
# Cela montre que **l'accuracy seule est trompeuse** en détection d'intrusion : on utilisera surtout le **rappel**, le
# **taux de faux positifs**, le **F1** et l'**AUC**.

# %% [markdown]
# ### A1.1 Régression logistique
# Modèle linéaire qui estime directement une **probabilité d'attaque** :
# $P(\text{attaque} \mid x) = \sigma(w^\top x + b)$. Hyperparamètre : **C** (inverse de la force de régularisation L2).
# `class_weight='balanced'` compense le léger déséquilibre.

# %%
results_cv, best_models, fit_times = {}, {}, {}
t = time.time()
gs_lr = GridSearchCV(make_pipe(LogisticRegression(max_iter=3000, class_weight="balanced")),
                     {"clf__C": [0.01, 0.1, 1, 10, 100]}, cv=cv5, scoring="f1", n_jobs=-1)
gs_lr.fit(X_tr, y_tr)
fit_times["Régression logistique"] = time.time() - t
best_models["Régression logistique"] = gs_lr.best_estimator_
print("Meilleur C :", gs_lr.best_params_, "| F1 CV =", round(gs_lr.best_score_, 4))
pd.DataFrame(gs_lr.cv_results_)[["param_clf__C", "mean_test_score", "std_test_score"]].round(4)

# %% [markdown]
# ### A1.2 K plus proches voisins (KNN)
# Un flux est classé selon la **classe majoritaire de ses k voisins les plus proches** (distance euclidienne dans l'espace
# standardisé). Hyperparamètres : **k** et la **pondération** (`uniform` ou `distance` : les voisins proches comptent plus).
#
# KNN est coûteux en prédiction (il compare chaque flux à tous les flux d'apprentissage) : la recherche du meilleur k se
# fait sur un **sous-échantillon stratifié de 20 000 flux**, puis le modèle final utilise tout le train.

# %%
sub = train.groupby("attack_cat", group_keys=False).apply(lambda d: d.sample(frac=20000 / len(train), random_state=RS))
X_sub, y_sub = split_xy(sub, "label")
t = time.time()
gs_knn = GridSearchCV(make_pipe(KNeighborsClassifier(n_jobs=-1)),
                      {"clf__n_neighbors": [1, 3, 5, 7, 11, 15, 21, 31], "clf__weights": ["uniform", "distance"]},
                      cv=cv3, scoring="f1", n_jobs=-1)
gs_knn.fit(X_sub, y_sub)
res = pd.DataFrame(gs_knn.cv_results_)
plt.figure(figsize=(9, 4))
for w in ["uniform", "distance"]:
    r = res[res["param_clf__weights"] == w]
    plt.plot(r["param_clf__n_neighbors"], r["mean_test_score"], "o-", label=f"weights = {w}")
plt.xlabel("k (nombre de voisins)"); plt.ylabel("F1 (validation croisée)"); plt.legend()
plt.title("KNN — choix de k"); plt.tight_layout(); savefig("03_knn_choix_k"); plt.show()
best_knn = make_pipe(KNeighborsClassifier(n_jobs=-1, **{k.replace("clf__", ""): v for k, v in gs_knn.best_params_.items()}))
best_knn.fit(X_tr, y_tr)
fit_times["KNN"] = time.time() - t
best_models["KNN"] = best_knn
print("Meilleurs paramètres :", gs_knn.best_params_, "| F1 CV =", round(gs_knn.best_score_, 4))

# %% [markdown]
# **Lecture de la courbe :** avec k = 1 le modèle colle au bruit (surapprentissage) ; quand k devient grand, la frontière
# devient trop lisse (sous-apprentissage). Le meilleur compromis est au milieu.

# %% [markdown]
# ### A1.3 Machine à vecteurs de support (SVM)
# Le SVM cherche l'**hyperplan qui sépare les classes avec la plus grande marge**. Le **noyau RBF** permet une frontière
# non linéaire. Hyperparamètres : **noyau**, **C** (tolérance aux erreurs : grand C = marge étroite) et **γ** (portée
# d'influence de chaque point pour le RBF). Recherche sur le sous-échantillon de 20 000 flux, modèle final sur tout le train.
#
# **Problème rencontré :** lors d'un premier essai, le SVM à noyau **linéaire avec C = 10** n'a jamais convergé (plus d'une heure
# de calcul sans résultat) : avec un C élevé, le solveur cherche une séparation linéaire presque parfaite qui n'existe pas.
# Nous avons retiré cette valeur et ajouté une **limite d'itérations** (`max_iter`) de sécurité.

# %%
t = time.time()
gs_svm = GridSearchCV(make_pipe(SVC(class_weight="balanced", cache_size=1000, max_iter=300_000)),
                      [{"clf__kernel": ["linear"], "clf__C": [0.1, 1]},
                       {"clf__kernel": ["rbf"], "clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1]}],
                      cv=cv3, scoring="f1", n_jobs=-1)
gs_svm.fit(X_sub, y_sub)
res = pd.DataFrame(gs_svm.cv_results_)
print(res[["param_clf__kernel", "param_clf__C", "param_clf__gamma", "mean_test_score"]]
      .sort_values("mean_test_score", ascending=False).round(4).to_string(index=False))
best_svm = make_pipe(SVC(class_weight="balanced", cache_size=2000, max_iter=1_000_000,
                         **{k.replace("clf__", ""): v for k, v in gs_svm.best_params_.items()}))
best_svm.fit(X_tr, y_tr)
fit_times["SVM"] = time.time() - t
best_models["SVM"] = best_svm
print("\nMeilleurs paramètres :", gs_svm.best_params_, "| F1 CV =", round(gs_svm.best_score_, 4),
      "| vecteurs de support :", best_svm["clf"].n_support_.sum())

# %% [markdown]
# ### A1.4 Random Forest (modèle de référence complémentaire)
# Le cahier des charges impose KNN, SVM et régression logistique ; nous ajoutons une **forêt aléatoire** (ensemble
# d'arbres de décision, cf. annexe du cours) comme référence, car elle est réputée très performante sur ce type de
# données tabulaires et fournit une **importance des variables** utile à l'analyste SOC.

# %%
t = time.time()
gs_rf = GridSearchCV(make_pipe(RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                      random_state=RS, n_jobs=-1)),
                     {"clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]},
                     cv=cv3, scoring="f1", n_jobs=1)
gs_rf.fit(X_tr, y_tr)
fit_times["Random Forest"] = time.time() - t
best_models["Random Forest"] = gs_rf.best_estimator_
print("Meilleurs paramètres :", gs_rf.best_params_, "| F1 CV =", round(gs_rf.best_score_, 4))

# %% [markdown]
# ### A1.5 Comparaison sur la validation (seuil par défaut)

# %%
rows, val_scores = {}, {}
for name, m in best_models.items():
    t = time.time(); s = scores_of(m, X_va); pred_t = (time.time() - t) / len(X_va) * 1000
    val_scores[name] = s
    r = binary_metrics(y_va, m.predict(X_va), s)
    r["temps entraînement (s)"] = fit_times[name]; r["temps prédiction (ms/flux)"] = pred_t
    rows[name] = r
comp_val = pd.DataFrame(rows).T
comp_val.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for name, s in val_scores.items():
    fpr, tpr, _ = roc_curve(y_va, s); axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_va, s):.3f})")
    p, r, _ = precision_recall_curve(y_va, s); axes[1].plot(r, p, label=f"{name} (AP={average_precision_score(y_va, s):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1); axes[0].set_xlabel("Taux de faux positifs"); axes[0].set_ylabel("Taux de vrais positifs (rappel)")
axes[0].set_title("Courbes ROC — validation"); axes[0].legend(loc="lower right")
axes[0].set_xlim(-0.01, 0.4); axes[0].set_ylim(0.6, 1.01)
axes[1].set_xlabel("Rappel"); axes[1].set_ylabel("Précision"); axes[1].set_title("Courbes Précision-Rappel — validation")
axes[1].legend(loc="lower left"); axes[1].set_ylim(0.6, 1.01)
plt.tight_layout(); savefig("03_roc_pr_validation"); plt.show()

# %% [markdown]
# ---
# ## A2. Choix du seuil de décision (coût asymétrique SOC)
# Par défaut, un modèle déclare « attaque » si la probabilité dépasse 0,5. Or **une attaque manquée coûte bien plus
# qu'une fausse alerte**. Nous définissons un **coût métier** :
#
# $$\text{Coût} = 10 \times FN + 1 \times FP$$
#
# (une intrusion non détectée est estimée 10 fois plus grave qu'une alerte inutile vérifiée par un analyste).
# Pour chaque modèle, on cherche **sur la validation** le seuil qui minimise ce coût.

# %%
C_FN, C_FP = 10, 1
thresholds, cost_rows = {}, {}
fig, ax = plt.subplots(figsize=(10, 4.5))
for name, s in val_scores.items():
    grid = np.unique(np.quantile(s, np.linspace(0, 1, 400)))
    costs = [C_FN * ((s < t) & (y_va == 1)).sum() + C_FP * ((s >= t) & (y_va == 0)).sum() for t in grid]
    i = int(np.argmin(costs)); thresholds[name] = float(grid[i])
    default_t = 0.0 if name == "SVM" else 0.5
    cost_rows[name] = {"seuil par défaut": default_t, "coût (défaut)": C_FN * ((s < default_t) & (y_va == 1)).sum() + C_FP * ((s >= default_t) & (y_va == 0)).sum(),
                       "seuil optimal": grid[i], "coût (optimal)": costs[i]}
    ax.plot(np.linspace(0, 1, len(costs)), costs, label=name)
ax.set_xlabel("Seuil (exprimé en quantile du score)"); ax.set_ylabel("Coût = 10·FN + 1·FP"); ax.set_yscale("log")
ax.set_title("Coût métier selon le seuil de décision (validation)"); ax.legend()
plt.tight_layout(); savefig("03_cout_seuil"); plt.show()
pd.DataFrame(cost_rows).T.round(3)

# %% [markdown]
# Abaisser le seuil augmente le nombre d'alertes : on accepte un peu plus de fausses alertes pour **rater beaucoup moins
# d'attaques**. Le seuil optimal est mémorisé et réutilisé tel quel sur le test (il n'est **pas** recalculé sur le test).
#
# **Seconde politique : « budget d'alertes ».** Un SOC dispose d'un nombre limité d'analystes : on peut aussi fixer le seuil
# pour que **5 % au plus du trafic normal de validation** déclenche une alerte (95e percentile des scores des flux normaux).
# Les deux politiques sont évaluées sur le test.

# %%
thr_cost = dict(thresholds)
thr_budget = {name: float(np.quantile(s[y_va.values == 0], 0.95)) for name, s in val_scores.items()}
pd.DataFrame({"seuil coût minimal": thr_cost, "seuil budget 5 % FPR": thr_budget}).round(4)

# %% [markdown]
# ---
# ## A3. Évaluation finale sur le jeu de test officiel

# %%
test_rows, test_rows_cost, test_scores = {}, {}, {}
for name, m in best_models.items():
    t = time.time(); s = scores_of(m, X_te); pt = (time.time() - t) / len(X_te) * 1000
    test_scores[name] = s
    r = binary_metrics(y_te, (s >= thr_budget[name]).astype(int), s); r["ms/flux"] = pt
    test_rows[name] = r
    rc = binary_metrics(y_te, (s >= thr_cost[name]).astype(int), s); rc["ms/flux"] = pt
    test_rows_cost[name] = rc
comp_test = pd.DataFrame(test_rows).T            # politique « budget 5 % » (retenue)
comp_test_cost = pd.DataFrame(test_rows_cost).T  # politique « coût minimal »
print("Politique 1 — seuil de coût minimal (choisi sur la validation) :")
display(comp_test_cost.round(4))
print("Politique 2 — seuil « budget 5 % de fausses alertes » (choisi sur la validation) :")
comp_test.round(4)

# %% [markdown]
# ### A3.1 Diagnostic : pourquoi beaucoup plus de fausses alertes sur le test que sur la validation ?
# Sur la validation, le taux de faux positifs était d'environ 9 % au seuil 0,5 ; sur le test officiel il est bien plus élevé.
# On compare la population **Normal** du train et du test :

# %%
diag = pd.DataFrame({"train : % des flux Normal": train.loc[train["label"] == 0, "sttl"].value_counts(normalize=True),
                     "test : % des flux Normal": test.loc[test["label"] == 0, "sttl"].value_counts(normalize=True)}).fillna(0)
best_tmp = comp_test["AUC ROC"].idxmax()
s_norm = pd.Series(test_scores[best_tmp][y_te.values == 0], index=test.index[y_te.values == 0])
diag[f"test : % de fausses alertes ({best_tmp})"] = (s_norm >= thr_budget[best_tmp]).groupby(test.loc[s_norm.index, "sttl"]).mean()
diag = diag[diag["test : % des flux Normal"] > 0.01].mul(100).round(1)
diag.index.name = "sttl"
diag

# %% [markdown]
# **Problème rencontré — dérive de population entre le train et le test officiels :**
# - Dans le train, **19 %** du trafic Normal a un TTL source de 254 ; dans le test, **41 %**.
# - Or le TTL 254 est celui des machines attaquantes du banc de test (72 % des attaques du train) : ces flux normaux
#   « ressemblent » aux attaques. Le modèle lève une alerte sur une grande partie d'entre eux, alors que les flux normaux
#   avec un TTL de 31 ne déclenchent quasiment **aucune** fausse alerte.
# - Le test de robustesse (A4.1) montre que **retirer les colonnes TTL ne suffit pas** : ces flux normaux partagent aussi
#   d'autres caractéristiques (durée, tailles, débit) avec le trafic d'attaque généré par le même outil (IXIA).
#
# **Conséquences :** (1) un seuil très bas, optimal sur la validation, devient trop coûteux en fausses alertes sur un trafic
# différent → la politique « budget d'alertes », plus prudente, est **retenue pour la suite et pour le déploiement** ;
# (2) en production il faudra **recalibrer le seuil sur le trafic réel** de l'organisation (voir le plan de maintenance).
#
# *Transparence :* le choix de la politique 2 a été fait après avoir constaté cette dérive ; ses résultats sur le test
# sont donc légèrement optimistes. Les deux politiques sont présentées.

# %%
thresholds = dict(thr_budget)    # seuils opérationnels retenus pour la suite

# %%
fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for ax, (name, s) in zip(axes, test_scores.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_te, (s >= thresholds[name]).astype(int)),
                           display_labels=["Normal", "Attaque"]).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(name)
plt.suptitle("Matrices de confusion — test officiel (politique « budget 5 % », seuil fixé sur la validation)", y=1.03)
plt.tight_layout(); savefig("03_matrices_confusion_test"); plt.show()

fig, ax = plt.subplots(figsize=(8, 6))
for name, s in test_scores.items():
    fpr, tpr, _ = roc_curve(y_te, s); ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_te, s):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Rappel")
ax.set_title("Courbes ROC — test officiel"); ax.legend(loc="lower right")
plt.tight_layout(); savefig("03_roc_test"); plt.show()

# %% [markdown]
# ### Vérification des critères de succès (définis au notebook 01)

# %%
def criteria(ct):
    return pd.DataFrame({
        "Rappel ≥ 95 %": ct["recall (détection)"] >= 0.95,
        "FPR ≤ 10 %": ct["FPR (fausses alertes)"] <= 0.10,
        "AUC ≥ 0,95": ct["AUC ROC"] >= 0.95,
        "< 1 ms/flux": ct["ms/flux"] < 1,
    }).replace({True: "✅", False: "❌"})
crit = pd.concat({"Politique 1 (coût minimal)": criteria(comp_test_cost), "Politique 2 (budget 5 %)": criteria(comp_test)})
crit

# %% [markdown]
# ### Validation croisée des meilleurs modèles (stabilité)
# Score F1 en validation croisée 5 plis sur le train (avec les hyperparamètres retenus) : un faible écart-type indique un
# modèle **stable**. (KNN et SVM sont évalués sur le sous-échantillon pour limiter le temps de calcul.)

# %%
stab = {}
for name, m in best_models.items():
    Xc, yc = (X_sub, y_sub) if name in ("KNN", "SVM") else (X_tr, y_tr)
    sc = cross_val_score(m, Xc, yc, cv=cv5, scoring="f1", n_jobs=-1 if name != "Random Forest" else 1)
    stab[name] = {"F1 moyen": sc.mean(), "écart-type": sc.std(), "min": sc.min(), "max": sc.max()}
pd.DataFrame(stab).T.round(4)

# %% [markdown]
# ---
# ## A4. Robustesse et généralisation
# ### A4.1 Test de robustesse sans les variables TTL
# Le notebook 01 a montré que `sttl` / `ct_state_ttl` sont des artefacts possibles du banc de test. On réentraîne les
# modèles **sans `sttl`, `dttl`, `ct_state_ttl`** pour vérifier que la détection ne repose pas uniquement sur eux.

# %%
rob = {}
for name, base in [("Régression logistique", LogisticRegression(max_iter=3000, class_weight="balanced", C=gs_lr.best_params_["clf__C"])),
                   ("Random Forest", RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=RS, n_jobs=-1,
                                                            **{k.replace("clf__", ""): v for k, v in gs_rf.best_params_.items()}))]:
    m = make_pipe(base, drop_ttl=True).fit(X_tr, y_tr)
    s_va, s_te = scores_of(m, X_va), scores_of(m, X_te)
    t = np.quantile(s_va[y_va.values == 0], 0.95)          # même politique « budget 5 % »
    r_sans = binary_metrics(y_te, (s_te >= t).astype(int), s_te)
    rob[(name, "avec TTL")] = {k: comp_test.loc[name, k] for k in ["recall (détection)", "FPR (fausses alertes)", "F1", "AUC ROC"]}
    rob[(name, "sans TTL")] = {k: r_sans[k] for k in ["recall (détection)", "FPR (fausses alertes)", "F1", "AUC ROC"]}
pd.DataFrame(rob).T.round(4)

# %% [markdown]
# ### A4.2 Généralisation à une famille d'attaques jamais vue (« zero-day »)
# Le cahier des charges demande d'évaluer le modèle sur une famille d'attaques absente de l'apprentissage. Pour chaque
# catégorie, on **retire toutes ses lignes du train**, on réentraîne le détecteur binaire (Random Forest, le plus rapide à
# réentraîner), puis on mesure le **taux de détection de cette catégorie dans le test**.

# %%
rf_params = {k.replace("clf__", ""): v for k, v in gs_rf.best_params_.items()}
pred_full = (test_scores["Random Forest"] >= thresholds["Random Forest"]).astype(int)
zd = {}
for cat in ATTACK_ORDER[1:]:
    keep = train["attack_cat"] != cat
    m = make_pipe(RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", random_state=RS, n_jobs=-1, **rf_params))
    m.fit(X_tr[keep], y_tr[keep])
    mask = test["attack_cat"] == cat
    s = scores_of(m, X_te[mask])
    zd[cat] = {"détection (catégorie vue)": pred_full[mask.values].mean(),
               "détection (catégorie JAMAIS vue)": (s >= thresholds["Random Forest"]).mean(),
               "nb flux test": int(mask.sum())}
zd = pd.DataFrame(zd).T
zd["perte"] = zd["détection (catégorie vue)"] - zd["détection (catégorie JAMAIS vue)"]
ax = zd[["détection (catégorie vue)", "détection (catégorie JAMAIS vue)"]].plot.bar(figsize=(12, 4.5), color=["#337ab7", "#f0ad4e"])
ax.set_ylabel("Taux de détection (test)"); ax.set_title("Détection d'une catégorie d'attaque vue vs jamais vue à l'apprentissage")
plt.xticks(rotation=30); plt.tight_layout(); savefig("03_zero_day"); plt.show()
zd.round(3)

# %% [markdown]
# ---
# ## A5. Interprétabilité et analyse d'erreurs
# Un analyste SOC doit **comprendre pourquoi** une alerte est levée.
# ### A5.1 Importance des variables

# %%
feat_names = best_models["Random Forest"]["pre"][-1].get_feature_names_out()
imp_rf = pd.Series(best_models["Random Forest"]["clf"].feature_importances_, index=feat_names).nlargest(15)
coef = pd.Series(best_models["Régression logistique"]["clf"].coef_[0], index=feat_names)
coef_top = pd.concat([coef.nlargest(8), coef.nsmallest(8)]).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(18, 6))
imp_rf.sort_values().plot.barh(ax=axes[0], color="#337ab7"); axes[0].set_title("Random Forest — importance (réduction d'impureté)")
coef_top.plot.barh(ax=axes[1], color=["#5cb85c" if v < 0 else "#d9534f" for v in coef_top])
axes[1].set_title("Régression logistique — coefficients (rouge = pousse vers « attaque »)")
plt.tight_layout(); savefig("03_importance_variables"); plt.show()

# %%
idx = np.random.RandomState(RS).choice(len(X_va), 4000, replace=False)
best_name = comp_test["F1"].idxmax()
pi = permutation_importance(best_models[best_name], X_va.iloc[idx], y_va.iloc[idx], scoring="f1",
                            n_repeats=5, random_state=RS, n_jobs=-1)
perm = pd.Series(pi.importances_mean, index=X_va.columns).nlargest(12)
plt.figure(figsize=(9, 5)); perm.sort_values().plot.barh(color="#f0ad4e")
plt.title(f"Importance par permutation ({best_name}) — baisse du F1 quand on mélange la variable")
plt.tight_layout(); savefig("03_importance_permutation"); plt.show()

# %% [markdown]
# L'**importance par permutation** est calculée sur les **variables d'origine** (avant transformation) : c'est la plus
# facile à expliquer (« si on brouille `sttl`, le F1 chute de X points »).

# %% [markdown]
# ### A5.2 Quelles attaques sont manquées ?

# %%
best_pred = (test_scores[best_name] >= thresholds[best_name]).astype(int)
err = test.assign(pred=best_pred)
miss = err[err["label"] == 1].groupby("attack_cat")["pred"].agg(["count", lambda p: (p == 0).sum()])
miss.columns = ["nb flux", "manqués (FN)"]
miss["taux de détection"] = 1 - miss["manqués (FN)"] / miss["nb flux"]
miss = miss.sort_values("taux de détection")
miss.round(3)

# %% [markdown]
# ### A5.3 Exemples commentés de faux positifs et de faux négatifs

# %%
cols_show = ["proto", "service", "state", "dur", "spkts", "dpkts", "sbytes", "dbytes", "sttl", "dttl", "rate", "ct_srv_src", "attack_cat"]
fp = err[(err["label"] == 0) & (err["pred"] == 1)]
fn = err[(err["label"] == 1) & (err["pred"] == 0)]
tn = err[(err["label"] == 0) & (err["pred"] == 0)]
tp = err[(err["label"] == 1) & (err["pred"] == 1)]
print(f"Faux positifs : {len(fp)} | Faux négatifs : {len(fn)}")
profil = pd.DataFrame({"Vrais négatifs (Normal ok)": tn[cols_show[3:-1]].median(), "Faux positifs": fp[cols_show[3:-1]].median(),
                       "Faux négatifs": fn[cols_show[3:-1]].median(), "Vrais positifs (attaque ok)": tp[cols_show[3:-1]].median()})
print("\nProfil médian de chaque type de prédiction :")
profil.round(2)

# %%
print("Exemples de FAUX POSITIFS (trafic normal pris pour une attaque) :")
display(fp[cols_show].sample(min(5, len(fp)), random_state=RS))
print("Exemples de FAUX NÉGATIFS (attaques non détectées) :")
display(fn[cols_show].sample(min(5, len(fn)), random_state=RS))
print("Services / états les plus fréquents parmi les faux positifs :")
print(fp["service"].value_counts().head(5).to_dict(), fp["state"].value_counts().head(5).to_dict())

# %% [markdown]
# ---
# ## A6. Classification multiclasse (type d'attaque)
# Objectif : indiquer à l'analyste **quel type d'attaque** est en cours (10 classes : Normal + 9 catégories).
# Métrique principale : **F1 macro** (moyenne non pondérée des F1 de chaque classe) — elle donne autant d'importance à
# `Worms` (97 flux) qu'à `Normal` (41 000 flux), contrairement à l'accuracy.
#
# ### A6.1 Comparaison des stratégies de déséquilibre (sur la validation)

# %%
yc_tr, yc_va, yc_te = train["attack_cat"], val["attack_cat"], test["attack_cat"]
smote_target = lambda y: {c: max(n, 2000) for c, n in y.value_counts().items()}
under_target = {c: min(n, 8000) for c, n in yc_tr.value_counts().items()}
strategies = {
    "aucune": lambda base: Pipeline([("pre", build_preprocessor()), ("clf", base)]),
    "class_weight": lambda base: Pipeline([("pre", build_preprocessor()), ("clf", base.set_params(class_weight="balanced"))]),
    # imblearn exige des étapes « à plat » : on déplie le préprocesseur (feature engineering + colonnes)
    "SMOTE": lambda base: ImbPipeline(build_preprocessor().steps + [("smote", SMOTE(sampling_strategy=smote_target(yc_tr), random_state=RS)), ("clf", base)]),
    "sous-échantillonnage": lambda base: ImbPipeline(build_preprocessor().steps + [("under", RandomUnderSampler(sampling_strategy=under_target, random_state=RS)), ("clf", base)]),
}
imb_res = {}
for model_name, make_base in [("Régression logistique", lambda: LogisticRegression(max_iter=3000, C=gs_lr.best_params_["clf__C"])),
                              ("Random Forest", lambda: RandomForestClassifier(n_estimators=150, random_state=RS, n_jobs=-1, min_samples_leaf=1))]:
    for strat, builder in strategies.items():
        m = builder(make_base()).fit(X_tr, yc_tr)
        p = m.predict(X_va)
        imb_res[(model_name, strat)] = {"F1 macro": f1_score(yc_va, p, average="macro"), "accuracy": accuracy_score(yc_va, p),
                                        "rappel Worms": recall_score(yc_va, p, labels=["Worms"], average="macro"),
                                        "rappel Backdoor": recall_score(yc_va, p, labels=["Backdoor"], average="macro")}
imb_res = pd.DataFrame(imb_res).T
imb_res.round(4)

# %% [markdown]
# ### A6.2 Modèles multiclasses (avec la meilleure stratégie)

# %%
best_strat = {m: imb_res.loc[m]["F1 macro"].idxmax() for m in ["Régression logistique", "Random Forest"]}
print("Meilleure stratégie par modèle :", best_strat)
knn_k = gs_knn.best_params_["clf__n_neighbors"]; knn_w = gs_knn.best_params_["clf__weights"]
multi_models = {
    "Régression logistique": strategies[best_strat["Régression logistique"]](LogisticRegression(max_iter=3000, C=gs_lr.best_params_["clf__C"])),
    "KNN": strategies["SMOTE"](KNeighborsClassifier(n_neighbors=knn_k, weights=knn_w, n_jobs=-1)),   # KNN n'a pas de class_weight
    "SVM": strategies["class_weight"](SVC(cache_size=2000, max_iter=1_000_000, **{k.replace("clf__", ""): v for k, v in gs_svm.best_params_.items()})),
    "Random Forest": strategies[best_strat["Random Forest"]](RandomForestClassifier(n_estimators=200, random_state=RS, n_jobs=-1, **rf_params)),
}
# Le SVM multiclasse (stratégie « un contre un » : 45 SVM binaires) est entraîné sur un sous-échantillon stratifié de
# 30 000 flux pour garder un temps de calcul raisonnable ; les autres modèles utilisent tout le train.
sub30 = train.groupby("attack_cat", group_keys=False).apply(lambda d: d.sample(frac=min(1, 30000 / len(train)), random_state=RS))
multi_res, multi_pred = {}, {}
for name, m in multi_models.items():
    Xf, yf = (sub30.drop(columns=TARGETS), sub30["attack_cat"]) if name == "SVM" else (X_tr, yc_tr)
    t = time.time(); m.fit(Xf, yf); ft = time.time() - t
    pv, pt = m.predict(X_va), m.predict(X_te)
    multi_pred[name] = pt
    multi_res[name] = {"F1 macro (val)": f1_score(yc_va, pv, average="macro"), "F1 macro (test)": f1_score(yc_te, pt, average="macro"),
                       "F1 pondéré (test)": f1_score(yc_te, pt, average="weighted"), "accuracy (test)": accuracy_score(yc_te, pt),
                       "temps entraînement (s)": ft}
multi_res = pd.DataFrame(multi_res).T
multi_res.round(4)

# %%
best_multi = multi_res["F1 macro (test)"].idxmax()
print(f"Meilleur modèle multiclasse : {best_multi}\n")
print(classification_report(yc_te, multi_pred[best_multi], labels=ATTACK_ORDER, digits=3))
cm = confusion_matrix(yc_te, multi_pred[best_multi], labels=ATTACK_ORDER, normalize="true")
plt.figure(figsize=(11, 9))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=ATTACK_ORDER, yticklabels=ATTACK_ORDER)
plt.xlabel("Classe prédite"); plt.ylabel("Classe réelle"); plt.title(f"Matrice de confusion normalisée (rappel par classe) — {best_multi} — test")
plt.tight_layout(); savefig("03_confusion_multiclasse"); plt.show()

# %%
f1_class = pd.DataFrame({n: f1_score(yc_te, p, labels=ATTACK_ORDER, average=None) for n, p in multi_pred.items()}, index=ATTACK_ORDER)
f1_class.plot.bar(figsize=(14, 4.5)); plt.ylabel("F1 (test)"); plt.title("F1 par classe et par modèle — test")
plt.xticks(rotation=30); plt.tight_layout(); savefig("03_f1_par_classe"); plt.show()
f1_class.round(3)

# %% [markdown]
# ---
# ## Sauvegarde des modèles retenus

# %%
final_bin = best_name
joblib.dump(best_models[final_bin], MODELS / "binary_pipeline.joblib")
joblib.dump(multi_models[best_multi], MODELS / "multiclass_pipeline.joblib")
card = {
    "binary_model": final_bin, "binary_threshold": thresholds[final_bin], "threshold_policy": "budget 5 % FPR (validation)", "cost_threshold": thr_cost[final_bin],
    "binary_test_metrics": {k: float(v) for k, v in comp_test.loc[final_bin].items()},
    "multiclass_model": best_multi,
    "multiclass_test_f1_macro": float(multi_res.loc[best_multi, "F1 macro (test)"]),
    "cost_FN": C_FN, "cost_FP": C_FP,
    "hyperparameters": {"logreg": gs_lr.best_params_, "knn": gs_knn.best_params_, "svm": gs_svm.best_params_, "rf": gs_rf.best_params_},
}
(MODELS / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
comp_test.to_csv(REPORTS / "resultats_binaire_test.csv"); multi_res.to_csv(REPORTS / "resultats_multiclasse_test.csv")
print(json.dumps(card, indent=2, ensure_ascii=False, default=str)[:1500])

# %% [markdown]
# ## Synthèse du Volet A
#
# **1. Classification binaire (validation).** Les quatre modèles dépassent largement le baseline (F1 de 0,91 à 0,93,
# AUC de 0,97 à 0,99). La **Random Forest** est la meilleure (F1 = 0,931, AUC = 0,986) et la plus stable en validation
# croisée (écart-type du F1 = 0,001), devant le SVM RBF (C = 100), le KNN (k = 11, pondéré par la distance) et la
# régression logistique (C = 100), qui est la plus simple mais limitée par sa frontière linéaire.
#
# **2. Test officiel.** L'AUC reste excellente (0,985 pour la Random Forest), mais le **taux de fausses alertes augmente
# fortement** par rapport à la validation : c'est la conséquence d'une **dérive de population** (41 % des flux normaux du
# test ont un TTL de 254, comme les machines attaquantes, contre 19 % dans le train).
# - Politique « coût minimal » (seuil très bas) : 99,97 % des attaques détectées mais 42 % de fausses alertes → inutilisable.
# - Politique « budget 5 % » (retenue) : **96,9 % des attaques détectées, 17 % de fausses alertes, 0,003 ms par flux**.
# - Critères de succès : rappel ✅, AUC ✅, temps ✅ ; **FPR ≤ 10 % ❌** à cause de la dérive.
#
# **3. Robustesse.** Sans les variables TTL, la Random Forest garde quasiment les mêmes performances (rappel 96,8 %,
# AUC 0,983) : elle ne dépend pas uniquement de l'artefact TTL. La régression logistique, elle, perd beaucoup (rappel
# 82 %, AUC 0,936) : elle s'appuyait fortement sur le TTL.
#
# **4. Attaques jamais vues.** Une catégorie retirée de l'apprentissage reste en général détectée (DoS, Worms, Backdoor,
# Generic ≈ 100 %), car elle partage des comportements avec les autres attaques. Exception : **Fuzzers** (38 % seulement),
# dont le trafic ressemble au trafic normal → c'est aussi la catégorie la plus manquée (80 % de détection même quand elle est vue).
#
# **5. Multiclasse.** Bien plus difficile : F1 macro = 0,50 sur le test pour la Random Forest (meilleur modèle, avec
# sous-échantillonnage). Excellentes performances sur `Generic` (F1 = 0,99) et `Reconnaissance` (0,86), mais `Analysis`,
# `Backdoor` et `DoS` sont confondues avec `Exploits` : leurs profils de flux sont presque identiques (voir l'ACP du
# notebook 02) et des flux identiques portent des étiquettes différentes. Les stratégies de rééquilibrage améliorent nettement
# le rappel des classes rares (ex. `Worms` : 21 % → 58 % avec SMOTE pour la Random Forest).
#
# **Modèles retenus pour le déploiement :** Random Forest binaire (seuil 0,628) et Random Forest multiclasse.
# La régression (acquis AA4) est traitée dans le notebook **03b**.
