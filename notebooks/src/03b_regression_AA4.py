# %% [markdown]
# # Notebook 03b — Volet A (suite) : Régression (acquis AA4)
# **Projet NIDS — UNSW-NB15**
#
# **Question métier :** pour un flux **légitime**, combien d'octets le serveur devrait-il renvoyer (`dbytes`), compte tenu
# du protocole, du service, de la durée et de ce que le client a envoyé ? Un flux dont la réponse réelle s'écarte fortement
# de la prédiction est **suspect** (exfiltration de données, réponse anormale, absence de réponse).
#
# - **Cible :** `log(1 + dbytes)` (le log réduit la forte asymétrie de la cible).
# - **Apprentissage sur le trafic Normal uniquement** : on modélise le comportement normal.
# - **Anti-fuite :** on exclut toutes les variables qui décrivent directement la réponse du serveur
#   (`dbytes`, `dpkts`, `dmean`, `dload`, `dloss`, `dinpkt`, `djit`, `dttl`, `dwin`, `dtcpb`, `tcprtt`, `synack`, `ackdat`,
#   `response_body_len`) ainsi que **`rate`**, qui est calculé à partir de `spkts + dpkts` et contient donc indirectement le
#   nombre de paquets reçus.
# - **Métriques :** MAE, RMSE (sur l'échelle log) et R², sur la validation.

# %%
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

from nids.preprocessing import load_processed, TARGETS, CAT_COLS

sns.set_theme(style="whitegrid", palette="deep")
FIG = ROOT / "reports" / "figures"
def savefig(name): plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
RS = 42

train, val, test = load_processed()
LEAK = ["dbytes", "dpkts", "dmean", "dload", "dloss", "dinpkt", "djit", "dttl", "dwin", "dtcpb", "ackdat", "tcprtt",
        "synack", "stcpb", "response_body_len", "rate"]
num_reg = [c for c in train.select_dtypes("number").columns if c not in LEAK + TARGETS]
print("Variables explicatives numériques :", num_reg)

def make_pre():
    return ColumnTransformer([
        ("num", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("sc", StandardScaler())]), num_reg),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False), CAT_COLS)])

norm_tr, norm_va = train[train["label"] == 0], val[val["label"] == 0]
Xr_tr, Xr_va = norm_tr.drop(columns=TARGETS), norm_va.drop(columns=TARGETS)
yr_tr, yr_va = np.log1p(norm_tr["dbytes"]), np.log1p(norm_va["dbytes"])
print(f"Flux normaux : train {len(norm_tr)} | validation {len(norm_va)}")

# %% [markdown]
# ## 1. Modèles de régression
# | Modèle | Principe | Hyperparamètre réglé (validation croisée 5 plis) |
# |---|---|---|
# | Régression linéaire | Moindres carrés : $\hat{y} = w^\top x + b$ | — |
# | Ridge | Régression linéaire + pénalité L2 sur les coefficients | α |
# | KNN régression | Moyenne de la cible des k voisins | k |
# | Random Forest régression | Moyenne de nombreux arbres de décision | profondeur |

# %%
cv = KFold(5, shuffle=True, random_state=RS)
search = {
    "Régression linéaire": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"reg__alpha": [0.1, 1, 10, 100]}),
    "KNN régression": (KNeighborsRegressor(weights="distance", n_jobs=-1), {"reg__n_neighbors": [5, 10, 20]}),
    "Random Forest régression": (RandomForestRegressor(n_estimators=150, random_state=RS, n_jobs=-1), {"reg__max_depth": [10, None]}),
}
reg_res, fitted = {}, {}
for name, (mdl, grid) in search.items():
    pipe = Pipeline([("pre", make_pre()), ("reg", mdl)])
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="r2", n_jobs=1 if "Forest" in name else -1).fit(Xr_tr, yr_tr) if grid else pipe.fit(Xr_tr, yr_tr)
    best = gs.best_estimator_ if grid else gs
    fitted[name] = best
    pr = best.predict(Xr_va)
    reg_res[name] = {"MAE (log)": mean_absolute_error(yr_va, pr), "RMSE (log)": np.sqrt(mean_squared_error(yr_va, pr)),
                     "R²": r2_score(yr_va, pr), "paramètres": gs.best_params_ if grid else "—"}
reg_res = pd.DataFrame(reg_res).T
reg_res

# %%
coefs = pd.Series(fitted["Régression linéaire"]["reg"].coef_, index=fitted["Régression linéaire"]["pre"].get_feature_names_out())
top = pd.concat([coefs.nlargest(6), coefs.nsmallest(6)]).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))
pr = fitted["Random Forest régression"].predict(Xr_va)
axes[0].scatter(yr_va, pr, s=3, alpha=.3, label="Random Forest")
pr_lin = fitted["Régression linéaire"].predict(Xr_va)
axes[0].scatter(yr_va, pr_lin, s=3, alpha=.15, label="Régression linéaire", color="#f0ad4e")
lim = [0, yr_va.max()]; axes[0].plot(lim, lim, "r--"); axes[0].legend(markerscale=5)
axes[0].set_xlabel("log(1+dbytes) réel"); axes[0].set_ylabel("log(1+dbytes) prédit")
axes[0].set_title("Prédit vs réel — validation (trafic normal)")
top.plot.barh(ax=axes[1], color=["#5cb85c" if v < 0 else "#337ab7" for v in top])
axes[1].set_title("Régression linéaire — coefficients les plus forts (variables standardisées)")
plt.tight_layout(); savefig("03b_regression"); plt.show()

# %% [markdown]
# **Interprétation :**
# - Le R² est **très élevé** pour tous les modèles (> 0,95) : sur ce banc de test, le trafic normal est très **régulier**
#   (les échanges sont rejoués par un générateur de trafic), donc la taille de la réponse se déduit bien de ce que le client
#   envoie (`sbytes`, `smean`, `spkts`), du service et de l'état de la connexion. Sur un trafic réel, le R² serait plus faible :
#   c'est une **limite** liée au caractère synthétique du dataset.
# - Les modèles non linéaires (KNN, Random Forest) sont nettement meilleurs que les modèles linéaires : la relation n'est pas
#   linéaire (seuils selon le service, l'état de la connexion…).
# - Ridge et la régression linéaire sont quasi identiques : avec beaucoup d'observations, la régularisation change peu.

# %% [markdown]
# ## 2. Le résidu de régression est-il un bon score d'anomalie ?
# Idée : pour chaque flux du test, on compare la réponse réelle à la réponse « normale » prédite. Si l'écart est grand,
# le flux est suspect. On mesure l'AUC de cet écart pour séparer Normal et Attaques.

# %%
auc = {}
fig, ax = plt.subplots(figsize=(10, 4.5))
for name, m in fitted.items():
    res = np.abs(np.log1p(test["dbytes"]) - m.predict(test.drop(columns=TARGETS)))
    auc[name] = {"AUC du résidu (test)": roc_auc_score(test["label"], res),
                 "résidu médian Normal": np.median(res[test["label"] == 0]), "résidu médian Attaques": np.median(res[test["label"] == 1])}
    if name in ("Régression linéaire", "Random Forest régression"):
        ax.hist(res[test["label"] == 1], bins=60, alpha=.45, density=True, label=f"Attaques — {name}")
ax.set_xlabel("|réel − prédit| (log)"); ax.set_ylabel("densité"); ax.legend(); ax.set_xlim(0, 6)
ax.set_title("Distribution des résidus sur les attaques du test")
plt.tight_layout(); savefig("03b_residus"); plt.show()
pd.DataFrame(auc).T.round(3)

# %% [markdown]
# **Résultat contre-intuitif (et instructif) :**
# - Le résidu de la **régression linéaire** sépare correctement les attaques (AUC ≈ 0,7) : beaucoup d'attaques n'obtiennent
#   pas la réponse qu'un échange normal de même nature aurait produite.
# - Le résidu du KNN reste utile (AUC ≈ 0,67), mais celui de la **Random Forest**, le modèle le plus flexible et le meilleur
#   au sens du R², est **inversé** (AUC ≈ 0,36 < 0,5) : elle a appris
#   que les flux « sans réponse » (état `INT`, 1 à 2 paquets) ont `dbytes = 0` — ce qui existe aussi dans le trafic normal —
#   et prédit donc parfaitement… la réponse nulle des attaques.
#
# **Conclusion :** le meilleur modèle de régression au sens du R² n'est pas le plus utile pour l'objectif métier.
# La régression sert ici d'**indicateur complémentaire** ; la détection repose sur la classification (notebook 03).

# %%
from nids.preprocessing import save_results
save_results("regression", {k: {**{m: float(v) for m, v in reg_res.loc[k, ["MAE (log)", "RMSE (log)", "R²"]].items()},
                                "AUC du résidu (test)": float(auc[k]["AUC du résidu (test)"])} for k in reg_res.index})
