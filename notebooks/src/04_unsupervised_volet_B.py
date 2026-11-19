# %% [markdown]
# # Notebook 04 — Volet B : Apprentissage non supervisé
# **Projet NIDS — UNSW-NB15 — CRISP-DM Phases 4 et 5**
#
# Ici, **on n'utilise pas les étiquettes pour apprendre**. Deux questions métier :
# 1. **Segmentation** : quels grands « comportements réseau » existent dans le trafic ? Retrouve-t-on les types
#    d'attaques sans les connaître ? → **K-Means, CAH, DBSCAN**
# 2. **Détection d'anomalies** : peut-on repérer les attaques en apprenant **seulement ce qu'est le trafic normal** ?
#    (utile contre les attaques inconnues / zero-day) → **DBSCAN entraîné sur le trafic bénin**, complété par
#    la distance au centre K-Means et **Isolation Forest**.
#
# Les étiquettes (`label`, `attack_cat`) ne servent **qu'après coup**, pour évaluer et interpréter les clusters.

# %%
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, normalized_mutual_info_score, roc_auc_score,
                             roc_curve, confusion_matrix, recall_score)

from nids.preprocessing import load_processed, split_xy, build_preprocessor, ATTACK_ORDER, TARGETS

sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 40)
FIG = ROOT / "reports" / "figures"; MODELS = ROOT / "models"
def savefig(name): plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
RS = 42
rng = np.random.RandomState(RS)

train, val, test = load_processed()
X_tr, _ = split_xy(train)

# %% [markdown]
# ## 1. Espace de travail : données standardisées puis ACP
# - Même préprocesseur que le volet A (log + standardisation + one-hot), **ajusté sur le train**.
# - On garde les **composantes principales expliquant 95 % de la variance** : les distances sont moins bruitées
#   (les dimensions redondantes ne comptent plus plusieurs fois) et les algorithmes sont plus rapides.
# - Les deux premières composantes servent à **visualiser** les clusters.

# %%
pre = build_preprocessor().fit(X_tr)
Z_tr = pre.transform(X_tr)
pca = PCA(n_components=0.95, random_state=RS).fit(Z_tr)
P_tr = pca.transform(Z_tr)
pca2 = PCA(n_components=2, random_state=RS).fit(Z_tr)
V_tr = pca2.transform(Z_tr)
print(f"{Z_tr.shape[1]} variables → {P_tr.shape[1]} composantes (95 % de variance)")

y_cat = train["attack_cat"].values
y_bin = train["label"].values

# Échantillon stratifié commun pour les métriques coûteuses (silhouette) et la CAH
def strat_sample(n):
    idx = (train.reset_index().groupby("attack_cat", group_keys=False)
                .apply(lambda d: d.sample(max(1, int(round(n * len(d) / len(train)))), random_state=RS))["index"].values)
    return np.sort(idx)
S = strat_sample(8000)
print("Échantillon d'évaluation :", len(S), "flux")

def purity(labels_true, labels_pred):
    ct = pd.crosstab(labels_pred, labels_true)
    return ct.max(axis=1).sum() / ct.values.sum()

def cluster_quality(name, X, labels, mask=None):
    """Métriques internes (sans étiquette) + externes (comparaison avec attack_cat)."""
    m = np.ones(len(labels), bool) if mask is None else mask
    n_cl = len(set(labels[m]))
    out = {"nb clusters": n_cl}
    if n_cl > 1:
        out.update({"silhouette ↑": silhouette_score(X[m], labels[m], sample_size=min(8000, m.sum()), random_state=RS),
                    "Davies-Bouldin ↓": davies_bouldin_score(X[m], labels[m]),
                    "Calinski-Harabasz ↑": calinski_harabasz_score(X[m], labels[m])})
    return out

# %% [markdown]
# ---
# ## 2. K-Means
# K-Means partitionne les flux en **k groupes** en minimisant la distance de chaque point au centre (centroïde) de son groupe.
# ### 2.1 Choix de k : méthode du coude et score de silhouette

# %%
ks = range(2, 16)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RS).fit(P_tr)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(P_tr[S], km.labels_[S]))
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
axes[0].plot(ks, inertia, "o-"); axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertie (somme des distances²)")
axes[0].set_title("Méthode du coude")
axes[1].plot(ks, sil, "o-", color="#d9534f"); axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette moyenne")
axes[1].set_title("Score de silhouette")
plt.tight_layout(); savefig("04_kmeans_coude_silhouette"); plt.show()
pd.DataFrame({"k": list(ks), "inertie": np.round(inertia, 0), "silhouette": np.round(sil, 4)}).set_index("k").T

# %% [markdown]
# **Règle de décision :** la silhouette mesure si chaque point est plus proche de son cluster que du cluster voisin
# (de −1 à 1). On retient le k qui maximise la silhouette **parmi les k situés après le « coude »**, et qui reste
# interprétable (on cherche à retrouver ~10 comportements : Normal + 9 attaques).

# %%
sil_s = pd.Series(sil, index=list(ks))
K_BEST = int(sil_s.loc[4:12].idxmax())
print("k retenu :", K_BEST)
kmeans = KMeans(n_clusters=K_BEST, n_init=20, random_state=RS).fit(P_tr)
lab_km = kmeans.labels_

# %% [markdown]
# ### 2.2 Visualisation et composition des clusters

# %%
def plot_clusters(labels, title, fname, noise_label=None):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    idx = rng.choice(len(V_tr), 15000, replace=False)
    pal = sns.color_palette("tab20", len(set(labels)))
    for i, c in enumerate(sorted(set(labels))):
        m = labels[idx] == c
        if noise_label is not None and c == noise_label:
            axes[0].scatter(V_tr[idx][m, 0], V_tr[idx][m, 1], s=6, c="black", marker="x", label="bruit / anomalie")
        else:
            axes[0].scatter(V_tr[idx][m, 0], V_tr[idx][m, 1], s=4, alpha=.5, color=pal[i % 20], label=f"cluster {c}")
    axes[0].legend(markerscale=4, fontsize=8, ncol=2); axes[0].set_title(f"{title} — clusters (projection ACP)")
    pal2 = dict(zip(ATTACK_ORDER, sns.color_palette("tab10", 10)))
    for c in ATTACK_ORDER:
        m = y_cat[idx] == c
        axes[1].scatter(V_tr[idx][m, 0], V_tr[idx][m, 1], s=4, alpha=.5, color=pal2[c], label=c)
    axes[1].legend(markerscale=4, fontsize=8); axes[1].set_title("Vraies catégories (pour comparaison uniquement)")
    for ax in axes: ax.set_xlabel("CP1"); ax.set_ylabel("CP2")
    plt.tight_layout(); savefig(fname); plt.show()

plot_clusters(lab_km, f"K-Means (k={K_BEST})", "04_kmeans_projection")

# %%
def composition(labels):
    ct = pd.crosstab(labels, y_cat).reindex(columns=ATTACK_ORDER, fill_value=0)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    pct.insert(0, "taille", ct.sum(axis=1))
    pct["catégorie dominante"] = ct.idxmax(axis=1)
    pct["% attaques"] = (1 - ct["Normal"] / ct.sum(axis=1)) * 100
    return pct

comp_km = composition(lab_km)
plt.figure(figsize=(13, 0.5 * K_BEST + 2))
sns.heatmap(comp_km[ATTACK_ORDER], annot=True, fmt=".0f", cmap="Reds", cbar_kws={"label": "% du cluster"})
plt.title("K-Means — composition de chaque cluster (% de chaque catégorie réelle)"); plt.ylabel("cluster")
plt.tight_layout(); savefig("04_kmeans_composition"); plt.show()
comp_km[["taille", "catégorie dominante", "% attaques"]].round(1)

# %% [markdown]
# ### 2.3 Profilage des segments (interprétation métier)

# %%
prof_cols = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "smean", "ct_srv_src", "ct_dst_src_ltm"]
prof = train.assign(cluster=lab_km).groupby("cluster")[prof_cols].median()
prof["proto dominant"] = train.assign(cluster=lab_km).groupby("cluster")["proto"].agg(lambda s: s.value_counts().index[0])
prof["service dominant"] = train.assign(cluster=lab_km).groupby("cluster")["service"].agg(lambda s: s.value_counts().index[0])
prof["state dominant"] = train.assign(cluster=lab_km).groupby("cluster")["state"].agg(lambda s: s.value_counts().index[0])
prof = prof.join(comp_km[["taille", "catégorie dominante", "% attaques"]])
prof.round(2)

# %% [markdown]
# *(L'interprétation de chaque segment est rédigée dans la synthèse en fin de notebook, à partir de ce tableau.)*

# %% [markdown]
# ---
# ## 3. Classification Ascendante Hiérarchique (CAH)
# La CAH part de chaque flux isolé et **fusionne pas à pas les deux groupes les plus proches**, ce qui produit un arbre
# (**dendrogramme**). Sa complexité est quadratique en mémoire → on travaille sur l'**échantillon stratifié de 8 000 flux**.
# ### 3.1 Choix du critère d'agrégation (linkage)

# %%
P_s = P_tr[S]
link_cmp = {}
for method in ["ward", "complete", "average", "single"]:
    lab = AgglomerativeClustering(n_clusters=K_BEST, linkage=method).fit_predict(P_s)
    sizes = np.bincount(lab)
    link_cmp[method] = {"silhouette": silhouette_score(P_s, lab), "ARI vs attack_cat": adjusted_rand_score(y_cat[S], lab),
                        "taille du plus gros cluster (%)": sizes.max() / len(lab) * 100}
pd.DataFrame(link_cmp).T.round(3)

# %% [markdown]
# Les liens `single` et `average` produisent souvent un **cluster géant** et quelques points isolés (effet de chaîne) :
# silhouette correcte mais segmentation inutile. Le critère de **Ward** (minimiser l'augmentation de variance
# intra-cluster) donne des groupes équilibrés et interprétables → **retenu**.
#
# ### 3.2 Dendrogramme et choix du nombre de clusters

# %%
Zlink = linkage(P_s, method="ward")
fig, ax = plt.subplots(figsize=(16, 6))
dendrogram(Zlink, truncate_mode="lastp", p=40, leaf_rotation=90, ax=ax, color_threshold=Zlink[-(K_BEST - 1), 2])
ax.axhline(Zlink[-(K_BEST - 1), 2], color="red", ls="--", label=f"coupure → {K_BEST} clusters")
ax.set_title("Dendrogramme (Ward) — 40 dernières fusions"); ax.set_ylabel("Distance de fusion"); ax.legend()
plt.tight_layout(); savefig("04_cah_dendrogramme"); plt.show()

gaps = np.diff(Zlink[::-1, 2])[:14] * -1
print("Saut de distance entre fusions successives (k = 2..15) :", np.round(gaps, 1))
sil_cah = {k: silhouette_score(P_s, fcluster(Zlink, k, "maxclust")) for k in range(2, 16)}
print("Silhouette CAH selon k :", {k: round(v, 3) for k, v in sil_cah.items()})

# %%
lab_cah_s = fcluster(Zlink, K_BEST, "maxclust") - 1
ct = pd.crosstab(lab_cah_s, y_cat[S]).reindex(columns=ATTACK_ORDER, fill_value=0)
plt.figure(figsize=(13, 0.5 * K_BEST + 2))
sns.heatmap(ct.div(ct.sum(axis=1), axis=0) * 100, annot=True, fmt=".0f", cmap="Purples")
plt.title(f"CAH (Ward, {K_BEST} clusters) — composition (% de chaque catégorie)"); plt.ylabel("cluster")
plt.tight_layout(); savefig("04_cah_composition"); plt.show()

# %% [markdown]
# Le dendrogramme montre de **grands sauts** de distance pour les premières fusions : la structure principale est en
# quelques grands groupes (essentiellement *trafic avec dialogue* vs *flux unidirectionnels*), puis des sous-groupes.
# On garde le même nombre de clusters que K-Means pour pouvoir **comparer** les deux méthodes.

# %% [markdown]
# ---
# ## 4. DBSCAN
# DBSCAN regroupe les points situés dans des **zones denses** : un point est « cœur » s'il a au moins `min_samples`
# voisins dans un rayon `eps`. Les points isolés sont étiquetés **bruit (−1)** — ce sont des **anomalies potentielles**.
# Avantages : pas besoin de fixer k, clusters de forme quelconque, détection naturelle des points atypiques.
#
# ### 4.1 Choix de `min_samples` et `eps` (graphe des k-distances)
# - `min_samples` : règle usuelle ≈ 2 × dimension → nous testons autour de cette valeur.
# - `eps` : on trace, pour chaque point, la distance à son `min_samples`-ième voisin, triée ; le **coude** de cette courbe
#   indique un bon rayon (au-delà, on commence à inclure des points isolés).

# %%
D_idx = strat_sample(20000)
P_d = P_tr[D_idx]
MIN_S = 2 * P_tr.shape[1]
nn = NearestNeighbors(n_neighbors=MIN_S).fit(P_d)
kdist = np.sort(nn.kneighbors(P_d)[0][:, -1])
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(kdist); ax.set_yscale("log")
for q in [0.90, 0.95, 0.98]:
    ax.axhline(np.quantile(kdist, q), ls="--", color="gray"); ax.text(200, np.quantile(kdist, q) * 1.05, f"quantile {q:.0%} = {np.quantile(kdist, q):.2f}")
ax.set_xlabel("Points triés"); ax.set_ylabel(f"Distance au {MIN_S}e voisin (log)"); ax.set_title("Graphe des k-distances pour choisir eps")
plt.tight_layout(); savefig("04_dbscan_kdistance"); plt.show()

# %%
grid = []
for ms in [MIN_S // 2, MIN_S, MIN_S * 2]:
    for q in [0.85, 0.90, 0.95, 0.98]:
        eps = float(np.quantile(kdist, q))
        lab = DBSCAN(eps=eps, min_samples=ms, n_jobs=-1).fit_predict(P_d)
        m = lab != -1
        n_cl = len(set(lab[m]))
        grid.append({"min_samples": ms, "eps": round(eps, 3), "quantile": q, "nb clusters": n_cl, "% bruit": (~m).mean() * 100,
                     "silhouette (hors bruit)": silhouette_score(P_d[m], lab[m], sample_size=6000, random_state=RS) if n_cl > 1 else np.nan,
                     "ARI (hors bruit)": adjusted_rand_score(y_cat[D_idx][m], lab[m]) if n_cl > 1 else np.nan,
                     "% d'attaques dans le bruit": y_bin[D_idx][~m].mean() * 100 if (~m).any() else np.nan})
grid = pd.DataFrame(grid)
grid.round(3)

# %% [markdown]
# **Compromis :** un `eps` trop petit classe une grande partie des flux en bruit ; trop grand, tout fusionne en un seul
# cluster géant (la silhouette peut rester élevée, mais la segmentation devient inutile). Règle de choix **sans utiliser
# les étiquettes** : peu de bruit (**< 5 %**), un nombre de clusters **interprétable (entre 5 et 15)**, puis la meilleure
# silhouette parmi ces candidats.

# %%
cand = grid[(grid["% bruit"] < 5) & (grid["nb clusters"].between(5, 15))]
best_db = (cand if len(cand) else grid).sort_values("silhouette (hors bruit)", ascending=False).iloc[0]
EPS, MS = float(best_db["eps"]), int(best_db["min_samples"])
print(f"Paramètres retenus : eps = {EPS}, min_samples = {MS}")
dbscan = DBSCAN(eps=EPS, min_samples=MS, n_jobs=-1).fit(P_d)
lab_db = dbscan.labels_
print(f"{len(set(lab_db)) - (1 if -1 in lab_db else 0)} clusters, {(lab_db == -1).mean():.1%} de points de bruit")

# %%
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
V_d = V_tr[D_idx]
pal = sns.color_palette("tab20", 20)
for i, c in enumerate(sorted(set(lab_db))):
    m = lab_db == c
    if c == -1:
        axes[0].scatter(V_d[m, 0], V_d[m, 1], s=8, c="black", marker="x", label="bruit (−1)")
    else:
        axes[0].scatter(V_d[m, 0], V_d[m, 1], s=4, alpha=.5, color=pal[i % 20], label=f"cluster {c}" if i < 15 else None)
axes[0].legend(markerscale=3, fontsize=8, ncol=2); axes[0].set_title(f"DBSCAN (eps={EPS}, min_samples={MS})")
pal2 = dict(zip(ATTACK_ORDER, sns.color_palette("tab10", 10)))
for c in ATTACK_ORDER:
    m = y_cat[D_idx] == c
    axes[1].scatter(V_d[m, 0], V_d[m, 1], s=4, alpha=.5, color=pal2[c], label=c)
axes[1].legend(markerscale=4, fontsize=8); axes[1].set_title("Vraies catégories")
plt.tight_layout(); savefig("04_dbscan_projection"); plt.show()

ct = pd.crosstab(np.where(lab_db == -1, "bruit", lab_db.astype(str)), y_cat[D_idx]).reindex(columns=ATTACK_ORDER, fill_value=0)
ct["total"] = ct.sum(axis=1)
ct.sort_values("total", ascending=False).head(15)

# %% [markdown]
# ---
# ## 5. Comparaison des trois algorithmes de clustering
# - **Métriques internes** (sans étiquettes) : silhouette ↑, Davies-Bouldin ↓, Calinski-Harabasz ↑.
# - **Métriques externes** (comparaison avec les vraies catégories, a posteriori) : **ARI** (indice de Rand ajusté, 0 = hasard,
#   1 = identique), **NMI** (information mutuelle normalisée) et **pureté** (part des flux appartenant à la catégorie dominante de leur cluster).
#
# Pour une comparaison équitable, tout est calculé sur le **même échantillon de 8 000 flux** (K-Means : prédiction du
# modèle entraîné sur tout le train ; DBSCAN : réentraîné sur l'échantillon avec les mêmes paramètres).

# %%
lab_km_s = lab_km[S]
lab_db_s = DBSCAN(eps=EPS, min_samples=max(3, int(MS * len(S) / len(D_idx))), n_jobs=-1).fit_predict(P_s)
rows = {}
for name, lab, mask in [("K-Means", lab_km_s, None), ("CAH (Ward)", lab_cah_s, None), ("DBSCAN (hors bruit)", lab_db_s, lab_db_s != -1)]:
    m = np.ones(len(lab), bool) if mask is None else mask
    r = cluster_quality(name, P_s, lab, m)
    r.update({"ARI ↑": adjusted_rand_score(y_cat[S][m], lab[m]), "NMI ↑": normalized_mutual_info_score(y_cat[S][m], lab[m]),
              "pureté (attack_cat) ↑": purity(y_cat[S][m], lab[m]), "pureté (Normal/Attaque) ↑": purity(y_bin[S][m], lab[m]),
              "% de points classés": m.mean() * 100})
    rows[name] = r
cmp_clust = pd.DataFrame(rows).T
cmp_clust.round(3)

# %% [markdown]
# ---
# ## 6. Détection d'anomalies : apprendre le trafic normal uniquement
# **Scénario SOC :** on dispose d'une période de trafic « propre » (sans attaque). On apprend la forme du trafic normal ;
# tout flux **trop éloigné** de ce comportement est signalé comme **anomalie**, même s'il s'agit d'une attaque jamais vue.
#
# Trois détecteurs, entraînés **uniquement sur les flux Normal du train** :
#
# | Détecteur | Score d'anomalie |
# |---|---|
# | **DBSCAN (bénin)** | distance au point « cœur » normal le plus proche ; anomalie si > eps |
# | **K-Means (bénin)** | distance au centroïde normal le plus proche |
# | **Isolation Forest** (complément) | facilité à isoler le point par des coupures aléatoires |
#
# Évaluation sur un échantillon du **test** (flux normaux et attaques) : les étiquettes ne servent qu'à mesurer.

# %%
normal_idx = np.where(y_bin == 0)[0]
N_idx = rng.choice(normal_idx, 20000, replace=False)
P_norm = P_tr[N_idx]

# DBSCAN sur le trafic bénin
nn_n = NearestNeighbors(n_neighbors=MS).fit(P_norm)
kd_n = np.sort(nn_n.kneighbors(P_norm)[0][:, -1])
EPS_N = float(np.quantile(kd_n, 0.95))
db_norm = DBSCAN(eps=EPS_N, min_samples=MS, n_jobs=-1).fit(P_norm)
core = P_norm[db_norm.core_sample_indices_]
nn_core = NearestNeighbors(n_neighbors=1).fit(core)
print(f"DBSCAN bénin : eps = {EPS_N:.3f}, {len(set(db_norm.labels_)) - 1} clusters normaux, {len(core)} points cœurs, "
      f"{(db_norm.labels_ == -1).mean():.1%} du trafic normal d'apprentissage en bruit")

# K-Means sur le trafic bénin
km_norm = KMeans(n_clusters=K_BEST, n_init=10, random_state=RS).fit(P_norm)
# Isolation Forest
iso = IsolationForest(n_estimators=300, contamination="auto", random_state=RS, n_jobs=-1).fit(P_norm)

# Échantillon de test
T_idx = rng.choice(len(test), 30000, replace=False)
te_s = test.iloc[T_idx]
P_te = pca.transform(pre.transform(te_s.drop(columns=TARGETS)))
y_te_s = te_s["label"].values

anom_scores = {
    "DBSCAN (bénin)": nn_core.kneighbors(P_te)[0][:, 0],
    "K-Means (bénin)": km_norm.transform(P_te).min(axis=1),
    "Isolation Forest": -iso.score_samples(P_te),
}
# Seuils : fixés sur le trafic NORMAL de la validation (aucune attaque utilisée) → 95e percentile = ~5 % de fausses alertes visées
P_va_norm = pca.transform(pre.transform(val[val["label"] == 0].drop(columns=TARGETS)))
val_norm_scores = {"DBSCAN (bénin)": nn_core.kneighbors(P_va_norm)[0][:, 0],
                   "K-Means (bénin)": km_norm.transform(P_va_norm).min(axis=1),
                   "Isolation Forest": -iso.score_samples(P_va_norm)}
anom_res = {}
for name, s in anom_scores.items():
    thr = EPS_N if name == "DBSCAN (bénin)" else np.quantile(val_norm_scores[name], 0.95)
    pred = (s > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te_s, pred).ravel()
    anom_res[name] = {"seuil": thr, "AUC ROC": roc_auc_score(y_te_s, s), "rappel attaques": tp / (tp + fn),
                      "FPR": fp / (fp + tn), "précision": tp / max(tp + fp, 1)}
anom_res = pd.DataFrame(anom_res).T
anom_res.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))
for name, s in anom_scores.items():
    fpr, tpr, _ = roc_curve(y_te_s, s); axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_te_s, s):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1); axes[0].legend(); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("Rappel")
axes[0].set_title("Détection d'anomalies (sans étiquette d'attaque) — ROC sur le test")
best_anom = anom_res["AUC ROC"].idxmax()
s = anom_scores[best_anom]
det = pd.Series(s > anom_res.loc[best_anom, "seuil"]).groupby(te_s["attack_cat"].values).mean().reindex(ATTACK_ORDER)
det.plot.bar(ax=axes[1], color=["#5cb85c"] + ["#d9534f"] * 9)
axes[1].set_title(f"{best_anom} — % de flux signalés comme anomalie par catégorie"); axes[1].set_ylabel("% signalés")
axes[1].tick_params(axis="x", rotation=30)
plt.tight_layout(); savefig("04_anomalies"); plt.show()
det.round(3).to_frame("% signalés")

# %% [markdown]
# **Lecture :** la barre « Normal » correspond au **taux de fausses alertes** ; les autres barres au **taux de détection** de
# chaque catégorie **sans que le détecteur n'ait jamais vu d'attaque**. Les attaques dont le comportement s'éloigne
# fortement du trafic normal (volumes, débit, TTL) sont repérées ; celles qui imitent un trafic légitime (certains
# `Exploits`, `Fuzzers`) passent plus facilement — c'est la limite de l'approche non supervisée, qui justifie de la
# **combiner** avec le modèle supervisé (volet A) dans l'application finale.

# %% [markdown]
# ## 7. Sauvegarde

# %%
joblib.dump({"preprocessor": pre, "pca": pca, "pca2": pca2, "kmeans": kmeans, "k": K_BEST,
             "segment_profile": prof.reset_index().to_dict(orient="list")}, MODELS / "clustering.joblib")
joblib.dump({"preprocessor": pre, "pca": pca, "nn_core": nn_core, "eps": EPS_N, "iso": iso,
             "iso_threshold": float(anom_res.loc["Isolation Forest", "seuil"])}, MODELS / "anomaly_detector.joblib")
print("Modèles sauvegardés : clustering.joblib, anomaly_detector.joblib")

# %% [markdown]
# ## Synthèse du Volet B
#
# **1. Segmentation K-Means (k = 9, silhouette ≈ 0,40)** — les segments ont une interprétation métier claire :
#
# | Cluster | Profil dominant | % attaques | Interprétation |
# |---|---|---|---|
# | 0 | tcp / none / fin, TTL 254 | 73 % | Sessions TCP courtes depuis les hôtes attaquants (Fuzzers, Exploits) |
# | 1 | udp / dns / int, débit énorme | 97 % | Rafales DNS/UDP sans réponse (`Generic`) |
# | 2 | tcp / ftp / fin | 48 % | Sessions FTP (mélange normal / attaques) |
# | 3 | tcp / none / fin, TTL 31 | 2 % | Conversations TCP normales (gros téléchargements) |
# | 4 | udp / dns / con, TTL 31 | 3 % | Requêtes DNS normales |
# | 5 | udp / none / int, débit énorme | 75 % | Rafales UDP unidirectionnelles (Fuzzers) |
# | 6 | tcp / http / fin | 71 % | Sessions HTTP (exploitation web) |
# | 7 | arp | 0 % | Trafic ARP local (normal) |
# | 8 | tcp / none / fin, 37 Ko envoyés | 81 % | Gros envois TCP (charges utiles d'exploits) |
#
# **2. CAH (Ward)** donne une segmentation très proche de K-Means (silhouette 0,38, ARI 0,16) ; les liens `single` et
# `average` créent un cluster géant (effet de chaîne). **DBSCAN** retrouve moins de groupes (5) mais isole 1 % de points
# atypiques. **K-Means** obtient les meilleures métriques internes et externes.
#
# **3. Retrouver les types d'attaques sans étiquettes :** partiellement (ARI < 0,2). Les clusters retrouvent les **grands
# comportements réseau**, et la plupart sont nettement « normaux » ou nettement « malveillants » (pureté Normal/Attaque
# = 82 %), mais pas les 9 catégories, qui se recouvrent fortement.
#
# **4. Détection d'anomalies sans étiquette :** **DBSCAN entraîné sur le trafic bénin** est le meilleur détecteur
# (AUC = 0,90 ; 48 % des attaques signalées pour 6 % de fausses alertes), devant la distance au centre K-Means (0,75) et
# Isolation Forest (0,73). Il repère très bien `Worms` (77 %) et `Generic` (71 %), mal `Shellcode` et `Fuzzers`.
# → Utile en **complément** du modèle supervisé pour les attaques inconnues ; il est intégré à l'application.

# %%
from nids.preprocessing import save_results
save_results("clustering", {
    "k": K_BEST, "sil_k": float(sil_s.loc[K_BEST]),
    "segments": [{"cluster": int(c), "taille": int(r["taille"]), "profil": f"{r['proto dominant']}/{r['service dominant']}/{r['state dominant']}",
                  "dominante": r["catégorie dominante"], "pct": f"{r['% attaques']:.0f} %",
                  "dur": float(r["dur"]), "sbytes": float(r["sbytes"]), "dbytes": float(r["dbytes"]), "rate": float(r["rate"]), "sttl": float(r["sttl"])}
                 for c, r in prof.iterrows()],
    "linkage": pd.DataFrame(link_cmp).T.to_dict(orient="index"),
    "dbscan": {"eps": EPS, "ms": MS, "n_clusters": int(len(set(lab_db)) - (1 if -1 in lab_db else 0)), "noise": float((lab_db == -1).mean())},
    "comparison": cmp_clust.to_dict(orient="index"),
    "anomaly": anom_res.drop(columns="seuil").to_dict(orient="index"),
    "anomaly_by_cat": det.to_dict(),
})
