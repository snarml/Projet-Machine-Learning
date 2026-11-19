# %% [markdown]
# # Notebook 05 — Volet C : Recommandation de contre-mesures
# **Projet NIDS — UNSW-NB15**
#
# **Objectif métier :** quand une attaque est détectée, **recommander à l'analyste SOC les contre-mesures les plus
# adaptées** (règles de pare-feu, durcissement, détection, réponse), classées par pertinence.
#
# ### Quel type de système de recommandation ?
# | Approche | Principe | Applicable ici ? |
# |---|---|---|
# | **Filtrage collaboratif** user-based / item-based | « les utilisateurs qui ont aimé X ont aussi aimé Y » — nécessite une matrice d'interactions utilisateurs × items (notes, clics) | ❌ Nous n'avons pas d'historique « analyste × contre-mesure appliquée » |
# | **Factorisation matricielle** (SVD…) | Décompose la matrice d'interactions en facteurs latents | ❌ Même raison |
# | **Filtrage basé sur le contenu** | Recommande des items dont la **description** ressemble au **profil** de l'utilisateur / de la requête | ✅ On peut décrire les flux et les contre-mesures |
# | **Hybride** | Combine plusieurs sources de score | ✅ Nous combinons deux approches basées sur le contenu |
#
# Conformément au cahier des charges (volet C « limité, basé sur le contenu »), notre système combine :
# 1. **Similarité flux ↔ attaques connues** : le flux est comparé (similarité cosinus) au profil moyen de chaque catégorie
#    d'attaque → on obtient des poids par catégorie → on recommande les contre-mesures associées à ces catégories via
#    une **table de correspondance attaque → techniques MITRE ATT&CK → mesures défensives** construite par l'équipe.
# 2. **Similarité comportement du flux ↔ description des contre-mesures** : chaque contre-mesure est décrite par des
#    *tags* (débit élevé, pas de réponse, HTTP, DNS…) ; le flux aussi → similarité cosinus.
#
# $$\text{score}(\text{flux}, cm) = \alpha \cdot \sum_{c} w_c(\text{flux}) \cdot \text{pertinence}(c, cm) \; + \; (1-\alpha)\cdot \cos(\text{tags}_\text{flux}, \text{tags}_{cm})$$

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
import joblib

from nids.preprocessing import load_processed, ATTACK_ORDER, TARGETS
from nids.recommender import CountermeasureRecommender, load_knowledge, TAGS

sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_columns", 30)
FIG = ROOT / "reports" / "figures"; MODELS = ROOT / "models"
def savefig(name): plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
RS = 42

train, val, test = load_processed()
pre = joblib.load(MODELS / "preprocessor.joblib")       # ajusté sur le train (notebook 02)
attacks, cms, rel = load_knowledge()

# %% [markdown]
# ## 1. Base de connaissances construite par l'équipe
# ### 1.1 Catégories d'attaques UNSW-NB15 → MITRE ATT&CK

# %%
attacks

# %% [markdown]
# ### 1.2 Catalogue de 18 contre-mesures (items à recommander)
# Chaque contre-mesure est rattachée à une **mitigation MITRE ATT&CK** (identifiant Mxxxx) et décrite par des tags
# comportementaux.

# %%
cms

# %% [markdown]
# ### 1.3 Matrice de pertinence attaque × contre-mesure
# Notée de 0 (inutile) à 3 (contre-mesure prioritaire) par l'équipe, à partir des mitigations recommandées par MITRE
# pour les techniques associées à chaque catégorie. Elle sert à la fois au **calcul des recommandations** et de
# **vérité terrain** pour l'évaluation (une contre-mesure est « pertinente » si sa note est ≥ 2).

# %%
plt.figure(figsize=(15, 5))
sns.heatmap(rel, annot=True, cmap="Greens", cbar_kws={"label": "pertinence (0-3)"},
            xticklabels=[f"{i}\n{n[:18]}" for i, n in zip(cms["cm_id"], cms["nom"])])
plt.xticks(fontsize=7, rotation=90); plt.title("Pertinence de chaque contre-mesure pour chaque catégorie d'attaque")
plt.tight_layout(); savefig("05_matrice_pertinence"); plt.show()

# %% [markdown]
# ## 2. Profils des attaques connues
# Le profil d'une catégorie = **vecteur moyen** (centroïde) de ses flux dans l'espace standardisé (54 dimensions),
# calculé sur le **train**. La similarité cosinus entre profils montre quelles attaques se ressemblent.

# %%
rec = CountermeasureRecommender().fit(train, pre)
prof_sim = rec.profiles.values @ rec.profiles.values.T
order = ATTACK_ORDER
prof_sim = pd.DataFrame(prof_sim, index=rec.profiles.index, columns=rec.profiles.index).loc[order, order]
plt.figure(figsize=(9, 7))
sns.heatmap(prof_sim, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Similarité cosinus entre les profils moyens des catégories"); plt.tight_layout(); savefig("05_similarite_profils"); plt.show()

# %% [markdown]
# `Exploits`, `DoS`, `Analysis` et `Backdoor` ont des profils **très proches** (cosinus élevé) : on retrouve la
# confusion observée dans le volet A. `Generic` et `Normal` sont au contraire très différents des autres.
# Pour la recommandation c'est acceptable : des attaques proches partagent souvent les mêmes contre-mesures.
#
# Les **seuils comportementaux** (tags) sont calculés sur le trafic **Normal** du train :

# %%
rec.thr

# %% [markdown]
# ## 3. Exemples de recommandations

# %%
def show(i_flow, data=test, k=5, **kw):
    row = data.loc[[i_flow]]
    r = rec.recommend(row, k=k, **kw)[0]
    print(f"Flux n°{i_flow} — vraie catégorie : {row['attack_cat'].iloc[0]}  | proto={row['proto'].iloc[0]}, "
          f"service={row['service'].iloc[0]}, state={row['state'].iloc[0]}, dur={row['dur'].iloc[0]:.4f}s, "
          f"sbytes={row['sbytes'].iloc[0]}, dbytes={row['dbytes'].iloc[0]}, rate={row['rate'].iloc[0]:.0f}")
    print("  Attaques connues les plus proches :", r.attrs["attaques_proches"])
    print("  Comportements détectés :", r.attrs["comportements"])
    print("  Démarrage à froid :", r.attrs["demarrage_a_froid"])
    display(r[["rang", "cm_id", "nom", "type", "mitre_mitigation", "score"]])

rs = np.random.RandomState(7)
for cat in ["DoS", "Reconnaissance", "Exploits", "Backdoor"]:
    show(rs.choice(test.index[test["attack_cat"] == cat]))

# %% [markdown]
# ## 4. Évaluation : Precision@K, Recall@K, couverture
# **Protocole :** pour chaque flux d'attaque, la liste des contre-mesures **pertinentes** est celle dont la note est ≥ 2
# pour sa **vraie** catégorie. On mesure :
# - **Precision@K** : part des K contre-mesures recommandées qui sont pertinentes ;
# - **Recall@K** : part des contre-mesures pertinentes retrouvées dans le top K ;
# - **nDCG@K** : qualité du classement (une contre-mesure prioritaire doit être en haut) ;
# - **Couverture** : part du catalogue recommandée au moins une fois (évite de toujours recommander les mêmes).
#
# Méthodes comparées :
# | Méthode | Description |
# |---|---|
# | Popularité (baseline) | Toujours les mêmes contre-mesures, les plus utiles en moyenne |
# | Tags seuls | Comportement du flux ↔ description des contre-mesures |
# | Profils d'attaques | Similarité du flux aux profils des catégories connues |
# | Hybride (profils + tags) | Combinaison α / 1−α |
# | Classifieur + tags | Les poids par catégorie viennent des probabilités du modèle multiclasse du volet A |
#
# Les hyperparamètres (α, température) sont réglés sur la **validation**, puis l'évaluation finale se fait sur le **test**.

# %%
REL = rel[cms["cm_id"]]
def evaluate(S, cats, k=5):
    top = np.argsort(-S, axis=1)[:, :k]
    R = REL.loc[cats].values
    relevant = R >= 2
    hits = np.take_along_axis(relevant, top, axis=1)
    gains = np.take_along_axis(R, top, axis=1)
    disc = 1 / np.log2(np.arange(2, k + 2))
    ideal = -np.sort(-R, axis=1)[:, :k]
    ndcg = (gains * disc).sum(1) / np.clip((ideal * disc).sum(1), 1e-9, None)
    return {f"Precision@{k}": hits.mean(), f"Recall@{k}": (hits.sum(1) / relevant.sum(1)).mean(),
            f"nDCG@{k}": ndcg.mean(), "couverture": len(np.unique(top)) / S.shape[1]}

freq = train.loc[train["label"] == 1, "attack_cat"].value_counts(normalize=True)
pop_scores = (REL.loc[freq.index].values * freq.values[:, None]).sum(0)

def all_methods(data, multi=None, alpha=None, temp=None):
    if alpha is not None: rec.alpha = alpha
    if temp is not None: rec.temperature = temp
    cats = data["attack_cat"].values
    res = {"Popularité (baseline)": np.tile(pop_scores, (len(data), 1)),
           "Tags seuls": rec.score(data, "tags")[0],
           "Profils d'attaques": rec.score(data, "attack_profile")[0],
           "Hybride (profils + tags)": rec.score(data, "hybrid")[0]}
    if multi is not None:
        proba = pd.DataFrame(multi.predict_proba(data.drop(columns=TARGETS)), columns=multi.classes_, index=data.index)
        res["Classifieur + tags"] = rec.score(data, "hybrid", proba=proba)[0]
    return {name: {**evaluate(S, cats, 3), **evaluate(S, cats, 5)} for name, S in res.items()}

multi = joblib.load(MODELS / "multiclass_pipeline.joblib")
if not hasattr(multi, "predict_proba"):
    multi = None
    print("Le modèle multiclasse retenu ne fournit pas de probabilités : méthode « Classifieur + tags » ignorée.")

va_att = val[val["label"] == 1]
grid = []
for a in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    for t in [0.02, 0.05, 0.1]:
        rec.alpha, rec.temperature = a, t
        g = evaluate(rec.score(va_att, "hybrid")[0], va_att["attack_cat"].values, 5)
        grid.append({"alpha": a, "température": t, **g})
grid = pd.DataFrame(grid).sort_values("nDCG@5", ascending=False)
best = grid.iloc[0]
print(f"Réglage retenu sur la validation : alpha = {best['alpha']}, température = {best['température']}")
grid.head(8).round(4)

# %%
te_att = test[test["label"] == 1].groupby("attack_cat", group_keys=False).apply(lambda d: d.sample(min(len(d), 1500), random_state=RS))
res_test = pd.DataFrame(all_methods(te_att, multi, alpha=best["alpha"], temp=best["température"])).T
print(f"Évaluation sur {len(te_att)} flux d'attaque du test (échantillon stratifié, max 1 500 par catégorie)")
res_test.round(4)

# %%
fig, ax = plt.subplots(figsize=(12, 4.5))
res_test[["Precision@3", "Precision@5", "Recall@5", "nDCG@5", "couverture"]].plot.bar(ax=ax)
ax.set_title("Comparaison des méthodes de recommandation — test"); ax.set_ylim(0, 1.05); plt.xticks(rotation=15)
plt.tight_layout(); savefig("05_comparaison_methodes"); plt.show()

# %%
best_method = res_test["nDCG@5"].idxmax()
S_best = {"Hybride (profils + tags)": lambda d: rec.score(d, "hybrid")[0],
          "Profils d'attaques": lambda d: rec.score(d, "attack_profile")[0],
          "Tags seuls": lambda d: rec.score(d, "tags")[0]}.get(best_method)
if S_best is None and multi is not None:
    S_best = lambda d: rec.score(d, "hybrid", proba=pd.DataFrame(multi.predict_proba(d.drop(columns=TARGETS)), columns=multi.classes_, index=d.index))[0]
per_cat = {c: evaluate(S_best(te_att[te_att["attack_cat"] == c]), te_att.loc[te_att["attack_cat"] == c, "attack_cat"].values, 5)
           for c in ATTACK_ORDER[1:]}
print("Méthode :", best_method)
pd.DataFrame(per_cat).T.round(3)

# %% [markdown]
# ## 5. Démarrage à froid (cold start)
# Deux situations de démarrage à froid existent pour un système de recommandation :
#
# **a) Nouvel item** — une nouvelle contre-mesure est ajoutée au catalogue, sans aucune note dans la matrice de pertinence.
# Avec seulement ses tags (20 % du score), elle reste mal classée. Solution **basée sur le contenu** : on estime sa ligne de
# pertinence comme la moyenne pondérée des contre-mesures existantes dont la **description (tags) est la plus similaire**
# (similarité cosinus). Un filtrage collaboratif en serait incapable : il n'existe aucun historique pour cet item.

# %%
new_cm = pd.DataFrame([{"cm_id": "CM19", "nom": "Blocage géographique (géo-IP)", "type": "Prévention",
                        "mitre_mitigation": "M1037 Filter Network Traffic",
                        "description": "Bloquer le trafic provenant de pays sans relation d'affaires",
                        "tags": "high_rate many_connections udp"}])
rec_cold = CountermeasureRecommender(alpha=best["alpha"], temperature=best["température"]).fit(train, pre)
rec_cold.cms = pd.concat([rec_cold.cms, new_cm], ignore_index=True)
rec_cold.rel = np.hstack([rec_cold.rel, np.zeros((rec_cold.rel.shape[0], 1))])     # aucune note : item froid
rec_cold.item_tags = np.array([[1.0 if t in str(s).split() else 0.0 for t in TAGS] for s in rec_cold.cms["tags"]])
dos = test[test["attack_cat"] == "DoS"].sample(300, random_state=RS)
def rank_of_new(r):
    S_c = r.score(dos, "hybrid")[0]
    return (np.argsort(-S_c, axis=1) == len(r.cms) - 1).argmax(axis=1) + 1
rank_raw = rank_of_new(rec_cold)
print(f"Sans aucune note : rang moyen de CM19 pour des flux DoS = {rank_raw.mean():.1f} / {len(rec_cold.cms)}")

# Solution « contenu » : estimer la pertinence du nouvel item à partir des items existants qui ont des tags similaires
from nids.recommender import _l2
sim_items = (_l2(rec_cold.item_tags[-1:]) @ _l2(rec_cold.item_tags[:-1]).T).ravel()
voisins = np.argsort(-sim_items)[:3]
w = sim_items[voisins] / sim_items[voisins].sum()
rec_cold.rel[:, -1] = rec_cold.rel[:, voisins] @ w
print("Contre-mesures les plus proches par le contenu :",
      [f"{rec_cold.cms.loc[i, 'cm_id']} {rec_cold.cms.loc[i, 'nom']} (cos={sim_items[i]:.2f})" for i in voisins])
print("Pertinence estimée de CM19 :", dict(zip(rec_cold.attack_names, (rec_cold.rel[:, -1] * 3).round(1))))
rank_new = rank_of_new(rec_cold)
print(f"Avec estimation par similarité de contenu : rang moyen = {rank_new.mean():.1f} / {len(rec_cold.cms)}, "
      f"dans le top 5 pour {np.mean(rank_new <= 5):.0%} des flux DoS")

# %% [markdown]
# **b) Nouveau comportement** — un flux qui **ne ressemble à aucune attaque connue** (similarité cosinus maximale
# inférieure à un seuil). Dans ce cas le système **ne se fie plus aux profils d'attaques** : il bascule sur les tags
# comportementaux seuls et signale « comportement nouveau » pour qu'un analyste l'examine.

# %%
sims = rec.attack_similarity(test)[rec.attack_names]
maxsim = sims.max(axis=1)
fig, ax = plt.subplots(figsize=(11, 4))
for v, nom, col in [(0, "Normal", "#5cb85c"), (1, "Attaque", "#d9534f")]:
    ax.hist(maxsim[test["label"] == v], bins=80, alpha=.6, density=True, label=nom, color=col)
ax.axvline(rec.cold_start_sim, color="black", ls="--", label=f"seuil démarrage à froid = {rec.cold_start_sim}")
ax.set_xlabel("Similarité maximale avec un profil d'attaque connu"); ax.legend()
ax.set_title("Ressemblance des flux du test aux attaques connues"); plt.tight_layout(); savefig("05_cold_start"); plt.show()
cold_att = (maxsim[test["label"] == 1] < rec.cold_start_sim)
print(f"Flux d'attaque en démarrage à froid : {cold_att.mean():.2%} ({cold_att.sum()} flux)")
print("Catégories concernées :", test.loc[cold_att[cold_att].index, "attack_cat"].value_counts().to_dict())

# %%
weird = test[test["label"] == 1].loc[cold_att[cold_att].index[:1]] if cold_att.any() else test[test["label"] == 1].iloc[[0]]
show(weird.index[0])

# %% [markdown]
# ## 6. Sauvegarde

# %%
rec.alpha, rec.temperature = float(best["alpha"]), float(best["température"])
joblib.dump(rec, MODELS / "recommender.joblib")
print("Recommandeur sauvegardé :", MODELS / "recommender.joblib")

# %% [markdown]
# ## Synthèse du Volet C
#
# | Méthode | Precision@3 | nDCG@5 | Couverture |
# |---|---|---|---|
# | Popularité (baseline) | 0,47 | 0,47 | 28 % |
# | Tags seuls | 0,33 | 0,41 | 100 % |
# | Profils d'attaques | 0,49 | 0,55 | 100 % |
# | Hybride (profils + tags), α = 0,8 | 0,48 | 0,56 | 100 % |
# | **Classifieur + tags** | **0,70** | **0,74** | 100 % |
#
# - Les **tags seuls** sont trop grossiers (moins bons que la popularité) ; la **similarité aux profils d'attaques** apporte
#   l'essentiel du gain et la combinaison hybride l'améliore légèrement.
# - Utiliser les **probabilités du classifieur multiclasse** (volet A) comme poids par catégorie donne les meilleures
#   recommandations (Precision@3 = 0,70) : le classifieur supervisé est plus précis que la simple similarité aux centroïdes.
# - Par catégorie : excellent pour `Generic`, `Exploits`, `Shellcode`, `Worms`, `Reconnaissance` (nDCG@5 > 0,8) ; faible pour
#   `Analysis` et `DoS`, confondues avec `Exploits` (même limite qu'au volet A).
# - **Couverture de 100 %** : contrairement à la popularité, tout le catalogue est recommandé quand c'est pertinent.
# - **Démarrage à froid** : un nouvel item est rendu recommandable par similarité de contenu (rang 16,4 → 7,2 sur 19) ;
#   un comportement nouveau (0,3 % des attaques du test) déclenche une alerte spécifique et des recommandations basées sur les tags.

# %%
from nids.preprocessing import save_results
save_results("recommendation", {"methods": res_test.to_dict(orient="index"), "alpha": float(best["alpha"]), "temp": float(best["température"]),
                                "best": best_method, "cold_rank_raw": f"{rank_raw.mean():.1f} / {len(rec_cold.cms)}", "cold_rank": f"{rank_new.mean():.1f} / {len(rec_cold.cms)}", "cold_top5": f"{np.mean(rank_new <= 5):.0%}",
                                "cold_pct": f"{cold_att.mean():.1%}", "per_cat": pd.DataFrame(per_cat).T.to_dict(orient="index")})
