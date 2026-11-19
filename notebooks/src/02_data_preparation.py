# %% [markdown]
# # Notebook 02 — Data Preparation
# **Projet NIDS — UNSW-NB15 — CRISP-DM Phase 3**
#
# Objectif : transformer les données brutes en données exploitables par les modèles, en corrigeant les
# **problèmes identifiés dans le notebook 01**, **sans fuite de données**.
#
# Règle d'or appliquée dans tout ce notebook :
# > Le **jeu de test officiel** n'intervient **ni** dans le nettoyage statistique, **ni** dans l'ajustement des
# > transformations (standardisation, encodage, ACP), **ni** dans le choix des hyperparamètres.
# > Toutes les transformations qui « apprennent » sont regroupées dans un **Pipeline** scikit-learn ajusté sur le train.
#
# Le code réutilisable (nettoyage, feature engineering, pipeline) est dans le module [`nids/preprocessing.py`](../nids/preprocessing.py),
# pour être utilisé à l'identique dans les notebooks suivants **et** dans l'application de déploiement.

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
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_class_weight

from nids.preprocessing import (load_raw, basic_cleaning, deduplicate_train, build_preprocessor,
                                FlowFeatureEngineer, CAT_COLS, TARGETS, RANDOM_COLS, REDUNDANT_COLS,
                                TTL_COLS, ATTACK_ORDER, PROCESSED)

sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 60)
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)
def savefig(name): plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
RS = 42  # graine aléatoire pour la reproductibilité

train_raw, test_raw = load_raw()
print("Train brut :", train_raw.shape, "| Test brut :", test_raw.shape)

# %% [markdown]
# ## 1. Nettoyage de base (ligne à ligne)
# Ces opérations **n'apprennent rien** des données : elles peuvent être appliquées de la même façon au train,
# au test et aux nouveaux flux en production (fonction `basic_cleaning`).
#
# | Problème (notebook 01) | Correction |
# |---|---|
# | n°9 — `id` trié par classe (fuite) | Suppression de la colonne `id` |
# | n°1 — `service = '-'` (valeur manquante cachée, 54 %) | Remplacement par la catégorie explicite `none` |
# | n°12 (nouveau) — `is_ftp_login` binaire contenant 2 et 4 | Écrêtage à 1 (valeur incohérente) |
# | Homogénéité des textes | Minuscules + suppression des espaces dans les catégorielles |

# %%
print("is_ftp_login avant :", train_raw["is_ftp_login"].value_counts().to_dict())
train_c = basic_cleaning(train_raw)
test_c = basic_cleaning(test_raw)
print("is_ftp_login après :", train_c["is_ftp_login"].value_counts().to_dict())
print("service avant :", (train_raw["service"] == "-").sum(), "valeurs '-' | après :",
      (train_c["service"] == "none").sum(), "valeurs 'none'")
print("Colonne id présente ?", "id" in train_c.columns)
print("Cohérence label / attack_cat :", ((train_c["attack_cat"] == "Normal") == (train_c["label"] == 0)).all())

# %% [markdown]
# **Problème rencontré n°12 — valeurs incohérentes :** `is_ftp_login` est décrite comme binaire (0/1) mais contient
# 16 fois la valeur 4 et 6 fois la valeur 2. Ce sont probablement des compteurs de connexions FTP mal agrégés ;
# nous les ramenons à 1 (« il y a eu un login FTP »).

# %% [markdown]
# ## 2. Doublons et étiquettes contradictoires (train uniquement)
# Fonction `deduplicate_train` :
# 1. on regroupe les flux ayant **exactement les mêmes caractéristiques** ;
# 2. pour chaque groupe on garde **une seule ligne** avec la **catégorie majoritaire** du groupe ;
# 3. `label` est recalculé à partir de `attack_cat` (Normal → 0, sinon 1) pour rester cohérent.
#
# **Pourquoi pas sur le test ?** Le test représente le trafic « réel » sur lequel le modèle sera jugé : on ne le modifie
# pas. Dans un vrai réseau, les attaques automatisées produisent effectivement beaucoup de flux identiques.

# %%
train_d = deduplicate_train(train_c)
print(f"Train : {len(train_c)} → {len(train_d)} lignes ({len(train_c) - len(train_d)} supprimées, "
      f"{(len(train_c) - len(train_d)) / len(train_c):.1%})")

avant = train_c["attack_cat"].value_counts()
apres = train_d["attack_cat"].value_counts()
comp = pd.DataFrame({"avant": avant, "après": apres}).reindex(ATTACK_ORDER)
comp["% conservé"] = (comp["après"] / comp["avant"] * 100).round(1)
comp

# %%
fig, ax = plt.subplots(figsize=(12, 4.5))
comp[["avant", "après"]].plot.bar(ax=ax, log=True, color=["#bbbbbb", "#337ab7"])
ax.set_title("Nombre de flux par catégorie avant / après suppression des doublons (échelle log)")
ax.set_ylabel("Nombre de flux"); plt.xticks(rotation=30)
plt.tight_layout(); savefig("02_dedoublonnage"); plt.show()

# %% [markdown]
# **Interprétation :**
# - `Generic` perd **90 % de ses lignes** et `DoS` **76 %** : ces attaques génèrent des flux répétitifs à l'identique.
#   Sans dédoublonnage, le modèle aurait surtout « appris par cœur » quelques flux `Generic` répétés des milliers de fois.
# - Le trafic `Normal` est peu touché (92 % conservé) : les connexions légitimes sont plus variées.
# - Le train dédoublonné contient maintenant **51 % de Normal / 49 % d'attaques** : l'équilibre binaire s'est inversé.
# - Contrepartie : le test, lui, contient encore beaucoup de flux `Generic` répétés. Si le modèle reconnaît bien un flux
#   `Generic`, il sera récompensé de nombreuses fois → nous analyserons aussi les résultats **par classe**.

# %% [markdown]
# ## 3. Sélection des variables
# ### 3.1 Variables aléatoires (`stcpb`, `dtcpb`)
# Ce sont les **numéros de séquence TCP initiaux**, choisis aléatoirement par le système d'exploitation pour
# chaque connexion (sécurité contre l'usurpation de session). Ils ne portent aucune information sur le comportement.

# %%
from sklearn.feature_selection import mutual_info_classif
sample = train_d.sample(20000, random_state=RS)
num_cols = sample.select_dtypes("number").columns.drop(TARGETS, errors="ignore")
mi = pd.Series(mutual_info_classif(sample[num_cols], sample["label"], random_state=RS), index=num_cols).sort_values()
plt.figure(figsize=(12, 9))
mi.plot.barh(color=["#d9534f" if c in RANDOM_COLS else "#337ab7" for c in mi.index])
plt.title("Information mutuelle entre chaque variable et la cible (label)")
plt.xlabel("Information mutuelle"); plt.tight_layout(); savefig("02_information_mutuelle"); plt.show()
mi.loc[RANDOM_COLS].round(3)

# %% [markdown]
# `stcpb` et `dtcpb` ont une information mutuelle **quasi nulle** (< 0,01) avec la cible : cela confirme qu'un numéro
# de séquence aléatoire ne dit rien du comportement. Les garder ajouterait seulement du **bruit** dans les distances
# (KNN, K-Means) → **suppression**. À l'inverse, `sttl`, `ct_state_ttl`, `smean`, `sbytes` sont parmi les plus informatives.
#
# ### 3.2 Variables redondantes (|r| > 0,95)
# Recalcul des corrélations **sur le train nettoyé** :

# %%
corr = train_d[num_cols].corr().abs()
pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
pairs = pairs[pairs > 0.95].sort_values(ascending=False).round(3).reset_index()
pairs.columns = ["variable 1", "variable 2", "|r|"]
pairs["variable supprimée"] = [a if a in REDUNDANT_COLS else (b if b in REDUNDANT_COLS else "— (gardées, ratio créé)")
                               for a, b in zip(pairs["variable 1"], pairs["variable 2"])]
pairs

# %% [markdown]
# **Règle de choix :** dans chaque paire, on supprime la variable la moins interprétable ou la plus « dérivée » :
# - `ct_ftp_cmd` (= `is_ftp_login`), `sloss`/`dloss` (pertes ≈ proportionnelles aux octets), `dwin` (= `swin`).
# - `ct_srv_dst` et `ct_src_dport_ltm` étaient corrélés à plus de 0,96 avec d'autres compteurs `ct_*` sur les données
#   brutes (notebook 01). Après dédoublonnage leur corrélation baisse (0,91 et 0,83) — **les doublons gonflaient
#   artificiellement les corrélations** — mais ils restent des quasi-copies d'autres compteurs : on les supprime aussi
#   pour alléger les modèles.
# - Les paires `spkts`/`sbytes` et `dpkts`/`dbytes` sont **conservées** : le nombre de paquets et le nombre d'octets n'ont pas
#   le même sens (beaucoup de petits paquets = scan ; peu de gros paquets = transfert). Nous créons plutôt une variable
#   `bytes_per_pkt` qui combine les deux.
#
# ### 3.3 Variables TTL
# `sttl`, `dttl`, `ct_state_ttl` sont **conservées** dans le modèle principal mais une **version du pipeline sans TTL**
# (`drop_ttl=True`) sera évaluée dans le notebook 03 (test de robustesse face à l'artefact identifié au notebook 01).

# %% [markdown]
# ## 4. Feature engineering
# Trois variables sont créées à partir de connaissances réseau (classe `FlowFeatureEngineer`) :
#
# | Nouvelle variable | Formule | Intuition métier |
# |---|---|---|
# | `bytes_ratio` | sbytes / (dbytes + 1) | Un scan ou un DoS envoie beaucoup sans recevoir de réponse → ratio très élevé |
# | `pkts_ratio` | spkts / (dpkts + 1) | Même idée en nombre de paquets |
# | `bytes_per_pkt` | (sbytes + dbytes) / (spkts + dpkts + 1) | Taille moyenne des paquets : petits paquets = sondage, gros = transfert |
#
# Le « +1 » évite la division par zéro (valeurs infinies) quand le serveur ne répond pas.

# %%
fe = FlowFeatureEngineer().fit_transform(train_d)
fe["attack_cat"] = train_d["attack_cat"].values
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, c in zip(axes, ["bytes_ratio", "pkts_ratio", "bytes_per_pkt"]):
    sns.boxplot(data=fe, y="attack_cat", x=np.log1p(fe[c]), order=ATTACK_ORDER, ax=ax, showfliers=False)
    ax.set_title(f"log(1 + {c})"); ax.set_ylabel(""); ax.set_xlabel("")
plt.suptitle("Nouvelles variables par catégorie d'attaque", y=1.02)
plt.tight_layout(); savefig("02_feature_engineering"); plt.show()
print("Valeurs infinies créées :", int(np.isinf(fe.select_dtypes("number")).sum().sum()))
print("Nombre de colonnes après feature engineering :", fe.shape[1] - 1)

# %% [markdown]
# Les nouvelles variables séparent bien certaines catégories : par exemple `Reconnaissance` et `Generic` ont des
# `bytes_per_pkt` très différents de `Normal`.

# %% [markdown]
# ## 5. Découpage train / validation / test sans fuite
# | Jeu | Origine | Rôle |
# |---|---|---|
# | **Train** (80 % du train officiel dédoublonné) | training-set | Apprentissage des modèles et des transformations |
# | **Validation** (20 % du train officiel dédoublonné) | training-set | Réglage des hyperparamètres, choix du seuil |
# | **Test** (testing-set officiel, intact) | testing-set | Évaluation finale **unique** |
#
# Le découpage est **stratifié sur `attack_cat`** pour garder la même proportion de chaque catégorie (important pour `Worms`).
# Comme les doublons ont été supprimés **avant** le découpage, un même flux ne peut pas se trouver à la fois dans
# le train et dans la validation.
#
# *Remarque :* le cahier des charges suggère un découpage temporel quand c'est pertinent. Le fichier train/test de
# UNSW-NB15 ne contient pas d'horodatage (supprimé par les auteurs), mais le découpage officiel train/test correspond
# à des captures différentes, ce qui joue un rôle équivalent.

# %%
train_set, val_set = train_test_split(train_d, test_size=0.2, stratify=train_d["attack_cat"], random_state=RS)
test_set = test_c.copy()
for nom, d in [("train", train_set), ("validation", val_set), ("test", test_set)]:
    print(f"{nom:<11}: {len(d):>6} flux | % attaques = {d['label'].mean():.1%}")

def key(d): return set(pd.util.hash_pandas_object(d.drop(columns=TARGETS), index=False))
print("\nFlux communs train ∩ validation :", len(key(train_set) & key(val_set)))
print("Flux du test présents dans le train :", len(key(test_set.drop_duplicates()) & key(train_set)))

pd.DataFrame({n: d["attack_cat"].value_counts(normalize=True).mul(100).round(2)
              for n, d in [("train %", train_set), ("val %", val_set), ("test %", test_set)]}).reindex(ATTACK_ORDER)

# %% [markdown]
# **Vérifications :** aucun flux commun entre train et validation (pas de fuite). Environ 1 000 flux distincts du test
# existent aussi dans le train : c'est une propriété du dataset officiel (des attaques identiques rejouées dans les deux
# captures), pas une erreur de notre découpage.
#
# **Attention à la différence de distribution :** `Generic` représente 3,9 % du train dédoublonné mais **22,9 % du test**
# (où les doublons sont conservés). Les métriques globales sur le test seront donc fortement influencées par `Generic`.

# %%
train_set.to_csv(PROCESSED / "train.csv", index=False)
val_set.to_csv(PROCESSED / "val.csv", index=False)
test_set.to_csv(PROCESSED / "test.csv", index=False)
print("Fichiers sauvegardés dans", PROCESSED)

# %% [markdown]
# ## 6. Encodage, transformation log et normalisation (Pipeline)
# Le préprocesseur (`build_preprocessor`) enchaîne :
# 1. **Feature engineering** (section 4) + suppression des colonnes inutiles ;
# 2. **Variables numériques** : `log(1 + x)` pour réduire l'asymétrie (toutes les variables sont ≥ 0), puis
#    **StandardScaler** (moyenne 0, écart-type 1) — indispensable pour KNN, SVM et K-Means qui utilisent des distances ;
# 3. **Variables catégorielles** : **One-Hot Encoding** avec
#    - `min_frequency=100` : les modalités rares (ex. les 128 protocoles peu fréquents) sont regroupées dans une
#      colonne `infrequent` → résout le problème n°5 (cardinalité) ;
#    - `handle_unknown='infrequent_if_exist'` : une modalité jamais vue (ex. `state = ACC` dans le test) est envoyée vers
#      `infrequent` au lieu de faire planter le pipeline → résout le problème n°6.
#
# **Pourquoi le One-Hot et pas un Label Encoding ?** `proto`, `service`, `state` sont des variables **nominales** (pas
# d'ordre) : coder `tcp=1, udp=2, icmp=3` ferait croire à KNN que `icmp` est « plus loin » de `tcp` que `udp`.
#
# **Pourquoi log + StandardScaler plutôt que MinMaxScaler ?** Avec des valeurs extrêmes (outliers conservés),
# MinMax écraserait presque toutes les valeurs près de 0. Le log ramène les ordres de grandeur, puis la standardisation centre-réduit.

# %%
X_train, y_train = train_set.drop(columns=TARGETS), train_set["label"]
pre = build_preprocessor()
Xt_train = pre.fit_transform(X_train)                 # fit UNIQUEMENT sur le train
feature_names = pre[-1].get_feature_names_out()
Xt_val = pre.transform(val_set.drop(columns=TARGETS))
Xt_test = pre.transform(test_set.drop(columns=TARGETS))
print("Matrice train :", Xt_train.shape, "| val :", Xt_val.shape, "| test :", Xt_test.shape)
print("NaN :", np.isnan(Xt_train).sum(), "| infinis :", np.isinf(Xt_train).sum())
print("\nModalités retenues par le one-hot :")
for c, cats in zip(CAT_COLS, pre[-1].named_transformers_["cat"].categories_):
    print(f"  {c}: {len(cats)} modalités vues, colonnes créées = "
          f"{[f for f in feature_names if f.startswith(c + '_')]}")

# %%
Xdf = pd.DataFrame(Xt_train, columns=feature_names)
fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for i, c in enumerate(["sbytes", "dur", "rate", "sload"]):
    axes[0, i].hist(X_train[c], bins=60, color="#bbbbbb"); axes[0, i].set_title(f"{c} brut (skew = {X_train[c].skew():.1f})")
    axes[1, i].hist(Xdf[c], bins=60, color="#337ab7"); axes[1, i].set_title(f"{c} après log + standardisation (skew = {Xdf[c].skew():.1f})")
plt.tight_layout(); savefig("02_avant_apres_transformation"); plt.show()
print("Moyennes après transformation (≈0) :", Xdf[["sbytes", "dur", "rate"]].mean().round(3).to_dict())
print("Écarts-types après transformation (≈1) :", Xdf[["sbytes", "dur", "rate"]].std().round(3).to_dict())

# %% [markdown]
# L'asymétrie est fortement réduite (voir les skewness dans les titres), et toutes les variables numériques ont maintenant
# la même échelle (moyenne 0, écart-type 1).

# %% [markdown]
# ## 7. Traitement du déséquilibre des classes
# Après dédoublonnage, le binaire est équilibré (≈ 51/49) mais le **multiclasse reste très déséquilibré** :

# %%
counts = train_set["attack_cat"].value_counts().reindex(ATTACK_ORDER)
weights = compute_class_weight("balanced", classes=np.array(ATTACK_ORDER), y=train_set["attack_cat"])
imb = pd.DataFrame({"nb flux (train)": counts, "%": (counts / counts.sum() * 100).round(2),
                    "poids class_weight='balanced'": weights.round(2)})
print(f"Ratio classe majoritaire / minoritaire : {counts.max() / counts.min():.0f}  (Normal / Worms)")
imb

# %% [markdown]
# Trois stratégies seront **comparées dans le notebook 03** :
#
# | Stratégie | Principe | Avantage | Inconvénient |
# |---|---|---|---|
# | **Pondération** (`class_weight='balanced'`) | Une erreur sur `Worms` coûte ~ 80 fois plus qu'une erreur sur `Normal` | Aucune donnée inventée, rapide | Pas disponible pour KNN |
# | **Sur-échantillonnage SMOTE** | Création de flux synthétiques par interpolation entre voisins d'une classe rare | Plus d'exemples rares | Risque de flux irréalistes, plus lent |
# | **Sous-échantillonnage** | Suppression aléatoire de flux des classes majoritaires | Rapide | Perte d'information |
#
# **Règle anti-fuite :** le rééchantillonnage s'applique **uniquement au jeu d'apprentissage**, et **à l'intérieur** de la
# validation croisée (pipeline `imblearn`) : la validation et le test gardent leur distribution réelle.
# Démonstration de l'effet de SMOTE sur le train (le résultat n'est pas sauvegardé) :

# %%
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
y_cat = train_set["attack_cat"]
cible_smote = {c: max(n, 2000) for c, n in y_cat.value_counts().items()}
X_sm, y_sm = SMOTE(sampling_strategy=cible_smote, random_state=RS).fit_resample(Xt_train, y_cat)
cible_under = {c: min(n, 5000) for c, n in y_cat.value_counts().items()}
X_us, y_us = RandomUnderSampler(sampling_strategy=cible_under, random_state=RS).fit_resample(Xt_train, y_cat)
demo = pd.DataFrame({"original": y_cat.value_counts(), "SMOTE (min 2000)": pd.Series(y_sm).value_counts(),
                     "Sous-échant. (max 5000)": pd.Series(y_us).value_counts()}).reindex(ATTACK_ORDER)
demo.plot.bar(figsize=(12, 4.5), log=True); plt.title("Effet des stratégies de rééquilibrage (train uniquement)")
plt.ylabel("Nb de flux (log)"); plt.xticks(rotation=30); plt.tight_layout(); savefig("02_reequilibrage"); plt.show()
demo

# %% [markdown]
# ## 8. Réduction de dimension — Analyse en Composantes Principales (ACP)
# L'ACP est ajustée **sur le train transformé uniquement**. Elle sert à :
# 1. mesurer la **redondance** restante entre variables ;
# 2. **visualiser** les données en 2D (et plus tard les clusters, notebook 04) ;
# 3. éventuellement **accélérer** KNN et SVM en réduisant le nombre de dimensions.

# %%
pca_full = PCA(random_state=RS).fit(Xt_train)
cum = np.cumsum(pca_full.explained_variance_ratio_)
n90, n95, n99 = [int(np.argmax(cum >= s) + 1) for s in (0.90, 0.95, 0.99)]
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.bar(range(1, len(cum) + 1), pca_full.explained_variance_ratio_, alpha=.6, label="variance de chaque composante")
ax.plot(range(1, len(cum) + 1), cum, "o-", color="#d9534f", label="variance cumulée")
for s, n in [(0.90, n90), (0.95, n95)]:
    ax.axhline(s, ls="--", color="gray"); ax.text(len(cum) - 8, s + 0.01, f"{s:.0%} → {n} composantes")
ax.set_xlabel("Composante principale"); ax.set_ylabel("Variance expliquée"); ax.legend(loc="center right")
ax.set_title("ACP — éboulis des valeurs propres et variance cumulée")
plt.tight_layout(); savefig("02_acp_variance"); plt.show()
print(f"{Xt_train.shape[1]} variables → {n90} composantes pour 90 %, {n95} pour 95 %, {n99} pour 99 % de la variance")

# %%
pca2 = PCA(n_components=2, random_state=RS).fit(Xt_train)
idx = np.random.RandomState(RS).choice(len(Xt_train), 15000, replace=False)
P = pca2.transform(Xt_train[idx])
lab = train_set["label"].values[idx]; cat = train_set["attack_cat"].values[idx]
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for v, nom, col in [(0, "Normal", "#5cb85c"), (1, "Attaque", "#d9534f")]:
    axes[0].scatter(P[lab == v, 0], P[lab == v, 1], s=4, alpha=.4, c=col, label=nom)
axes[0].legend(markerscale=4); axes[0].set_title("Projection ACP (2 premières composantes) — Normal vs Attaque")
pal = dict(zip(ATTACK_ORDER, sns.color_palette("tab10", 10)))
for c in ATTACK_ORDER:
    m = cat == c
    axes[1].scatter(P[m, 0], P[m, 1], s=4 if c == "Normal" else 7, alpha=.5, color=pal[c], label=c)
axes[1].legend(markerscale=3, fontsize=9); axes[1].set_title("Projection ACP — par catégorie d'attaque")
for ax in axes:
    ax.set_xlabel(f"CP1 ({pca2.explained_variance_ratio_[0]:.1%})"); ax.set_ylabel(f"CP2 ({pca2.explained_variance_ratio_[1]:.1%})")
plt.tight_layout(); savefig("02_acp_projection"); plt.show()

# %%
load = pd.DataFrame(pca2.components_.T, index=feature_names, columns=["CP1", "CP2"])
top = pd.concat([load["CP1"].abs().nlargest(8).rename("|poids| CP1"), load["CP2"].abs().nlargest(8).rename("|poids| CP2")], axis=1)
top.round(3)

# %% [markdown]
# **Interprétation de l'ACP :**
# - **15 composantes sur 54 suffisent pour garder 95 % de la variance** (11 pour 90 %) : il reste beaucoup de redondance
#   (notamment entre les colonnes one-hot et les variables numériques liées).
# - **CP1 (34 % de la variance)** est portée par `sjit`, `djit`, `rate`, `sload`, `dttl`, `swin`, `dbytes` : elle mesure
#   l'existence d'un **vrai dialogue** (le serveur répond, fenêtre TCP ouverte, gigue des deux côtés). À gauche
#   (CP1 ≈ −8) on trouve des flux courts unidirectionnels à très haut débit : le nuage orange `Generic`.
# - **CP2 (18 %)** est portée par `ct_state_ttl`, `sttl`, `dload` et les temps de poignée de main TCP (`tcprtt`, `synack`,
#   `ackdat`) : elle sépare **presque parfaitement Normal (CP2 < 0) et Attaques (CP2 > 0)** — on retrouve l'effet TTL
#   identifié au notebook 01.
# - En 2D, `Exploits`, `Fuzzers`, `DoS`, `Analysis` et `Backdoor` se **superposent** dans le même nuage → la
#   classification multiclasse sera beaucoup plus difficile que la binaire.
#
# **Décision :** les modèles supervisés seront entraînés sur toutes les variables transformées (la performance prime) ;
# l'ACP sera utilisée pour la **visualisation** et testée comme **accélération** pour KNN/SVM dans le notebook 03.

# %%
joblib.dump(pre, MODELS / "preprocessor.joblib")
print("Préprocesseur ajusté sauvegardé :", MODELS / "preprocessor.joblib")

# %% [markdown]
# ## Synthèse de la préparation des données
#
# | Étape | Ce qui a été fait | Problème(s) résolu(s) |
# |---|---|---|
# | Nettoyage de base | Suppression `id`, `service '-'` → `none`, `is_ftp_login` écrêté | n°1, n°9, n°12 |
# | Dédoublonnage | 175 341 → 101 040 flux uniques, étiquette majoritaire | n°2, n°3 |
# | Sélection | Suppression de 2 variables aléatoires + 6 redondantes | n°8 |
# | Feature engineering | `bytes_ratio`, `pkts_ratio`, `bytes_per_pkt` | — |
# | Découpage | Train 80 % / Validation 20 % (stratifiés) / Test officiel intact | Absence de fuite |
# | Transformation | log(1+x) + StandardScaler ; One-Hot avec modalités rares/inconnues | n°5, n°6, n°7, n°11 |
# | Déséquilibre | Pondération / SMOTE / sous-échantillonnage (train seulement), comparés au notebook 03 | n°10 |
# | ACP | Variance, projection 2D, interprétation des axes | n°8 (redondance) |
#
# **Fichiers produits :** `data/processed/train.csv`, `val.csv`, `test.csv`, `models/preprocessor.joblib`.
