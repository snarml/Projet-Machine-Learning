# %% [markdown]
# # Notebook 01 — Business Understanding & Data Understanding
# **Projet : Détection d'intrusions réseau (NIDS) par Machine Learning — Dataset UNSW-NB15**
#
# Démarche **CRISP-DM** — Phases 1 et 2.
#
# | Phase | Notebook |
# |---|---|
# | 1. Business Understanding + 2. Data Understanding | **01 (ce notebook)** |
# | 3. Data Preparation | 02 |
# | 4-5. Modélisation supervisée + évaluation (Volet A) | 03 |
# | 4-5. Modélisation non supervisée (Volet B) | 04 |
# | Volet C. Recommandation de contre-mesures | 05 |
# | 6. Deployment | 06 + application Streamlit |

# %% [markdown]
# ---
# ## Phase 1 — Business Understanding
#
# ### 1.1 Contexte
# Les entreprises subissent chaque jour des attaques réseau : déni de service (DoS), balayage de ports
# (reconnaissance), exploitation de vulnérabilités, portes dérobées (backdoors), vers (worms)…
# Les **IDS à signatures** (comme Snort) ne détectent que les attaques déjà connues et le chiffrement
# massif du trafic rend l'inspection du contenu difficile. Les équipes de supervision (**SOC — Security
# Operations Center**) complètent donc les signatures par une **analyse comportementale des flux** basée sur le
# Machine Learning : on n'analyse pas le contenu des paquets, mais des statistiques sur le flux
# (durée, nombre d'octets, TTL, débit, nombre de connexions…).
#
# ### 1.2 Problématique
# > **Comment distinguer automatiquement le trafic légitime des attaques, regrouper les comportements réseau
# > et aider l'analyste SOC à choisir une contre-mesure ?**
#
# ### 1.3 Objectifs métier → objectifs ML
# | Objectif métier | Traduction ML | Volet |
# |---|---|---|
# | Lever une alerte quand un flux est malveillant | Classification binaire Normal / Attaque | A |
# | Indiquer le type d'attaque à l'analyste | Classification multiclasse (9 catégories d'attaques + Normal) | A |
# | Découvrir des comportements sans étiquettes, repérer l'anormal | Clustering (K-Means, CAH, DBSCAN) + détection d'anomalies | B |
# | Proposer une réponse adaptée | Recommandation de contre-mesures basée sur le contenu (MITRE ATT&CK) | C |
# | Mettre l'outil à disposition | Pipeline sauvegardé + application Streamlit | Déploiement |
#
# ### 1.4 Critères de succès mesurables
# Dans un SOC, **les erreurs n'ont pas le même coût** :
# - **Faux négatif** (attaque non détectée) → intrusion, vol de données, rançongiciel : **coût très élevé**.
# - **Faux positif** (fausse alerte) → temps perdu par l'analyste, « fatigue d'alerte » : coût modéré mais réel.
#
# Nous fixons donc les critères suivants (sur le jeu de test officiel, jamais vu pendant l'apprentissage) :
#
# | Critère | Cible |
# |---|---|
# | **Rappel (recall) sur la classe Attaque** | **≥ 95 %** (on rate moins de 5 % des attaques) |
# | Taux de faux positifs (FPR) | ≤ 10 % |
# | AUC ROC (binaire) | ≥ 0,95 |
# | F1 macro (multiclasse) | le plus élevé possible, analyse classe par classe |
# | Temps de prédiction | < 1 ms par flux (compatible temps réel) |
#
# ### 1.5 Risques et considérations éthiques
# - **Fuite de données** : identifiants (`id`) ou variables artefacts du banc de test → résultats trop optimistes.
# - **Dérive (drift)** : de nouvelles attaques apparaissent ; un modèle entraîné en 2015 peut se dégrader.
# - **Dataset synthétique** : UNSW-NB15 a été généré dans un laboratoire (outil IXIA PerfectStorm), le trafic réel est différent.
# - **Éthique / légalité** : expérimentations uniquement sur le dataset fourni, aucun scan ni test sur des systèmes réels.
#   Le dataset ne contient pas d'adresses IP dans la version train/test utilisée (pas de données personnelles).
# - **Licence** : usage académique libre (citation : Moustafa & Slay, *UNSW-NB15: a comprehensive data set for network
#   intrusion detection systems*, MilCIS 2015).

# %% [markdown]
# ---
# ## Phase 2 — Data Understanding
# ### 2.1 Chargement des données
# Le dataset est fourni avec un découpage officiel **training-set (175 341 flux)** / **testing-set (82 332 flux)**.
# Le jeu de test sera conservé intact pour l'évaluation finale.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW = ROOT / "data" / "raw"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

def savefig(name):
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")

train = pd.read_csv(RAW / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")
test = pd.read_csv(RAW / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
print("Train :", train.shape, " | Test :", test.shape)
train.head()

# %% [markdown]
# ### 2.2 Description des variables
# Chaque ligne est un **flux réseau** (une connexion entre une source et une destination), décrit par 42 caractéristiques
# extraites par les outils Argus et Bro-IDS, plus deux étiquettes :
# - `label` : 0 = Normal, 1 = Attaque (cible binaire)
# - `attack_cat` : catégorie d'attaque (cible multiclasse)

# %%
descriptions = {
    "id": "Identifiant de la ligne (numéro d'enregistrement)",
    "dur": "Durée totale du flux (secondes)",
    "proto": "Protocole de transport (tcp, udp, …)",
    "service": "Service applicatif (http, dns, ftp, …) ; '-' si non identifié",
    "state": "État de la connexion (FIN, INT, CON, REQ, …)",
    "spkts": "Nombre de paquets source → destination",
    "dpkts": "Nombre de paquets destination → source",
    "sbytes": "Octets envoyés source → destination",
    "dbytes": "Octets envoyés destination → source",
    "rate": "Débit en paquets par seconde",
    "sttl": "TTL (Time To Live) des paquets source",
    "dttl": "TTL des paquets destination",
    "sload": "Débit source (bits/s)",
    "dload": "Débit destination (bits/s)",
    "sloss": "Paquets source retransmis ou perdus",
    "dloss": "Paquets destination retransmis ou perdus",
    "sinpkt": "Temps moyen entre deux paquets source (ms)",
    "dinpkt": "Temps moyen entre deux paquets destination (ms)",
    "sjit": "Gigue (jitter) source (ms)",
    "djit": "Gigue destination (ms)",
    "swin": "Taille de fenêtre TCP source",
    "stcpb": "Numéro de séquence TCP initial source",
    "dtcpb": "Numéro de séquence TCP initial destination",
    "dwin": "Taille de fenêtre TCP destination",
    "tcprtt": "Temps aller-retour d'établissement TCP (synack + ackdat)",
    "synack": "Temps entre SYN et SYN-ACK",
    "ackdat": "Temps entre SYN-ACK et ACK",
    "smean": "Taille moyenne des paquets source (octets)",
    "dmean": "Taille moyenne des paquets destination (octets)",
    "trans_depth": "Profondeur de la transaction HTTP (requêtes pipelinées)",
    "response_body_len": "Taille du corps de la réponse HTTP",
    "ct_srv_src": "Nb de connexions même service + même source (100 dernières)",
    "ct_state_ttl": "Nb de connexions par combinaison état / TTL",
    "ct_dst_ltm": "Nb de connexions vers la même destination (100 dernières)",
    "ct_src_dport_ltm": "Nb de connexions même source + même port destination",
    "ct_dst_sport_ltm": "Nb de connexions même destination + même port source",
    "ct_dst_src_ltm": "Nb de connexions même source + même destination",
    "is_ftp_login": "1 si session FTP avec login/mot de passe",
    "ct_ftp_cmd": "Nb de commandes FTP dans la session",
    "ct_flw_http_mthd": "Nb de méthodes HTTP (GET, POST) dans le flux",
    "ct_src_ltm": "Nb de connexions de la même source (100 dernières)",
    "ct_srv_dst": "Nb de connexions même service + même destination",
    "is_sm_ips_ports": "1 si IP et ports source = destination",
    "attack_cat": "Catégorie d'attaque (cible multiclasse)",
    "label": "0 = Normal, 1 = Attaque (cible binaire)",
}
dico = pd.DataFrame({
    "type": train.dtypes.astype(str),
    "nb_valeurs_uniques": train.nunique(),
    "exemple": train.iloc[0],
    "description": pd.Series(descriptions),
})
dico

# %% [markdown]
# **Types de variables :** 41 numériques (dont des compteurs, des durées, des débits, des binaires) et
# 3 catégorielles (`proto`, `service`, `state`) + la cible textuelle `attack_cat`.
# Les variables peuvent être regroupées en familles :
# - **Basiques** : `dur`, `proto`, `service`, `state`, `spkts`, `sbytes`, `sttl`…
# - **Contenu** : `swin`, `stcpb`, `trans_depth`, `response_body_len`…
# - **Temporelles** : `sjit`, `sinpkt`, `tcprtt`, `synack`…
# - **Contextuelles (fenêtre des 100 dernières connexions)** : toutes les variables `ct_*`.

# %% [markdown]
# ### 2.3 Statistiques descriptives

# %%
train.describe().T.round(2)

# %%
train.describe(include="object").T

# %% [markdown]
# **Observations :**
# - Les échelles sont **très différentes** : `sbytes` va jusqu'à plusieurs millions alors que `is_ftp_login` vaut 0 ou 1
#   → une **normalisation** sera indispensable pour KNN, SVM et K-Means (algorithmes basés sur les distances).
# - Beaucoup de variables ont une **médiane à 0** et un maximum énorme → distributions très asymétriques.
# - `stcpb` / `dtcpb` sont des numéros de séquence TCP aléatoires : *a priori* aucune information utile.

# %% [markdown]
# ### 2.4 Distribution des cibles — déséquilibre des classes

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (nom, df) in zip(axes[:2], [("Train", train), ("Test", test)]):
    vc = df["label"].map({0: "Normal", 1: "Attaque"}).value_counts()
    couleurs = ["#d9534f" if i == "Attaque" else "#5cb85c" for i in vc.index]
    ax.pie(vc, labels=vc.index, autopct="%1.1f%%", colors=couleurs, startangle=90)
    ax.set_title(f"{nom} — Normal vs Attaque")
order = train["attack_cat"].value_counts().index
cats = pd.DataFrame({"Train": train["attack_cat"].value_counts(), "Test": test["attack_cat"].value_counts()}).loc[order]
cats.plot.barh(ax=axes[2], log=True)
axes[2].invert_yaxis(); axes[2].set_title("Catégories d'attaques (échelle log)"); axes[2].set_xlabel("Nombre de flux")
plt.tight_layout(); savefig("01_distribution_cibles"); plt.show()

pd.DataFrame({"train_n": train["attack_cat"].value_counts(),
              "train_%": (train["attack_cat"].value_counts(normalize=True) * 100).round(2),
              "test_n": test["attack_cat"].value_counts(),
              "test_%": (test["attack_cat"].value_counts(normalize=True) * 100).round(2)})

# %% [markdown]
# **Observations :**
# - En binaire, le train contient **68 % d'attaques** : c'est l'inverse de la réalité (les attaques sont rares
#   dans un vrai réseau). Le dataset a été construit ainsi pour avoir assez d'exemples d'attaques.
# - En multiclasse, le **déséquilibre est extrême** : `Generic` = 40 000 flux, `Worms` = **130 flux** (ratio ≈ 300).
#   Les classes rares (`Worms`, `Shellcode`, `Backdoor`, `Analysis`) seront difficiles à apprendre
#   → il faudra **pondérer les classes** ou **rééchantillonner** (uniquement sur le train).

# %% [markdown]
# ### 2.5 Valeurs manquantes et valeurs infinies

# %%
num_cols = train.select_dtypes("number").columns
print("Valeurs NaN (train) :", train.isna().sum().sum(), "| (test) :", test.isna().sum().sum())
print("Valeurs infinies (train) :", int(np.isinf(train[num_cols]).sum().sum()))

manquants_caches = pd.DataFrame({c: [(train[c] == "-").sum(), round((train[c] == "-").mean() * 100, 1)]
                                 for c in ["proto", "service", "state"]}, index=["nb '-'", "% '-'"]).T
manquants_caches

# %%
fig, ax = plt.subplots(figsize=(10, 4))
sv = train["service"].value_counts()
sv.plot.bar(ax=ax, color=["#d9534f" if s == "-" else "#337ab7" for s in sv.index])
ax.set_title("Variable 'service' : la valeur '-' (service non identifié) est majoritaire")
ax.set_ylabel("Nombre de flux")
plt.tight_layout(); savefig("01_service_valeurs_manquantes"); plt.show()

# %% [markdown]
# **Problème rencontré n°1 — valeurs manquantes « cachées » :**
# il n'y a **aucun NaN**, mais la colonne `service` contient la valeur **`'-'` dans 54 % des lignes**.
# Ce n'est pas une vraie valeur : elle signifie « service non identifié par Bro-IDS ». `pandas` ne la détecte pas comme
# manquante → il faut la repérer à la main. Comme elle concerne plus de la moitié des flux, la supprimer est impossible ;
# nous la traiterons comme **une catégorie à part entière (« none »)** car l'absence de service est elle-même informative
# (beaucoup d'attaques ne correspondent à aucun service standard).

# %% [markdown]
# ### 2.6 Doublons et étiquettes contradictoires

# %%
feat = train.drop(columns=["id"])
X_only = feat.drop(columns=["label", "attack_cat"])
n_dup = feat.duplicated().sum()
print(f"Doublons exacts (hors id) dans le train : {n_dup} ({n_dup / len(train):.1%})")
print(f"Doublons exacts (hors id) dans le test  : {test.drop(columns=['id']).duplicated().sum()}")

dup_rows = feat[X_only.duplicated(keep=False)]
grp = dup_rows.groupby(list(X_only.columns), dropna=False)
n_lbl = grp["label"].nunique()
n_cat = grp["attack_cat"].nunique()
print(f"Groupes de flux identiques avec des 'label' différents     : {(n_lbl > 1).sum()}")
print(f"Groupes de flux identiques avec des 'attack_cat' différents : {(n_cat > 1).sum()}")

print("\nPourcentage de doublons par catégorie (train) :")
(feat[feat.duplicated()]["attack_cat"].value_counts() / feat["attack_cat"].value_counts() * 100).round(1).sort_values(ascending=False).rename("% de doublons")

# %%
tr_keys = pd.util.hash_pandas_object(train.drop(columns=["id", "label", "attack_cat"]), index=False)
te_keys = pd.util.hash_pandas_object(test.drop(columns=["id", "label", "attack_cat"]), index=False)
commun = te_keys.isin(set(tr_keys))
print(f"Flux du test présents à l'identique dans le train : {commun.sum()} ({commun.mean():.1%})")

# %% [markdown]
# **Problème rencontré n°2 — doublons massifs :** **38,6 % des lignes du train (67 601) sont des doublons exacts**.
# Ils concernent surtout les attaques `Generic`, `Exploits` et `DoS` (trafic généré automatiquement et répétitif).
# Conséquences : le modèle « voit » plusieurs fois le même exemple (biais), et la validation croisée devient trop optimiste
# (le même flux peut être à la fois dans le pli d'apprentissage et dans le pli de validation).
#
# **Problème rencontré n°3 — étiquettes contradictoires :** des flux **strictement identiques** portent des étiquettes
# différentes : **229 groupes** ont des `label` différents (Normal ET Attaque) et **1 772 groupes** ont des `attack_cat`
# différentes (ex. `Exploits` une fois, `DoS` une autre). Aucun modèle ne peut les séparer :
# c'est du **bruit d'étiquetage** qui fixe une limite haute à la performance multiclasse.
#
# **Problème rencontré n°4 — recouvrement train / test :** **8 541 flux du test (10,4 %)** existent à l'identique dans le train.
# Nous le signalerons dans l'évaluation.

# %% [markdown]
# ### 2.7 Variables catégorielles : cardinalité et modalités rares

# %%
for c in ["proto", "state"]:
    vc = train[c].value_counts()
    print(f"{c} : {vc.size} modalités | 5 premières = {vc.head(5).to_dict()} | modalités avec < 100 flux : {(vc < 100).sum()}")
print("\nModalités présentes dans le TEST mais absentes du TRAIN :")
for c in ["proto", "service", "state"]:
    print(f"  {c} : {sorted(set(test[c]) - set(train[c]))}")

# %% [markdown]
# **Problème rencontré n°5 — forte cardinalité :** `proto` a **133 modalités** ; `tcp` et `udp` couvrent 82 % des flux,
# les 131 autres se partagent le reste (31 ont moins de 100 flux).
# Un one-hot encoding naïf créerait 133 colonnes presque vides → on regroupera les modalités rares dans `other`.
#
# **Problème rencontré n°6 — modalités inconnues :** `state` contient `ACC` et `CLO` dans le test mais jamais dans le train.
# L'encodeur devra gérer les catégories inconnues (`handle_unknown`), sinon le pipeline plante en production.

# %% [markdown]
# ### 2.8 Valeurs aberrantes (outliers) et asymétrie

# %%
num = train[num_cols].drop(columns=["id", "label"])
q1, q3 = num.quantile(0.25), num.quantile(0.75)
iqr = q3 - q1
outliers = ((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).mean() * 100
resume = pd.DataFrame({"skewness": num.skew().round(1), "% outliers (IQR)": outliers.round(1),
                       "% de zéros": ((num == 0).mean() * 100).round(1), "max": num.max()})
resume.sort_values("skewness", ascending=False).head(15)

# %%
cols = ["dur", "sbytes", "dbytes", "rate", "sload", "smean", "sinpkt", "ct_srv_src"]
fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for ax, c in zip(axes.ravel(), cols):
    sns.boxplot(x=train["label"], y=np.log1p(train[c]), ax=ax, palette=["#5cb85c", "#d9534f"])
    ax.set_title(f"log(1 + {c})"); ax.set_xticklabels(["Normal", "Attaque"]); ax.set_xlabel(""); ax.set_ylabel("")
plt.suptitle("Distribution (échelle log) de quelques variables selon la classe", y=1.02)
plt.tight_layout(); savefig("01_boxplots_log"); plt.show()

# %% [markdown]
# **Problème rencontré n°7 — distributions très asymétriques et outliers :** une douzaine de variables ont une
# asymétrie (skewness) > 10 (`sbytes`, `dbytes`, `sload`, `response_body_len`…). Les « outliers » détectés par la
# règle IQR **ne sont pas des erreurs** : ce sont souvent des gros transferts légitimes ou… des attaques (DoS = débit énorme).
# **Les supprimer ferait disparaître justement ce qu'on cherche à détecter.** Nous les conserverons et appliquerons une
# **transformation log(1+x)** pour réduire l'asymétrie, suivie d'une standardisation.

# %% [markdown]
# ### 2.9 Corrélations et redondance

# %%
corr = num.corr()
plt.figure(figsize=(16, 13))
sns.heatmap(corr, cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": .6})
plt.title("Matrice de corrélation (Pearson) des variables numériques")
savefig("01_correlation"); plt.show()

up = corr.abs().where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
fortes = up[up > 0.9].sort_values(ascending=False).round(3).rename("|corrélation|")
print(f"{len(fortes)} paires de variables avec |r| > 0,9 :")
fortes

# %% [markdown]
# **Problème rencontré n°8 — forte redondance :** 16 paires de variables ont une corrélation supérieure à 0,9
# (`is_ftp_login` ↔ `ct_ftp_cmd` r = 1,00 ; `sbytes` ↔ `sloss` ; `dbytes` ↔ `dloss` ; `swin` ↔ `dwin`…).
# La redondance pénalise KNN (certaines informations comptent double dans la distance) et la régression logistique
# (multicolinéarité). Solutions : supprimer une variable par paire très corrélée et/ou utiliser l'**ACP**.

# %% [markdown]
# ### 2.10 Recherche de fuites de données (data leakage)

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
tmp = train.assign(tranche=pd.cut(train["id"], 20, labels=False))
tmp.groupby("tranche")["label"].mean().plot(ax=axes[0], marker="o")
axes[0].set_title("Proportion d'attaques selon la position de la ligne (id)")
axes[0].set_xlabel("Tranche de id (0 = début du fichier)"); axes[0].set_ylabel("% d'attaques")

ct = pd.crosstab(train["sttl"], train["label"])
ct = ct[ct.sum(axis=1) > 300]
ct.columns = ["Normal", "Attaque"]
ct.plot.bar(ax=axes[1], color=["#5cb85c", "#d9534f"], log=True)
axes[1].set_title("Valeur de sttl (TTL source) selon la classe"); axes[1].set_ylabel("Nb de flux (log)")
plt.tight_layout(); savefig("01_fuites"); plt.show()
ct

# %% [markdown]
# **Problème rencontré n°9 — fuites de données :**
# 1. **`id`** : le fichier est **trié par classe** (d'abord le trafic normal, puis les attaques). Un modèle qui utiliserait
#    `id` apprendrait la position de la ligne et non le comportement réseau → **`id` sera supprimé**.
# 2. **`sttl` / `ct_state_ttl`** : la valeur du TTL est un **artefact du banc de test** UNSW (les machines attaquantes
#    avaient un TTL différent). `sttl = 31` ⇒ toujours Normal ; `sttl = 254` ⇒ attaque dans 90 % des cas.
#    Dans un vrai réseau, ce TTL dépend du système d'exploitation et du nombre de routeurs, pas de la malveillance.
#    Nous les **garderons dans le modèle principal** (car ce sont des variables réseau réelles, disponibles au moment de
#    la prédiction), mais nous ferons un **test de robustesse sans `sttl`, `dttl` et `ct_state_ttl`** pour vérifier que
#    le modèle ne dépend pas uniquement de cet artefact.
# 3. **`attack_cat`** ne doit jamais servir de variable pour prédire `label` (elle contient la réponse).

# %% [markdown]
# ### 2.11 Comparaison des distributions train / test (dérive)

# %%
from scipy.stats import ks_2samp
ks = pd.Series({c: ks_2samp(train[c], test[c]).statistic for c in num.columns}).sort_values(ascending=False)
plt.figure(figsize=(12, 4))
ks.head(15).plot.bar(color="#f0ad4e")
plt.title("Statistique de Kolmogorov-Smirnov train vs test (0 = même distribution)")
plt.ylabel("KS"); plt.tight_layout(); savefig("01_drift_ks"); plt.show()
ks.head(8).round(3)

# %% [markdown]
# Les distributions train et test sont proches mais pas identiques (les proportions de classes diffèrent : 68 % d'attaques
# dans le train contre 55 % dans le test). C'est une **légère dérive** qu'il faudra garder en tête : le test officiel est
# plus difficile que la validation croisée sur le train.

# %% [markdown]
# ### 2.12 Profil moyen de chaque catégorie d'attaque

# %%
prof_cols = ["dur", "sbytes", "dbytes", "rate", "sttl", "smean", "dmean", "ct_srv_src", "ct_dst_src_ltm"]
profil = train.groupby("attack_cat")[prof_cols].median()
plt.figure(figsize=(12, 5))
sns.heatmap(np.log1p(profil), annot=profil.round(1), fmt="g", cmap="YlOrRd", cbar_kws={"label": "log(1 + médiane)"})
plt.title("Médiane de quelques variables par catégorie d'attaque")
plt.tight_layout(); savefig("01_profil_attaques"); plt.show()

# %% [markdown]
# **Lecture :**
# - **Normal** : flux plus longs, plus d'octets reçus (`dbytes`) — de vraies conversations client/serveur.
# - **Generic / DoS / Exploits** : flux très courts, débit (`rate`) très élevé, beaucoup de connexions répétées
#   vers le même service (`ct_srv_src`) — signature d'un trafic automatisé.
# - **Reconnaissance** (scan) : très peu d'octets, aucune réponse du serveur — on « frappe à la porte » de nombreux ports.
#
# Ces profils distincts montrent que le problème est **apprenable** avec des statistiques de flux.

# %% [markdown]
# ---
# ## Synthèse — Problèmes rencontrés dans le dataset et décisions
#
# | # | Problème | Constat | Décision (notebook 02) |
# |---|---|---|---|
# | 1 | Valeurs manquantes cachées | `service = '-'` dans 54 % des flux | Catégorie à part « none » |
# | 2 | Doublons | 38,6 % de doublons exacts dans le train | Suppression des doublons du train |
# | 3 | Étiquettes contradictoires | 229 groupes (label) et 1 772 groupes (attack_cat) contradictoires | Garder l'étiquette majoritaire du groupe |
# | 4 | Recouvrement train / test | 10,4 % des flux du test déjà présents dans le train | Signalé dans l'évaluation |
# | 5 | Forte cardinalité | `proto` : 133 modalités | Regroupement des modalités rares (`other`) |
# | 6 | Modalités inconnues | `state` ACC/CLO seulement dans le test | `OneHotEncoder(handle_unknown='ignore')` |
# | 7 | Asymétrie et outliers | skewness > 10 pour 12 variables | Conservés + transformation log(1+x) + standardisation |
# | 8 | Redondance | 16 paires avec corrélation > 0,9 | Suppression des redondantes + ACP |
# | 9 | Fuites de données | `id` trié par classe ; `sttl` artefact | Suppression de `id` ; test de robustesse sans TTL |
# | 10 | Déséquilibre | binaire 68/32 ; multiclasse ratio 300 (Worms) | `class_weight` / sur-échantillonnage sur le train uniquement |
# | 11 | Échelles très différentes | de 0-1 à plusieurs millions | `StandardScaler` (dans un pipeline) |
