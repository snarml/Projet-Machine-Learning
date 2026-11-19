"""Préparation des données UNSW-NB15 — code réutilisé par tous les notebooks et par l'application.

Principe anti-fuite : tout ce qui « apprend » quelque chose des données (catégories du one-hot,
moyenne/écart-type de la standardisation, ACP) est placé DANS un Pipeline scikit-learn,
qui n'est ajusté (fit) que sur le jeu d'apprentissage.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

ID_COLS = ["id"]
TARGETS = ["label", "attack_cat"]
CAT_COLS = ["proto", "service", "state"]
# Numéros de séquence TCP initiaux : aléatoires par construction, aucune information comportementale
RANDOM_COLS = ["stcpb", "dtcpb"]
# Une variable de chaque paire très corrélée (|r| > 0,95), justifié dans le notebook 02
REDUNDANT_COLS = ["ct_ftp_cmd", "sloss", "dloss", "dwin", "ct_srv_dst", "ct_src_dport_ltm"]
# Variables liées au TTL : artefact possible du banc de test (test de robustesse)
TTL_COLS = ["sttl", "dttl", "ct_state_ttl"]

ATTACK_ORDER = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
                "Analysis", "Backdoor", "Shellcode", "Worms"]


def load_raw():
    """Charge le découpage officiel train / test."""
    train = pd.read_csv(RAW / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")
    test = pd.read_csv(RAW / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
    return train, test


def basic_cleaning(df):
    """Nettoyage « ligne à ligne » sans apprentissage : applicable au train, au test et en production."""
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns]).copy()
    for c in CAT_COLS:
        df[c] = df[c].astype(str).str.strip().str.lower()
    df["service"] = df["service"].replace("-", "none")          # valeur manquante cachée
    df["is_ftp_login"] = df["is_ftp_login"].clip(upper=1)       # binaire contenant 2 et 4
    if "attack_cat" in df.columns:
        df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
    return df


def deduplicate_train(df):
    """Supprime les doublons du TRAIN et résout les étiquettes contradictoires.

    Pour un groupe de flux identiques (mêmes caractéristiques), on garde une seule ligne
    avec la catégorie d'attaque majoritaire du groupe ; `label` est recalculé depuis `attack_cat`.
    À ne jamais appliquer au jeu de test (il doit rester représentatif du trafic réel).
    """
    feats = [c for c in df.columns if c not in TARGETS]
    key = pd.util.hash_pandas_object(df[feats], index=False)
    majority = (df.assign(_k=key.values)
                  .groupby("_k")["attack_cat"]
                  .agg(lambda s: s.value_counts().index[0]))
    out = df.assign(_k=key.values).drop_duplicates("_k").copy()
    out["attack_cat"] = out["_k"].map(majority)
    out["label"] = (out["attack_cat"] != "Normal").astype(int)
    return out.drop(columns="_k").reset_index(drop=True)


class FlowFeatureEngineer(BaseEstimator, TransformerMixin):
    """Création de variables + suppression des colonnes inutiles / redondantes (sans apprentissage)."""

    def __init__(self, drop_ttl=False):
        self.drop_ttl = drop_ttl

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["bytes_ratio"] = X["sbytes"] / (X["dbytes"] + 1)      # asymétrie de l'échange
        X["pkts_ratio"] = X["spkts"] / (X["dpkts"] + 1)
        X["bytes_per_pkt"] = (X["sbytes"] + X["dbytes"]) / (X["spkts"] + X["dpkts"] + 1)
        drop = ID_COLS + TARGETS + RANDOM_COLS + REDUNDANT_COLS + (TTL_COLS if self.drop_ttl else [])
        return X.drop(columns=[c for c in drop if c in X.columns])

    def get_feature_names_out(self, input_features=None):
        return None


def build_preprocessor(drop_ttl=False, min_frequency=100):
    """Pipeline complet : feature engineering → log(1+x) + standardisation | one-hot des catégorielles."""
    numeric = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                sparse_output=False)
    columns = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, CAT_COLS),
    ], verbose_feature_names_out=False)
    return Pipeline([("features", FlowFeatureEngineer(drop_ttl=drop_ttl)), ("columns", columns)])


def load_processed():
    """Charge les jeux préparés par le notebook 02."""
    tr = pd.read_csv(PROCESSED / "train.csv")
    va = pd.read_csv(PROCESSED / "val.csv")
    te = pd.read_csv(PROCESSED / "test.csv")
    return tr, va, te


def split_xy(df, target="label"):
    return df.drop(columns=TARGETS), df[target]


def save_results(section, data):
    """Enregistre des résultats chiffrés dans reports/results.json (utilisé par le rapport et la présentation)."""
    import json
    path = ROOT / "reports" / "results.json"
    allres = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allres[section] = data
    path.write_text(json.dumps(allres, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
