"""Volet C — Recommandation de contre-mesures basée sur le contenu.

Deux sources de « contenu » sont combinées :
1. Profil du flux vs profils des attaques connues : similarité cosinus entre le vecteur standardisé du flux et
   le vecteur moyen (centroïde) de chaque catégorie d'attaque du train → poids par catégorie → contre-mesures
   pertinentes pour ces catégories (matrice attaque × contre-mesure construite par l'équipe, liée à MITRE ATT&CK).
2. Profil comportemental du flux vs description des contre-mesures : tags (débit élevé, pas de réponse,
   HTTP, DNS…) calculés sur le flux, comparés aux tags de chaque contre-mesure (similarité cosinus).

Le score final est hybride : alpha × (partie « attaques connues ») + (1 − alpha) × (partie « tags »).
Si le flux ne ressemble à aucune attaque connue (similarité max faible) → démarrage à froid : on bascule sur
les tags seuls et on signale « comportement nouveau » à l'analyste.
"""
from pathlib import Path

import numpy as np
import pandas as pd

KNOWLEDGE = Path(__file__).resolve().parent.parent / "data" / "knowledge"
TAGS = ["high_rate", "many_connections", "short_flow", "no_response", "tcp_incomplete", "large_payload",
        "http", "dns", "ftp", "smtp", "udp", "unusual_proto"]
TAG_LABELS = {"high_rate": "débit très élevé", "many_connections": "nombreuses connexions répétées",
              "short_flow": "flux très court", "no_response": "aucune réponse du serveur",
              "tcp_incomplete": "connexion TCP non terminée", "large_payload": "volume envoyé anormalement grand",
              "http": "service HTTP", "dns": "service DNS", "ftp": "service FTP", "smtp": "messagerie (SMTP/POP3)",
              "udp": "protocole UDP", "unusual_proto": "protocole inhabituel"}


def load_knowledge():
    attacks = pd.read_csv(KNOWLEDGE / "attack_mitre.csv")
    cms = pd.read_csv(KNOWLEDGE / "countermeasures.csv")
    rel = pd.read_csv(KNOWLEDGE / "relevance.csv").set_index("attack_cat")
    return attacks, cms, rel


def _l2(a):
    a = np.asarray(a, dtype=float)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(n == 0, 1, n)


class CountermeasureRecommender:
    def __init__(self, alpha=0.7, temperature=0.05, cold_start_sim=0.3):
        self.alpha = alpha
        self.temperature = temperature
        self.cold_start_sim = cold_start_sim

    # ------------------------------------------------------------------ apprentissage
    def fit(self, train_df, preprocessor):
        """train_df : jeu d'apprentissage nettoyé (avec attack_cat) ; preprocessor : pipeline déjà ajusté."""
        self.pre = preprocessor
        self.attacks, self.cms, rel = load_knowledge()
        self.attack_names = list(rel.index)
        self.rel = rel[self.cms["cm_id"]].values / 3.0                         # pertinence normalisée 0..1
        Z = preprocessor.transform(train_df.drop(columns=["label", "attack_cat"], errors="ignore"))
        cats = train_df["attack_cat"].values
        self.profiles = pd.DataFrame(_l2(np.vstack([Z[cats == c].mean(axis=0) for c in self.attack_names + ["Normal"]])),
                                     index=self.attack_names + ["Normal"])
        normal = train_df[train_df["attack_cat"] == "Normal"]
        self.thr = {"rate": float(normal["rate"].quantile(0.95)), "sbytes": float(normal["sbytes"].quantile(0.95)),
                    "ct": float(normal["ct_srv_src"].quantile(0.90)), "dur": float(normal["dur"].quantile(0.10))}
        self.item_tags = np.array([[1.0 if t in str(s).split() else 0.0 for t in TAGS] for s in self.cms["tags"]])
        return self

    # ------------------------------------------------------------------ profils du flux
    def flow_tags(self, df):
        t = pd.DataFrame(index=df.index)
        t["high_rate"] = df["rate"] > self.thr["rate"]
        t["many_connections"] = (df["ct_srv_src"] > self.thr["ct"]) | (df["ct_dst_src_ltm"] > self.thr["ct"])
        t["short_flow"] = df["dur"] <= self.thr["dur"]
        t["no_response"] = df["dbytes"] == 0
        t["tcp_incomplete"] = (df["proto"] == "tcp") & (~df["state"].isin(["fin", "con"]))
        t["large_payload"] = df["sbytes"] > self.thr["sbytes"]
        t["http"] = df["service"] == "http"
        t["dns"] = df["service"] == "dns"
        t["ftp"] = df["service"].isin(["ftp", "ftp-data"])
        t["smtp"] = df["service"].isin(["smtp", "pop3"])
        t["udp"] = df["proto"] == "udp"
        t["unusual_proto"] = ~df["proto"].isin(["tcp", "udp"])
        return t[TAGS].astype(float)

    def attack_similarity(self, df):
        """Similarité cosinus entre chaque flux et le profil moyen de chaque catégorie (y compris Normal)."""
        Z = _l2(self.pre.transform(df.drop(columns=["label", "attack_cat"], errors="ignore")))
        return pd.DataFrame(Z @ self.profiles.values.T, index=df.index, columns=self.profiles.index)

    def _softmax(self, S):
        e = np.exp((S - S.max(axis=1, keepdims=True)) / self.temperature)
        return e / e.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------ scores
    def score(self, df, method="hybrid", proba=None):
        """Retourne (scores n × contre-mesures, poids n × attaques, indicateur démarrage à froid)."""
        sims = self.attack_similarity(df)[self.attack_names].values
        cold = sims.max(axis=1) < self.cold_start_sim
        if proba is not None:                               # probabilités du classifieur multiclasse (sans Normal)
            P = proba[self.attack_names].values
            W = P / np.clip(P.sum(axis=1, keepdims=True), 1e-9, None)
        else:
            W = self._softmax(sims)
        attack_part = W @ self.rel
        tag_part = _l2(self.flow_tags(df).values) @ _l2(self.item_tags).T
        if method == "attack_profile":
            S = attack_part
        elif method == "tags":
            S = tag_part
        else:
            S = self.alpha * attack_part + (1 - self.alpha) * tag_part
            S[cold] = tag_part[cold]                         # démarrage à froid → tags seuls
        return S, pd.DataFrame(W, index=df.index, columns=self.attack_names), cold

    def recommend(self, df, k=5, method="hybrid", proba=None):
        """Top-k contre-mesures par flux (liste de DataFrames)."""
        S, W, cold = self.score(df, method, proba)
        tags = self.flow_tags(df)
        out = []
        for i in range(len(df)):
            top = np.argsort(-S[i])[:k]
            rec = self.cms.iloc[top][["cm_id", "nom", "type", "mitre_mitigation", "description"]].copy()
            rec.insert(0, "rang", range(1, len(top) + 1))
            rec["score"] = S[i, top].round(3)
            rec.attrs["attaques_proches"] = W.iloc[i].sort_values(ascending=False).head(3).round(3).to_dict()
            rec.attrs["comportements"] = [TAG_LABELS[t] for t in TAGS if tags.iloc[i][t] > 0]
            rec.attrs["demarrage_a_froid"] = bool(cold[i])
            out.append(rec.reset_index(drop=True))
        return out
