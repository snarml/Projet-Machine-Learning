"""Service d'inférence : charge tous les modèles sauvegardés et analyse des flux réseau.

Utilisé par le notebook 06 (fonction de prédiction) et par l'application Streamlit.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from nids.preprocessing import basic_cleaning, ATTACK_ORDER
from nids.recommender import load_knowledge

MODELS = Path(__file__).resolve().parent.parent / "models"


class NIDSService:
    def __init__(self, models_dir=MODELS):
        d = Path(models_dir)
        self.card = json.loads((d / "model_card.json").read_text(encoding="utf-8"))
        self.binary = joblib.load(d / "binary_pipeline.joblib")
        self.threshold = float(self.card["binary_threshold"])
        self.multi = joblib.load(d / "multiclass_pipeline.joblib")
        self.anomaly = joblib.load(d / "anomaly_detector.joblib")
        self.clustering = joblib.load(d / "clustering.joblib")
        self.recommender = joblib.load(d / "recommender.joblib")
        self.attacks_kb = load_knowledge()[0].set_index("attack_cat")
        prof = pd.DataFrame(self.clustering["segment_profile"])
        self.segment_names = {int(r["cluster"]): f"Segment {int(r['cluster'])} — {r['proto dominant']}/{r['service dominant']} "
                                                  f"(majorité {r['catégorie dominante']}, {r['% attaques']:.0f} % d'attaques)"
                              for _, r in prof.iterrows()}

    # ------------------------------------------------------------------
    def _binary_score(self, X):
        if hasattr(self.binary, "predict_proba"):
            return self.binary.predict_proba(X)[:, 1]
        return self.binary.decision_function(X)

    def analyze(self, flows: pd.DataFrame, k=5):
        """Analyse un DataFrame de flux bruts (mêmes colonnes que UNSW-NB15). Retourne un DataFrame de résultats
        et la liste des recommandations (une par flux)."""
        df = basic_cleaning(flows)
        X = df.drop(columns=["label", "attack_cat"], errors="ignore")
        score = self._binary_score(X)
        is_attack = score >= self.threshold

        res = pd.DataFrame(index=flows.index)
        res["score_attaque"] = score
        res["alerte"] = is_attack
        # Seuil à deux niveaux (autoriser / vérifier / bloquer)
        hi = self.card.get("block_threshold", None)
        res["décision"] = np.where(~is_attack, "AUTORISER", "VÉRIFIER")
        if hi is not None:
            res.loc[score >= hi, "décision"] = "BLOQUER"

        # Type d'attaque
        res["type_prédit"] = self.multi.predict(X)
        proba = None
        if hasattr(self.multi, "predict_proba"):
            proba = pd.DataFrame(self.multi.predict_proba(X), columns=self.multi.classes_, index=flows.index)
            res["confiance_type"] = proba.max(axis=1).values

        # Anomalie (DBSCAN entraîné sur le trafic normal)
        a = self.anomaly
        P = a["pca"].transform(a["preprocessor"].transform(X))
        dist = a["nn_core"].kneighbors(P)[0][:, 0]
        res["distance_au_normal"] = dist
        res["anomalie"] = dist > a["eps"]

        # Segment de comportement (K-Means)
        c = self.clustering
        seg = c["kmeans"].predict(c["pca"].transform(c["preprocessor"].transform(X)))
        res["segment"] = [self.segment_names.get(int(s), f"Segment {s}") for s in seg]

        # MITRE + recommandations
        res["techniques_MITRE"] = [self.attacks_kb.loc[t, "mitre_techniques"] if t in self.attacks_kb.index else "—"
                                   for t in res["type_prédit"]]
        recs = self.recommender.recommend(df, k=k, proba=proba)
        return res, recs, proba
