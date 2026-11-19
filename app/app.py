"""Démonstrateur NIDS — application Streamlit.

Lancement (depuis la racine du projet) :
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nids.inference import NIDSService          # noqa: E402
from nids.preprocessing import ATTACK_ORDER     # noqa: E402

st.set_page_config(page_title="NIDS — Détection d'intrusions", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_service():
    return NIDSService()


@st.cache_data
def get_test():
    return pd.read_csv(ROOT / "data" / "processed" / "test.csv")


svc = get_service()
test = get_test()
FEATURES = [c for c in test.columns if c not in ("label", "attack_cat")]
normal_median = test[test["label"] == 0][FEATURES].median(numeric_only=True)

DECISION_STYLE = {"AUTORISER": ("✅", "green"), "VÉRIFIER": ("⚠️", "orange"), "BLOQUER": ("⛔", "red")}

st.title("🛡️ Détection d'intrusions réseau par Machine Learning")
st.caption("Projet Advanced Machine Learning — dataset UNSW-NB15 — démarche CRISP-DM")

tab_flow, tab_batch, tab_model = st.tabs(["🔎 Analyser un flux", "📁 Analyser un fichier", "📊 Performances du modèle"])


def show_result(flow_raw, true_cat=None):
    res, recs, proba = svc.analyze(flow_raw)
    r, rec = res.iloc[0], recs[0]
    icon, color = DECISION_STYLE[r["décision"]]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"### {icon} :{color}[{r['décision']}]")
    c1.caption("Décision recommandée")
    c2.metric("Score d'attaque", f"{r['score_attaque']:.3f}", help=f"Seuil d'alerte = {svc.threshold:.3f}")
    c3.metric("Type d'attaque prédit", r["type_prédit"] if r["alerte"] else "—",
              help="Modèle multiclasse (volet A)")
    c4.metric("Anomalie (vs trafic normal)", "OUI" if r["anomalie"] else "non",
              f"distance {r['distance_au_normal']:.2f} (seuil {svc.anomaly['eps']:.2f})", delta_color="off")
    if true_cat is not None:
        ok = (true_cat != "Normal") == bool(r["alerte"])
        st.info(f"Vérité terrain (dataset) : **{true_cat}** → détection {'correcte ✅' if ok else 'incorrecte ❌'}")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Pourquoi cette décision ?")
        st.write("**Segment de comportement (K-Means) :**", r["segment"])
        st.write("**Comportements observés :**", ", ".join(rec.attrs["comportements"]) or "aucun comportement particulier")
        st.write("**Poids par type d'attaque utilisés pour la recommandation :**",
                 ", ".join(f"{k} ({v:.0%})" for k, v in rec.attrs["attaques_proches"].items()))
        if proba is not None:
            st.write("**Probabilités par type (modèle multiclasse) :**")
            st.bar_chart(proba.iloc[0].reindex(ATTACK_ORDER).fillna(0))
    with right:
        st.subheader("Contre-mesures recommandées")
        if not r["alerte"]:
            st.success("Aucune alerte : aucune contre-mesure nécessaire.")
        else:
            st.write("**Techniques MITRE ATT&CK associées :**", r["techniques_MITRE"])
            if rec.attrs["demarrage_a_froid"]:
                st.warning("Comportement nouveau (ne ressemble à aucune attaque connue) : "
                           "recommandations basées uniquement sur le comportement — à examiner par un analyste.")
            st.dataframe(rec[["rang", "nom", "type", "mitre_mitigation", "score"]], hide_index=True, use_container_width=True)
            with st.expander("Détail des contre-mesures"):
                for _, x in rec.iterrows():
                    st.markdown(f"**{x['rang']}. {x['nom']}** ({x['mitre_mitigation']}) — {x['description']}")


with tab_flow:
    mode = st.radio("Source du flux", ["Flux du jeu de test", "Saisie manuelle"], horizontal=True)
    if mode == "Flux du jeu de test":
        c1, c2 = st.columns([1, 2])
        cat = c1.selectbox("Catégorie réelle", ["(toutes)"] + ATTACK_ORDER)
        pool = test if cat == "(toutes)" else test[test["attack_cat"] == cat]
        if "flow_idx" not in st.session_state or st.session_state.get("flow_cat") != cat:
            st.session_state.flow_idx = int(pool.sample(1).index[0]); st.session_state.flow_cat = cat
        if c2.button("🎲 Tirer un autre flux"):
            st.session_state.flow_idx = int(pool.sample(1).index[0])
        row = test.loc[[st.session_state.flow_idx]]
        with st.expander(f"Caractéristiques du flux n°{st.session_state.flow_idx}"):
            st.dataframe(row[FEATURES], hide_index=True)
        show_result(row[FEATURES], true_cat=row["attack_cat"].iloc[0])
    else:
        st.write("Renseignez les principales caractéristiques ; les autres prennent la valeur médiane du trafic normal.")
        c = st.columns(4)
        proto = c[0].selectbox("Protocole", ["tcp", "udp", "arp", "ospf", "unas"])
        service = c[1].selectbox("Service", ["none", "http", "dns", "ftp", "ftp-data", "smtp", "ssh", "pop3"])
        state = c[2].selectbox("État", ["fin", "int", "con", "req", "rst"])
        dur = c[3].number_input("Durée (s)", 0.0, 100.0, 0.5)
        c = st.columns(4)
        spkts = c[0].number_input("Paquets envoyés", 1, 100000, 10)
        dpkts = c[1].number_input("Paquets reçus", 0, 100000, 10)
        sbytes = c[2].number_input("Octets envoyés", 0, 10**8, 1000)
        dbytes = c[3].number_input("Octets reçus", 0, 10**8, 2000)
        c = st.columns(4)
        sttl = c[0].number_input("TTL source", 0, 255, 31)
        dttl = c[1].number_input("TTL destination", 0, 255, 29)
        ct_srv_src = c[2].number_input("Connexions même service/source (100 dern.)", 0, 100, 2)
        ct_dst_src_ltm = c[3].number_input("Connexions même source/destination", 0, 100, 2)
        flow = normal_median.to_frame().T.copy()
        for k, v in dict(proto=proto, service=service, state=state, dur=dur, spkts=spkts, dpkts=dpkts, sbytes=sbytes,
                         dbytes=dbytes, sttl=sttl, dttl=dttl, ct_srv_src=ct_srv_src, ct_dst_src_ltm=ct_dst_src_ltm).items():
            flow[k] = v
        flow["rate"] = (spkts + dpkts) / max(dur, 1e-6)
        flow["smean"] = sbytes / max(spkts, 1); flow["dmean"] = dbytes / max(dpkts, 1)
        flow["sload"] = sbytes * 8 / max(dur, 1e-6); flow["dload"] = dbytes * 8 / max(dur, 1e-6)
        if st.button("Analyser ce flux", type="primary"):
            show_result(flow[FEATURES])

with tab_batch:
    st.write("Chargez un fichier CSV au format UNSW-NB15 (mêmes colonnes) — ou utilisez un échantillon du jeu de test.")
    up = st.file_uploader("Fichier CSV", type="csv")
    n = st.slider("Taille de l'échantillon de démonstration", 100, 5000, 1000, step=100)
    data = pd.read_csv(up) if up is not None else test.sample(n, random_state=0)
    if st.button("Lancer l'analyse", type="primary"):
        with st.spinner("Analyse en cours…"):
            res, _, _ = svc.analyze(data[[c for c in FEATURES if c in data.columns]])
        out = pd.concat([data.reset_index(drop=True), res.reset_index(drop=True)], axis=1)
        c1, c2, c3 = st.columns(3)
        c1.metric("Flux analysés", len(out)); c2.metric("Alertes", int(out["alerte"].sum()))
        c3.metric("Anomalies", int(out["anomalie"].sum()))
        st.subheader("Répartition des décisions"); st.bar_chart(out["décision"].value_counts())
        st.subheader("Types d'attaques prédits (flux en alerte)")
        st.bar_chart(out.loc[out["alerte"], "type_prédit"].value_counts())
        if "label" in out.columns:
            from sklearn.metrics import recall_score, precision_score
            st.write(f"**Sur cet échantillon :** rappel = {recall_score(out['label'], out['alerte']):.3f}, "
                     f"précision = {precision_score(out['label'], out['alerte']):.3f}")
        st.dataframe(out.head(200), use_container_width=True)
        st.download_button("Télécharger les résultats (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "resultats_nids.csv", "text/csv")

with tab_model:
    card = svc.card
    st.subheader(f"Détecteur binaire : {card['binary_model']}")
    m = card["binary_test_metrics"]
    c = st.columns(5)
    c[0].metric("Rappel (détection)", f"{m['recall (détection)']:.1%}")
    c[1].metric("Taux de fausses alertes", f"{m['FPR (fausses alertes)']:.1%}")
    c[2].metric("F1", f"{m['F1']:.3f}")
    c[3].metric("AUC ROC", f"{m['AUC ROC']:.3f}")
    c[4].metric("Seuil", f"{svc.threshold:.3f}")
    st.subheader(f"Classifieur multiclasse : {card['multiclass_model']} — F1 macro test = {card['multiclass_test_f1_macro']:.3f}")
    figs = ROOT / "reports" / "figures"
    for f, cap in [("03_roc_test.png", "Courbes ROC (test)"), ("03_matrices_confusion_test.png", "Matrices de confusion (test)"),
                   ("03_confusion_multiclasse.png", "Matrice de confusion multiclasse"), ("04_kmeans_projection.png", "Segments K-Means")]:
        if (figs / f).exists():
            st.image(str(figs / f), caption=cap)
