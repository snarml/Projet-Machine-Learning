"""Génère la présentation de soutenance : python presentation/build_presentation.py → presentation/Soutenance_NIDS.pptx"""
import json
import sys
from pathlib import Path

from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from pptx_helpers import Deck, NAVY, BLUE, RED, GREEN, ORANGE, GREY, LIGHT, WHITE   # noqa: E402

F = ROOT / "reports" / "figures"
RES = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
CARD = json.loads((ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))
M = CARD["binary_test_metrics"]
def pct(x, d=1):
    return f"{x * 100:.{d}f} %".replace(".", ",")
def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")
D = Deck()
I = Inches

# 1 ─ Titre
D.title_slide("Détection d'intrusions réseau\npar Machine Learning",
              "Supervisé · Non supervisé · Recommandation de contre-mesures — dataset UNSW-NB15",
              ["Module Advanced Machine Learning — Projet C1 (cybersécurité)", "Réalisé par : ……………… et ………………"])

# 2 ─ Contexte
s = D.slide("Pourquoi détecter les intrusions par Machine Learning ?", "Business Understanding")
D.bullets(s, I(0.5), I(1.5), I(6.3), I(4.5), [
    "Les IDS à **signatures** ne voient que les attaques déjà connues",
    "Le trafic est de plus en plus **chiffré** : on ne peut plus lire le contenu",
    "Idée : analyser le **comportement des flux** (durée, octets, TTL, débit, connexions répétées…)",
    "Utilisateur cible : l'**analyste SOC** qui reçoit les alertes"], size=18)
D.card(s, I(7.2), I(1.5), I(5.6), I(1.6), "Problématique",
       "Distinguer automatiquement le trafic légitime des attaques, regrouper les comportements réseau et aider "
       "l'analyste à choisir une contre-mesure.", color=BLUE)
D.card(s, I(7.2), I(3.3), I(5.6), I(2.6), "Coût asymétrique des erreurs",
       "Attaque manquée (FN) → intrusion, vol de données : coût très élevé.\nFausse alerte (FP) → temps perdu, fatigue "
       "d'alerte.\n\nCritères fixés avant de modéliser : rappel ≥ 95 %, FPR ≤ 10 %, AUC ≥ 0,95, < 1 ms/flux.", color=RED)
D.notes(s, "Contexte : les SOC complètent les signatures par l'analyse comportementale. On a fixé des critères chiffrés dès la phase 1.")

# 3 ─ Démarche & dataset
s = D.slide("Démarche CRISP-DM et dataset UNSW-NB15", "Méthodologie")
steps = ["Business\nUnderstanding", "Data\nUnderstanding", "Data\nPreparation", "Modeling\nA · B · C", "Evaluation", "Deployment"]
for i, st in enumerate(steps):
    x = I(0.5 + i * 2.1)
    D._rect(s, x, I(1.6), I(1.9), I(1.0), BLUE if i in (2, 3) else NAVY)
    D._text(s, x, I(1.6), I(1.9), I(1.0), st, size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=3)
D.kpi(s, I(0.5), I(3.2), I(3), "257 673", "flux réseau (175 341 train + 82 332 test)")
D.kpi(s, I(3.6), I(3.2), I(3), "42", "caractéristiques par flux")
D.kpi(s, I(6.7), I(3.2), I(3), "9", "catégories d'attaques + Normal")
D.kpi(s, I(9.8), I(3.2), I(3), "7", "notebooks + appli Streamlit")
D.bullets(s, I(0.5), I(5.0), I(12.3), I(1.5), [
    "Attaques : Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms",
    "Code réutilisable (module `nids/`) : le même pipeline sert à l'entraînement et au déploiement"], size=15)
D.notes(s, "UNSW-NB15, Australian Centre for Cyber Security, 2015. Découpage officiel train/test conservé.")

# 4 ─ Problèmes du dataset
s = D.slide("12 problèmes rencontrés dans le dataset", "Data Understanding")
D.table(s, I(0.5), I(1.45), I(7.6), ["Problème", "Constat", "Décision"], [
    ["Doublons", "38,6 % du train", "Suppression (train)"],
    ["Étiquettes contradictoires", "229 + 1 772 groupes", "Étiquette majoritaire"],
    ["Manquants cachés", "service = '-' : 54 %", "Catégorie « none »"],
    ["Fuite : id", "fichier trié par classe", "Suppression"],
    ["Fuite : TTL", "sttl 31 ⇒ toujours Normal", "Test sans TTL"],
    ["Valeurs incohérentes", "is_ftp_login = 2 ou 4", "Écrêtage à 1"],
    ["Cardinalité", "133 protocoles", "Modalités rares groupées"],
    ["Déséquilibre", "ratio 300 (Worms)", "class_weight / SMOTE"],
    ["Asymétrie, redondance", "skew > 10 ; 16 paires r > 0,9", "log + ACP"]],
    col_w=[2.5, 2.7, 2.4], size=11)
D.image(s, F / "01_fuites.png", I(8.3), I(1.5), w=I(4.7))
D.card(s, I(8.3), I(3.6), I(4.7), I(2.5), "À retenir",
       "Pas un seul NaN… mais des valeurs manquantes cachées, des doublons massifs et deux fuites de données. "
       "Sans ces corrections, les scores auraient été trompeurs.", color=ORANGE, body_size=13)
D.notes(s, "Insister sur id trié par classe et sur sttl : deux fuites. TTL 31 = toujours normal, 254 = attaque à 90 %.")

# 5 ─ Préparation
s = D.slide("Préparation des données sans fuite", "Data Preparation")
boxes = [("Nettoyage", "id supprimé\n'-' → none\nécrêtage"), ("Dédoublonnage", "175 341 →\n101 040 flux"),
         ("Variables", "−8 inutiles\n+3 créées"), ("Découpage", "train 80 % / val 20 %\ntest officiel intact"),
         ("Pipeline", "log(1+x) + Standard\nOne-Hot tolérant"), ("Déséquilibre", "SMOTE / poids\n(train seul)")]
for i, (t, b) in enumerate(boxes):
    x = I(0.5 + i * 2.1)
    D.card(s, x, I(1.5), I(1.95), I(1.8), t, b, color=BLUE if i % 2 == 0 else NAVY, title_size=14, body_size=12)
D.image(s, F / "02_acp_projection.png", I(0.5), I(3.55), w=I(7.6))
D.bullets(s, I(8.4), I(3.6), I(4.5), I(3), [
    "ACP : **15 composantes** gardent 95 % de la variance (54 variables)",
    "CP2 sépare presque parfaitement Normal / Attaques… grâce au TTL",
    "Exploits, Fuzzers, DoS, Analysis, Backdoor **se superposent** → multiclasse difficile"], size=14)
D.notes(s, "Toutes les transformations qui apprennent sont dans un Pipeline ajusté sur le train uniquement.")

# 6 ─ Volet A modèles
s = D.slide("Volet A — 4 modèles comparés (validation)", "Apprentissage supervisé")
D.table(s, I(0.5), I(1.5), I(8), ["Modèle", "Hyperparamètres", "F1", "AUC", "ms/flux"], [
    ["Régression logistique", "C = 100", "0,907", "0,972", "0,004"],
    ["KNN", "k = 11, distance", "0,919", "0,979", "0,52"],
    ["SVM", "RBF, C = 100", "0,921", "0,979", "3,04"],
    ["Random Forest", "200 arbres, prof. 20", "0,931", "0,986", "0,012"]],
    col_w=[2.4, 2.4, 1, 1.1, 1.1], size=13, highlight_row=3)
D.image(s, F / "03_knn_choix_k.png", I(8.8), I(1.5), w=I(4.2))
D.bullets(s, I(0.5), I(4.0), I(12.3), I(2.5), [
    "GridSearchCV + validation croisée stratifiée ; pipeline réajusté dans chaque pli (pas de fuite)",
    "Baseline « toujours Normal » : 51 % d'accuracy… et **0 attaque détectée** → l'accuracy est trompeuse",
    "Problème rencontré : SVM linéaire avec C = 10 **ne converge jamais** → valeur retirée + limite d'itérations",
    "Random Forest : meilleure et la plus stable (écart-type du F1 en CV = 0,001)"], size=15)
D.notes(s, "Expliquer le choix de k (surapprentissage à k=1) et la frontière linéaire limitée de la régression logistique.")

# 7 ─ Test & dérive
s = D.slide("Sur le test officiel : une dérive de population", "Évaluation")
D.kpi(s, I(0.4), I(1.4), I(3), pct(M['recall (détection)']), "des attaques détectées", GREEN)
D.kpi(s, I(3.4), I(1.4), I(3), num(M['AUC ROC']), "AUC ROC", GREEN)
D.kpi(s, I(6.4), I(1.4), I(3), pct(M['FPR (fausses alertes)'], 0), "de fausses alertes (cible 10 %)", RED)
D.kpi(s, I(9.4), I(1.4), I(3.5), num(M['ms/flux']) + " ms", "par flux", GREEN)
D.table(s, I(0.5), I(3.3), I(7.2), ["TTL source", "Normal train", "Normal test", "Fausses alertes"], [
    ["31", "75 %", "45 %", "0 %"], ["62", "4 %", "11 %", "14 %"], ["254", "19 %", "41 %", "38 %"]],
    col_w=[1.6, 1.9, 1.9, 1.8], size=13, highlight_row=2)
D.card(s, I(8.0), I(3.3), I(4.9), I(2.9), "Diagnostic",
       "41 % du trafic normal du test a le TTL des machines attaquantes (19 % dans le train). Le seuil « coût minimal » "
       "donnait 42 % de fausses alertes → politique « budget 5 % » retenue. Critère FPR non atteint : expliqué, pas masqué.",
       color=RED, body_size=13)
D.notes(s, "Message clé : une excellente validation ne garantit pas la généralisation. Transparence sur le choix du seuil.")

# 8 ─ Robustesse
s = D.slide("Robustesse : TTL et attaques jamais vues", "Évaluation")
D.image(s, F / "03_zero_day.png", I(0.5), I(1.4), w=I(7.6))
D.table(s, I(8.4), I(1.5), I(4.5), ["Modèle", "Rappel", "AUC"], [
    ["RF avec TTL", "0,969", "0,985"], ["RF sans TTL", "0,968", "0,983"],
    ["LR avec TTL", "0,943", "0,974"], ["LR sans TTL", "0,820", "0,936"]], col_w=[2.1, 1.2, 1.2], size=13)
D.bullets(s, I(8.4), I(3.8), I(4.5), I(2.8), [
    "La Random Forest **ne dépend pas** de l'artefact TTL",
    "Catégorie retirée de l'apprentissage : encore détectée à ≈ 100 % (DoS, Worms…)",
    "Exception : **Fuzzers** (38 %), qui imitent le trafic normal"], size=14)
D.notes(s, "Test zero-day : on retire une catégorie entière du train et on mesure sa détection sur le test.")

# 9 ─ Interprétabilité
s = D.slide("Pourquoi une alerte ? Interprétabilité et erreurs", "Analyse d'erreurs")
D.image(s, F / "03_importance_permutation.png", I(0.5), I(1.4), w=I(6.6))
D.bullets(s, I(7.4), I(1.5), I(5.5), I(5), [
    "Variables clés : **TTL**, volumes (`sbytes`, `dbytes`), connexions répétées source → destination",
    "Connexion **INT/REQ** (non terminée) ⇒ attaque ; **FIN/CON** ⇒ normal",
    "**Faux négatifs** : 88 % sont des Fuzzers qui imitent une session TCP normale",
    "**Faux positifs** : sessions TCP normales depuis des hôtes au TTL 254",
    "→ Zone grise que les statistiques de flux seules ne peuvent pas trancher"], size=15)
D.notes(s, "Importance par permutation : baisse du F1 quand on mélange une variable. Exemples commentés dans le notebook 03.")

# 10 ─ Multiclasse & régression
reg = RES.get("regression", {})
s = D.slide("Multiclasse et régression", "Apprentissage supervisé")
D.image(s, F / "03_confusion_multiclasse.png", I(0.4), I(1.35), h=I(5.3))
D.bullets(s, I(6.9), I(1.4), I(6), I(2.6), [
    f"F1 macro test = **{CARD['multiclass_test_f1_macro']:.2f}** (Random Forest + sous-échantillonnage)",
    "Generic (0,99) et Reconnaissance (0,86) très bien reconnues",
    "Analysis, Backdoor, DoS confondues avec Exploits (profils identiques)",
    "SMOTE : rappel de Worms 21 % → 58 %"], size=14)
if reg:
    D.card(s, I(6.9), I(4.1), I(6), I(2.4), "Régression (AA4) : volume de réponse normal",
           f"R² = {reg['Régression linéaire']['R²']:.2f} (linéaire) à {reg['Random Forest régression']['R²']:.3f} (RF). "
           f"Mais le résidu de la RF est inutile pour détecter (AUC {reg['Random Forest régression']['AUC du résidu (test)']:.2f}) "
           f"alors que celui de la linéaire aide (AUC {reg['Régression linéaire']['AUC du résidu (test)']:.2f}) : "
           "le meilleur R² n'est pas le plus utile.", color=ORANGE, body_size=13)
D.notes(s, "La classification fine est limitée par le recouvrement des profils et les étiquettes contradictoires.")

# 11 ─ Volet B segmentation
cl = RES.get("clustering", {})
s = D.slide(f"Volet B — {cl.get('k', 9)} comportements réseau découverts sans étiquette", "Apprentissage non supervisé")
D.image(s, F / "04_kmeans_projection.png", I(0.4), I(1.35), w=I(7.4))
D.table(s, I(8.0), I(1.4), I(5), ["Segment", "% attaques"], [
    ["Rafales DNS/UDP (Generic)", "97 %"], ["Gros envois TCP (exploits)", "81 %"], ["Rafales UDP (Fuzzers)", "75 %"],
    ["Sessions HTTP (exploitation)", "71 %"], ["Conversations TCP normales", "2 %"], ["Requêtes DNS normales", "3 %"]],
    col_w=[3.7, 1.3], size=12)
cmp_ = cl.get("comparison", {})
if cmp_:
    D.bullets(s, I(8.0), I(4.4), I(5), I(2.2), [
        f"K-Means : silhouette {cmp_['K-Means']['silhouette ↑']:.2f}, ARI {cmp_['K-Means']['ARI ↑']:.2f}",
        f"CAH (Ward) : {cmp_['CAH (Ward)']['silhouette ↑']:.2f} / {cmp_['CAH (Ward)']['ARI ↑']:.2f} ; DBSCAN : {cmp_['DBSCAN (hors bruit)']['silhouette ↑']:.2f} / {cmp_['DBSCAN (hors bruit)']['ARI ↑']:.2f}",
        "Choix de k : coude + silhouette ; eps : graphe des k-distances"], size=13)
D.notes(s, "Les clusters retrouvent les grands comportements (pureté Normal/Attaque 82 %), pas les 9 catégories.")

# 12 ─ Anomalies
an = cl.get("anomaly", {})
s = D.slide("Détecter l'inconnu : apprendre uniquement le trafic normal", "Détection d'anomalies")
D.image(s, F / "04_anomalies.png", I(0.4), I(1.4), w=I(8.2))
if an:
    D.table(s, I(8.9), I(1.5), I(4), ["Détecteur", "AUC"], [[k, f"{v['AUC ROC']:.2f}"] for k, v in an.items()], col_w=[2.8, 1.2], size=13)
    db = an.get("DBSCAN (bénin)", {})
    D.card(s, I(8.9), I(3.5), I(4), I(2.9), "DBSCAN entraîné sur le bénin",
           f"{pct(db.get('rappel attaques', 0), 0)} des attaques signalées pour {pct(db.get('FPR', 0), 0)} de fausses alertes, "
           "sans jamais avoir vu d'attaque. Très bon sur Worms/Generic, faible sur Fuzzers/Shellcode → complément du supervisé.",
           color=GREEN, body_size=13)
D.notes(s, "Distance au point cœur normal le plus proche ; anomalie si > eps. Seuils fixés sur le trafic normal de validation.")

# 13 ─ Volet C
rc = RES.get("recommendation", {})
s = D.slide("Volet C — Recommander la bonne contre-mesure", "Recommandation basée sur le contenu")
D.bullets(s, I(0.5), I(1.4), I(6.3), I(2.5), [
    "Pas d'historique analyste × contre-mesure ⇒ **filtrage collaboratif impossible**",
    "Base construite par l'équipe : attaques → **MITRE ATT&CK**, 18 contre-mesures (M1037, M1031, M1051…)",
    "Score hybride : α · similarité aux **attaques connues** + (1−α) · similarité des **comportements (tags)**"], size=14)
mt = rc.get("methods", {})
if mt:
    D.table(s, I(0.5), I(4.0), I(6.3), ["Méthode", "P@3", "nDCG@5"],
            [[k, f"{v['Precision@3']:.2f}", f"{v['nDCG@5']:.2f}"] for k, v in mt.items()], col_w=[3.7, 1.2, 1.4], size=12,
            highlight_row=list(mt).index(rc.get("best")) if rc.get("best") in mt else None)
D.image(s, F / "05_matrice_pertinence.png", I(7.1), I(1.4), w=I(5.9))
D.card(s, I(7.1), I(4.2), I(5.9), I(2.3), "Démarrage à froid",
       f"Nouvel item : pertinence estimée via les contre-mesures aux tags similaires (rang {rc.get('cold_rank_raw', '?')} → "
       f"{rc.get('cold_rank', '?')}).\nNouveau comportement : bascule sur les tags + alerte « comportement nouveau ».",
       color=BLUE, body_size=12)
D.notes(s, "Precision@K : part des K contre-mesures recommandées qui sont pertinentes (note ≥ 2 pour la vraie catégorie).")

# 14 ─ Déploiement
dp = RES.get("deployment", {})
s = D.slide("Déploiement : une application pour l'analyste SOC", "Deployment")
D.bullets(s, I(0.5), I(1.4), I(6.2), I(3), [
    "Pipelines sauvegardés (joblib) + `model_card.json`",
    "`NIDSService.analyze()` : flux brut → décision, type, anomalie, segment, techniques MITRE, contre-mesures",
    "Application **Streamlit** : flux du test, saisie manuelle, fichier CSV, performances",
    f"Analyse complète en **{num(dp.get('latency', 0), 2)} ms/flux**"], size=15)
D.card(s, I(0.5), I(4.4), I(6.2), I(2.1), "Seuil à deux niveaux",
       f"Score < {num(dp.get('alert', 0), 2)} → AUTORISER · entre les deux → VÉRIFIER (analyste) · ≥ {num(dp.get('block', 0), 2)} → BLOQUER "
       "(précision ≥ 99,5 % sur la validation)", color=ORANGE, body_size=14)
D.image(s, F / "06_politique_decision.png", I(7.0), I(1.4), w=I(6))
D.bullets(s, I(7.0), I(4.4), I(6), I(2.2), [
    "Suivi : dérive (PSI, KS), volume d'alertes, rappel/FPR des alertes validées",
    "Réentraînement mensuel, démarrage en **mode observation**"], size=13)
D.notes(s, "Faire la démonstration Streamlit ici : streamlit run app/app.py")

# 15 ─ Démo
s = D.slide("Démonstration", "Application Streamlit")
D._rect(s, I(1.5), I(1.6), I(10.3), I(4.6), LIGHT)
D._text(s, I(1.5), I(2.0), I(10.3), I(1), "streamlit run app/app.py", size=30, bold=True, color=BLUE, align=PP_ALIGN.CENTER, font="Consolas")
D.bullets(s, I(2.3), I(3.2), I(9), I(3), [
    "1. Tirer un flux DoS → décision BLOQUER, contre-mesures : limitation de débit, anti-DDoS",
    "2. Tirer un flux Reconnaissance → fermeture des ports, détection de scans",
    "3. Saisie manuelle d'un flux normal → AUTORISER",
    "4. Analyse d'un fichier de 1 000 flux → répartition des décisions"], size=17)

# 16 ─ Conclusion
s = D.slide("Conclusion et enseignements", "Bilan")
D.card(s, I(0.5), I(1.4), I(6.1), I(2.4), "Réalisé",
       "CRISP-DM complet · 12 problèmes de données traités · 4 modèles supervisés + régression · 3 algorithmes de clustering "
       "+ détection d'anomalies · recommandation MITRE · application Streamlit", color=GREEN, body_size=14)
D.card(s, I(6.8), I(1.4), I(6.1), I(2.4), "Résultat principal",
       f"Random Forest : {pct(M['recall (détection)'])} des attaques détectées, AUC {num(M['AUC ROC'])}, {num(M['ms/flux'])} ms/flux. "
       f"Fausses alertes à {pct(M['FPR (fausses alertes)'], 0)} à cause de la dérive train/test.", color=BLUE, body_size=14)
D.bullets(s, I(0.5), I(4.1), I(12.3), I(2.6), [
    "**La qualité des données compte plus que l'algorithme** (doublons, fuites, artefact TTL)",
    "**Une bonne validation ne garantit pas la généralisation** : diagnostiquer la dérive plutôt que la masquer",
    "**La métrique doit refléter le métier** : coût asymétrique, budget d'alertes, seuil à deux niveaux",
    "Perspectives : boosting, datasets récents (CIC-IDS2017), contexte IP, retours analystes → filtrage collaboratif"], size=15)

# 17 ─ Merci
D.title_slide("Merci de votre attention", "Questions ?", ["Code, notebooks et rapport disponibles dans le dépôt Git du projet"])

out = ROOT / "presentation" / "Soutenance_NIDS.pptx"
D.save(out)
print("Présentation générée :", out, f"({len(D.prs.slides)} diapositives)")
