"""Rapport — partie 2 : Volets A, B, C, Déploiement, Conclusion."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "reports" / "results.json"      # chiffres des volets B et C, écrits par extract_results.py


SEGMENT_NAMES = {0: "Sessions TCP courtes depuis les hôtes attaquants (Fuzzers, Exploits)",
                 1: "Rafales DNS/UDP sans réponse (Generic)", 2: "Sessions FTP (mélange normal / attaques)",
                 3: "Conversations TCP normales (gros téléchargements)", 4: "Requêtes DNS normales",
                 5: "Rafales UDP unidirectionnelles (Fuzzers)", 6: "Sessions HTTP (exploitation web)",
                 7: "Trafic ARP local (normal)", 8: "Gros envois TCP (charges utiles d'exploits)"}


def _res():
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}


def supervised(R, F):
    R.h1("4. Volet A — Apprentissage supervisé")
    R.h2("4.1 Protocole d'évaluation")
    R.bullets(["Réglage des hyperparamètres par **validation croisée stratifiée** (GridSearchCV) sur le train ;",
               "Chaque modèle est un **Pipeline préprocesseur → modèle** : la standardisation et l'encodage sont réajustés "
               "dans chaque pli, sans fuite ;",
               "Choix du seuil de décision sur la **validation** ; évaluation **unique** sur le **test officiel** ;",
               "KNN et SVM, coûteux, sont réglés sur un sous-échantillon stratifié de 20 000 flux puis réentraînés sur tout le train."])
    R.p("Un **baseline** qui prédit toujours la classe majoritaire obtient 51 % d'accuracy mais ne détecte **aucune** "
        "attaque : l'accuracy seule est trompeuse, d'où l'usage du rappel, du taux de faux positifs (FPR), du F1 et de l'AUC.",
        align="justify")
    R.h2("4.2 Modèles et hyperparamètres")
    R.table(["Modèle", "Principe", "Hyperparamètres testés", "Retenu"],
            [["Régression logistique", "Probabilité σ(wᵀx+b), frontière linéaire", "C ∈ {0,01 … 100}", "C = 100"],
             ["KNN", "Vote des k plus proches voisins (distance euclidienne)", "k ∈ {1 … 31}, uniform/distance", "k = 11, distance"],
             ["SVM", "Hyperplan à marge maximale, noyau", "linéaire (C), RBF (C, γ)", "RBF, C = 100, γ = scale"],
             ["Random Forest (référence)", "Ensemble de 200 arbres de décision", "profondeur, min_samples_leaf", "profondeur 20"]],
            caption="Modèles supervisés et hyperparamètres", widths=[3.4, 5.4, 4.2, 3], font=8.5)
    R.callout("**Problème rencontré :** le SVM à noyau linéaire avec C = 10 n'a jamais convergé (plus d'une heure de calcul). "
              "Avec un C élevé, le solveur cherche une séparation linéaire presque parfaite qui n'existe pas. Nous avons retiré "
              "cette valeur et ajouté une limite d'itérations de sécurité.")
    R.h2("4.3 Résultats sur la validation")
    R.table(["Modèle", "Précision", "Rappel", "F1", "FPR", "AUC ROC", "AUC PR", "Prédiction (ms/flux)"],
            [["Régression logistique", "0,861", "0,958", "0,907", "0,148", "0,972", "0,966", "0,004"],
             ["KNN", "0,908", "0,931", "0,919", "0,090", "0,979", "0,974", "0,52"],
             ["SVM (RBF)", "0,892", "0,952", "0,921", "0,109", "0,979", "0,974", "3,04"],
             ["**Random Forest**", "**0,911**", "**0,952**", "**0,931**", "**0,089**", "**0,986**", "**0,984**", "0,012"]],
            caption="Comparaison des modèles binaires sur la validation (seuil par défaut)", widths=[3.6, 1.7, 1.6, 1.4, 1.4, 1.8, 1.8, 2.7], font=8.5)
    R.figure(F / "03_roc_pr_validation.png", "Courbes ROC et précision-rappel sur la validation")
    R.p("La validation croisée 5 plis confirme ce classement et la **stabilité** des modèles : F1 moyen de 0,905 "
        "(régression logistique), 0,915 (KNN), 0,917 (SVM) et 0,928 (Random Forest), avec des écarts-types ≤ 0,0025.",
        align="justify")
    R.h2("4.4 Choix du seuil et évaluation sur le test officiel")
    R.p("Avec un **coût métier** Coût = 10 × FN + 1 × FP (une attaque manquée est jugée dix fois plus grave qu'une fausse "
        "alerte), le seuil optimal sur la validation est très bas (0,19 pour la Random Forest). Nous avons aussi défini une "
        "politique de **budget d'alertes** : le seuil laisse passer au plus 5 % du trafic normal de validation (seuil 0,63).",
        align="justify")
    R.table(["Politique / modèle", "Rappel", "FPR", "F1", "AUC ROC"],
            [["Coût minimal — Random Forest", "0,9997", "0,416", "0,855", "0,985"],
             ["Coût minimal — Régression logistique", "0,9998", "0,426", "0,852", "0,974"],
             ["Budget 5 % — Régression logistique", "0,943", "0,148", "0,914", "0,974"],
             ["Budget 5 % — KNN", "0,958", "0,182", "0,910", "0,962"],
             ["Budget 5 % — SVM", "0,954", "0,174", "0,910", "0,962"],
             ["**Budget 5 % — Random Forest (retenu)**", "**0,969**", "**0,170**", "**0,920**", "**0,985**"]],
            caption="Résultats sur le test officiel selon la politique de seuil", widths=[7, 2.2, 2.2, 2.2, 2.4])
    R.figure(F / "03_matrices_confusion_test.png", "Matrices de confusion sur le test (politique budget 5 %)")
    R.h3("Diagnostic : une dérive de population entre le train et le test")
    R.p("Le taux de fausses alertes est bien plus élevé sur le test que sur la validation. En comparant la population "
        "**Normal** des deux jeux, nous avons identifié la cause :", align="justify")
    R.table(["TTL source", "% des flux Normal (train)", "% des flux Normal (test)", "% de fausses alertes (test)"],
            [["31", "75,5 %", "45,1 %", "0,0 %"], ["62", "3,9 %", "11,2 %", "13,8 %"], ["254", "19,1 %", "40,7 %", "38,0 %"]],
            caption="Fausses alertes selon le TTL des flux normaux du test", widths=[3, 4.3, 4.3, 4.4])
    R.p("**41 % des flux normaux du test ont un TTL de 254** — celui des machines attaquantes du banc de test — contre 19 % "
        "dans le train. Ces flux normaux ressemblent aux attaques et concentrent presque toutes les fausses alertes, alors que "
        "les flux normaux avec un TTL de 31 n'en déclenchent aucune. Retirer les colonnes TTL ne suffit pas (section 4.5) : ces "
        "flux partagent aussi d'autres caractéristiques avec le trafic d'attaque généré par le même outil. Le seuil très bas de la "
        "politique « coût minimal » devient alors inutilisable (42 % de fausses alertes) ; la politique « budget d'alertes », plus "
        "prudente, est retenue. Par transparence : ce choix a été fait après avoir constaté la dérive, ses résultats sur le test "
        "sont donc légèrement optimistes.", align="justify")
    R.table(["Critère (phase 1)", "Cible", "Random Forest (test)", "Atteint ?"],
            [["Rappel attaques", "≥ 95 %", "96,9 %", "✅"], ["Taux de faux positifs", "≤ 10 %", "17,0 %", "❌ (dérive)"],
             ["AUC ROC", "≥ 0,95", "0,985", "✅"], ["Temps de prédiction", "< 1 ms/flux", "0,003 ms", "✅"]],
            caption="Vérification des critères de succès", widths=[4.5, 3, 4.5, 4])
    R.h2("4.5 Robustesse et généralisation")
    R.table(["Modèle", "Variables", "Rappel", "FPR", "F1", "AUC ROC"],
            [["Régression logistique", "avec TTL", "0,943", "0,148", "0,914", "0,974"],
             ["Régression logistique", "sans TTL", "0,820", "0,145", "0,846", "0,936"],
             ["Random Forest", "avec TTL", "0,969", "0,170", "0,920", "0,985"],
             ["Random Forest", "sans TTL", "0,968", "0,177", "0,916", "0,983"]],
            caption="Test de robustesse sans les variables sttl, dttl, ct_state_ttl (test)", widths=[4, 2.5, 2.2, 2.2, 2.2, 2.9])
    R.p("La Random Forest garde quasiment les mêmes performances sans les variables TTL : elle ne dépend pas uniquement de "
        "l'artefact. La régression logistique, en revanche, perd 12 points de rappel : elle s'appuyait fortement sur le TTL.",
        align="justify")
    R.figure(F / "03_zero_day.png", "Détection d'une catégorie vue vs jamais vue à l'apprentissage (Random Forest, test)", 15)
    R.p("Pour simuler une attaque inconnue (« zero-day »), chaque catégorie est retirée à tour de rôle de l'apprentissage. "
        "La plupart restent détectées (DoS, Worms, Backdoor, Generic ≈ 100 %, Exploits 94 %, Reconnaissance 95 %), car elles "
        "partagent des comportements avec les autres attaques. L'exception est **Fuzzers** : 38 % de détection quand la "
        "catégorie n'a jamais été vue (80 % sinon), car son trafic ressemble au trafic normal.", align="justify")
    R.h2("4.6 Interprétabilité et analyse d'erreurs")
    R.figure(F / "03_importance_variables.png", "Importance des variables (Random Forest) et coefficients (régression logistique)")
    R.figure(F / "03_importance_permutation.png", "Importance par permutation sur les variables d'origine (Random Forest)", 12)
    R.p("Les variables les plus utiles sont le **TTL** (`sttl`, `ct_state_ttl`), les **volumes** (`sbytes`, `dbytes`), le "
        "nombre de connexions récentes entre la même source et la même destination (`ct_dst_src_ltm`) et les temps de poignée "
        "de main TCP. Pour la régression logistique, un état de connexion **INT** ou **REQ** (connexion non terminée) pousse "
        "fortement vers « attaque », un état **FIN** ou **CON** (connexion normalement établie/fermée) vers « normal ».",
        align="justify")
    R.table(["Catégorie", "Flux (test)", "Manqués", "Taux de détection"],
            [["Fuzzers", "6 062", "1 229", "79,7 %"], ["Analysis", "677", "13", "98,1 %"], ["Shellcode", "378", "6", "98,4 %"],
             ["Exploits", "11 132", "119", "98,9 %"], ["DoS", "4 089", "16", "99,6 %"], ["Reconnaissance", "3 496", "4", "99,9 %"],
             ["Generic / Backdoor / Worms", "19 498", "4", "≈ 100 %"]],
            caption="Attaques manquées par catégorie (Random Forest, test)", widths=[5, 3, 3, 4])
    R.p("**Faux négatifs :** 88 % des attaques manquées sont des **Fuzzers** qui imitent une session TCP normale (une dizaine "
        "de paquets, connexion fermée proprement, ~600 octets). **Faux positifs :** il s'agit surtout de sessions TCP normales "
        "sans service identifié (`service = none`, état FIN) émises par des machines au TTL 254 : leur profil médian est "
        "presque identique à celui des faux négatifs. Pour un analyste SOC, ces deux groupes forment une **zone grise** que les "
        "statistiques de flux seules ne peuvent pas trancher : il faudrait des informations de contenu (charge utile, "
        "réputation de l'adresse IP).", align="justify")
    R.h2("4.7 Classification multiclasse")
    R.table(["Modèle", "Aucune", "class_weight", "SMOTE", "Sous-échantillonnage"],
            [["Régression logistique", "0,482", "0,475", "**0,509**", "0,508"],
             ["Random Forest", "0,679", "0,689", "0,705", "**0,723**"]],
            caption="F1 macro sur la validation selon la stratégie de déséquilibre", widths=[4.5, 2.6, 2.8, 2.6, 3.5])
    R.p("Le rééquilibrage améliore nettement les classes rares : le rappel de `Worms` passe de 21 % à 58 % (SMOTE, Random "
        "Forest) et celui de `Backdoor` de 7 % à 70 % (pondération, régression logistique).", align="justify")
    R.table(["Modèle", "F1 macro (val)", "F1 macro (test)", "F1 pondéré (test)", "Accuracy (test)"],
            [["Régression logistique (SMOTE)", "0,509", "0,369", "0,720", "0,681"],
             ["KNN (SMOTE)", "0,586", "0,420", "0,750", "0,716"],
             ["SVM (class_weight)", "0,581", "0,391", "0,696", "0,636"],
             ["**Random Forest (sous-échant.)**", "**0,717**", "**0,497**", "0,733", "0,693"]],
            caption="Modèles multiclasses", widths=[5, 2.7, 2.7, 3, 2.6])
    R.figure(F / "03_confusion_multiclasse.png", "Matrice de confusion normalisée (Random Forest, test)", 13)
    R.p("`Generic` (F1 = 0,99) et `Reconnaissance` (0,86) sont très bien reconnues. `Analysis`, `Backdoor` et `DoS` sont "
        "massivement confondues avec `Exploits` : leurs profils de flux sont presque identiques (ACP, section 3.6) et des flux "
        "identiques portent des étiquettes différentes (problème n°3). Le rappel de la classe Normal chute aussi (60 %) à cause "
        "de la dérive décrite en 4.4. Pour l'analyste, la prédiction multiclasse est donc une **indication** à confirmer, pas "
        "une certitude ; c'est pourquoi le volet C raisonne aussi par similarité de comportement.", align="justify")
    R.h2("4.8 Régression (acquis AA4)")
    res = _res().get("regression", {})
    R.p("**Question :** pour un flux légitime, quel volume de réponse (`dbytes`) le serveur devrait-il renvoyer ? Un écart "
        "important entre la réponse réelle et la réponse prédite signale un flux suspect. Les modèles sont entraînés sur le "
        "**trafic normal uniquement**, avec la cible log(1 + dbytes), en excluant toutes les variables décrivant la réponse "
        "(dont `rate`, calculé à partir du nombre de paquets reçus).", align="justify")
    if res:
        R.table(["Modèle", "MAE (log)", "RMSE (log)", "R²", "AUC du résidu (test)"],
                [[k, f"{v['MAE (log)']:.3f}", f"{v['RMSE (log)']:.3f}", f"{v['R²']:.4f}", f"{v['AUC du résidu (test)']:.3f}"]
                 for k, v in res.items()],
                caption="Modèles de régression (validation, trafic normal) et utilité du résidu", widths=[5, 2.5, 2.5, 2.5, 3.5])
    R.figure(F / "03b_regression.png", "Prédit vs réel et coefficients de la régression linéaire")
    R.p("Le R² est très élevé (> 0,95) car le trafic normal de ce banc de test est très régulier, ce qui est une limite du "
        "dataset synthétique. Résultat instructif : le **meilleur modèle au sens du R² n'est pas le plus utile**. Le résidu de "
        "la régression linéaire sépare correctement les attaques (AUC ≈ 0,69, KNN ≈ 0,67), tandis que celui de la Random "
        "Forest, pourtant la meilleure au sens du R², est inversé (AUC ≈ 0,36) : elle a appris que les flux sans réponse ont "
        "`dbytes = 0`, et prédit donc parfaitement la réponse nulle des attaques. La régression reste un indicateur complémentaire.", align="justify")


def unsupervised(R, F):
    r = _res().get("clustering", {})
    R.h1("5. Volet B — Apprentissage non supervisé")
    R.p("Les étiquettes ne sont **pas utilisées pour apprendre** ; elles servent uniquement, après coup, à évaluer et "
        "interpréter les groupes. Les algorithmes travaillent dans l'espace standardisé réduit par ACP à **15 composantes "
        "(95 % de la variance)** : distances moins bruitées et calculs plus rapides.", align="justify")
    R.h2("5.1 K-Means")
    R.figure(F / "04_kmeans_coude_silhouette.png", "Méthode du coude et score de silhouette selon k")
    R.p(f"L'inertie décroît régulièrement sans coude net ; la silhouette atteint son maximum pour **k = {r.get('k', 9)}** "
        f"(silhouette ≈ {r.get('sil_k', 0.398):.2f}), une valeur cohérente avec la dizaine de comportements attendus.", align="justify")
    R.figure(F / "04_kmeans_projection.png", "Clusters K-Means (gauche) et vraies catégories (droite) dans le plan ACP")
    R.figure(F / "04_kmeans_composition.png", "Composition de chaque cluster K-Means (% de chaque catégorie réelle)", 14)
    seg = r.get("segments", [])
    if seg:
        R.table(["Cluster", "Taille", "Profil dominant", "Catégorie dominante", "% attaques", "Interprétation métier"],
                [[s["cluster"], f"{s['taille']:,}".replace(",", " "), s["profil"], s["dominante"], s["pct"], SEGMENT_NAMES.get(s["cluster"], "")] for s in seg],
                caption="Profilage des segments K-Means", widths=[1.4, 1.6, 3.2, 2.6, 1.8, 5.4], font=8)
    R.h2("5.2 Classification Ascendante Hiérarchique (CAH)")
    R.p("La CAH est quadratique en mémoire : elle est appliquée à un échantillon stratifié de 8 000 flux. Le critère "
        "d'agrégation a été choisi en comparant quatre liens :", align="justify")
    lk = r.get("linkage", {})
    if lk:
        R.table(["Lien", "Silhouette", "ARI vs catégories", "Taille du plus gros cluster"],
                [[k, f"{v['silhouette']:.3f}", f"{v['ARI vs attack_cat']:.3f}", f"{v['taille du plus gros cluster (%)']:.0f} %"] for k, v in lk.items()],
                caption="Comparaison des critères d'agrégation (CAH)", widths=[3, 3, 4, 5])
    R.p("Les liens `single` et `average` produisent un **cluster géant** (effet de chaîne) : segmentation inutile. Le lien "
        "`complete` obtient le meilleur ARI mais avec un groupe de 47 % des flux. Le critère de **Ward** donne des groupes "
        "équilibrés, la meilleure silhouette, et a été retenu.", align="justify")
    R.figure(F / "04_cah_dendrogramme.png", "Dendrogramme (Ward) : 40 dernières fusions et coupure retenue")
    R.h2("5.3 DBSCAN")
    R.p("DBSCAN regroupe les zones denses et marque les points isolés comme **bruit**, ce qui en fait un détecteur naturel "
        "d'anomalies. `min_samples` part de la règle « 2 × dimension » ; `eps` est choisi à l'aide du graphe des k-distances, "
        "puis par une grille, avec une règle sans étiquettes : moins de 5 % de bruit, entre 5 et 15 clusters, meilleure silhouette.",
        align="justify")
    if r.get("dbscan"):
        d = r["dbscan"]
        R.p(f"Paramètres retenus : **eps = {d['eps']}**, **min_samples = {d['ms']}** → {d['n_clusters']} clusters et "
            f"{d['noise']:.1%} de points de bruit. Un premier réglage (sélection sur la seule silhouette) donnait un cluster "
            f"géant de 84 % des flux : la silhouette seule ne suffit pas pour DBSCAN.", align="justify")
    R.figure(F / "04_dbscan_projection.png", "Clusters DBSCAN (noir : bruit) et vraies catégories")
    R.h2("5.4 Comparaison des algorithmes")
    cmpd = r.get("comparison", {})
    if cmpd:
        cols = ["silhouette ↑", "Davies-Bouldin ↓", "ARI ↑", "NMI ↑", "pureté (attack_cat) ↑", "pureté (Normal/Attaque) ↑"]
        R.table(["Algorithme", "Clusters"] + cols,
                [[k, f"{v['nb clusters']:.0f}"] + [f"{v[c]:.3f}" for c in cols] for k, v in cmpd.items()],
                caption="Métriques internes et externes (échantillon commun de 8 000 flux)",
                widths=[3.2, 1.6, 1.8, 2, 1.4, 1.4, 2.3, 2.3], font=8)
    R.p("K-Means obtient les meilleurs scores internes et externes. Les ARI restent modestes (< 0,2) : les clusters "
        "retrouvent les **grands comportements réseau** (dialogue TCP normal, rafales UDP/DNS, sessions HTTP, gros envois), "
        "mais pas les dix catégories, qui se recouvrent fortement. La pureté Normal/Attaque de plus de 80 % montre en revanche "
        "que la plupart des clusters sont nettement « normaux » ou nettement « malveillants ».", align="justify")
    R.h2("5.5 Détection d'anomalies : apprendre le trafic normal uniquement")
    R.p("Scénario SOC : on apprend la forme du trafic normal à partir d'une période « propre » ; tout flux trop éloigné est "
        "signalé, même s'il s'agit d'une attaque inconnue. Trois détecteurs sont entraînés **sur les flux Normal du train "
        "seulement** ; leur seuil est fixé sur le trafic normal de la validation (aucune attaque utilisée).", align="justify")
    an = r.get("anomaly", {})
    if an:
        R.table(["Détecteur", "AUC ROC", "Rappel attaques", "FPR", "Précision"],
                [[k, f"{v['AUC ROC']:.3f}", f"{v['rappel attaques']:.1%}", f"{v['FPR']:.1%}", f"{v['précision']:.1%}"] for k, v in an.items()],
                caption="Détection d'anomalies sans étiquette d'attaque (échantillon de 30 000 flux du test)", widths=[4.5, 2.5, 3, 2.5, 3])
    R.figure(F / "04_anomalies.png", "ROC des détecteurs d'anomalies et taux de signalement par catégorie")
    R.p("**DBSCAN entraîné sur le trafic bénin** est le meilleur détecteur (AUC ≈ 0,89) : distance au point « cœur » normal le "
        "plus proche, anomalie si elle dépasse eps. Avec environ 5 % de fausses alertes, il détecte une partie des attaques sans "
        "en avoir jamais vu : très bien les `Worms` et `Generic`, mal les `Fuzzers` et `Shellcode` qui imitent un trafic légitime. "
        "C'est la limite de l'approche non supervisée, qui justifie de la combiner au modèle supervisé dans l'application.",
        align="justify")


def recommendation(R, F):
    r = _res().get("recommendation", {})
    R.h1("6. Volet C — Recommandation de contre-mesures")
    R.h2("6.1 Choix de l'approche")
    R.table(["Approche", "Principe", "Applicable ?"],
            [["Filtrage collaboratif (user/item-based)", "« Les analystes qui ont appliqué X ont aussi appliqué Y » : matrice d'interactions", "Non : aucun historique analyste × contre-mesure"],
             ["Factorisation matricielle (SVD)", "Facteurs latents de la matrice d'interactions", "Non : même raison"],
             ["Filtrage basé sur le contenu", "Items dont la description ressemble au profil de la requête", "Oui"],
             ["Hybride", "Combinaison de plusieurs scores", "Oui (deux sources de contenu)"]],
            caption="Approches de recommandation", widths=[4.5, 7, 4.5])
    R.h2("6.2 Base de connaissances construite par l'équipe")
    R.bullets(["**Table attaque → MITRE ATT&CK :** chaque catégorie UNSW-NB15 est associée à une tactique et à des techniques "
               "(ex. DoS → T1498 Network Denial of Service ; Reconnaissance → T1595 Active Scanning, T1046 ; Exploits → T1190, T1210 ; "
               "Backdoor → T1505, T1071 ; Worms → T1210, T1570) ;",
               "**Catalogue de 18 contre-mesures**, chacune rattachée à une mitigation MITRE (M1037 Filter Network Traffic, "
               "M1031 Network Intrusion Prevention, M1051 Update Software, M1030 Network Segmentation…) et décrite par des "
               "**tags comportementaux** (débit élevé, pas de réponse, HTTP, DNS…) ;",
               "**Matrice de pertinence** attaque × contre-mesure notée de 0 à 3."])
    R.figure(F / "05_matrice_pertinence.png", "Pertinence de chaque contre-mesure pour chaque catégorie d'attaque")
    R.h2("6.3 Fonctionnement")
    R.p("Score(flux, cm) = α · Σc wc(flux) · pertinence(c, cm) + (1 − α) · cos(tags du flux, tags de cm)", align="center", italic=True)
    R.bullets(["**Profil du flux vs profils des attaques connues :** similarité cosinus entre le vecteur standardisé du flux et le "
               "centroïde de chaque catégorie (train), transformée en poids wc par un softmax ;",
               "**Comportement du flux vs description des contre-mesures :** tags calculés sur le flux (seuils fixés sur le trafic "
               "normal du train) comparés aux tags des contre-mesures ;",
               "Variante « classifieur + tags » : les poids wc viennent des probabilités du modèle multiclasse du volet A."])
    R.h2("6.4 Évaluation")
    R.p("Une contre-mesure est pertinente pour un flux si sa note est ≥ 2 pour la vraie catégorie. Les hyperparamètres α et "
        "température sont réglés sur la validation, puis évalués sur un échantillon stratifié des attaques du test.", align="justify")
    mt = r.get("methods", {})
    if mt:
        cols = ["Precision@3", "Precision@5", "Recall@5", "nDCG@5", "couverture"]
        R.table(["Méthode"] + cols, [[k] + [f"{v[c]:.3f}" for c in cols] for k, v in mt.items()],
                caption="Comparaison des méthodes de recommandation (test)", widths=[5, 2.2, 2.2, 2.2, 2.2, 2.2])
    if r.get("best"):
        R.p(f"Réglage retenu sur la validation : α = {r['alpha']}, température = {r['temp']}. Meilleure méthode sur le test : "
            f"**{r['best']}**.", align="justify")
    R.h2("6.5 Démarrage à froid (cold start)")
    R.bullets([f"**Nouvel item :** une contre-mesure ajoutée sans aucune note (CM19 « Blocage géographique ») n'obtient, avec ses "
               f"seuls tags, qu'un rang moyen de {r.get('cold_rank_raw', '—')} pour les flux DoS. Solution basée sur le contenu : sa "
               f"pertinence est estimée à partir des trois contre-mesures existantes dont les tags sont les plus similaires "
               f"(cosinus). Son rang moyen passe alors à {r.get('cold_rank', '—')} (top 5 pour {r.get('cold_top5', '—')} des flux "
               "DoS) — ce qu'un filtrage collaboratif ne pourrait pas faire, faute d'historique ;",
               f"**Nouveau comportement :** si un flux ne ressemble à aucune attaque connue (similarité maximale < 0,3), le système "
               f"bascule sur les tags seuls et signale « comportement nouveau » à l'analyste ({r.get('cold_pct', '—')} des "
               "attaques du test sont concernées)."])


def deployment(R, F):
    r = _res().get("deployment", {})
    R.h1("7. Deployment")
    R.h2("7.1 Artefacts et fonction de prédiction")
    R.bullets(["**Pipelines sauvegardés (joblib)** : préprocesseur, détecteur binaire, classifieur multiclasse, clustering, "
               "détecteur d'anomalies, recommandeur, plus une fiche `model_card.json` (modèle, seuils, métriques) ;",
               "**`NIDSService.analyze(flux)`** (module `nids/inference.py`) : prend des flux bruts au format UNSW-NB15 et applique "
               "exactement le même nettoyage et les mêmes transformations qu'à l'entraînement ;",
               "**Application Streamlit** (`streamlit run app/app.py`) : analyse d'un flux du test ou saisi manuellement, analyse "
               "d'un fichier CSV, page de performances."])
    R.h2("7.2 Seuil à deux niveaux : autoriser / vérifier / bloquer")
    R.p("Bloquer automatiquement un flux légitime interrompt un service. Un second seuil, plus élevé, est fixé sur la "
        f"validation pour garantir une précision ≥ 99,5 % : au-delà le flux est **bloqué**, entre les deux seuils il est "
        f"**envoyé à un analyste**. Seuil d'alerte = {r.get('alert', 0.628):.3f} ; seuil de blocage = {r.get('block', 0):.3f}.",
        align="justify")
    pol = r.get("policy")
    if pol:
        R.table(["Décision"] + list(pol[next(iter(pol))].keys()),
                [[k] + [f"{v:,}".replace(",", " ") for v in vals.values()] for k, vals in pol.items()],
                caption="Décisions du système par catégorie réelle (test complet)", font=7.5)
    R.figure(F / "06_politique_decision.png", "Décision du système par catégorie réelle (test)", 14)
    if r.get("cost"):
        R.table(["Politique", "Coût total (test)"], [[k, f"{v:,.0f}".replace(",", " ")] for k, v in r["cost"].items()],
                caption="Coût simulé (attaque manquée = 10, vérification = 0,5, blocage à tort = 5)", widths=[9, 5])
    if r.get("latency"):
        R.p(f"Temps d'analyse complet (tous volets) : **{r['latency']:.3f} ms par flux**, compatible avec un usage en temps réel.",
            align="justify")
    R.h2("7.3 Plan de suivi et de maintenance")
    R.table(["Élément surveillé", "Indicateur", "Fréquence", "Action"],
            [["Dérive des variables", "PSI / Kolmogorov-Smirnov", "Quotidienne", "Analyse et réentraînement si PSI > 0,25"],
             ["Volume d'alertes", "Alertes par heure", "Temps réel", "Vérifier attaque massive ou bug de collecte"],
             ["Qualité de détection", "Rappel, FPR sur alertes validées", "Hebdomadaire", "Recalibrer le seuil sur données récentes"],
             ["Comportements nouveaux", "Flux en démarrage à froid (volet C)", "Hebdomadaire", "Enrichir la base de connaissances"],
             ["Modèles", "Version, date, métriques (model_card)", "À chaque mise à jour", "Traçabilité, retour arrière"],
             ["Réentraînement", "Ancien train + flux étiquetés récents", "Mensuelle", "Déploiement après validation (shadow mode)"]],
            caption="Plan de suivi et de maintenance", widths=[3.5, 4.5, 2.8, 5.2], font=8.5)
    R.p("La démonstration de détection de dérive (PSI entre train et test) confirme que plusieurs variables, dont le TTL, "
        "dérivent fortement : un déploiement réel commencerait en **mode observation**, sans blocage automatique, pour "
        "recalibrer les seuils sur le trafic de l'organisation. Chaque alerte traitée par un analyste devient une donnée "
        "étiquetée pour le réentraînement, et l'historique des contre-mesures appliquées permettrait à terme un filtrage "
        "collaboratif pour le volet C.", align="justify")


def conclusion(R):
    R.h1("Conclusion et perspectives")
    R.p("Ce projet a permis de construire, selon la démarche CRISP-DM, une solution complète de détection d'intrusions "
        "réseau sur le dataset UNSW-NB15 :", align="justify")
    R.bullets(["une **préparation rigoureuse** qui a traité douze problèmes de qualité (doublons massifs, étiquettes "
               "contradictoires, valeurs manquantes cachées, fuites de données…) sans fuite entre apprentissage et évaluation ;",
               "un **détecteur supervisé** (Random Forest) qui identifie 96,9 % des attaques du test officiel avec une AUC de "
               "0,985, en 0,003 ms par flux, après une comparaison argumentée avec KNN, SVM et régression logistique ;",
               "une **segmentation non supervisée** qui retrouve les grands comportements réseau et un **détecteur d'anomalies** "
               "(DBSCAN entraîné sur le trafic normal) capable de signaler des attaques jamais vues ;",
               "un **système de recommandation** de contre-mesures basé sur le contenu et relié à MITRE ATT&CK, qui gère le "
               "démarrage à froid ;",
               "un **démonstrateur Streamlit** et un plan de suivi pour le déploiement."])
    R.h2("Principaux enseignements")
    R.bullets(["**La qualité des données compte plus que le choix de l'algorithme** : les doublons et les artefacts (TTL) ont "
               "plus d'impact sur les résultats que la différence entre les modèles ;",
               "**Une excellente validation ne garantit pas la généralisation** : la dérive de population entre le train et le "
               "test officiels a fait passer le taux de fausses alertes de 5 % à 17 %. Le critère FPR ≤ 10 % n'est pas atteint "
               "sur le test, et nous l'avons expliqué plutôt que masqué ;",
               "**La métrique doit refléter le métier** : coût asymétrique, budget d'alertes et seuil à deux niveaux ont plus de "
               "sens pour un SOC que l'accuracy ;",
               "**La classification fine des attaques est limitée** par le recouvrement des profils et le bruit d'étiquetage "
               "(F1 macro = 0,50)."])
    R.h2("Perspectives")
    R.bullets(["Tester des modèles de boosting (XGBoost, LightGBM) et calibrer les probabilités ;",
               "Valider sur d'autres datasets plus récents (CIC-IDS2017, CIC-IoT-2023) pour mesurer la généralisation ;",
               "Ajouter des informations de contexte (réputation des IP, horodatage) pour lever la zone grise Fuzzers/Normal ;",
               "Collecter les retours des analystes pour passer à un filtrage collaboratif et à un apprentissage actif."])
    R.h2("Références")
    R.bullets(["N. Moustafa, J. Slay, « UNSW-NB15: a comprehensive data set for network intrusion detection systems », MilCIS, 2015.",
               "MITRE ATT&CK — https://attack.mitre.org (techniques et mitigations).",
               "Pedregosa et al., « Scikit-learn: Machine Learning in Python », JMLR, 2011 ; imbalanced-learn.",
               "Supports du cours Advanced Machine Learning : préparation des données, régression linéaire, KNN, SVM, arbres de "
               "décision, métriques d'évaluation, apprentissage non supervisé.",
               "Déclaration : des outils d'IA générative ont été utilisés comme aide à la programmation, conformément au cahier des charges."])
