"""Rapport — partie 1 : page de garde, introduction, Business Understanding, Data Understanding, Data Preparation."""
from docx.shared import Pt, Cm

FIG = None  # défini par build_report


def cover(R):
    d = R.doc
    for _ in range(5):
        d.add_paragraph()
    R.p("Module Advanced Machine Learning", align="center", size=14, color=None)
    t = d.add_paragraph(style="Title"); t.alignment = 1
    t.add_run("Détection d'intrusions réseau par Machine Learning")
    R.p("Apprentissage supervisé, non supervisé et recommandation de contre-mesures sur le dataset UNSW-NB15",
        align="center", size=14, italic=True)
    d.add_paragraph()
    R.p("Projet C1 — Cybersécurité — Démarche CRISP-DM", align="center", size=12, bold=True)
    for _ in range(8):
        d.add_paragraph()
    R.p("Réalisé par : ……………………………… et ………………………………", align="center", size=12)
    R.p("Encadrant : ………………………………", align="center", size=12)
    R.p("Année universitaire 2026-2027", align="center", size=12)
    R.page_break()


def intro(R):
    R.h1("Table des matières")
    R.toc()
    R.page_break()
    R.h1("Introduction")
    R.p("Les attaques réseau (déni de service, balayage de ports, exploitation de vulnérabilités, portes dérobées, vers) "
        "visent chaque jour les systèmes d'information. Les systèmes de détection d'intrusion (IDS) classiques reposent sur "
        "des **signatures** : ils ne reconnaissent que les attaques déjà connues et sont aveugles au contenu chiffré. "
        "Les centres de supervision de sécurité (**SOC**) les complètent donc par une **analyse comportementale des flux "
        "réseau** fondée sur le Machine Learning.", align="justify")
    R.p("Ce projet, réalisé dans le cadre du module Advanced Machine Learning (sujet C1 du cahier des charges), construit "
        "une solution complète de détection d'intrusions à partir du dataset **UNSW-NB15**, exploité sous trois angles "
        "complémentaires :", align="justify")
    R.bullets(["**Volet A — Apprentissage supervisé :** détecter si un flux est une attaque (classification binaire) et "
               "identifier le type d'attaque (multiclasse) avec KNN, SVM et régression logistique, complétés par une forêt "
               "aléatoire et un modèle de régression ;",
               "**Volet B — Apprentissage non supervisé :** segmenter le trafic (K-Means, CAH, DBSCAN) et détecter les "
               "comportements anormaux sans utiliser les étiquettes ;",
               "**Volet C — Recommandation :** proposer à l'analyste les contre-mesures adaptées à une attaque détectée, "
               "par une approche basée sur le contenu liée au référentiel MITRE ATT&CK."])
    R.p("La démarche suit les six phases de **CRISP-DM**, qui structurent ce rapport. Le code est livré sous forme de "
        "notebooks Jupyter reproductibles (un par phase/volet), d'un module Python réutilisable et d'une application de "
        "démonstration Streamlit.", align="justify")
    R.table(["Phase CRISP-DM", "Notebook", "Section du rapport"],
            [["1. Business Understanding", "01_business_data_understanding", "1"],
             ["2. Data Understanding", "01_business_data_understanding", "2"],
             ["3. Data Preparation", "02_data_preparation", "3"],
             ["4-5. Modeling & Evaluation — Volet A", "03_supervised_volet_A", "4"],
             ["4-5. Modeling & Evaluation — Volet B", "04_unsupervised_volet_B", "5"],
             ["4-5. Modeling & Evaluation — Volet C", "05_recommendation_volet_C", "6"],
             ["6. Deployment", "06_deployment + app/app.py", "7"]],
            caption="Correspondance entre CRISP-DM, les notebooks et le rapport", widths=[6, 6.5, 3.5])


def business(R):
    R.h1("1. Business Understanding")
    R.h2("1.1 Contexte")
    R.p("Un SOC reçoit en permanence des millions de flux réseau. Un flux est une connexion entre une source et une "
        "destination, résumée par des statistiques : durée, nombre de paquets et d'octets dans chaque sens, TTL, débit, "
        "nombre de connexions récentes vers le même service, etc. L'objectif est d'exploiter ces statistiques — "
        "disponibles même lorsque le contenu est chiffré — pour repérer automatiquement les flux malveillants.", align="justify")
    R.h2("1.2 Problématique")
    R.callout("**Comment distinguer automatiquement le trafic légitime des attaques, regrouper les comportements réseau "
              "et aider l'analyste SOC à choisir une contre-mesure ?**", fill="E8EEF5", border="1F3A5F")
    R.h2("1.3 Objectifs métier et objectifs Machine Learning")
    R.table(["Objectif métier", "Traduction ML", "Volet"],
            [["Lever une alerte quand un flux est malveillant", "Classification binaire Normal / Attaque", "A"],
             ["Indiquer le type d'attaque à l'analyste", "Classification multiclasse (Normal + 9 catégories)", "A"],
             ["Estimer le comportement normal d'un flux", "Régression du volume de réponse (dbytes)", "A (AA4)"],
             ["Découvrir des comportements, repérer l'anormal", "Clustering + détection d'anomalies", "B"],
             ["Proposer une réponse adaptée", "Recommandation de contre-mesures basée sur le contenu", "C"],
             ["Mettre l'outil à disposition", "Pipeline sauvegardé + application Streamlit", "Déploiement"]],
            caption="Objectifs du projet", widths=[6, 7.5, 2.5])
    R.h2("1.4 Coût asymétrique des erreurs et critères de succès")
    R.p("En détection d'intrusion, les deux types d'erreur n'ont pas le même coût :", align="justify")
    R.bullets(["un **faux négatif** (attaque manquée) peut conduire à une intrusion, un vol de données ou un rançongiciel : "
               "coût très élevé ;",
               "un **faux positif** (fausse alerte) fait perdre du temps à l'analyste et provoque une « fatigue d'alerte » : "
               "coût modéré mais réel."])
    R.p("Nous avons donc fixé, avant toute modélisation, des critères mesurables évalués sur le jeu de test officiel :")
    R.table(["Critère", "Cible", "Justification"],
            [["Rappel sur la classe Attaque", "≥ 95 %", "Rater moins de 5 % des attaques"],
             ["Taux de faux positifs (FPR)", "≤ 10 %", "Charge d'alertes supportable"],
             ["AUC ROC", "≥ 0,95", "Bonne capacité de séparation globale"],
             ["F1 macro (multiclasse)", "Maximal", "Toutes les catégories comptent, même rares"],
             ["Temps de prédiction", "< 1 ms / flux", "Compatible avec un usage temps réel"]],
            caption="Critères de succès définis en phase 1", widths=[5.5, 3, 7.5])
    R.h2("1.5 Risques et considérations éthiques")
    R.bullets(["**Fuite de données :** identifiants ou artefacts du banc de test pouvant rendre les résultats trop optimistes.",
               "**Dérive :** le trafic et les attaques évoluent ; un modèle entraîné en 2015 peut se dégrader.",
               "**Données synthétiques :** UNSW-NB15 a été généré en laboratoire (outil IXIA PerfectStorm).",
               "**Éthique et légalité :** expérimentations uniquement sur le dataset fourni, aucun scan ni test sur des systèmes "
               "réels ; la version train/test utilisée ne contient pas d'adresses IP.",
               "**Licence :** usage académique libre, avec citation de Moustafa & Slay (2015)."])


def data_understanding(R, F):
    R.h1("2. Data Understanding")
    R.h2("2.1 Présentation du dataset")
    R.p("UNSW-NB15 a été créé par l'Australian Centre for Cyber Security (UNSW Canberra). Nous utilisons le découpage "
        "officiel : **175 341 flux d'apprentissage** et **82 332 flux de test**, décrits par 42 caractéristiques extraites "
        "par les outils Argus et Bro-IDS, et deux étiquettes : `label` (0 = Normal, 1 = Attaque) et `attack_cat` (catégorie).",
        align="justify")
    R.table(["Famille", "Exemples de variables", "Signification"],
            [["Basiques", "dur, proto, service, state, spkts, sbytes, sttl", "Durée, protocole, volumes, TTL"],
             ["Contenu", "swin, stcpb, trans_depth, response_body_len", "Fenêtre TCP, profondeur HTTP"],
             ["Temporelles", "sjit, sinpkt, tcprtt, synack, ackdat", "Gigue, intervalles, poignée de main TCP"],
             ["Contextuelles", "ct_srv_src, ct_dst_ltm, ct_state_ttl…", "Connexions similaires parmi les 100 dernières"],
             ["Cibles", "label, attack_cat", "Normal/Attaque et catégorie d'attaque"]],
            caption="Familles de variables", widths=[3, 7, 6])
    R.p("Le jeu contient 41 variables numériques (compteurs, durées, débits, binaires) et 3 variables catégorielles "
        "(`proto`, `service`, `state`). Les échelles sont très différentes : `sbytes` atteint plusieurs millions alors que "
        "`is_ftp_login` vaut 0 ou 1.", align="justify")
    R.h2("2.2 Distribution des classes")
    R.figure(F / "01_distribution_cibles.png", "Répartition Normal/Attaque (train et test) et catégories d'attaques (échelle log)")
    R.p("Le train contient **68 % d'attaques**, l'inverse de la réalité (les auteurs ont voulu disposer d'assez d'exemples). "
        "En multiclasse, le **déséquilibre est extrême** : 40 000 flux `Generic` contre **130 flux `Worms`**.", align="justify")
    R.h2("2.3 Problèmes rencontrés dans le dataset")
    R.p("L'exploration a mis en évidence douze problèmes de qualité, chacun associé à une décision de préparation :", align="justify")
    R.table(["#", "Problème", "Constat", "Décision"],
            [["1", "Valeurs manquantes cachées", "service = '-' dans 54 % des flux (aucun NaN détecté par pandas)", "Catégorie explicite « none »"],
             ["2", "Doublons", "38,6 % de doublons exacts dans le train (67 601 lignes)", "Suppression (train uniquement)"],
             ["3", "Étiquettes contradictoires", "229 groupes de flux identiques avec label différent, 1 772 avec attack_cat différente", "Étiquette majoritaire"],
             ["4", "Recouvrement train/test", "10,4 % des flux du test présents dans le train", "Signalé à l'évaluation"],
             ["5", "Forte cardinalité", "proto : 133 modalités", "Regroupement des modalités rares"],
             ["6", "Modalités inconnues", "state ACC et CLO uniquement dans le test", "Encodeur tolérant"],
             ["7", "Asymétrie et outliers", "skewness > 10 pour 12 variables", "Conservés + log(1+x)"],
             ["8", "Redondance", "16 paires de variables corrélées à plus de 0,9", "Suppression + ACP"],
             ["9", "Fuites de données", "id trié par classe ; sttl artefact du banc de test", "Suppression de id ; test sans TTL"],
             ["10", "Déséquilibre", "Ratio 300 entre Generic et Worms", "Pondération / SMOTE (train)"],
             ["11", "Échelles hétérogènes", "De 0-1 à plusieurs millions", "Standardisation"],
             ["12", "Valeurs incohérentes", "is_ftp_login (binaire) contient 2 et 4", "Écrêtage à 1"]],
            caption="Synthèse des problèmes détectés dans le dataset", widths=[0.8, 3.4, 7, 4.8], font=8.5)
    R.h3("Doublons et étiquettes contradictoires")
    R.p("Les doublons concernent surtout `Generic`, `Exploits` et `DoS`, dont le trafic est généré automatiquement et de "
        "façon répétitive. Ils biaisent l'apprentissage (un même exemple compte des milliers de fois) et rendent la validation "
        "croisée trop optimiste. Plus grave, des flux **strictement identiques** portent des étiquettes différentes : c'est du "
        "bruit d'étiquetage qui limite la performance atteignable, surtout en multiclasse.", align="justify")
    R.h3("Fuites de données")
    R.figure(F / "01_fuites.png", "Gauche : proportion d'attaques selon la position de la ligne (id). Droite : classe selon sttl")
    R.p("Le fichier est **trié par classe** : la colonne `id` permettrait de « deviner » l'étiquette sans rien comprendre au "
        "trafic. Elle est supprimée. Le **TTL source** (`sttl`) sépare presque parfaitement les classes (`sttl = 31` ⇒ toujours "
        "Normal ; `sttl = 254` ⇒ attaque à 90 %) : c'est un **artefact du banc de test**, car les machines attaquantes avaient "
        "un TTL différent. Nous l'avons conservé (c'est une vraie mesure réseau), mais nous avons prévu un test de robustesse sans "
        "les variables TTL — et cet artefact s'est révélé déterminant lors de l'évaluation (section 4.4).", align="justify")
    R.h3("Asymétrie, outliers et corrélations")
    R.figure(F / "01_boxplots_log.png", "Distribution (échelle log) de quelques variables selon la classe")
    R.p("Les valeurs extrêmes ne sont **pas des erreurs** : ce sont de gros transferts légitimes ou des attaques (un DoS a un "
        "débit énorme). Les supprimer ferait disparaître ce que l'on cherche à détecter ; nous les conservons et appliquons "
        "une transformation logarithmique. La matrice de corrélation révèle 16 paires très redondantes "
        "(`is_ftp_login`/`ct_ftp_cmd` : r = 1,00 ; `sbytes`/`sloss` ; `dbytes`/`dloss`…).", align="justify")
    R.figure(F / "01_profil_attaques.png", "Médiane de quelques variables par catégorie d'attaque", 14.5)
    R.p("Les profils sont distincts : le trafic normal est fait de vraies conversations (durée plus longue, octets reçus), "
        "les attaques `Generic`/`DoS` sont des flux très courts à débit très élevé, et la reconnaissance envoie très peu "
        "d'octets sans réponse. Le problème est donc **apprenable** à partir de statistiques de flux.", align="justify")


def data_preparation(R, F):
    R.h1("3. Data Preparation")
    R.p("Règle appliquée dans toute la préparation : **le jeu de test officiel n'intervient ni dans le nettoyage statistique, "
        "ni dans l'ajustement des transformations, ni dans le choix des hyperparamètres.** Toutes les transformations qui "
        "« apprennent » des données sont regroupées dans un `Pipeline` scikit-learn ajusté sur le train ; le code est "
        "centralisé dans le module `nids/preprocessing.py`, réutilisé à l'identique par l'application de déploiement.", align="justify")
    R.h2("3.1 Nettoyage")
    R.bullets(["Suppression de `id` (fuite) ; `service = '-'` remplacé par la catégorie `none` ;",
               "`is_ftp_login` écrêté à 1 (16 valeurs à 4 et 6 valeurs à 2 pour une variable binaire) ;",
               "Homogénéisation des textes (minuscules, espaces) ;",
               "**Dédoublonnage du train** : pour chaque groupe de flux identiques, une seule ligne avec la catégorie majoritaire ; "
               "`label` recalculé à partir de `attack_cat`. Le test n'est pas modifié."])
    R.figure(F / "02_dedoublonnage.png", "Nombre de flux par catégorie avant/après suppression des doublons (échelle log)")
    R.p("Le train passe de 175 341 à **101 040 flux uniques** (−42 %). `Generic` perd 90 % de ses lignes et `DoS` 76 %, "
        "alors que le trafic normal est conservé à 92,5 %. Le train dédoublonné contient désormais 51 % de Normal. "
        "Conséquence à garder en tête : `Generic` représente 3,9 % du train mais 22,9 % du test, qui conserve ses doublons.",
        align="justify")
    R.h2("3.2 Sélection et création de variables")
    R.bullets(["**Variables aléatoires supprimées :** `stcpb`, `dtcpb` (numéros de séquence TCP initiaux, information mutuelle < 0,01) ;",
               "**Variables redondantes supprimées :** `ct_ftp_cmd`, `sloss`, `dloss`, `dwin`, `ct_srv_dst`, `ct_src_dport_ltm`. "
               "Observation intéressante : après dédoublonnage, certaines corrélations baissent — les doublons les gonflaient ;",
               "**Variables créées** à partir de connaissances réseau : `bytes_ratio` = sbytes/(dbytes+1) (un scan envoie sans "
               "recevoir), `pkts_ratio` = spkts/(dpkts+1), `bytes_per_pkt` (petits paquets = sondage, gros = transfert)."])
    R.figure(F / "02_feature_engineering.png", "Nouvelles variables par catégorie d'attaque")
    R.h2("3.3 Découpage sans fuite")
    R.table(["Jeu", "Taille", "% attaques", "Rôle"],
            [["Train (80 % du train dédoublonné, stratifié)", "80 832", "48,8 %", "Apprentissage"],
             ["Validation (20 %, stratifié)", "20 208", "48,8 %", "Hyperparamètres, seuil de décision"],
             ["Test officiel (intact)", "82 332", "55,1 %", "Évaluation finale unique"]],
            caption="Découpage des données", widths=[6.5, 2.2, 2.3, 5])
    R.p("Le dédoublonnage étant fait avant le découpage, aucun flux n'est commun au train et à la validation (vérifié).",
        align="justify")
    R.h2("3.4 Encodage, transformation et normalisation")
    R.bullets(["**Numériques :** log(1+x) puis StandardScaler (moyenne 0, écart-type 1), indispensable pour KNN, SVM et "
               "K-Means qui reposent sur des distances. MinMaxScaler a été écarté : avec des valeurs extrêmes, il écraserait "
               "presque toutes les valeurs près de 0 ;",
               "**Catégorielles :** One-Hot Encoding (variables nominales, sans ordre) avec regroupement des modalités rares "
               "(< 100 occurrences) et gestion des modalités inconnues : les 133 protocoles deviennent 6 colonnes et "
               "`state = ACC` (absent du train) ne fait pas planter le pipeline. Résultat : **54 variables**."])
    R.figure(F / "02_avant_apres_transformation.png", "Distributions avant (gris) et après (bleu) transformation log + standardisation")
    R.h2("3.5 Traitement du déséquilibre")
    R.p("Après dédoublonnage, le binaire est équilibré (51/49), mais le multiclasse reste très déséquilibré : ratio de "
        "**427** entre `Normal` (41 421 flux) et `Worms` (97 flux). Trois stratégies sont comparées au volet A : pondération "
        "des classes (`class_weight='balanced'`), sur-échantillonnage **SMOTE** et sous-échantillonnage. Le rééchantillonnage "
        "est appliqué **uniquement au jeu d'apprentissage, à l'intérieur du pipeline**, jamais à la validation ni au test.",
        align="justify")
    R.figure(F / "02_reequilibrage.png", "Effet des stratégies de rééquilibrage sur le train", 15)
    R.h2("3.6 Analyse en Composantes Principales (ACP)")
    R.figure(F / "02_acp_variance.png", "Éboulis des valeurs propres et variance cumulée", 15)
    R.p("**15 composantes sur 54 suffisent pour expliquer 95 % de la variance** (11 pour 90 %).", align="justify")
    R.figure(F / "02_acp_projection.png", "Projection sur les deux premières composantes : Normal/Attaque et catégories")
    R.bullets(["**CP1 (34 %)** — `sjit`, `djit`, `rate`, `sload`, `dttl`, `swin`, `dbytes` : existence d'un vrai dialogue "
               "(le serveur répond). À gauche, le nuage `Generic` : flux courts unidirectionnels à très haut débit ;",
               "**CP2 (18 %)** — `ct_state_ttl`, `sttl`, `dload`, temps de poignée de main TCP : elle sépare presque "
               "parfaitement Normal (CP2 < 0) et attaques (CP2 > 0), ce qui illustre à nouveau l'effet TTL ;",
               "`Exploits`, `Fuzzers`, `DoS`, `Analysis` et `Backdoor` se superposent : la classification multiclasse sera "
               "difficile."])
