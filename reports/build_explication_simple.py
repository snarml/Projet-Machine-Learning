"""Document simple et pédagogique sur les phases 1 à 3 du projet (pour faciliter la lecture du professeur).

python reports/build_explication_simple.py → reports/Projet_NIDS_Explication_Phases_1-3.docx
puis : powershell -File tools/office_export.ps1 <chemin absolu du .docx>  (PDF)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from docx_helpers import Report                                    # noqa: E402

F = ROOT / "reports" / "figures"
R = Report()
J = dict(align="justify")

# ---------------------------------------------------------------- en-tête
t = R.doc.add_paragraph(style="Title"); t.alignment = 1
t.add_run("Détection d'intrusions réseau par Machine Learning")
R.p("Explication simple du projet — étapes 1 à 3 : comprendre le besoin, comprendre les données, préparer les données",
    align="center", italic=True, size=13)
R.p("Réalisé par : ……………………………… et ……………………………… — Module Advanced Machine Learning — Dataset UNSW-NB15",
    align="center", size=10)

# ---------------------------------------------------------------- le projet en bref
R.h1("Le projet en quelques mots")
R.p("Dans une entreprise, les ordinateurs communiquent sans arrêt entre eux et avec Internet. Chaque communication "
    "(par exemple, ouvrir un site web) s'appelle un **flux réseau**. Parmi ces millions de flux, quelques-uns sont des "
    "**attaques** : un pirate qui cherche une porte ouverte, qui essaie de bloquer un serveur ou d'y entrer.", **J)
R.p("Ces flux sont surveillés par une équipe de sécurité appelée **SOC** (Security Operations Center) : une salle de "
    "surveillance où des analystes regardent ce qui se passe sur le réseau. Ils ne peuvent pas examiner chaque flux à la "
    "main. **Notre projet construit un outil de Machine Learning qui trie automatiquement les flux** : il dit lequel est "
    "normal et lequel est suspect, puis aide l'analyste à réagir.", **J)
R.callout("**Question du projet :** comment reconnaître automatiquement les attaques au milieu du trafic normal, "
          "regrouper les comportements réseau, et proposer à l'analyste une action pour se protéger ?",
          fill="E8EEF5", border="1F3A5F")
R.p("Le projet a trois parties, comme demandé dans le cahier des charges :")
R.table(["Partie", "Ce que fait le modèle", "Type d'apprentissage"],
        [["Volet A", "Dire si un flux est normal ou une attaque, et deviner le type d'attaque", "Supervisé (on lui donne les réponses pour apprendre)"],
         ["Volet B", "Former des groupes de flux qui se ressemblent et repérer ceux qui ne ressemblent à rien de connu", "Non supervisé (sans les réponses)"],
         ["Volet C", "Proposer une contre-mesure adaptée à l'attaque détectée", "Recommandation"]],
        widths=[2.2, 8.3, 5.5])
R.p("Nous avons suivi la méthode **CRISP-DM**, qui découpe un projet de données en six étapes. Ce document explique les "
    "trois premières : **(1) comprendre le besoin**, **(2) comprendre les données**, **(3) préparer les données**.", **J)

# ---------------------------------------------------------------- étape 1
R.h1("Étape 1 — Comprendre le besoin (Business Understanding)")
R.h2("Qu'est-ce qu'on veut obtenir ?")
R.bullets(["**Alerter** quand un flux est une attaque → classification binaire (normal / attaque) ;",
           "**Dire quel type d'attaque** c'est → classification multiclasse ;",
           "**Repérer les comportements anormaux**, même pour des attaques jamais vues → clustering et détection d'anomalies ;",
           "**Conseiller une action** (bloquer, filtrer, mettre à jour…) → recommandation ;",
           "**Rendre l'outil utilisable** → une application (dashboard)."])
R.h2("Toutes les erreurs ne se valent pas")
R.p("Le modèle peut se tromper de deux façons :", **J)
R.bullets(["**Rater une attaque** (faux négatif) : le pirate entre sans être vu. C'est **très grave**.",
           "**Donner une fausse alerte** (faux positif) : l'analyste perd du temps pour rien. C'est **gênant**, mais moins grave."])
R.p("Pour cette raison, notre priorité est d'**attraper le plus d'attaques possible**, tout en gardant un nombre de "
    "fausses alertes raisonnable. Nous avons fixé ces objectifs **avant** de construire les modèles :", **J)
R.table(["Mesure", "Ce qu'elle veut dire", "Objectif"],
        [["Rappel", "Sur 100 attaques, combien sont détectées ?", "au moins 95"],
         ["Taux de fausses alertes", "Sur 100 flux normaux, combien déclenchent une alerte par erreur ?", "au plus 10"],
         ["AUC ROC", "Capacité à donner un score plus élevé aux attaques qu'au trafic normal (1 = parfait, 0,5 = hasard)", "au moins 0,95"],
         ["F1 macro", "Note moyenne sur tous les types d'attaques, où chaque type compte autant, même les plus rares", "la plus haute possible"],
         ["Rapidité", "Temps pour analyser un flux", "moins de 1 milliseconde"]],
        widths=[3.3, 9.7, 3])
R.h2("Points de vigilance")
R.bullets(["Les données ont été **créées en laboratoire** : elles ne sont pas identiques à un vrai réseau d'entreprise ;",
           "Le trafic et les attaques **évoluent avec le temps** ;",
           "Certaines colonnes peuvent **« tricher »** en donnant la réponse sans rapport avec le comportement réel (nous en avons trouvé deux) ;",
           "Nous travaillons **uniquement sur le dataset**, sans tester d'attaque sur un vrai système."])

# ---------------------------------------------------------------- choix du dataset
R.h2("Le choix du dataset : UNSW-NB15")
R.p("Nous avons comparé plusieurs jeux de données publics utilisés pour la détection d'intrusions :", **J)
R.table(["Dataset", "Pourquoi nous ne l'avons pas pris / pourquoi nous l'avons pris"],
        [["KDD Cup 99 (1999)", "Le plus connu, mais ses attaques datent de 1998 et il contient énormément de doublons"],
         ["NSL-KDD (2009)", "Version nettoyée de KDD99, mais avec le même trafic ancien"],
         ["CIC-IDS2017 (2017)", "Récent, mais très volumineux (2,8 millions de lignes, 80 colonnes) et long à nettoyer"],
         ["**UNSW-NB15 (2015)**", "**Retenu** : attaques modernes, 9 types d'attaques, taille raisonnable, découpage "
                                  "officiel entre apprentissage et test, très utilisé dans les articles scientifiques"]],
        widths=[3.8, 12.2])
R.p("**Ses caractéristiques en bref :**")
R.bullets(["créé en 2015 par l'Australian Centre for Cyber Security (Moustafa et Slay), en mélangeant du trafic normal "
           "et des attaques générées en laboratoire ;",
           "nous utilisons la version officielle : **175 341 flux pour apprendre** et **82 332 flux pour tester** ;",
           "chaque flux (une ligne) est décrit par **42 mesures** (colonnes) : 39 nombres et 3 catégories ;",
           "deux colonnes donnent la réponse : `label` (0 = normal, 1 = attaque) et `attack_cat` (le type d'attaque) ;",
           "**9 types d'attaques** : Fuzzers, Analysis, Backdoor, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms ;",
           "il ne contient pas toutes les attaques existantes (pas de phishing ni de rançongiciel par exemple), d'où "
           "l'intérêt du volet B qui repère les comportements inconnus."])

# ---------------------------------------------------------------- étape 2
R.h1("Étape 2 — Comprendre les données (Data Understanding)")
R.h2("Que mesure-t-on sur un flux ?")
R.p("On ne lit jamais le contenu des messages (souvent chiffré). On mesure seulement des **statistiques sur la "
    "conversation**, comme si l'on connaissait la durée et le nombre de mots d'un appel sans l'écouter. "
    "Une colonne qui commence par **s** concerne la machine qui commence la conversation (source), une colonne qui "
    "commence par **d** concerne celle qui répond (destination).", **J)
R.table(["Famille", "Ce qu'elle décrit", "Exemples expliqués"],
        [["Basiques", "La carte d'identité du flux",
          "`dur` durée ; `proto` protocole (TCP, UDP…) ; `service` application (http, dns, ftp…) ; "
          "`state` façon dont la connexion s'est terminée ; `spkts`/`sbytes` paquets et octets envoyés ; "
          "`sttl` compteur de durée de vie des paquets (TTL)"],
         ["Contenu", "Ce qui se passe dans la connexion, sans lire les messages",
          "`swin` taille de la fenêtre TCP ; `trans_depth` nombre de requêtes web ; "
          "`response_body_len` taille de la réponse du serveur"],
         ["Temps", "Le rythme de la conversation",
          "`sinpkt` temps entre deux paquets ; `sjit` régularité de ce rythme ; "
          "`tcprtt` durée du « bonjour » entre les deux machines"],
         ["Contexte", "Ce qui se passe autour, dans les 100 dernières connexions",
          "`ct_srv_src` nombre de connexions récentes d'une même source vers un même service : "
          "un chiffre très élevé est suspect"],
         ["Réponses", "Ce que le modèle doit apprendre à deviner", "`label` et `attack_cat`"]],
        widths=[2.3, 4.7, 9], font=8.5)

R.h2("Combien d'attaques et de flux normaux ?")
R.figure(F / "01_distribution_cibles.png", "Répartition normal / attaque, puis nombre de flux par type d'attaque", 15.5)
R.p("Le jeu d'apprentissage contient **68 % d'attaques**, alors que dans un vrai réseau elles sont très rares. Les "
    "types d'attaques sont aussi très **déséquilibrés** : environ 40 000 flux `Generic` contre seulement 130 flux "
    "`Worms`. Un modèle risque donc d'ignorer les types rares.", **J)

R.h2("Les problèmes trouvés dans les données")
R.p("En explorant le dataset, nous avons découvert plusieurs problèmes. Chacun a reçu une solution à l'étape 3 :", **J)
R.table(["Problème", "Explication simple", "Notre solution"],
        [["Valeurs manquantes cachées", "La colonne `service` contient « - » dans 54 % des flux : le service est inconnu", "Remplacer « - » par « none »"],
         ["Doublons", "38,6 % des lignes d'apprentissage sont des copies exactes", "Garder une seule copie"],
         ["Réponses contradictoires", "Des flux identiques sont étiquetés différemment", "Garder l'étiquette la plus fréquente"],
         ["Colonnes qui « trichent »", "`id` suit l'ordre du fichier, trié par classe ; le TTL trahit les machines pirates du laboratoire", "Supprimer `id` ; tester le modèle sans TTL"],
         ["Valeurs extrêmes", "Certains flux font des millions d'octets, d'autres zéro", "Les garder (ce sont souvent des attaques) et les « compresser » avec un logarithme"],
         ["Échelles très différentes", "Certaines colonnes valent 0 ou 1, d'autres des millions", "Mettre toutes les colonnes à la même échelle"],
         ["Colonnes en double", "16 paires de colonnes disent presque la même chose", "Supprimer les colonnes redondantes"],
         ["Trop de catégories", "`proto` a 133 valeurs, presque toutes très rares", "Regrouper les valeurs rares"],
         ["Valeur impossible", "`is_ftp_login` (oui/non) contient les valeurs 2 et 4", "Ramener à 1"],
         ["Déséquilibre", "Beaucoup plus de `Generic` que de `Worms`", "Rééquilibrage (SMOTE, pondération)"]],
        widths=[3.4, 7.1, 5.5], font=8.5)

R.h2("Zoom sur les colonnes qui « trichent » (fuite de données)")
R.figure(F / "01_fuites.png", "À gauche : part d'attaques selon la position de la ligne. À droite : classe selon le TTL", 15)
R.p("**À gauche :** le fichier est rangé par classe. Avec la seule colonne `id` (numéro de ligne), un modèle pourrait "
    "deviner la réponse sans rien comprendre au trafic. **À droite :** les machines pirates du laboratoire avaient un "
    "TTL de 254 et les machines normales un TTL de 31. Le modèle peut s'appuyer sur ce détail qui n'existera pas dans "
    "un vrai réseau. On appelle cela une **fuite de données** : un indice qui donne la réponse « par accident ».", **J)

R.h2("Ce que les données nous apprennent")
R.p("Les profils sont différents : le trafic normal ressemble à de vraies conversations (le serveur répond), les "
    "attaques `Generic` et `DoS` sont des flux très courts et très rapides, et la `Reconnaissance` envoie de petits "
    "messages sans recevoir de réponse. **Il est donc possible d'apprendre à reconnaître les attaques à partir de ces "
    "statistiques.**", **J)

# ---------------------------------------------------------------- étape 3
R.h1("Étape 3 — Préparer les données (Data Preparation)")
R.p("Les modèles ont besoin de données propres, sans répétitions et sous forme de nombres. Voici ce que nous avons "
    "fait, dans l'ordre.", **J)
R.callout("**Règle d'or :** le jeu de test officiel est mis de côté et n'est jamais utilisé pour préparer les données "
          "ni régler les modèles. Il sert uniquement à l'évaluation finale, comme un examen dont on ne voit pas les "
          "questions à l'avance.")

R.h2("1. Nettoyer")
R.bullets(["suppression de la colonne `id` ;",
           "« - » remplacé par « none » dans `service` ;",
           "`is_ftp_login` ramené à 0 ou 1 ;",
           "suppression des doublons et choix de l'étiquette majoritaire pour les flux contradictoires."])
R.figure(F / "02_dedoublonnage.png", "Nombre de flux par type avant et après suppression des doublons", 14.5)
R.p("Le jeu d'apprentissage passe de 175 341 à **101 040 flux uniques**. Les attaques `Generic` perdent 90 % de leurs "
    "lignes : elles étaient presque toutes répétées.", **J)

R.h2("2. Choisir et créer des colonnes")
R.bullets(["**supprimées :** deux colonnes aléatoires (`stcpb`, `dtcpb`, des numéros tirés au hasard) et six colonnes "
           "en double ;",
           "**créées :** trois **ratios** (un ratio est une division qui compare deux nombres) :"])
R.bullets(["`bytes_ratio` = octets envoyés ÷ octets reçus : un pirate qui scanne envoie beaucoup et ne reçoit presque rien ;",
           "`pkts_ratio` = la même chose en nombre de paquets ;",
           "`bytes_per_pkt` = taille moyenne d'un paquet : petits paquets = sondage, gros paquets = vrai transfert."],
          style="List Bullet 2")

R.h2("3. Découper les données")
R.table(["Partie", "Nombre de flux", "À quoi elle sert"],
        [["Apprentissage (80 %)", "80 832", "Le modèle apprend sur ces exemples"],
         ["Validation (20 %)", "20 208", "Choisir les réglages du modèle"],
         ["Test officiel", "82 332", "Note finale, utilisée une seule fois"]],
        widths=[4.5, 3.5, 8])

R.h2("4. Transformer en nombres comparables")
R.bullets(["**Logarithme :** il « compresse » les très grandes valeurs (1 000 000 devient environ 14), pour qu'elles "
           "n'écrasent pas les autres ;",
           "**Standardisation :** toutes les colonnes sont mises sur la même échelle (moyenne 0, écart-type 1). C'est "
           "indispensable pour les modèles qui calculent des distances, comme KNN, SVM ou K-Means ;",
           "**Encodage One-Hot :** les catégories comme `proto` = tcp ou udp sont transformées en colonnes 0/1, "
           "car un modèle ne comprend que les nombres. Les catégories rares sont regroupées et une catégorie jamais vue "
           "ne fait pas planter le modèle."])
R.p("À la fin, chaque flux est décrit par **54 colonnes numériques**. Toutes ces transformations sont réunies dans un "
    "seul « pipeline » réutilisé à l'identique par l'application finale.", **J)

R.h2("5. Rééquilibrer les types d'attaques")
R.p("Pour que le modèle n'ignore pas les attaques rares, nous avons prévu trois solutions : donner plus de poids aux "
    "classes rares, en **créer des exemples artificiels** proches des vrais (méthode **SMOTE**), ou réduire les classes "
    "trop nombreuses. Cela se fait **seulement sur les données d'apprentissage**, jamais sur le test.", **J)

R.h2("6. Résumer les données (ACP)")
R.p("L'**Analyse en Composantes Principales** résume les 54 colonnes en quelques « super-colonnes » qui gardent "
    "l'essentiel de l'information. **15 super-colonnes gardent 95 % de l'information.** Cela permet de dessiner les "
    "données en 2D et d'accélérer le clustering du volet B. Sur ce dessin, le trafic normal et les attaques se séparent "
    "bien, mais plusieurs types d'attaques se superposent : les distinguer sera la partie la plus difficile.", **J)

# ---------------------------------------------------------------- résumé
R.h1("En résumé")
R.table(["Étape", "Ce que nous avons fait", "Résultat"],
        [["1. Besoin", "Définir le problème, les objectifs et les erreurs à éviter ; choisir le dataset",
          "Objectifs chiffrés ; dataset UNSW-NB15"],
         ["2. Données", "Explorer les 42 mesures, la répartition des classes et la qualité",
          "10 problèmes identifiés, dont 2 colonnes qui « trichent »"],
         ["3. Préparation", "Nettoyer, supprimer les doublons, créer des ratios, découper, transformer, rééquilibrer, résumer",
          "101 040 flux propres, 54 colonnes numériques, prêts pour les modèles"]],
        widths=[2.6, 8, 5.4])
R.p("Les données sont maintenant prêtes pour la suite du projet : les modèles supervisés (KNN, SVM, régression "
    "logistique, Random Forest), le clustering (K-Means, CAH, DBSCAN) et la recommandation de contre-mesures.", **J)
R.p("Référence : N. Moustafa, J. Slay, UNSW-NB15: a comprehensive data set for network intrusion detection systems, "
    "MilCIS 2015.", italic=True, size=9)

out = ROOT / "reports" / "Projet_NIDS_Explication_Phases_1-3.docx"
R.save(out)
print("Document généré :", out)
