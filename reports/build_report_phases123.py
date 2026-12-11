"""Rapport sur les trois premières phases CRISP-DM (Business Understanding, Data Understanding, Data Preparation).

python reports/build_report_phases123.py → reports/Rapport_Phases_1-3_NIDS.docx
puis : powershell -File tools/office_export.ps1 <chemin absolu du .docx>  (table des matières + PDF)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "reports"))
from docx_helpers import Report                                    # noqa: E402
import report_part1 as p1                                          # noqa: E402

F = ROOT / "reports" / "figures"
R = Report()

# Ce rapport s'arrête à la préparation : on retire les renvois aux sections de modélisation.
_p = R.p
REPLACE = {" — et cet artefact s'est révélé déterminant lors de l'évaluation (section 4.4)":
           " — ce point sera à surveiller lors de la modélisation",
           "Trois stratégies sont comparées au volet A :": "Trois stratégies sont prévues pour la modélisation :",
           "Le jeu contient 41 variables numériques": "Les 42 caractéristiques comprennent 39 variables numériques"}


def p_filtered(text, *a, **k):
    for old, new in REPLACE.items():
        text = text.replace(old, new)
    return _p(text, *a, **k)


R.p = p_filtered


def cover(R):
    d = R.doc
    for _ in range(5):
        d.add_paragraph()
    R.p("Module Advanced Machine Learning", align="center", size=14)
    t = d.add_paragraph(style="Title"); t.alignment = 1
    t.add_run("Détection d'intrusions réseau par Machine Learning")
    R.p("Rapport des phases 1 à 3 de CRISP-DM : Business Understanding, Data Understanding et Data Preparation",
        align="center", size=14, italic=True)
    d.add_paragraph()
    R.p("Projet C1 — Cybersécurité — Dataset UNSW-NB15", align="center", size=12, bold=True)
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
        "visent chaque jour les systèmes d'information. Les systèmes de détection d'intrusion classiques reposent sur des "
        "**signatures** et ne reconnaissent que les attaques déjà connues. Les centres de supervision de sécurité (**SOC**) "
        "les complètent par une **analyse comportementale des flux réseau** fondée sur le Machine Learning.", align="justify")
    R.p("Ce rapport présente les **trois premières phases de la démarche CRISP-DM** appliquées à notre projet de détection "
        "d'intrusions : la compréhension du besoin métier, le choix et l'exploration du dataset, puis la préparation des "
        "données qui serviront aux modèles supervisés, non supervisés et au système de recommandation.", align="justify")
    R.table(["Phase CRISP-DM", "Question traitée", "Notebook"],
            [["1. Business Understanding", "Quel problème veut-on résoudre et comment mesurer le succès ?",
              "01_business_data_understanding"],
             ["2. Data Understanding", "Quel dataset choisir, que contient-il, quels problèmes présente-t-il ?",
              "01_business_data_understanding"],
             ["3. Data Preparation", "Comment rendre les données propres, fiables et exploitables sans fuite ?",
              "02_data_preparation"]],
            caption="Phases couvertes par ce rapport", widths=[4.5, 7.5, 4.5])


def dataset_choice(R):
    R.h2("1.6 Choix du dataset")
    R.p("Plusieurs datasets publics de détection d'intrusions ont été comparés selon cinq critères : la **modernité** des "
        "attaques, la **qualité** des données, une **taille** compatible avec un ordinateur personnel, la présence d'un "
        "**découpage train/test officiel** et la richesse des **étiquettes** (binaire et multiclasse).", align="justify")
    R.table(["Dataset", "Année", "Points forts", "Limites"],
            [["KDD Cup 99", "1999", "Historique, très cité", "Attaques obsolètes, ~78 % de doublons, trafic peu réaliste"],
             ["NSL-KDD", "2009", "Version nettoyée de KDD99 (sans doublons)", "Même trafic de 1998, donc toujours obsolète"],
             ["CIC-IDS2017", "2017", "Récent, attaques variées", "~2,8 millions de flux, 80 variables, 8 fichiers : "
                                                                "nettoyage lourd et volumineux"],
             ["**UNSW-NB15**", "**2015**", "Attaques modernes (9 catégories), split officiel, taille raisonnable",
              "Données de laboratoire, quelques artefacts (étudiés en phase 2)"]],
            caption="Comparaison des datasets candidats", widths=[2.8, 1.4, 5.6, 6.2], font=8.5)
    R.p("Nous avons retenu **UNSW-NB15** : c'est le meilleur compromis entre réalisme, qualité et facilité d'utilisation, "
        "et il est largement utilisé dans la littérature scientifique, ce qui permet de situer nos résultats.",
        align="justify")
    R.h3("Fiche d'identité du dataset UNSW-NB15")
    R.table(["Caractéristique", "Description"],
            [["Auteurs / origine", "N. Moustafa et J. Slay, Australian Centre for Cyber Security (UNSW Canberra), 2015"],
             ["Génération", "Outil IXIA PerfectStorm : trafic normal réaliste mélangé à des attaques modernes, "
                            "capturé en 100 Go de fichiers pcap"],
             ["Extraction", "Outils Argus et Bro-IDS : chaque connexion est résumée en un **flux** statistique"],
             ["Volume total", "2,54 millions de flux (version complète)"],
             ["Version utilisée", "Découpage officiel : **175 341 flux d'apprentissage** et **82 332 flux de test**"],
             ["Variables", "42 caractéristiques : 39 numériques (durées, octets, paquets, TTL, débits, compteurs de "
                           "connexions) et 3 catégorielles (`proto`, `service`, `state`)"],
             ["Étiquettes", "`label` (0 = Normal, 1 = Attaque) et `attack_cat` (Normal + 9 catégories)"],
             ["Catégories d'attaques", "Fuzzers, Analysis, Backdoor, DoS, Exploits, Generic, Reconnaissance, "
                                       "Shellcode, Worms"],
             ["Répartition", "Train : 68 % d'attaques ; test : 55 % d'attaques (plus que dans un réseau réel)"],
             ["Format / licence", "Fichiers CSV ; usage académique libre avec citation des auteurs ; "
                                  "aucune adresse IP dans la version train/test"]],
            caption="Principales caractéristiques d'UNSW-NB15", widths=[4, 12], font=9)


def conclusion(R):
    R.h1("Conclusion")
    R.p("Ces trois premières phases ont permis de passer d'un besoin métier — aider un SOC à détecter les attaques et à "
        "y répondre — à des données propres et prêtes pour la modélisation :", align="justify")
    R.bullets(["**Business Understanding :** problématique formulée, objectifs traduits en tâches ML (classification, "
               "régression, clustering, recommandation) et critères de succès chiffrés tenant compte du coût asymétrique "
               "des erreurs ;",
               "**Data Understanding :** choix argumenté d'UNSW-NB15 et identification de douze problèmes de qualité, dont "
               "les doublons, les étiquettes contradictoires et deux fuites de données (`id` et TTL) ;",
               "**Data Preparation :** nettoyage et dédoublonnage (101 040 flux uniques), création de trois variables "
               "métier, découpage sans fuite, pipeline de transformation réutilisable (54 variables), stratégies de "
               "rééquilibrage et ACP (15 composantes pour 95 % de la variance)."])
    R.p("Les données ainsi préparées alimentent la suite du projet : modèles supervisés (volet A), clustering et détection "
        "d'anomalies (volet B), et recommandation de contre-mesures (volet C).", align="justify")
    R.h2("Référence")
    R.p("N. Moustafa, J. Slay, *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, "
        "Military Communications and Information Systems Conference (MilCIS), 2015.".replace("*", ""), italic=False)


cover(R)
intro(R)
p1.business(R)
dataset_choice(R)
R.page_break()
p1.data_understanding(R, F)
R.page_break()
p1.data_preparation(R, F)
conclusion(R)

out = ROOT / "reports" / "Rapport_Phases_1-3_NIDS.docx"
R.save(out)
print("Rapport généré :", out)
