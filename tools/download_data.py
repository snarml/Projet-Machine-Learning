"""Télécharge le dataset UNSW-NB15 (découpage officiel train/test) dans data/raw/.

Source officielle : https://research.unsw.edu.au/projects/unsw-nb15-dataset
Miroir utilisé (fichiers identiques : 175 341 et 82 332 lignes) :
https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15
Remarque : sur ce miroir, les noms train/test sont inversés ; on les renomme ici.

Usage : python tools/download_data.py
"""
from pathlib import Path
import urllib.request

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
BASE = "https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15/resolve/main/"
FILES = {"test.csv": "UNSW_NB15_training-set.csv", "train.csv": "UNSW_NB15_testing-set.csv"}

RAW.mkdir(parents=True, exist_ok=True)
for src, dst in FILES.items():
    out = RAW / dst
    if out.exists():
        print(f"déjà présent : {out.name}")
        continue
    print(f"téléchargement de {dst} …")
    urllib.request.urlretrieve(BASE + src, out)
print("OK")
