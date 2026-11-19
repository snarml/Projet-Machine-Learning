"""Génère le rapport Word du projet : python reports/build_report.py → reports/Rapport_Projet_NIDS.docx"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "reports"))
from docx_helpers import Report                                    # noqa: E402
import report_part1 as p1                                          # noqa: E402
import report_part2 as p2                                          # noqa: E402

F = ROOT / "reports" / "figures"
R = Report()
p1.cover(R)
p1.intro(R)
p1.business(R)
p1.data_understanding(R, F)
p1.data_preparation(R, F)
p2.supervised(R, F)
p2.unsupervised(R, F)
p2.recommendation(R, F)
p2.deployment(R, F)
p2.conclusion(R)
out = ROOT / "reports" / "Rapport_Projet_NIDS.docx"
R.save(out)
print("Rapport généré :", out)
