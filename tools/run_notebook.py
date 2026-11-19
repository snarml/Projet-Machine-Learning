"""Exécute un notebook en place en affichant la progression (cellule, durée).

Usage : python tools/run_notebook.py notebooks/03_supervised_volet_A.ipynb
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

path = Path(sys.argv[1]).resolve()
nb = nbformat.read(path, as_version=4)
n_code = sum(c.cell_type == "code" for c in nb.cells)
state = {"i": 0, "t": time.time(), "t0": time.time()}


def on_start(cell, cell_index, **kw):
    if cell.cell_type == "code":
        state["i"] += 1
        state["t"] = time.time()
        first = cell.source.strip().splitlines()[0][:70] if cell.source.strip() else ""
        print(f"[{state['i']}/{n_code}] {first}", flush=True)


def on_done(cell, cell_index, **kw):
    if cell.cell_type == "code":
        print(f"      ok en {time.time() - state['t']:.1f} s", flush=True)


client = NotebookClient(nb, timeout=-1, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}},
                        on_cell_start=on_start, on_cell_executed=on_done)
try:
    client.execute()
finally:
    nbformat.write(nb, path)
    print(f"Terminé en {(time.time() - state['t0']) / 60:.1f} min → {path.name}", flush=True)
