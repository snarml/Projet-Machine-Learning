"""Convertit un script Python au format « percent » (# %% / # %% [markdown])
en notebook Jupyter (.ipynb).

Usage : python tools/build_notebook.py notebooks/src/01_xxx.py notebooks/01_xxx.ipynb
"""
import sys
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell


def parse(path):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if not text.strip():
            return
        if kind == "md":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines()]
            cells.append(new_markdown_cell("\n".join(lines)))
        else:
            cells.append(new_code_cell(text))

    with open(path, encoding="utf-8") as f:
        for line in f.read().splitlines():
            if line.startswith("# %% [markdown]"):
                flush(); kind, buf = "md", []
            elif line.startswith("# %%"):
                flush(); kind, buf = "code", []
            else:
                buf.append(line)
    flush()
    return cells


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    nb = new_notebook(cells=parse(src))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbformat.write(nb, dst)
    print(f"{dst} : {len(nb.cells)} cellules")
