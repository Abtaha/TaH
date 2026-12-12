# Final paper (ACL format)

The 4–6 page final report, built from the chapters in `report/`.

| File | What it is |
| --- | --- |
| `main.tex` | The paper text. Every measured number is a macro (`\N...`) and every table is an `\input`. |
| `numbers.py` | Reads the chapters' data and analysis files and writes `numbers.tex` (one macro per number), `tables/*.tex` and `figures/*.dat` (points for the pgfplots figure). A second run gives identical files. These outputs are not committed; run it before building. |
| `references.bib` | Bibliography. Each entry was checked against its arXiv, proceedings or publisher page. |
| `flatten.py` | Writes `overleaf/` and `overleaf.zip`: one self-contained `main.tex` with the numbers and tables pasted in, for hand editing (not committed). |

## Build

```bash
python3 report/paper/numbers.py      # after any chapter changes
python3 report/paper/flatten.py      # hand-editable copy + zip for Overleaf
cd report/paper && tectonic main.tex # or: latexmk -pdf main.tex
```

The ACL layout needs the official style files `acl.sty` and `acl_natbib.bst`, which are not in this repository. With them in the same folder, `main.tex` uses them. Without them it falls back to a close two-column Times layout, so it always compiles.

## Overleaf

1. On Overleaf, open the official ACL template (New Project → Templates → search "ACL"). It contains `acl.sty` and `acl_natbib.bst`.
2. Upload the contents of `overleaf.zip` into that project: `main.tex`, `references.bib` and `figures/`. Overwrite the template's `main.tex` (in the menu, set the main document to `main.tex` if the template's file has another name).
3. Compile with pdfLaTeX.

The Overleaf copy is plain LaTeX that you can edit directly. It is not read back: if a chapter changes later, regenerate with `numbers.py` and `flatten.py` and redo the hand edits, or edit the numbers by hand.
