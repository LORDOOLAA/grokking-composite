#!/bin/sh
# Rebuild every number, figure, table and the PDF from the ledgers in data/.
# Requires python3 with numpy and matplotlib, and pdflatex. No GPU, no network.
set -e
cd "$(dirname "$0")"

echo "[1/6] cell statistics and per-seed rows from the Stage B ledger"
python3 code/an_stageB.py

echo "[2/6] per-modulus crossings, onsets, bootstrap intervals (both stages)"
python3 code/figdata.py

echo "[3/6] figures F1, F2"
python3 code/makefigs.py

echo "[4/6] figures F3, F4 (final layout)"
python3 code/fixfigs.py

echo "[5/6] tables T1 to T3, and the numbers behind the post-hoc tables T4 and T5"
python3 code/mktables.py
python3 code/sens.py
python3 code/sens_cross.py

echo "[6/6] the paper"
cd paper
pdflatex -interaction=nonstopmode main.tex > /dev/null
pdflatex -interaction=nonstopmode main.tex > /dev/null
echo "done: paper/main.pdf"
