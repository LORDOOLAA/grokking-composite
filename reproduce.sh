#!/bin/sh
# Rebuild every number, figure, table and the PDF from the ledgers in data/.
# Requires python3 with numpy, matplotlib and scipy, and pdflatex. No GPU, no network.
set -e
cd "$(dirname "$0")"

echo "[1/9] cell statistics and per-seed rows from the Stage B ledger"
python3 code/an_stageB.py

echo "[2/9] per-modulus crossings, onsets, bootstrap intervals (both stages)"
python3 code/figdata.py

echo "[3/9] figures F1, F2"
python3 code/makefigs.py

echo "[4/9] figures F3, F4 (final layout)"
python3 code/fixfigs.py

echo "[5/9] tables T1 to T3, and the numbers behind the post-hoc tables T4 and T5"
python3 code/mktables.py
python3 code/sens.py
python3 code/sens_cross.py

echo "[5b/9] the effective information budget, the variance decomposition and Tables 2 and 3"
python3 code/keff.py

echo "[5c/9] the level errors at the measured crossing (Discussion)"
python3 code/levels.py

echo "[5d/9] the split test behind Section 4.5 (held-out prediction, ten covariates)"
python3 code/split_test.py

echo "[6/9] the specification curve: grid, residual matrix, both populations, Tables 7 and 9, Figure 6"
cd code/speccurve
python3 sc.py
python3 sc2.py
cd ../..

echo "[7/9] the paper"
cd paper
pdflatex -interaction=nonstopmode main.tex > /dev/null
pdflatex -interaction=nonstopmode main.tex > /dev/null
echo "done: paper/main.pdf"
