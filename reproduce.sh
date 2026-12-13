#!/bin/sh
# Rebuilds the figures and the generated table sources from the ledgers in data/, then compiles the PDF.
# Figure 1 and Table 1 are static files in this archive and are not rebuilt here; the paper's
# Reproducibility section says the same.
# Requires python3 with numpy, matplotlib and scipy, and pdflatex. No GPU, no network.
set -e
cd "$(dirname "$0")"

echo "[1/9] cell statistics and per-seed rows from the Stage B ledger"
python3 code/an_stageB.py

echo "[2/9] per-modulus crossings, onsets, bootstrap intervals (both stages)"
python3 code/figdata.py

echo "[3/9] figures f1_mechanism and f2_against_law (the paper's Figures 2 and 3), with a first pass at f3_attribution and f4_delay"
python3 code/makefigs.py

echo "[4/9] f3_attribution and f4_delay in their final layout (the paper's Figures 4 and 5)"
python3 code/fixfigs.py

echo "[5/9] a draft cross-check of Table 1 (t1_generated.tex, not input by the paper), the source of Table 5 (t3.tex), and the printed numbers behind the post-hoc tables"
python3 code/mktables.py
python3 code/sens.py
python3 code/sens_cross.py

echo "[5b/9] the effective information budget, the variance decomposition and the sources of Tables 2 and 3 (t7.tex and t2.tex)"
python3 code/keff.py

echo "[5c/9] the level errors at the measured crossing, printed for the Discussion"
python3 code/levels.py

echo "[5d/9] the split test behind Section 4.5, printed (held-out prediction, ten covariates)"
python3 code/split_test.py

echo "[5e/9] the component-law table (Table 4)"
python3 code/component_table.py

echo "[6/9] the specification curve: grid, residual matrix, both populations, the Table 8 and Table 9 files (both set inline in the paper) and Figure 6"
cd code/speccurve
python3 sc.py
python3 sc2.py
cd ../..

echo "[7/9] the paper"
cd paper
pdflatex -interaction=nonstopmode main.tex > /dev/null
pdflatex -interaction=nonstopmode main.tex > /dev/null
echo "done: paper/main.pdf"
