# Specification curve (Section 4.10 and Figure 6)

Everything in Section 4.10 and Figure 6 of the paper is produced by these files from the
ledgers in `../../data/`.

- `sc.py` builds the grid (`specs.json`) and the matrix of onset residuals it is applied to
  (`R.npy`) from `../../data/ledger_stageB.jsonl` and `../../data/ledger_stageA.jsonl`. Rerunning
  it reproduces all three files exactly. It prints only the matrix shape; every reported number comes
  from `sc2.py`.
- `specs.json` is the grid itself: 360 records, each listing the five axis levels it takes.
- `MASK.npy` is the 360 x 16 boolean mask that records which grid cells were substituted, `True`
  where the rule left that modulus's onset unidentified and the top width of the fit window was used
  in its place. Table 8 is computed from it.
- `R.npy` is the 360 x 16 matrix of onset residuals in dex. Rows are specifications in the
  order of `specs.json`; columns are the moduli in the order
  98, 100, 105, 106, 108, 110, 114, 117, 119, 121, 125, 130, 134, 135, 138, 143.
- `sc2.py` computes the reported numbers and draws Figure 6. It reports two populations: all 360
  specifications, and the 96 that identify all sixteen onsets (the grid substitutes the top width of
  the fit window for an unidentified onset, so the two bracket the truth from opposite sides). For
  each it prints the share holding, the median and interquartile range over the dex aggregations, the
  sign-flip null with 4,000 draws, the whole-search p-value, the family-adjusted p-value for the
  pre-registered specification and the effective number of tests. It writes the per-level table
  (`tab_levels.tex`, Table 7), the identified-against-substituted means for every partially
  substituted cell (`tab_oneway.tex`, Table 8), the machine-readable summary (`curve_out.json`) and
  the figure, whose panel (a) shows the 270 dex-aggregation specifications only, since the sign
  statistic is a fraction of signs and not a residual in dex.

The grid is the full cross of five design axes, 5 x 3 x 3 x 2 x 4 = 360:

| axis | levels |
| --- | --- |
| threshold rule | `prereg` (all seeds positive), `val99` (final validation accuracy 0.99), `median` (median matched threshold), `strict` (monotone strict), `smooth` (logistic, Section 4.8) |
| fit window | `full`, `narrow`, `lower` |
| seed rule | `all`, `nocens` (drop unresolved seeds), `min8` (minimum-of-eight) |
| prime baseline | `prereg` (printed offsets), `reest` (offsets re-estimated under the same rule) |
| aggregation | `mean`, `median`, `sign`, `ncov` (intercept of a regression on n) |

Reproduce with:

    python3 sc.py     # rebuild specs.json and R.npy from the ledgers
    python3 sc2.py    # every number in Section 4.10 and Figure 6
