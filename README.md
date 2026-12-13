# Does the capacity law of grokking survive composite moduli?

Data, code and manuscript for a pre-registered test of the Song and Ye capacity law on sixteen
composite moduli under multiplication.

Every number in the paper is computed from `data/` by the scripts here, and one command runs the
whole chain: it rebuilds the figures and the generated table sources, then compiles the paper. One
table source and Figure 1 are static files shipped with the archive, as the paper says. No GPU, no
network, about a minute.

## Layout

| path | what it is |
|---|---|
| `prereg/` | `predictions.md`, the pre-registration (decision rules, tolerance, attribution rules, the two-stage design) and `baseline.md`, the Stage A offsets that were fixed before any composite run |
| `data/ledger_stageB.jsonl` | the Stage B ledger, 4,345 lines, one JSON object per run |
| `data/ledger_stageA.jsonl` | the Stage A ledger (prime multiplication), used for the baseline offsets |
| `data/environment_stageA.jsonl` | hardware and library record for the Stage A runs |
| `pipeline/` | the code that produced the runs: `runner.py` (resumable driver), `law.py` (published law constants, nothing fitted), `analyze.py` (the pre-registered estimators), `timing.py`, `verify_stageB.py`, `kaggle_driver.py`, and the Kaggle notebook |
| `code/` | the analysis and the artefacts: `an_stageB.py`, `figdata.py`, `makefigs.py`, `fixfigs.py`, `mktables.py`, `sens.py`, `sens_cross.py`, `keff.py` (the effective information budget, the variance decomposition and the sources of Tables 2 and 3), `levels.py` (the level errors at the measured crossing, quoted in the Discussion), `split_test.py` (the held-out prediction and the ten-covariate split test of Section 4.5), `component_table.py` (the component-law table, Table 4, from the ledgers), and `speccurve/`, the specification curve behind Section 4.4 and Appendix C (`sc.py` builds the grid and the residual matrix from the ledgers, `sc2.py` computes both populations, the appendix tables and Figure 6) |
| `paper/` | `main.tex`, `main.pdf`, the five numbered figures as PDF and PNG, the specification curve as PNG, and the table sources |

## Reproduce

```sh
sh reproduce.sh
```

The script rebuilds the cell statistics, the per-modulus crossings and onsets with their bootstrap
intervals, the paper's Figures 2 to 5 (files `f1` to `f4`), the table sources, the effective information budget, the variance
decomposition, and the numbers behind the post-hoc sensitivity tables, then the specification
curve, then compiles `paper/main.pdf`. `paper/tab/t1.tex` is typeset by hand from the numbers this
prints and is the source the paper includes; `mktables.py` writes its own draft of it to
`t1_generated.tex` rather than over it. That draft is a cross-check, not an input: nothing in
`paper/` includes it. It needs `python3` with
`numpy`, `matplotlib` and `scipy`, and `pdflatex`. If `booktabs` is
not installed the table sources fall back to plain rules and still compile.

This was tested on a clean clone of this repository: `git clone`, `sh reproduce.sh`, about eighty
seconds on one laptop CPU, a 27-page `paper/main.pdf`. The specification-curve step reads only the two ledgers and takes about a
second; it prints the numbers in Section 4.4 and Appendix C and writes both appendix tables and
Figure 6. The analysis path takes no GPU and no network.

The reproduction has two tiers, and only the first is in this archive. Everything from the ledgers
to the figures, the tables and the PDF runs from `sh reproduce.sh` with the three Python packages
and `pdflatex`. The training runs that produced the ledgers are not reproducible here: the driver
needs a GPU and a checkout of the reference implementation, and the checkpoints and per-epoch
curves were not kept.

## Software versions

The numbers, figures and tables were produced with:

- Python 3.10.12
- numpy 2.2.6
- matplotlib 3.10.9
- a TeX installation with `pdflatex`; `booktabs` is used if present and not required

`requirements.txt` pins the three Python packages. The training runs are not part of the reproduction
path and do not need torch; they used Python 3.11.17 and torch 2.5.1+cu121, recorded in
`data/environment_stageA.jsonl`. The model and the training loop are the reference implementation at
`github.com/PerceptronV/grokking-capacity`, commit `154fbf2`. That repository is not copied into this
archive: `pipeline/runner.py` invokes it as a subprocess from a checkout of it, and `pipeline/` holds
only our driver, our analysis code and the published law constants.

## Pre-registration

The pre-registration is `prereg/predictions.md`, commit `0f4af06`, dated 2026-12-05T08:48:25Z, in
`github.com/LORDOOLAA/grokking-composite`. That commit is the asset the whole claim rests on: it
fixes the tolerance, the estimators, the attribution rules and the two-stage design before any
composite run existed. `prereg/baseline.md` records the Stage A offsets that were fixed next, before
Stage B started. The commit hashes are recorded in those documents; confirm them with `git log` on
the public repository, since this archive is a copy and carries no git history.

## The ledger

One JSON object per run, appended when the run finished. Fields: `run_id`, `kind` (`task` or
`rand`), `n`, `op`, `dim` (width), `seed`, `max_epochs`, `rc`, `wall_s`, `params`, `n_train`,
`finished_at`, `status`, `epochs_run`, `e_train99`, `e_val98`, `e_val99`, `final_train`,
`final_val`. Random-label runs also carry `saturated` and `e_sat`.

The two epoch fields the analysis uses are `e_train99` (first epoch at which training accuracy
reaches 0.99) and `e_val98` (first epoch at which validation accuracy reaches 0.98). The per-seed
delay is their difference, floored at zero. A run whose validation accuracy never reaches 0.98 is
censored and carries no `e_val98`.

## What is not here

- Model checkpoints. The ledger carries the epoch-level summaries the analysis uses, not weights.
- Full per-epoch accuracy curves. The ledger records threshold epochs only; the 4,803 `trace.npz` files (39,617,906 bytes) are public in [LORDOOLAA/threshold-invariance](https://github.com/LORDOOLAA/threshold-invariance), under `traces/` at commit `b948b39`.
- The source paper's run databases, which are not public. This is a recipe-level reproduction, not
  an exact one; the paper says so and quantifies the gap on primes.
- The Stage B environment record. No environment file was archived for the Stage B runs, so there
  is none to ship. The only archived record is `data/environment_stageA.jsonl`, five entries covering
  Stage A and the A2 top-width extension, and the paper uses it as the environment for the analysis
  because the re-run that replaced the five Kaggle moduli ran on the same laptop under it. The
  Stage B ledger carries wall time and a finish timestamp per run and no device field.

## Known artefacts

- 17 random-label runs hit the 5,000-epoch cap without saturating, all in the two lowest-capacity
  cells of `n=125` and `n=130`. They are excluded from memorisation means rather than assigned the
  cap.
- Two random-label runs at `n=108` carry wall times inflated by a machine suspend. Their epoch and
  accuracy fields are normal, and no quantity in the paper reads wall time.
- The onset estimator is grid-limited. The paper's Section 6 lists the consequences and Section 4.4
  reports a post-hoc smooth estimator that removes the two extreme values.
- The crossing estimator is not grid-limited in the same way. Section 4.8 repeats the post-hoc check
  for it: a smooth crossing moves a modulus by a median of 0.012 dex (maximum 0.039), against 0.265
  dex (maximum 6.48) for the onset, so the crossover results do not depend on how the crossing is
  measured.

## Revision record

The paper was revised before submission. Two claims in an earlier version are withdrawn, and the
paper identifies them where it states the withdrawal.

- The earlier headline was a count, twelve of sixteen moduli inside a tolerance. It is now a
  measurement, the effective information budget recovered by inverting the law, and the count
  survives only as a secondary summary.
- The code, both run ledgers and the pre-registration were added to this archive; earlier versions of
  the paper are in the repository history.
- The two robustness analyses in Sections 4.4 and 4.8 and the split test in Section 4.5 are post-hoc,
  run after the pre-registered analysis. The pre-registered estimators remain primary throughout.
- Formatting was brought into line with the journal's submission requirements: abstract length,
  keyword count, and the heading "Statements and Declarations".

## Licence

Two licences, split by material:

- **MIT** (`LICENSE`) for the code in `code/` and `pipeline/`.
- **CC BY 4.0** (`LICENSE-CC-BY-4.0`) for the manuscript, the figures, the table sources, the ledgers
  and the pre-registration.
