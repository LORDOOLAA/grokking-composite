# Does the capacity law of grokking survive composite moduli?

Data, code and manuscript for a pre-registered test of the Song and Ye capacity law on sixteen
composite moduli under multiplication.

Everything reported in the paper regenerates from `data/` with one command. No GPU, no network,
about thirty seconds.

## Layout

| path | what it is |
|---|---|
| `prereg/` | `predictions.md`, the pre-registration (decision rules, tolerance, attribution rules, the two-stage design) and `baseline.md`, the Stage A offsets that were fixed before any composite run |
| `data/ledger_stageB.jsonl` | the Stage B ledger, 4,345 lines, one JSON object per run |
| `data/ledger_stageA.jsonl` | the Stage A ledger (prime multiplication), used for the baseline offsets |
| `data/environment_stageA.jsonl` | hardware and library record for the Stage A runs |
| `pipeline/` | the code that produced the runs: `runner.py` (resumable driver), `law.py` (published law constants, nothing fitted), `analyze.py` (the pre-registered estimators), `timing.py`, `verify_stageB.py`, `kaggle_driver.py`, and the Kaggle notebook |
| `code/` | the analysis and the artefacts: `an_stageB.py`, `figdata.py`, `makefigs.py`, `fixfigs.py`, `mktables.py`, `sens.py`, `sens_cross.py`, and `speccurve/`, the specification curve behind Section 4.10 and Appendix C (`sc.py` builds the grid and the residual matrix from the ledgers, `sc2.py` computes both populations, Tables 7 and 8 and Figure 6) |
| `paper/` | `main.tex`, `main.pdf`, the four figures as PDF and PNG, and the table sources |

## Reproduce

```sh
sh reproduce.sh
```

The script rebuilds the cell statistics, the per-modulus crossings and onsets with their bootstrap
intervals, figures F1 to F4, tables T1 to T3, and the numbers behind the post-hoc sensitivity
tables T4 and T5, then the specification curve, then compiles `paper/main.pdf`. It needs `python3` with
`numpy`, `matplotlib` and `scipy`, and `pdflatex`. If `booktabs` is
not installed the table sources fall back to plain rules and still compile.

This was tested on a clean unpack of this archive: `unzip`, `sh reproduce.sh`, under a minute, a
22-page `paper/main.pdf`. The specification-curve step reads only the two ledgers and takes about a
second; it prints the numbers in Section 4.10 and writes both appendix tables and Figure 6. The analysis path takes no GPU and no network.

## Software versions

The numbers, figures and tables were produced with:

- Python 3.10.12
- numpy 2.2.6
- matplotlib 3.10.9
- a TeX installation with `pdflatex`; `booktabs` is used if present and not required

`requirements.txt` pins the two Python packages. The training runs are not part of the reproduction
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
- Full per-epoch accuracy curves. The ledger records threshold epochs only.
- The source paper's run databases, which are not public. This is a recipe-level reproduction, not
  an exact one; the paper says so and quantifies the gap on primes.
- The Stage B environment record. The Stage B ledger carries wall time and timestamps per run, and
  the paper reports the hardware used.

## Known artefacts

- 17 random-label runs hit the 5,000-epoch cap without saturating, all in the two lowest-capacity
  cells of `n=125` and `n=130`. They are excluded from memorisation means rather than assigned the
  cap.
- Two random-label runs at `n=108` carry wall times inflated by a machine suspend. Their epoch and
  accuracy fields are normal, and no quantity in the paper reads wall time.
- The onset estimator is grid-limited. The paper's Section 6 lists the consequences and Section 4.7
  reports a post-hoc smooth estimator that removes the two extreme values.
- The crossing estimator is not grid-limited in the same way. Section 4.8 repeats the post-hoc check
  for it: a smooth crossing moves a modulus by a median of 0.014 dex (maximum 0.039), against 0.274
  dex (maximum 0.729) for the onset, so the crossover results do not depend on how the crossing is
  measured.

## Licence

Two licences, split by material:

- **MIT** (`LICENSE`) for the code in `code/` and `pipeline/`.
- **CC BY 4.0** (`LICENSE-CC-BY-4.0`) for the manuscript, the figures, the table sources, the ledgers
  and the pre-registration.

If you would rather have one licence for the whole archive, MIT for everything is the simpler
choice; say so in the repository and drop `LICENSE-CC-BY-4.0`.
