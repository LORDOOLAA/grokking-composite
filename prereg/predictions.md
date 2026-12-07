# Pre-registered predictions: does the Song and Ye crossover law survive composite moduli?

Status: DRAFT. Not yet committed. Nothing in the composite grid has been run. The only runs so far are Gate 1 (division, p = 97, 113, 139) and a p = 13 smoke test.

Question. Song and Ye (arXiv 2605.09724 v3) predict the grokking onset for prime p from the crossover of two fitted laws. For multiplication modulo composite n, does that prediction still hold? If it breaks, does the size of the break track omega(n), the number of distinct prime factors, or z(n), the fraction of zero-divisor pairs?

## 1. The law (published constants, n substituted for p)

- Generalisation time: T_gen(P) = A * n^a * P^(-b), with A = 8.02e8, a = -0.452, b = 1.11.
- Memorisation time: T_mem(P) = B * exp(gamma * K / (C * P)), with B = 2.94, gamma = 15.5, C = 0.784933 bits per parameter.
- Memorisation cost: K = alpha * N * log2(n + 2), alpha = 0.5 (train fraction), N = n^2 for multiplication. So **K = 0.5 * n^2 * log2(n + 2)**. (The brief's alpha-less form was dropped: the repo's dataset-size code includes alpha, and Gate 1 used it.)
- Parameters: P = 32 d^2 + (2n + 9) d for width d (depth 2, 1 head).
- Predicted crossover P_cross(n) is the smallest-P root of T_gen = T_mem, solved numerically (scripts/law.py, log10_cross_law).
- Recipe: depth 2, 1 head, dropout 0.2, weight decay 1, lr 1e-3, batch 512, train fraction 0.5, AdamW betas (0.9, 0.98), cap 5000 epochs.

## 2. Gate 1 evidence (division, recipe-level reproduction)

The authors' run databases are not public, so this is a recipe-level reproduction, not an exact one. 668 of 670 planned runs completed; 10 seeds per cell; 12 widths per prime.

| p | cross measured | cross law | dev | onset measured | onset ref (law - 0.170) | dev |
|---|---|---|---|---|---|---|
| 97 | 5.184 | 5.167 | +0.017 | 5.018 | 4.997 | +0.021 |
| 113 | 5.303 | 5.385 | -0.082 | 5.084 | 5.215 | -0.131 |
| 139 | 5.633 | 5.721 | -0.088 | 5.455 | 5.551 | -0.096 |

Pass line (fixed before the data): all |dev| <= 0.176 log10 (factor 1.5). Worst dev 0.131. Measured onset-minus-cross offsets: -0.165, -0.219, -0.178 (median -0.178; the authors' division median is -0.170). The authors' multiplication median on primes is -0.394, so the offset for multiplication is **not** taken from the paper. We measure it.

## 3. Two-stage plan (what is fixed when)

Stage A: prime multiplication baseline. Run n = 97, 113, 127, 139, op '*', same recipe, 12 widths, 10 seeds, task and random-label runs. From these, before any composite run, fix:
- delta_cross = median over the 4 primes of (measured log10 P_cross - L(n)),
- delta_onset = median over the 4 primes of (measured log10 P_onset - L(n)),
- sigma_prime = SD of the 4 prime residuals (onset and crossover separately).
These go into baseline.md, committed with a timestamp before Stage B starts.

Stage B: composites. Run the moduli in section 4 with the same recipe. Widths per modulus come from runner.widths_for(n, '*'), a grid spanning 0.80 x the predicted onset width to 1.25 x the predicted crossover width (12 widths).

## 4. Predictions

L(n) is the law crossover with K computed from n^2. Predicted crossover = L(n) + delta_cross. Predicted onset = L(n) + delta_onset. Both deltas are measured in Stage A, so the table gives L(n) only. The primes are the Stage A reference. Values are log10 of parameter count.

omega = distinct prime factors, Omega = prime factors with multiplicity, z = (number of pairs a, b in 1..n-1 with a*b = 0 mod n) / (n-1)^2.


### Primes (baseline)

| n | factorisation | omega | Omega | z | K (bits) | L(n) log10 P | widths (first..last) |
|---|---|---|---|---|---|---|---|
| 97 | 97 | 1 | 1 | 0.0000 | 31188 | 5.173 | 42..82 |
| 113 | 113 | 1 | 1 | 0.0000 | 43705 | 5.391 | 54..106 |
| 127 | 127 | 1 | 1 | 0.0000 | 56542 | 5.572 | 68..130 |
| 139 | 139 | 1 | 1 | 0.0000 | 68972 | 5.726 | 82..156 |

### Square-free composites

| n | factorisation | omega | Omega | z | K (bits) | L(n) log10 P | widths (first..last) |
|---|---|---|---|---|---|---|---|
| 105 | 3*5*7 | 3 | 3 | 0.0348 | 37162 | 5.284 | 48..92 |
| 110 | 2*5*11 | 3 | 3 | 0.0293 | 41184 | 5.351 | 52..100 |
| 114 | 2*3*19 | 3 | 3 | 0.0257 | 44563 | 5.404 | 56..106 |
| 130 | 2*5*13 | 3 | 3 | 0.0250 | 59525 | 5.610 | 70..136 |
| 138 | 2*3*23 | 3 | 3 | 0.0213 | 67885 | 5.713 | 80..154 |

### Non-square-free composites

| n | factorisation | omega | Omega | z | K (bits) | L(n) log10 P | widths (first..last) |
|---|---|---|---|---|---|---|---|
| 98 | 2*7^2 | 2 | 3 | 0.0217 | 31904 | 5.187 | 44..82 |
| 100 | 2^2*5^2 | 2 | 4 | 0.0328 | 33362 | 5.215 | 44..86 |
| 108 | 2^2*3^3 | 2 | 5 | 0.0378 | 39549 | 5.325 | 50..98 |
| 117 | 3^2*13 | 2 | 3 | 0.0217 | 47192 | 5.443 | 58..112 |
| 121 | 11^2 | 1 | 2 | 0.0069 | 50823 | 5.495 | 62..118 |
| 125 | 5^3 | 1 | 3 | 0.0114 | 54599 | 5.546 | 66..126 |
| 135 | 3^3*5 | 2 | 4 | 0.0256 | 64681 | 5.674 | 76..146 |

### Tier B (proposed, needs sign-off): break the omega / square-free confound

| n | factorisation | omega | Omega | z | K (bits) | L(n) log10 P | widths (first..last) |
|---|---|---|---|---|---|---|---|
| 106 | 2*53 | 2 | 2 | 0.0094 | 37949 | 5.298 | 50..94 |
| 119 | 7*17 | 2 | 2 | 0.0138 | 48989 | 5.469 | 60..116 |
| 134 | 2*67 | 2 | 2 | 0.0075 | 63631 | 5.661 | 76..144 |
| 143 | 11*13 | 2 | 2 | 0.0119 | 73411 | 5.779 | 86..166 |

Reading the table. The law has no term for factor structure, so its null prediction is that composites sit on the same curve as primes after the baseline shift. Two properties of the design to state now:
- In the planned grid every square-free composite has omega = 3 and every non-square-free modulus has omega <= 2. So omega is confounded with square-freeness. Tier B (106 = 2*53, 119 = 7*17, 134 = 2*67, 143 = 11*13: square-free, omega = 2, small z) is there to break that. Without Tier B, an omega effect cannot be separated from a square-freeness effect.
- z is small everywhere (0.007 to 0.038) and falls as n grows. Zero products carry little of the output entropy, so even if z matters, the predicted effect on K is a few percent at most. A null result on z is therefore weak evidence, and we will say so.

## 5. Decision rules (fixed before any run)

Residual for modulus n: r(n) = measured log10 P - (L(n) + delta), computed separately for crossover and onset.

1. Tolerance: tau = max(0.176, 2 x sigma_prime). 0.176 is the factor-1.5 line used in Gate 1.
2. Modulus n "holds" if |r(n)| <= tau and both quantities are identified. "Breaks" if |r(n)| > tau. If a crossover or onset is not identified on the grid, that modulus is reported as unidentified, not as holding or breaking.
3. Law-level verdict: if every identified composite holds, the predictor survives composites at this tolerance and there is no break to attribute. If some break, go to rule 4.
4. Attribution, on the identified composites only: Spearman correlation of r(n) with omega, with z, and with Omega, each with a two-sided permutation p-value (10,000 shuffles), plus an OLS of r on omega and z together, and the same with a square-free indicator added. Call it "tracks omega" only if the omega association has p < 0.05 and survives adding the square-free indicator and z. Call it "tracks z" only if z has p < 0.05 and survives adding omega. Anything else is "not separable at this sample size".
5. No modulus, seed, or width is dropped after seeing results. Censored random-label runs are excluded from T_mem means (the cap is never substituted). A min-8-of-10-seeds crossover is reported as a sensitivity check and flagged if it moves by more than 0.05. Onset is the first width where every seed has a positive delay and all smaller widths have a zero-delay seed; onsets are grid-limited, so the onset resolution is the width spacing (about 0.04 log10 near onset), not finer.

## 6. Commit plan

1. Commit this file (with Stage A deltas left blank) to a public repository. The commit timestamp is the pre-registration. Record the commit hash and URL.
2. Run Stage A. Commit baseline.md with the deltas and sigma_prime. Then run Stage B.
3. Every results zip is accompanied by the ledger.jsonl and environment.jsonl, which record device, thread count and torch version.
4. If no GitHub account is available: any host with a public, immutable, timestamped history works (a Zenodo or OSF deposit, or a GitLab or Codeberg repo). A local git commit alone is not a public timestamp. SHA-256 of this file at commit time: to be recorded.

## 7. What was cut or is unknown

- Gate 1 skipped 50 random-label runs where the law's T_mem exceeds 3000 epochs. Two task or random runs at p = 139 (d = 146, 154) are missing and do not touch the crossover or onset.
- Stage B size: about 16 moduli x 12 widths x 10 seeds x 2 run kinds, about 3,800 runs, plus about 1,200 for Tier B. Runtime estimate is not measured for multiplication.
- Gate 1 was division. The multiplication baseline offset is unmeasured until Stage A.
