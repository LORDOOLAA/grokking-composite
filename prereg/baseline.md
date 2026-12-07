# Stage A baseline: multiplication modulo a prime

Pre-registration this builds on and deviates from: `predictions.md`, commit 0f4af06, 2026-12-05T08:48:25Z, https://github.com/LORDOOLAA/grokking-composite

Status: DRAFT for commit. Written after Stage A and Stage A2 were complete (1,150 of 1,150 planned runs, 10 seeds per cell, 0 missing). Computed from `ledger.jsonl` (the final pack, `stageA_results`), by `analyze.py --verdict stageA` and checked independently with my own code on the same ledger. Device: NVIDIA T1200 Laptop GPU, 2 workers, 1 thread each, torch 2.5.1+cu121, repo commit 154fbf2.

## 1. Deviation from the pre-registered protocol (read this first)

Decided after seeing Stage A data. Neither touches a prediction, L(n), or a decision rule in predictions.md section 5.

1. What triggered it. The Stage A width grid was built from the division law, with its top width at 1.25 x the law's crossover width. Under multiplication the measured crossover sits about +0.18 log10 above the law, which is at or past that top edge. In the first Stage A ledger, n = 97 had no identified crossover, and 113, 127 and 139 were each bracketed by the last width pair only. The pre-registered rule needs the crossover and onset of all four primes before deltas are fixed. So the grid was extended, not the rule.
2. What changed in Stage A. Stage A2 added 3 top widths per prime, 10 seeds, task and random-label runs, 240 runs: 97: 90, 98, 106. 113: 114, 122, 136. 127: 140, 152, 168. 139: 166, 180, 200.
3. What changes in Stage B (width column only). The top width of each composite grid moves to the width at L(n) + 0.40 (it was 1.25 x the width at L(n)). The bottom stays at 0.80 x the width at L(n) - 0.17. The number of widths per modulus goes from 12 to 14, so the spacing near onset stays about 0.06 log10 instead of 0.07. Widths in predictions.md are a design column, not predictions. The 14-width grids are in section 6.
4. Everything else is as pre-registered: the recipe, 10 seeds, task and random-label runs, the rand-skip rule (law T_mem > 3000 epochs), the censoring rules, tau = max(0.176, 2 x sigma_prime), and the attribution rules.

## 2. What the first, narrower grid said (provisional, kept for the record)

Before Stage A2, with the original 12 widths, n = 97 had no crossover. For the other three: crossover minus L(n) was +0.179 (113), +0.182 (127), +0.177 (139). Onset minus L(n) was -0.307, -0.218, -0.201 (97: -0.155). These crossover numbers are unchanged by the extension, to three decimals: 5.569, 5.754, 5.903. The n = 97 crossover only exists on the extended grid.

## 3. Measured baseline (log10 of parameter count)

| n | L(n) | cross measured | cross - L | onset measured | onset - L | onset - cross |
|---|---|---|---|---|---|---|
| 97 | 5.173 | 5.369 | +0.196 | 5.018 | -0.155 | -0.351 |
| 113 | 5.391 | 5.569 | +0.179 | 5.084 | -0.307 | -0.485 |
| 127 | 5.572 | 5.754 | +0.182 | 5.354 | -0.218 | -0.400 |
| 139 | 5.726 | 5.903 | +0.177 | 5.526 | -0.201 | -0.377 |

All four primes identify a crossover and an onset, so the pre-registered four-prime rule is met. I did not need a three-prime fallback.

- **delta_cross = +0.180** (median of the 4: 0.1805, mean of the middle two).
- **delta_onset = -0.209** (median of the 4: -0.2092).
- **sigma_prime**, SD with n-1, over the 4 primes: crossover **0.009**, onset **0.064**.
- **tau = max(0.176, 2 x sigma_prime) = 0.176** for both crossover (2 sigma = 0.018) and onset (2 sigma = 0.128). The 0.176 floor decides. A modulus "holds" if it lands within 0.176 log10 of the prediction, which is a factor of 1.5.
- Caveat on tau: sigma_prime for the crossover (0.009) is smaller than the seed-bootstrap half-width of a single crossover (about 0.02 to 0.07, below), and far smaller than the authors' prime-to-prime SD of 0.225. Four primes whose offsets happen to agree do not show that composites would. So the pre-registered tolerance is generous compared with measurement noise. In the Stage B report, I will give the residuals themselves, not just the hold or break call.

## 4. Precision. Do not quote more than this.

Seed-bootstrap (1,000 resamples of the 10 seeds) 95% intervals, and leave-one-seed-out ranges (LOSO), for the crossover:

| n | cross | bootstrap 95% | LOSO range | crossover bracketed by |
|---|---|---|---|---|
| 97 | 5.369 | 5.347 to 5.392 | 5.362 to 5.380 | d82 and d90 |
| 113 | 5.569 | 5.549 to 5.588 | 5.565 to 5.574 | d100 and d106 |
| 127 | 5.754 | 5.734 to 5.785 | 5.749 to 5.764 | d122 and d130 |
| 139 | 5.903 | 5.892 to 5.974 | 5.900 to 5.909 | d146 and d156 |

- Each crossover is one sign change in log(T_mem / T_gen), between two adjacent measured widths, and the extended grid has widths above it on the other side: 97 (d90, 98, 106), 113 (d114, 122, 136), 127 (d140, 152, 168), 139 (d166, 180, 200). The crossovers are no longer on the top edge.
- n = 97 is the weakest. At d82 the two times are almost equal (T_mem 90.7, T_gen 90.0, a 0.8% gap), so its crossing sits just above d82 and depends on that small difference. It is the largest of the four, +0.196. The 95% interval is +-0.02, and at 4 primes this value moves delta_cross only a little (the median uses the middle two, 113 and 127).
- At 113, 127 and 139 the pre-extension crossover was bracketed by the last pair only. That is now confirmed from above.
- Onsets are grid-limited and fragile. Under multiplication the delay is small (cell minima 1 to 2 epochs; means 2 to 5 at n >= 113). In the bootstrap the onset is unidentified in 0.7% of resamples at 97, 34.9% at 113, 0.2% at 127, 9.9% at 139. At 113 the onset cell is non-monotone: d58 has minimum delay 1 and d62 returns to 0. Leave-one-seed-out onsets: 97: 5.018 (stable). 113: 5.084, or unidentified for one seed left out. 127: 5.267 to 5.354. 139: 5.417 to 5.526 in the bootstrap, 5.473 to 5.526 leave-one-out. **Quote onset to +-0.05 to 0.1 at best.** sigma_prime for onset (0.064) is of the same size as that uncertainty, so it is mostly measurement noise.

## 5. A finding worth reporting in itself: multiplication groks faster, and the gap matches the authors' figure

- Onset minus crossover is -0.351, -0.485, -0.400, -0.377 for 97, 113, 127, 139 (median -0.389). The authors report a multiplication median of -0.394 on primes. Our own division gate 1 gave -0.165, -0.219, -0.178 (median -0.178), against the authors' division -0.170. So both offsets reproduce, from scratch, at recipe level (their run databases are not public, so this is not an exact reproduction), and they differ between operations the way the paper says.
- Task epochs to 99% validation accuracy are 0.60 of what the division-calibrated T_gen law predicts, on the geometric mean over the 910 Stage A grid runs (random-label memorisation time is 1.12 of its law). So multiplication generalises roughly 40% faster than the division-fitted law says, and the crossover sits +0.18 log10 above L(n).
- This strengthens the gate 1 reproduction claim: the law's shape holds for multiplication with a shifted generalisation prefactor, and the shift is consistent over 97 to 139 (cross minus L = +0.177 to +0.196).
- What it does not show: that the law's K term is right for composites. That is Stage B.

## 6. Stage B predictions and the width rule

Predicted crossover = L(n) + 0.180. Predicted onset = L(n) - 0.209. tau = 0.176 on both. L(n) uses K = 0.5 n^2 log2(n+2). The numbers are in log10 P, the omega, Omega and z values are as in predictions.md. Onset predictions are good to about +-0.1 (section 4).

| n | omega | z | L(n) | predicted cross | predicted onset | widths (14) first..last |
|---|---|---|---|---|---|---|
| **Square-free, omega 3** | | | | | | |
| 105 | 3 | 0.0348 | 5.284 | 5.465 | 5.075 | 48..120 |
| 110 | 3 | 0.0293 | 5.351 | 5.532 | 5.142 | 52..130 |
| 114 | 3 | 0.0257 | 5.404 | 5.584 | 5.195 | 56..138 |
| 130 | 3 | 0.0250 | 5.610 | 5.790 | 5.401 | 70..174 |
| 138 | 3 | 0.0213 | 5.713 | 5.894 | 5.504 | 80..196 |
| **Non-square-free** | | | | | | |
| 98 | 2 | 0.0217 | 5.187 | 5.368 | 4.978 | 44..106 |
| 100 | 2 | 0.0328 | 5.215 | 5.396 | 5.006 | 44..110 |
| 108 | 2 | 0.0378 | 5.325 | 5.505 | 5.115 | 50..126 |
| 117 | 2 | 0.0217 | 5.443 | 5.624 | 5.234 | 58..144 |
| 121 | 1 | 0.0069 | 5.495 | 5.675 | 5.286 | 62..152 |
| 125 | 1 | 0.0114 | 5.546 | 5.726 | 5.337 | 66..162 |
| 135 | 2 | 0.0256 | 5.674 | 5.855 | 5.465 | 76..188 |
| **Tier B (approved by the user): square-free, omega 2** | | | | | | |
| 106 | 2 | 0.0094 | 5.298 | 5.478 | 5.088 | 50..122 |
| 119 | 2 | 0.0138 | 5.469 | 5.649 | 5.260 | 60..148 |
| 134 | 2 | 0.0075 | 5.661 | 5.842 | 5.452 | 76..186 |
| 143 | 2 | 0.0119 | 5.779 | 5.960 | 5.570 | 86..212 |

Full width lists are produced by `runner.widths_for_B(n)` in the Stage B kit. Stage B is 16 moduli x 14 widths x 10 seeds, task and random-label runs, 4,310 runs after the rand-skip rule. Runs are done in 5 chunks. Each chunk mixes square-free, non-square-free and Tier B moduli: C1 105, 98, 106, 100. C2 110, 108, 119. C3 114, 117, 134. C4 130, 125, 143. C5 138, 135, 121.

The Stage B kit and `-Step packB` refuse to call a pack final until every planned cell has 10 seeds.

## 7. Open limits

- 12 Stage A runs crashed at process start (a Windows 0xC0000409 code, 9 to 10 s in) and were rerun without change. I read this as a random start fault (about 1%), not a size effect. That reading is my inference.
- Gate 1 and Stage A are recipe-level reproductions. The authors' databases are not public.
- 97's crossover depends on one near-tie (section 4). If a later reader prefers to drop n = 97, the medians become delta_cross = +0.179, delta_onset = -0.218. Neither moves any composite prediction by more than 0.01, far below tau. The pre-registered rule uses all four primes, so the table above stands.
