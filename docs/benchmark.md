# Benchmark

Goal: 100 symmetry-distinct structures on a 600-atom BaZrO3(001) slab, Y in the first three Zr layers,
at most 60 s per run. Median time of three seeds. Made by `experiments/benchmark.py` on arm64 Darwin,
Python 3.12.10, OR-Tools 9.15.6755.

| Rules | Method | Structures | Time (s) | Peak memory (MB) | Stopped because (median run) |
|---|---|---|---|---|---|
| loose: 12 Y, 3 V_O, 6 H, vacancies not adjacent | random, then filter | 100 | 0.25 | 421 | complete (110 tried) |
| loose: 12 Y, 3 V_O, 6 H, vacancies not adjacent | AtoMosaic | 100 | 2.34 | 446 | complete (0 duplicates) |
| medium: 12 Y not adjacent, 3 V_O, 6 H | random, then filter | 100 | 3.60 | 421 | complete (143429 tried) |
| medium: 12 Y not adjacent, 3 V_O, 6 H | AtoMosaic | 100 | 2.35 | 445 | complete (0 duplicates) |
| strict: 18 Y not adjacent, 9 V_O | random, then filter | 0 | 60.17 | 420 | time limit (2598520 tried) |
| strict: 18 Y not adjacent, 9 V_O | AtoMosaic | 100 | 0.29 | 431 | complete (0 duplicates) |
| very strict: 22 Y not adjacent, 11 V_O | random, then filter | 0 | 60.18 | 421 | time limit (2207004 tried) |
| very strict: 22 Y not adjacent, 11 V_O | AtoMosaic | 100 | 0.28 | 432 | complete (0 duplicates) |
| impossible: 26 Y not adjacent, 13 V_O | random, then filter | 0 | 60.25 | 421 | time limit (1780282 tried) |
| impossible: 26 Y not adjacent, 13 V_O | AtoMosaic | 0 | 0.63 | 429 | proved impossible (infeasible) |

Both methods share the same rule check and symmetry code. "Random, then filter" is our own baseline; other
packages were not timed. AtoMosaic times also include the first feasibility check and placing the O-H bonds, which
the baseline skips; this is most of the time in the two cases with H. Peak memory includes Python and all imported libraries.
