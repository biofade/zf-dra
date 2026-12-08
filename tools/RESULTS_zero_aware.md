# Zero-aware aggregation: the audit rejects it too

`zero_aware.py` tests the constructive reading of the manuscript's finding 1
("a zero run is a measurement, not a missing value").  If zeros carry signal,
then an aggregation that uses them explicitly should beat one that ignores
them.  Five variants of the first axis were built from the 71,550 run-level
ipSAE values and entered into the same composite skeleton as the manuscript
(0.5 axis + 0.25 compactness + 0.25 contact recovery, all within-target ranks),
then audited with the same protocol.

## In-sample (238 designs / 9 targets / 27 heads)

| first axis | composite macro AP | first-place heads |
|---|---|---|
| `q25_incl` (manuscript: 25th percentile of all runs) | **0.586** | **7/9** |
| `q25_nz` (25th percentile of the non-zero runs) | 0.535 | 6/9 |
| `two_part` (rank mean of P(non-zero) and `q25_nz`) | 0.504 | 5/9 |
| `frac_0.3` (fraction of runs above 0.3) | 0.430 | 4/9 |
| `p_nz` (fraction of runs above zero) | 0.421 | 3/9 |

The best zero-aware variant (`q25_nz`, 2:1:1) is **0.051 below** the manuscript
composite in paired comparison over the nine targets, 3/4/2, sign p = 1.00,
exact sign-flip p = 0.69, and is not separated from mean ipSAE either
(+0.090 [-0.051, +0.207], 6/1/2, sign p = 0.29).

## Leave-one-target-out re-selection

Over the grid of five axes × three weight triples (15 rules), re-selecting the
rule with one target withheld gives **0.485 with 5/9 first-place heads**,
against 0.540 / 6-of-9 for the manuscript rule space and 0.512 / 5-of-9 for the
choice-augmented space.  The folds re-select the inclusive `q25_incl` axis in
8 of 9 cases; only Nipah-G switches to `q25_nz`, and on that fold the held-out
AP is 0.500 rather than 1.000.

## Why: the inclusive quantile is already zero-aware

- 10 of the 238 designs have `q25_incl = 0` because at least a quarter of their
  runs collapse to zero; **none of the 10 is a head**.
- For those designs the zero-excluded variant gives a median of 0.258 instead of
  0, i.e. it lifts exactly the designs that should stay at the bottom.
- Across the 238 designs the two axes correlate at 0.965; the difference is
  concentrated in the collapsed designs.

So removing zeros from the 25th percentile does not "recover information", it
removes the penalty that collapse already encodes.  The constructive attempt
fails in the same direction as the destructive one: zeros are signal.

## Files

- `zero_aware.py` - rebuilds the five axes from `SCORES_CANONICAL.parquet`,
  evaluates the 15 composite rules, the paired inference and the LOTO grid.
- `out/zero_aware_rules.csv` - the 15 rules and their metrics.
- `out/zero_aware_loto.csv` - the nine held-out folds.
- `out/zero_aware_scores.csv` - per-design axis values and rank columns.

## If this is folded into the paper

One paragraph in Results (after the zero-collapse finding) plus one row in
Table S3 or a short Table S25b would carry it: "we also tried the constructive
reading - excluding zeros from the quantile - and it is worse (0.535 vs 0.586)
and does not survive re-selection (0.485, 5/9); the inclusive quantile is
already zero-aware."  That closes the obvious reviewer objection to finding 1
("if zeros matter, why not remove them?") with a measured answer.
