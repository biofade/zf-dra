# ZF-DRA: reference implementation and data tables

Companion repository for the manuscript *Within-Target Affinity Head Screening of De Novo
Miniprotein Binders via Fixed-Weight Rank Aggregation*.

The score is a deterministic function of three cofolding-derived quantities and a target
identifier:

    ZF-DRA = 1/2 [ R_t(t2b_q25) + 0.5 R_t(-support_contacts) + 0.5 R_t(fnat_min) ]

where `R_t` is the within-target percentile rank. Weights are fixed a priori and nothing is
fitted to affinity data at the level of the weights.

## Quick start

```bash
pip install -r requirements.txt
python check_zfdra_definition.py
```

Expected output (values reproduced to machine precision):

```
t2b_q25           max|diff| = 2.98e-08
fnat_min          max|diff| = 0.00e+00
support_contacts  identical to the shipped column
ZF-DRA            max|diff| vs frozen column = 8.33e-17
```

## Contents

| Path | Content |
|---|---|
| `check_zfdra_definition.py` | three-axis aggregation and ZF-DRA recomputation (CPU, about 20 s) |
| `rim_reference.py` | reference implementation of `support_contacts` |
| `data/SCORES_CANONICAL.parquet` | per-run scores (ipSAE both directions, DockQ Fnat and iRMSD) |
| `data/BASELINE_SCORES.csv` | incumbent `ipSAE q25` baseline |
| `data/physicochem_features.csv` | `support_contacts` for 354 designs (validation reference) |
| `data/SUPPORT_CONTACTS_334.csv` | recomputed values, 334 designs across 14 targets |
| `data/COHORT_238.csv` | evaluation cohort: 238 designs, 9 targets, 27 positives |
| `data/TABLE_S1_cofolding_architectures.csv` | the ten predictors, with run and seed counts |
| `data/TABLE_S2_bootstrap_CI.csv` | percentile bootstrap intervals behind Table 1 |
| `data/TABLE_S3_predictor_collapse.csv` | per-predictor zero rates and bidirectional correlations |
| `data/TABLE_S4_gated_pool.csv` | per-design scores of the gated pool (121 designs) |
| `data/TABLE_S5_trem2_single_model.csv` | single-model comparison on the independent campaign |

## `support_contacts`, complete definition

The interface-residue table contains binder-side residues only:

1. `n_contact_atoms` is the number of target heavy atoms within 5 Å, summed over the heavy atoms
   of the residue (an atom-pair count from the binder side);
2. `dsasa` is SASA(free binder) minus SASA(complex) for the same residue;
3. interface residues are those with `n_contact_atoms > 0` or `dsasa > 1 Å²`;
4. `g = z(log(1 + n)) + z(dssasa)`, `z` taken across the interface residues of that complex;
5. the core is the top 10% by `g`, `k = max(1, round(0.10 N_iface))` residues;
6. the rim is the set of interface residues with a Cα–Cα distance ≤ 8 Å from any core residue,
   excluding the core;
7. `support_contacts` is the mean of `n` over the rim, entered negatively.

Recomputed on the interface-residue table, this reproduces `data/physicochem_features.csv` to a
maximum absolute difference of 1.8e-15 (Spearman 1.000).

## Two different quantities named q25

| Name | Definition | Value in the manuscript |
|---|---|---|
| `ipSAE q25` (baseline) | 25th percentile of `ipsae_min` across runs | 0.422 |
| `t2b_q25` (first axis) | 25th percentile of target-to-binder ipSAE across runs | 0.449 |

## Licence

See `LICENSE`. Correspondence: biofader@sjtu.edu.cn
