# ZF-DRA: protocol and audit for early-recognition screens of de novo binders

This archive accompanies the manuscript "Auditing Early-Recognition Screens of De Novo Binders: A
Reproducible Protocol". It contains the per-design scores, the derived tables and the scripts that
regenerate every number and every figure.

## Layout

- `evaluate.py` - headline metrics (Table 1), paired comparisons (Figure 6) and bootstrap intervals.
- `check_zfdra_definition.py` - verifies the score definition and the within-target percentile convention.
- `rim_reference.py` - reference implementation of the interface-compactness descriptor.
- `construction_sensitivity.py` - the construction ladder (Table S13).
- `choice_loto.py` - the choice-augmented leave-one-target-out analysis (Table S14).
- `sabdab_check.py` - the deduplicated external check (Table S16b).
- `head_rule_sensitivity.py` - head-rule sensitivity (Table S19).
- `rebuild_fig*.py` - one script per figure.
- `data/` - every table as CSV or Parquet, including `COHORT_238.csv`.

## Quick start

    python evaluate.py

Prints the macro average precisions, the paired differences with their bootstrap intervals, and the
sign tests reported in Table 1 and Table S12.

## Data

`data/COHORT_238.csv` holds the 238 evaluated designs with their components, scores and head flags.
`data/SCORES_CANONICAL.parquet` holds the 71,550 cofolding runs. `data/TABLE_S*.csv` mirror the
supporting information.

## License

MIT. See `LICENSE`.
