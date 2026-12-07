# Stage 05 — Final 24-feature clinical associations

**Archive version:** `2026-12-07-final`  
**Modification/archive date:** 2026-12-07  
**Source file:** `Ridge_Yeo8_OLD_clinical_associations_REVISED.py`  
**Source SHA-256:** `1bd9a08d42f1715c6106d29c8c36a783267af8a2a9ec4eed3524841ffb2fa071`

This is the final Stage 05 script confirmed as the actual Ubuntu run source. It is preserved byte-for-byte. The matching output metadata records the same `script_sha256`.

## Feature set and analyses

- 24 signed features: positive and negative normative-deviation magnitudes for 12 S2-selected seed-network pairs.
- Disease-stage trends (CN=0, SCD=1, MCI=2), unadjusted and adjusted for age, sex and education.
- Group ANCOVA with HC3 robust inference, adjusted means and pairwise contrasts.
- Overall and diagnosis-stratified partial correlations for MOCA, CMMS and TASKB.
- S2 regression sensitivity including age, sex, education and diagnosis.
- Separate Old associations, explicitly marked post-selection.
- Plasma biomarker associations for the five available `ln_` columns.

## Interpretation

The 24 features were selected using Old in the same cohort. All downstream clinical associations are exploratory/post-selection. Old associations are not independent validation. Positive/negative denote normative Z-deviation magnitudes, not the sign of Pearson FC. Partial-correlation confidence intervals use an approximate Fisher-z transformation. Biomarker columns with `ln_` prefixes are used as supplied; no additional log transformation is applied.

## Outputs

The matching 15 aggregate output files are in `02_results/05_clinical_association/`. Participant-level rows and raw inputs are excluded. Run settings, input hashes and Stage 3 selection hashes are preserved in `00_run_metadata.json`.
