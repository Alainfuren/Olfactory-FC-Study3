# Research 3 — cross-conversation handover

Start with this file, then read `PROJECT_STATUS.md`, `checkpoints/2026-12-07_final_five_stage_archive.md`, `research_decisions/2026-12-07_final_five_stage_archive.md`, and `ARCHIVE_MANIFEST_20261207.json`.

## Current source of truth

- The active project archive contains Stages 01–05 only.
- Stage 01–04 scripts and outputs correspond to the input/script hashes recorded in their run metadata.
- Stage 05 is the final 24-feature clinical-association analysis. Its script is `01_scripts/05_clinical_association/Ridge_Yeo8_OLD_clinical_associations_REVISED.py`; SHA-256 `1bd9a08d42f1715c6106d29c8c36a783267af8a2a9ec4eed3524841ffb2fa071`. The Stage 05 metadata records the same script hash.
- The 15 Stage 05 outputs are in `02_results/05_clinical_association/`.
- Stage 05 feature selection used Old in the same cohort; all downstream associations are exploratory/post-selection and Old is not independent validation.

## Key sample counts

432 imaging participants; 341 complete clinical cases (CN=100, SCD=140, MCI=101). Biomarker sample sizes vary by marker and are listed in Stage 05 `00_sample_sizes.csv`.

## Data protection

Do not request or commit participant-level predictions, subject IDs, aligned clinical rows, raw Z/FC matrices, raw clinical files or imaging data. Only aggregate outputs and non-identifying metadata belong in GitHub.

## How to continue

For manuscript work, use the current Stage 01–05 result directories and their metadata. Before any new run, record the script version/date/change, input hashes, parameters, sample counts and random seeds. After reviewing the output and privacy, update the manifest and commit only the approved version.
