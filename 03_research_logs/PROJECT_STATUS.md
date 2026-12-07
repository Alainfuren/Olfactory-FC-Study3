# Research 3 — project status

**Status date:** 2026-12-07  
**Archive version:** `2026-12-07-final`  
**Current scope:** five completed analysis stages (01–05).

## Current archived analyses

| Stage | Analysis | Current archived content |
|---|---|---|
| 01 | Original66 vs 6D | Aggregate model comparison and run metadata |
| 02 | Yeo8 Ridge | 192-feature prediction, model summaries and 1000-permutation inference |
| 03 | Seed ablation | 12-seed ablation summary and rankings |
| 04 | Network/direction ablation | Seed-network and signed-direction importance summaries |
| 05 | Clinical associations | Final 24-feature script and its matching 15 aggregate output files |

## Cohort and feature definitions

- Imaging cohort: 432 participants, CN/SCD/MCI = 144/144/144.
- Complete clinical sample for the principal outcomes: 341, CN/SCD/MCI = 100/140/101.
- Stage 05 includes MOCA, CMMS, TASKB, Old and five plasma biomarkers where available; biomarker sample sizes are outcome-specific and are listed in `02_results/05_clinical_association/00_sample_sizes.csv`.
- Yeo8 contains seven cortical networks and one subcortical target grouping. Positive/negative features are magnitudes of positive/negative normative Z deviation.

## Stage 05 interpretation boundary

The 24 selected features are derived from 12 S2-selected seed-network pairs, each represented by positive and negative deviation magnitudes. Because feature selection used Old in the same cohort, all subsequent clinical association analyses are exploratory/post-selection. Old associations are not independent validation. These analyses do not establish causality or clinical utility.

## Data and version control

The run metadata and archive manifest preserve the source-script and input SHA-256 values. Only aggregate outputs, feature definitions, scripts and non-identifying metadata are included. Participant-level predictions, IDs, aligned clinical rows, raw input matrices and imaging data remain outside GitHub.

## Next work

1. Integrate the five-stage verified results into the manuscript, preserving the exploratory/post-selection evidence boundary.
2. Review the Stage 05 clinical association tables and decide which results merit main-text vs supplementary presentation.
3. Any new analysis must be added as a separately versioned stage or analysis branch, with script hash, input hash, run metadata and aggregate-only output review before commit.

See `handover/LATEST.md`, the 2026-12-07 checkpoint and `ARCHIVE_MANIFEST_20261207.json` for handover and file-level provenance.
