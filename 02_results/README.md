# Results — aggregate-only archive

The active result set contains only the reviewed aggregate outputs and run metadata for Stages 01–05. No participant-level predictions, subject IDs, aligned clinical rows, raw clinical data, raw Z/FC matrices or imaging files are stored here.

| Stage | Result directory | Core outputs |
|---|---|---|
| 01 | `01_original66_6D/` | Feature definitions, sample sizes, compact and full model summaries |
| 02 | `02_Yeo8_Ridge/` | 192-feature definitions, run metadata, model summaries and 1000-permutation inference |
| 03 | `03_seed_ablation/` | Feature-to-seed mapping, sample sizes, baseline summary and seed importance ranking |
| 04 | `04_network_direction_ablation/` | Feature mapping, run metadata, network and direction rankings, selection and reproduction audit |
| 05 | `05_clinical_association/` | 24-feature definitions, disease-stage trends, ANCOVA, partial correlations, S2 associations, Old post-selection associations and plasma biomarkers |

For each stage, use the script hash and input hashes recorded in `00_run_metadata.json`. Stage 05 is the final 24-feature run described in `01_scripts/05_clinical_association/README.md`.
