# Stage 05 — final clinical-association outputs

This directory contains the 15 aggregate files produced by the final 24-feature Stage 05 script.

| File | Contents |
|---|---|
| `00_run_metadata.json` | Script/input hashes, selected features, outcome definitions and interpretation cautions |
| `00_run_summary.json` | Counts of models and consolidated significant/nominal findings |
| `00_sample_sizes.csv` | Available sample sizes by analysis and biomarker |
| `00_selected_24_direction_features.csv` | The 24 selected signed features from 12 seed-network pairs |
| `00_all_192_feature_definitions.csv` | Complete 192-feature definition map |
| `01_disease_stage_trends_HC3_FDR24.csv` | Disease-stage trend models |
| `02_group_ANCOVA_HC3_FDR24.csv` | HC3 group ANCOVA omnibus tests |
| `02_group_ANCOVA_adjusted_means.csv` | Adjusted group means |
| `02_group_ANCOVA_pairwise_HC3_FDR72.csv` | Pairwise adjusted group contrasts |
| `03_partial_correlations_overall_FDR.csv` | Overall partial correlations for MOCA, CMMS and TASKB |
| `04_partial_correlations_by_diagnosis_FDR.csv` | Diagnosis-stratified partial correlations |
| `05_overall_clinical_associations_S2_HC3_FDR.csv` | Associations adjusted for age, sex, education and diagnosis |
| `06_OLD_target_associations_POSTSELECTION.csv` | Separate Old associations, explicitly post-selection |
| `07_plasma_biomarker_associations_HC3_FDR.csv` | Associations with five available plasma biomarkers |
| `08_nominal_or_FDR_significant_results.csv` | Consolidated nominal or FDR-significant results |

All analyses are exploratory/post-selection because the 24 features were selected using Old in the same cohort. Old associations are not independent validation. No participant-level records are included.
