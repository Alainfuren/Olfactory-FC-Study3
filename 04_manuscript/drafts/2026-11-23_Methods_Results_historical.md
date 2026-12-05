> Historical draft, 2026-11-23; extracted text and tables, not a byte-identical Word original. Old score 15→5 correction pending. Original Word file stays local.

Normative functional connectivity and olfactory memory: a four-stage analysis

Methods, Results, figure legends, tables, and evidence hierarchy

Manuscript development draft | Extracted from four supplied analysis result sets | 23 November 2026

Purpose. This document integrates (i) incremental Ridge prediction, (ii) source-seed ablation, (iii) seed-to-network and sign-specific ablation, and (iv) post-selection clinical characterization. It is a working manuscript draft and does not constitute independent replication or external validation.

Key integrated findings

In a three-group cohort, Yeo8 normative functional-connectivity features provided a small incremental out-of-fold prediction signal for olfactory memory (Old) above age, sex, education, and diagnostic group. A one-sided 1,000-permutation analysis supported this increment under the primary S2 model (p=0.004995; Benjamini–Hochberg q=0.02997 across the 12 tested outcome/covariate combinations). The corresponding Holm-adjusted p value was 0.05994. Subsequent ablation analyses mapped model reliance to five source-seed blocks, ten selected seed-to-network blocks, and their 20 signed predictors. None of the 20 imaging measures showed an FDR-significant three-group effect, and no association survived global correction across 180 clinical tests. The latter analyses are post-selection clinical characterization, not independent validation.

Evidence levels and permitted interpretation

Tier labels are descriptive evidence categories for manuscript reporting; they are not standardized grading-system scores.

Methods

Study population, imaging data, and missingness

The analytic database comprised 432 individuals (144 cognitively normal [CN], 144 with subjective cognitive decline [SCD], and 144 with mild cognitive impairment [MCI]). Full-brain normative functional-connectivity deviation data comprised 2,952 source-seed-to-Brainnetome atlas ROI Z values per participant (12 source seeds × 246 target ROIs). For predictive analyses, complete observations on the outcome, age, sex, and education were required to ensure identical participants across S0, S1, and S2. This yielded 341 participants (CN=100, SCD=140, MCI=101) for each of MoCA, CMMS, TASKB (odor identification), and Old (olfactory memory). Unadjusted group comparisons of selected features used all 432 participants with available imaging; adjusted analyses used the 341 complete covariate cases. Plasma-marker analyses had 103–107 complete observations per outcome. Imaging acquisition, preprocessing details, cognitive assessment instruments, and the upstream normative model training/held-out construction require completion from the original study records.

Normative Z-value provenance: The investigator reported that CN Z scores were generated out of fold. The available predictive output metadata did not include a subject-level normative training/test-ID audit (the machine-readable flag remained unverified). Accordingly, this claim should be documented with an auditable normative-model split record before submission; the downstream cross-validation alone cannot establish upstream out-of-fold provenance.

Feature representation

For each participant, 12 olfactory source seeds were linked to 246 Brainnetome target ROIs. Target ROIs were mapped to the seven Yeo cortical networks and an additional eighth subcortical ROI grouping. For source seed s and target group g, positive and negative deviation magnitudes were summarized separately: X+(s,g)=mean over target ROIs max(Z,0) and X−(s,g)=mean max(−Z,0), respectively. This yielded 12×8×2=192 features. Positive and negative refer to normative FC-Z deviation direction, not the sign of the original BOLD correlation. The eighth grouping is subcortical and is not an eighth canonical Yeo cortical network.

Stage 1: incremental prediction by nested Ridge regression

Four endpoints (MoCA, CMMS, TASKB, Old) were independently modeled in the pooled CN+SCD+MCI sample. M0 was an ordinary-least-squares baseline with covariates left unpenalized. M1 added the 192 imaging features with an L2 penalty; nuisance covariates were unpenalized and imaging variables standardized within training folds only. S0 included the intercept, S1 additionally included age, sex, and education, and S2 further included diagnostic group (CN reference, SCD and MCI indicators). The primary specification was S2, with S0 and S1 as sensitivity analyses.

Prediction used 20 repeats of fivefold outer cross-validation, stratified by diagnostic group. For each outer training fold, a stratified fivefold inner cross-validation selected the Ridge parameter α from 25 logarithmically spaced candidates from 10^−2 to 10^10. Models were evaluated on identical held-out participants within each outer split using R², mean absolute error (MAE), and root-mean-square error (RMSE). The main effect measure was the paired out-of-fold increment ΔR² = R²(M1) − R²(M0), summarized by the median and 10th–90th percentiles across 20 dependent CV repeats. Because these repeats reuse participants, their fraction of positive differences is a descriptive stability measure, not a binomial significance test.

For conditional inference, 1,000 Freedman–Lane reduced-model residual permutations were performed separately for each outcome and covariate specification. Under S2, residuals were permuted within diagnostic strata; for S0/S1 they were freely permuted. Each permuted outcome underwent a fresh inner Ridge α selection and full re-fitting using the same pre-established splits. The permutation statistic was the mean paired ΔR² across the first five prespecified outer-CV repeats, with an upper-tail plus-one p value. This statistic is intentionally different from the 20-repeat median reported for prediction stability. BH-FDR adjustment was calculated across all 12 permutation tests and additionally across the four S2 outcomes; Holm correction across 12 tests was reported as a stricter sensitivity check. These nuisance-adjusted residual permutations are approximate and depend on exchangeability assumptions, especially for S0/S1.

Stage 2: source-seed ablation

After identifying Old as the main predictive outcome, model reliance was explored using leave-one-source-seed-out ablation in the same 341 complete cases. For each of the 12 seeds, all 16 signed seed-to-network features were removed (192→176). The full and reduced models used the identical outer folds, and α was optimized independently within the inner fivefold CV for every model. Seed importance was defined as R²(FULL)−R²(without seed); the complementary MAE contrast was MAE(without seed)−MAE(FULL). An exploratory source-seed selection rule was defined on the primary S2 output as median ΔR²>0 and positive importance in strictly more than half the 20 repeats (at least 11/20). The rule was data-informed and is not an established significance threshold. Repeated-CV distribution and fixed averaged out-of-fold participant bootstrap (2,000 draws) were descriptive only.

Stage 3: target-network and deviation-sign ablation

All five S2-eligible source seeds were carried forward. In the first layer, both positive and negative features for one seed-to-network group were removed together (192→190), creating 5×8=40 network-block ablations. Within each seed, S2 networks were eligible for sign-specific follow-up if their median ΔR² was positive, at least 60% of repeats showed positive importance, and median MAE deterioration was positive; at most two highest-ranked networks per seed were retained. This yielded ten seed–network pairs. In the second layer, the positive and negative features of each retained pair were removed separately (192→191), resulting in 20 direction-specific ablations. Both layers re-tuned α using nested CV and identical participants/outer splits. S0/S1 sensitivity analyses evaluated the S2-selected networks without re-selection. All rankings, bootstrap distributions, and sign comparisons were exploratory, and component contributions were not assumed to be additive.

Stage 4: group comparisons and clinical characterization

All 20 sign-specific variables entering Stage 3 direction ablation were reconstructed identically for Stage 4, with no further outcome-driven filtering. For each variable, a one-way group ANOVA (CN/SCD/MCI) used all 432 participants and assessed the unadjusted mean difference by a conventional F test, with Welch and HC3 heteroskedasticity-robust variants as sensitivity analyses. A same-sample unadjusted ANOVA used the 341 covariate-complete cases to separate changes due to sample composition from changes due to covariate adjustment. Group ANCOVA used the same 341 cases with age, sex, and education adjustment and HC3-robust joint F tests. BH-FDR was applied separately to each set of 20 omnibus tests; 60 pairwise group contrasts were adjusted as a separate family.

Clinical characterization fitted 180 separate HC3-robust regressions, representing 20 signed features × nine outcomes: MoCA, CMMS, TASKB, Old, and five log-transformed plasma variables (ln_pTau181V2, ln_pTau217, ln_GFAP, ln_NfL, and ln_Abeta42_40). Each model included one feature, age, sex, education, and diagnostic group. Standardized feature coefficients, 95% HC3 intervals, unadjusted p values, and BH-FDR across the global 180-test family were reported. Models excluding diagnosis and those applying log1p to the nonnegative imaging metric served as sensitivity analyses. Exploratory feature-by-diagnosis interactions for Old were tested using HC3 joint F tests with BH-FDR across 20 interactions. Since these features were selected using Old-related information in the same cohort, the associated clinical tests are post-selection descriptive analyses and should not be presented as independently confirmatory.

Results

Stage 1: incremental predictive value of imaging

Only Old showed a consistently positive imaging increment across all three covariate specifications. In S2, the median out-of-fold R² was 0.0288 for M0 and 0.0371 for M1, with a median paired ΔR² of +0.01005 (10th–90th percentile, −0.00114 to +0.02140; positive in 17/20 repeats). Median MAE decreased from 1.5765 to 1.5629. The primary one-sided permutation result was p=0.004995, q=0.01998 when correcting the four S2 outcomes, and q=0.02997 when correcting all 12 outcome/specification combinations. The Holm-adjusted p across 12 tests was 0.05994. Crucially, the observed five-repeat permutation statistic was +0.01533, not the reported 20-repeat median +0.01005. Neither MoCA, CMMS, nor TASKB yielded a positive S2 median increment with multiple-test-supported permutation evidence.

Table 1. Stage-1 primary S2 results. R² and ΔR² entries are medians of 20 repeated outer CV tests; permutation p is based on a different, prespecified five-repeat mean statistic. BH q(12) is adjusted across four outcomes × three covariate designs.

For Old, S0 and S1 median ΔR² values were +0.01516 and +0.00784, respectively, with one-sided permutation p=0.004995 and p=0.013986. Across 12 tests, BH q=0.02997 for S0 and q=0.05594 for S1. Fixed-prediction participant bootstrap ranges for Old/S2 were −0.01668 to +0.04654 and are descriptive rather than a nested-pipeline confidence interval. Among diagnostic groups, the Old/S2 median MSE improvement was positive in CN (+0.1441) and MCI (+0.0681), but negative in SCD (−0.0533); these are subgroup diagnostics without formal between-group inference.

Stage 2: source-seed reliance

Five of the 12 source seeds met the exploratory S2 positive-majority criterion: Pri_r, IN_l, HP_l, AM_r, and AM_l. Their median ΔR² values were +0.00875, +0.00776, +0.00631, +0.00609, and +0.00607, respectively. Their positive-repeat counts were 19, 18, 20, 16, and 15 of 20. Pri_l showed a slightly positive median (+0.00104) but only 10/20 positive repeats and was excluded under the fixed rule. The median ablation results thus prioritized right piriform cortex, left insula, left hippocampus, and bilateral amygdala as exploratory sources of predictive information.

Table 2. All 12 source-seed ablations in the primary S2 analysis. Positive ΔR²/ΔMAE indicates worse held-out prediction after feature removal. Repeats are dependent; no seed-level p values were calculated.

Stage 3: localization to networks and deviation signs

Across 40 network-block tests, the strongest S2 median losses included Pri_r→N03 (dorsal attention; ΔR²=+0.00496, 20/20 positive), AM_r→N08 (subcortical; +0.00471, 19/20), AM_r→N05 (limbic; +0.00318, 20/20), HP_l→N07 (default; +0.00280, 19/20), and IN_l→N07 (default; +0.00240, 17/20). All five source seeds contributed two networks to sign-specific evaluation, producing ten pairs and twenty direction-specific ablations. Sensitivity analyses for S0 and S1 retained these same S2-selected networks, thereby avoiding a second network-selection step.

Table 3. S2-selected network groups for sign-specific follow-up. A network group removes both positive and negative deviation magnitudes. All 40 first-layer tests are retained in the supplementary tables and Figure 4.

Sign-specific ablation revealed heterogeneous model reliance. Pri_r→N03 was primarily carried by positive deviations (+0.00440 after removing the positive feature versus +0.00022 for the negative feature). IN_l→N05 and HP_l→N07 were predominantly associated with negative deviations (+0.00225 and +0.00218, respectively, following negative-feature deletion). AM_r→N05 and AM_r→N08 displayed positive information-loss values for both signed features. These findings characterize how the fitted model uses nonnegative magnitudes of above-norm versus below-norm FC-Z variation; they do not provide the direction of a causal effect on Old and do not establish feature-level statistical significance.

Stage 4: three-group differences and clinical associations

None of the 20 selected signed variables showed an FDR-significant three-group omnibus difference under full-sample one-way ANOVA (432 participants; lowest conventional p=0.07532; minimum BH q=0.68922), same-sample ANOVA (341 participants; minimum p=0.05313, minimum q=0.58854), or adjusted ANCOVA (341 participants; minimum HC3 p=0.06337, minimum q=0.61729). The minimum-q findings remained nonsignificant with heteroskedasticity-sensitive ANOVA variants. Three of 60 adjusted pairwise contrasts had uncorrected p<0.05, but none survived their separate 60-comparison BH correction (minimum q approximately 0.722).

In the 180 age-, sex-, education-, and diagnosis-adjusted association models, 18 tests had unadjusted p<0.05 (MoCA 3/20; CMMS 0/20; TASKB 3/20; Old 12/20; plasma markers 0/100), but none survived global BH-FDR correction (minimum q=0.28871). The strongest unadjusted Old association involved Pri_r→N03 positive deviation (standardized β=−0.18153, HC3 p=0.001683; global q=0.28871). Other exploratory Old associations included Pri_r→N02 positive (β=−0.15331, p=0.00642), AM_r→N05 positive (β=−0.14713, p=0.00764), HP_l→N07 negative (β=+0.12768, p=0.01123), and IN_l→N05 negative (β=+0.11928, p=0.02720). Since the selected features were chosen on Old-related predictive performance in the same cohort, these nominal results should be interpreted only as post-selection description of the model-relevant features.

Exploratory Old-by-diagnosis interaction tests were FDR-null (0/20; minimum uncorrected p=0.00812 and minimum q=0.16244). The five log-transformed plasma markers each had only 103–107 complete participants, restricting precision and power; none of their 100 tested associations had unadjusted p<0.05.

Table 4. Fourth-stage multiplicity-controlled summary. The association row pools outcomes with varying sample sizes. This table describes conditional tests after the predictor-selection process.

Integrated interpretation

The four analyses are complementary but not independent. The Stage-1 result supports a small, internally permutation-supported predictive increment for Old under a particular functional-connectivity representation and conditional residual-exchangeability assumptions; the absolute R² remained low. Stages 2 and 3 identify where the fitted Ridge predictor relies on information, rather than proving that specific connections uniquely or causally determine olfactory memory. Stage 4 documents that model-relevant predictors do not necessarily separate diagnostic-group means and that their nominal Old associations do not survive the global clinical test correction. Cross-stage recurrence of the same feature is not independent replication because all stages reuse the same cohort and Old-driven selection. Generalizability would require fixed features, network definitions, model tuning, and effect directions evaluated in a genuinely external dataset, or a nested discovery/validation design that repeats selection entirely within the training partition.

Manuscript reporting caveats / items to complete

Document source imaging acquisition, task-fMRI processing, ROI extraction, and reference-population normative modelling; the provided scripts begin with FC-Z outputs, not raw fMRI.

Archive subject-level CN normative model fit/test membership to corroborate the reported out-of-fold Z generation; currently this is investigator-confirmed but not machine-verified in the supplied results.

Specify how clinical diagnosis was established and its relationship to MoCA; diagnosis-adjusted models may partly encode outcome-linked information.

Preserve the exact inferential families: 12 global permutation comparisons, four S2 outcomes, 20 group metrics, 60 pairwise contrasts, 180 clinical regressions and 20 interaction tests.

Treat 20 repeated CV results and fixed-OOF bootstrap as dependent descriptive evaluations, not independent replications or fully refitted 95% confidence intervals.

The seed selection rule (>half positive CV repeats) and network selection rule (≥60% plus positive ΔMAE, max two per seed) are exploratory conventions established after reviewing source data; they do not carry published significance thresholds.

Provide an external validation or fully nested hierarchical selection analysis before making confirmatory claims about individual seed–network–direction combinations.

Figures and proposed captions

Figure 1. Study design and hierarchy of evidence. From the 192-dimensional pooled Ridge predictor to source-seed, network, and signed-deviation ablations, followed by clinical characterization.

Figure 2. Stage-1 incremental predictive gain. Panels show S2 outcome-specific gains and Old sensitivity across covariate specifications. Bars represent 20-repeat median ΔR²; whiskers are descriptive 10th–90th percentiles, not confidence intervals.

Figure 3. Twelve-source-seed ablation. Each model excludes 16 signed Yeo8 summary features and is re-tuned in nested CV. Green bars meet the primary S2 exploratory positive-majority criterion.

Figure 4. Source-seed-to-network ablation heatmap. Each cell indicates 20-repeat median ΔR² after removal of a two-feature source-seed→target-system block. Outlines mark the ten groups advanced to signed ablation.

Figure 5. Sign-specific contribution patterns. Positive and negative refer to clipped normative FC-Z deviation magnitudes. The two directions are tested independently from the full 192-feature Ridge model and are not additive.

Figure 6. Group-analysis sensitivity and multiplicity. Three-group unadjusted p values are shown for two ANOVAs and ANCOVA; all 20-metric BH families are nonsignificant. Full and complete-case data sets differ.

Figure 7. Clinical characterization of Old. HC3-based confidence intervals from single-metric age-, sex-, education-, and diagnosis-adjusted regressions. Global BH-FDR across 180 tests was nonsignificant; estimates are post-selection descriptive.

Source register and reproducibility

All numerical findings in this draft were regenerated or cross-checked against the following uploaded result tables, not against preliminary short smoke-test runs:

Stage 1: 02_Ridge_Yeo8_M0_M1_compact_WITH_PERM.csv; 06_PERMUTATION_1000_inference.csv; 04_diagnosis_heldout_diagnostics.csv

Stage 2: 03_seed_importance_ranked.csv; 06_fixed_OOF_bootstrap_descriptive.csv; 03_full_model_baseline_summary.csv

Stage 3: 02_level1_network_importance_ranked.csv; 03_S2_networks_selected_for_direction.csv; 04_level2_direction_importance_ranked.csv; 00_stage2_FULL_reproduction_audit.csv

Stage 4: 01_ANOVA_vs_ANCOVA_20_comparison.csv; 02_clinical_associations_S2_HC3_FDR180.csv; 03_OLD_diagnosis_interactions_HC3_FDR20.csv; 00_outcome_sample_sizes.csv

The accompanying tables/ CSV files and seven 280-dpi PNG figures provide a detailed, traceable companion to this editorial manuscript draft. The figure-reproduction script uses curated CSV data only; it does not refit statistical models or reconstruct raw normative connectivity.

Methodological references previously discussed

Kwak S, Kim H, Kim H, Youm Y, Chey J. Distributed functional connectivity predicts neuropsychological test performance among older adults. Human Brain Mapping. 2021;42:3305–3325. doi:10.1002/hbm.25436.

Kohoutová L, Heo J, Cha S, et al. Toward a unified framework for interpreting machine-learning models in neuroimaging. Nature Protocols. 2020;15:1399–1435. doi:10.1038/s41596-019-0289-5.

Miller AE, Russell E, Reisman DS, Kim HE, Dinh V. A machine learning approach to identifying important features for achieving step thresholds in individuals with chronic stroke. PLOS ONE. 2022;17:e0270105. doi:10.1371/journal.pone.0270105.

Rosenblatt M, Tejavibulya L, Jiang R, Noble S, Scheinost D. Data leakage inflates prediction performance in connectome-based machine learning models. Nature Communications. 2024;15:1829. doi:10.1038/s41467-024-46150-w.

## Extracted tables

### Table 1

| Level | Analysis | What the evidence supports | What it does not establish |
| --- | --- | --- | --- |
| A | Stage 1: Ridge + permutations | Conditional internal incremental prediction of Old in this cohort | External validity, strong person-level prediction, a causal marker |
| B | Stages 2–3: ablation | Exploratory model-reliance rankings and their repeat stability | Feature-level statistical significance or unique neural mechanisms |
| C | Stage 4: group/clinical profiling | Descriptive group effects and post-selection associations; FDR-null primary tests | Independent clinical validation or confirmed biomarker associations |

### Table 2

| Outcome | M0 R² | M1 R² | Paired ΔR² | Positive | Perm. p | BH q(12) |
| --- | --- | --- | --- | --- | --- | --- |
| MOCA | 0.3233 | 0.3223 | -0.0007 | 10/20 | 0.3107 | 0.4143 |
| CMMS | 0.0317 | 0.0317 | -0.0000 | 0/20 | 0.1019 | 0.2038 |
| TASKB | 0.0673 | 0.0614 | -0.0052 | 1/20 | 0.8332 | 0.8611 |
| Old | 0.0288 | 0.0371 | +0.0100 | 17/20 | 0.0050 | 0.0300 |

### Table 3

| Seed | Median ΔR² | Positive | Median ΔMAE | Selected |
| --- | --- | --- | --- | --- |
| Pri_r | +0.0087 | 19/20 | +0.0073 | Yes |
| IN_l | +0.0078 | 18/20 | +0.0054 | Yes |
| HP_l | +0.0063 | 20/20 | +0.0047 | Yes |
| AM_r | +0.0061 | 16/20 | +0.0099 | Yes |
| AM_l | +0.0061 | 15/20 | +0.0064 | Yes |
| Pri_l | +0.0010 | 10/20 | -0.0007 | No |
| OFC_r | -0.0004 | 10/20 | -0.0005 | No |
| IN_r | -0.0011 | 7/20 | +0.0039 | No |
| EC_r | -0.0014 | 6/20 | -0.0010 | No |
| EC_l | -0.0039 | 3/20 | -0.0006 | No |
| OFC_l | -0.0039 | 1/20 | -0.0035 | No |
| HP_r | -0.0044 | 1/20 | -0.0023 | No |

### Table 4

| Seed | Network | Target system | Median ΔR² | Positive |
| --- | --- | --- | --- | --- |
| Pri_r | N03 | Dorsal Attention | +0.0050 | 20/20 |
| Pri_r | N02 | Somatomotor | +0.0029 | 15/20 |
| IN_l | N07 | Default | +0.0024 | 17/20 |
| IN_l | N05 | Limbic | +0.0018 | 18/20 |
| HP_l | N07 | Default | +0.0028 | 19/20 |
| HP_l | N02 | Somatomotor | +0.0018 | 17/20 |
| AM_r | N08 | Subcortical | +0.0047 | 19/20 |
| AM_r | N05 | Limbic | +0.0032 | 20/20 |
| AM_l | N04 | Ventral Attention | +0.0024 | 18/20 |
| AM_l | N01 | Visual | +0.0008 | 16/20 |

### Table 5

| Stage-4 analysis | N | Test family | FDR-significant | Lowest raw p / lowest BH q |
| --- | --- | --- | --- | --- |
| One-way ANOVA (all) | 432 | 20 group tests | 0/20 | 0.0753 / 0.6892 |
| One-way ANOVA (matched) | 341 | 20 group tests | 0/20 | 0.0531 / 0.5885 |
| ANCOVA (HC3) | 341 | 20 group tests | 0/20 | 0.0634 / 0.6173 |
| Adjusted clinical regressions | 103–341 | 180 tests | 0/180 | 0.00168 / 0.2887 |
| Old × diagnosis interactions | 341 | 20 tests | 0/20 | 0.00812 / 0.1624 |
