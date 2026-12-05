Old follow-up | exploratory | historical score version
The investigator confirmed one Old=15 entry should be 5. By request, every numerical
analysis here uses 15 for this participant. Use this designation for all tables.
Archived S2 OLS and S2+Yeo192 predictions are read directly; no old model or old
permutation is rerun. The historical archive signature binds participant order,
outcomes, S2 covariates, network predictors and both archived OOF prediction matrices.

S2 = intercept, age, gender code 2, education, SCD and MCI indicators (CN reference).
Global24 = each of 12 seeds' positive and negative FC-Z deviation magnitudes averaged
over all 246 target ROIs (zeros retained). Yeo192 uses the same ROIs and clipping,
within the seven cortical networks and the fixed eighth group as labelled in the atlas. All input ROIs
are retained in both. Seed-mask overlap has to be established from the imaging records.
For each new Ridge fit only imaging is penalized. Train-only scaling, unpenalized
covariate projection, 5 outer x 5 inner diagnosis-stratified folds, same split seeds
and 25 alphas as the original; tuning minimizes pooled inner validation squared error.

route_summary.csv: first read Yeo192_vs_global24 and Yeo192_given_TASKB.
Model metrics are calculated on all held-out people in each repeat, then summarized.
delta_R2 = R2(candidate) - R2(reference); MAE_gain = MAE(reference) - MAE(candidate)
in Old score points. Positive values favor the candidate. In change_in_Yeo_gain_after_TASKB,
positive means the imaging increment increases after adjustment; negative means attenuation.
That contrast is computed only on identical participants and splits. Repeat quantiles
describe split variability. The 2,000 within-diagnosis participant resamples keep all
repeat predictions fixed and summarize the same median statistic; these ranges do
not include model-refit uncertainty. Repeats are not independent observations.

map_benchmark.csv: real and alternative 192-feature maps are evaluated against
global24 on the same first up to five repeats. Each random map is common to every
subject/seed. Shuffle homologous label pairs within anatomical macroregions; preserve
hemisphere-specific network sizes. Keep all group-8 and unpaired parcels fixed. Exact parcel geometry
and spatial autocorrelation are not matched. The empirical fraction is descriptive.

TASKB_conditional_permutation.csv: newly computed for Yeo192 vs clinical+TASKB only.
Freedman-Lane: fit the low-dimensional reduced mean model, shuffle its residuals
within diagnosis, add back fitted values, re-tune and test with the same nested splits.
One-sided plus-one p for mean paired delta_R2 across the first up to five repeats.
Approximate inference requires exchangeable residuals within diagnosis. The new
exploratory p is unadjusted; the archived 12-test family does not test this question.

subject_gains_by_group.csv: first average paired loss differences across repeats per
person, then summarize by group. Improved = positive mean absolute-error reduction.
Top 5% share refers to absolute changes in mean squared error, not net improvement.
included_excluded.csv uses available observations within each stratum; n_observed=0
means the variable cannot inform the comparison. No cause of missingness is inferred.
New is reported descriptively where available. Trial counts and the New scoring key
are unconfirmed; no d-prime or criterion is inferred from the observed maxima.
