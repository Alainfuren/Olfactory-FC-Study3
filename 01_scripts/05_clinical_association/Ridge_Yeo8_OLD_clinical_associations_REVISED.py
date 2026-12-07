#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Study 3: revised clinical association analyses for the 24 Stage-3 Yeo8 FC-Z features.

This script is an additive follow-up to the original
Ridge_Yeo8_OLD_20features_ANOVA_ANCOVA_associations.py. It does not overwrite
the original script or its output directory.

Analyses
--------
1) Disease-stage trend:
   FC-Z feature ~ ordinal stage (CN=0, SCD=1, MCI=2), unadjusted and adjusted
   for age, sex, and education. HC3 robust inference; BH-FDR across 24 features.

2) Cognitive/olfactory partial correlations:
   Partial r between each selected FC-Z feature and MOCA, CMMS, TASKB,
   controlling age, sex, and education, both in the whole sample and separately
   in CN, SCD, and MCI. The whole-sample and diagnosis-stratified analyses are
   reported separately. BH-FDR is provided.

3) Overall S2 sensitivity:
   Outcome ~ standardized FC feature + age + sex + education + diagnosis,
   HC3 robust standardized beta. This checks whether an overall association
   persists after accounting for diagnostic group.

4) Plasma biomarkers:
   For available log-transformed biomarker columns, outcome ~ standardized FC
   feature + age + sex + education + diagnosis, HC3 robust standardized beta.
   BH-FDR across all available feature-biomarker tests.

5) Group ANCOVA:
   FC-Z feature ~ diagnosis + age + sex + education, HC3 robust omnibus test,
   adjusted means, and pairwise contrasts.

6) Old target outcome:
   Old is analyzed separately and explicitly labeled POST-SELECTION because
   the 24 features were selected using Old in the same participants. These
   results are not independent clinical validation and are not included in
   the primary cognitive/olfactory family.

Interpretation
--------------
Positive/negative FC-Z features represent magnitudes of positive/negative
normative deviation, not positive/negative Pearson functional connectivity.
All analyses are observational and exploratory/post-selection. No causal
interpretation is warranted.

Expected inputs:
  Z.csv
  FC_seed12_BNA246_Z.csv
  subregion_func_network_Yeo_updated.csv
  Stage-3 output containing:
    03_S2_networks_selected_for_direction.csv
    00_run_metadata.json
    00_Yeo8_192_feature_mapping.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as ss
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


SEEDS = tuple(
    f"{region}_{side}"
    for region in ("AM", "EC", "HP", "IN", "OFC", "Pri")
    for side in ("l", "r")
)
EDGE_PATTERN = re.compile(r"^(AM|EC|HP|IN|OFC|Pir|Pri)_([lr])-(\d+)$", re.I)

PRIMARY_OUTCOMES = ("MOCA", "CMMS", "TASKB")
OLD_OUTCOME = "Old"
BIOMARKER_OUTCOMES = (
    "ln_pTau181V2",
    "ln_pTau217",
    "ln_GFAP",
    "ln_NfL",
    "ln_Abeta42_40",
)
OUTCOME_LABELS = {
    "MOCA": "global cognition",
    "CMMS": "global cognition",
    "TASKB": "olfactory identification",
    "Old": "olfactory memory (target outcome; post-selection)",
    "ln_pTau181V2": "plasma biomarker",
    "ln_pTau217": "plasma biomarker",
    "ln_GFAP": "plasma biomarker",
    "ln_NfL": "plasma biomarker",
    "ln_Abeta42_40": "plasma biomarker",
}
NETWORK_NAMES = {
    1: "Visual", 2: "Somatomotor", 3: "Dorsal Attention",
    4: "Ventral Attention", 5: "Limbic", 6: "Frontoparietal",
    7: "Default", 8: "Subcortical",
}
GROUP_LABELS = {1: "CN", 2: "SCD", 3: "MCI"}


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_with_ids(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False, dtype={"participant_id": "string"}).dropna(how="all")
    df.columns = df.columns.astype(str).str.strip()
    if "participant_id" not in df.columns:
        raise ValueError(f"{path} must contain participant_id")
    df["participant_id"] = df["participant_id"].astype("string").str.strip()
    if (
        df["participant_id"].isna().any()
        or df["participant_id"].eq("").any()
        or df["participant_id"].duplicated().any()
    ):
        raise ValueError(f"Invalid, blank, or duplicated participant_id in {path}")
    return df


def canonical_seed(region: str, side: str) -> str:
    region = region.lower().replace("pir", "pri")
    names = {"am": "AM", "ec": "EC", "hp": "HP", "in": "IN",
             "ofc": "OFC", "pri": "Pri"}
    return f"{names[region]}_{side.lower()}"


def load_inputs(args):
    z = read_with_ids(args.input66)
    required = ["group", "age", "gender", "edu"]
    missing = sorted(set(required) - set(z.columns))
    if missing:
        raise ValueError("Z.csv is missing required fields: " + ", ".join(missing))

    optional_outcomes = [
        c for c in (*PRIMARY_OUTCOMES, OLD_OUTCOME, *BIOMARKER_OUTCOMES)
        if c in z.columns
    ]
    for col in [*required, *optional_outcomes]:
        z[col] = pd.to_numeric(z[col], errors="coerce")

    if z["group"].isna().any() or not z["group"].isin([1, 2, 3]).all():
        raise ValueError("group must be complete and coded 1=CN, 2=SCD, 3=MCI")
    if not z["gender"].dropna().isin([1, 2]).all():
        raise ValueError("gender must be coded 1/2 where observed")

    fc = read_with_ids(args.input2952)
    ids = z["participant_id"].astype(str).tolist()
    if len(fc) != len(z) or set(fc["participant_id"].astype(str)) != set(ids):
        raise ValueError("Participant IDs in Z.csv and full-brain FC-Z file do not match")
    fc = fc.set_index("participant_id").loc[ids]

    if "group" in fc.columns:
        fc_group = pd.to_numeric(fc["group"], errors="coerce").to_numpy(float)
        if not np.array_equal(fc_group, z["group"].to_numpy(float)):
            raise ValueError("Group values differ between Z.csv and FC-Z input")

    edges = {}
    for col in fc.columns:
        match = EDGE_PATTERN.fullmatch(str(col))
        if match:
            key = (canonical_seed(match.group(1), match.group(2)), int(match.group(3)))
            if key in edges or not 1 <= key[1] <= 246:
                raise ValueError(f"Invalid or duplicate FC edge: {col}")
            edges[key] = col
    if len(edges) != 12 * 246:
        raise ValueError(f"Expected 2952 FC edges; found {len(edges)}")

    ordered = [edges[(seed, roi)] for seed in SEEDS for roi in range(1, 247)]
    raw = fc[ordered].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(raw).all():
        raise ValueError("Full-brain FC-Z input contains missing or non-finite values")

    atlas = pd.read_csv(args.network_map, encoding="utf-8-sig")
    atlas.columns = atlas.columns.astype(str).str.strip()
    if not {"Label", "Yeo_7network"}.issubset(atlas.columns):
        raise ValueError("Network map must contain Label and Yeo_7network")
    atlas = atlas[["Label", "Yeo_7network"]].copy()
    for col in atlas.columns:
        atlas[col] = pd.to_numeric(atlas[col], errors="raise")
        if atlas[col].isna().any() or not np.array_equal(
            atlas[col].to_numpy(), atlas[col].astype(int).to_numpy()
        ):
            raise ValueError(f"Network map contains missing/noninteger values in {col}")
        atlas[col] = atlas[col].astype(int)
    if (
        len(atlas) != 246
        or atlas["Label"].duplicated().any()
        or set(atlas["Label"]) != set(range(1, 247))
    ):
        raise ValueError("Atlas ROI labels must be unique integers 1..246")

    network = (
        atlas.set_index("Label")
        .loc[list(range(1, 247)), "Yeo_7network"]
        .to_numpy(int)
    )
    if set(network) != set(range(1, 9)):
        raise ValueError("Expected Yeo network identifiers 1..8")

    arr = raw.reshape((len(z), 12, 246))
    feature_data = {}
    feature_map = []
    for seed_index, seed in enumerate(SEEDS):
        for net_id in range(1, 9):
            values = arr[:, seed_index, network == net_id]
            for direction, vector in (
                ("positive", np.maximum(values, 0).mean(axis=1)),
                ("negative", np.maximum(-values, 0).mean(axis=1)),
            ):
                feature = f"{seed}|N{net_id:02d}|{direction}"
                feature_data[feature] = vector
                feature_map.append({
                    "feature": feature,
                    "seed": seed,
                    "network": net_id,
                    "network_name": NETWORK_NAMES[net_id],
                    "direction": direction,
                    "n_target_ROI": int(values.shape[1]),
                    "zero_fraction": float(np.mean(vector == 0)),
                })

    features = pd.DataFrame(feature_data)
    data = pd.concat(
        [
            z[["participant_id", *required, *optional_outcomes]].reset_index(drop=True),
            features.reset_index(drop=True),
        ],
        axis=1,
    )
    return data, pd.DataFrame(feature_map), optional_outcomes


def load_stage3_selection(args, feature_map):
    stage3 = args.stage3_output
    selection_path = stage3 / "03_S2_networks_selected_for_direction.csv"
    metadata_path = stage3 / "00_run_metadata.json"
    mapping_path = stage3 / "00_Yeo8_192_feature_mapping.csv"
    for path in (selection_path, metadata_path, mapping_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Stage-3 file: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    hashes = metadata.get("hashes") or metadata.get("inputs_hashes") or {}
    for input_path in (args.input66, args.input2952, args.network_map):
        prior_hash = hashes.get(input_path.name)
        if prior_hash is None:
            raise ValueError(
                f"Stage-3 metadata has no input hash for {input_path.name}; "
                "cannot verify that the selected features match the current inputs."
            )
        if sha256(input_path) != prior_hash:
            raise ValueError(
                f"SHA256 mismatch for {input_path.name}. Re-run Stage 3 using the "
                "current input CSVs before running clinical associations."
            )

    previous_map = pd.read_csv(mapping_path, encoding="utf-8-sig")
    if len(previous_map) != 192 or set(previous_map["feature"]) != set(feature_map["feature"]):
        raise ValueError("Stage-3 192-feature mapping does not match the reconstructed Yeo8 features")
    for row in previous_map.itertuples(index=False):
        current = feature_map.loc[feature_map["feature"] == row.feature].iloc[0]
        previous_network = getattr(row, "Yeo8_network", getattr(row, "network", None))
        if previous_network is not None and int(previous_network) != int(current.network):
            raise ValueError(f"Network mapping mismatch for {row.feature}")
        if str(row.direction) != str(current.direction):
            raise ValueError(f"Direction mapping mismatch for {row.feature}")

    selected = pd.read_csv(selection_path, encoding="utf-8-sig")
    required = {"setting", "seed", "network", "selected_for_direction"}
    if not required.issubset(selected.columns):
        raise ValueError(f"Stage-3 selection file is missing: {required - set(selected.columns)}")

    selected = selected.loc[selected["setting"].astype(str).eq("S2")].copy()
    selected_flag = selected["selected_for_direction"].astype(str).str.strip().str.lower()
    selected = selected.loc[selected_flag.isin(["true", "1", "yes"])].copy()
    selected["network"] = pd.to_numeric(selected["network"], errors="raise").astype(int)

    if selected.duplicated(["seed", "network"]).any():
        raise ValueError("Duplicate selected seed-network pairs in Stage-3 output")
    if len(selected) != 12:
        raise ValueError(
            f"Expected 12 selected S2 seed-network pairs (24 signed features), "
            f"but Stage 3 selected {len(selected)}. Inspect the new Stage-3 result; "
            "do not manually pad the feature list."
        )
    if selected["seed"].nunique() != 6:
        raise ValueError("Expected exactly six selected source seeds in Stage-3 output")

    records = []
    available_features = set(feature_map["feature"])
    for row in selected.itertuples(index=False):
        for direction in ("positive", "negative"):
            name = f"{row.seed}|N{int(row.network):02d}|{direction}"
            if name not in available_features:
                raise ValueError(f"Selected feature is absent from reconstructed map: {name}")
            records.append({
                "feature": name,
                "seed": row.seed,
                "network": int(row.network),
                "network_name": NETWORK_NAMES[int(row.network)],
                "direction": direction,
            })
    selected_features = pd.DataFrame(records)
    if len(selected_features) != 24 or selected_features["feature"].duplicated().any():
        raise AssertionError("Expected exactly 24 unique selected signed features")

    audit = {
        "stage3_selection_sha256": sha256(selection_path),
        "stage3_metadata_sha256": sha256(metadata_path),
        "stage3_mapping_sha256": sha256(mapping_path),
    }
    return selected_features, audit


def bh_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    q_values = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if valid.any():
        q_values[valid] = multipletests(values[valid], method="fdr_bh")[1]
    return q_values


def scalar(value):
    return float(np.asarray(value).reshape(-1)[0])


def base_covariates(df):
    age = df["age"].to_numpy(float)
    edu = df["edu"].to_numpy(float)
    gender = df["gender"].to_numpy(float)
    return pd.DataFrame({
        "const": np.ones(len(df)),
        "age_c": age - np.nanmean(age),
        "gender_2": (gender == 2).astype(float),
        "edu_c": edu - np.nanmean(edu),
    }, index=df.index)


def add_diagnosis_dummies(design, df):
    out = design.copy()
    out["G_SCD"] = (df["group"].to_numpy(int) == 2).astype(float)
    out["G_MCI"] = (df["group"].to_numpy(int) == 3).astype(float)
    return out


def extract_term(fit, term):
    test = fit.t_test(np.asarray([1.0 if c == term else 0.0 for c in fit.model.exog_names]))
    ci = np.asarray(test.conf_int()).reshape(-1, 2)[0]
    return {
        "estimate": scalar(test.effect),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "t": scalar(test.tvalue),
        "p": scalar(test.pvalue),
    }


def disease_stage_trends(data, selected_features):
    rows = []
    for feature in selected_features:
        for model_name in ("unadjusted", "adjusted_age_sex_education"):
            required = [feature, "group"]
            if model_name == "adjusted_age_sex_education":
                required += ["age", "gender", "edu"]
            sub = data.dropna(subset=required).copy()
            y = sub[feature].to_numpy(float)
            if len(sub) < 25 or np.std(y, ddof=1) == 0:
                continue
            stage = sub["group"].astype(int).to_numpy() - 1  # CN=0, SCD=1, MCI=2
            y_sd = float(np.std(y, ddof=1))
            y_z = (y - float(np.mean(y))) / y_sd

            if model_name == "unadjusted":
                design = pd.DataFrame({"const": 1.0, "stage_ordinal": stage}, index=sub.index)
            else:
                design = base_covariates(sub)
                design["stage_ordinal"] = stage
                design = design[["const", "stage_ordinal", "age_c", "gender_2", "edu_c"]]
            fit = sm.OLS(y_z, design).fit(cov_type="HC3", use_t=True)
            term = extract_term(fit, "stage_ordinal")
            rows.append({
                "feature": feature,
                "model": model_name,
                "n": int(len(sub)),
                "n_CN": int((sub.group == 1).sum()),
                "n_SCD": int((sub.group == 2).sum()),
                "n_MCI": int((sub.group == 3).sum()),
                "stage_coding": "CN=0, SCD=1, MCI=2",
                "beta_standardized_feature_per_stage": term["estimate"],
                "CI95_low_HC3": term["ci_low"],
                "CI95_high_HC3": term["ci_high"],
                "slope_raw_feature_units_per_stage": term["estimate"] * y_sd,
                "t_HC3": term["t"],
                "p_HC3": term["p"],
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["q_BH_within_model_24"] = np.nan
        for model, indices in result.groupby("model").groups.items():
            idx = list(indices)
            result.loc[idx, "q_BH_within_model_24"] = bh_adjust(result.loc[idx, "p_HC3"])
    return result


def partial_correlation(x, y, covariates):
    """Partial Pearson r from residualized x/y; Fisher-z CI is approximate."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    c = np.asarray(covariates, dtype=float)
    n = len(x)
    k = c.shape[1] - 1  # covariate count excluding intercept
    if n <= k + 3 or np.std(x, ddof=1) == 0 or np.std(y, ddof=1) == 0:
        return None

    bx = np.linalg.lstsq(c, x, rcond=None)[0]
    by = np.linalg.lstsq(c, y, rcond=None)[0]
    rx = x - c @ bx
    ry = y - c @ by
    if np.std(rx, ddof=1) == 0 or np.std(ry, ddof=1) == 0:
        return None
    r = float(np.corrcoef(rx, ry)[0, 1])
    r_clip = float(np.clip(r, -0.999999, 0.999999))
    dfree = n - k - 2
    t_value = r_clip * np.sqrt(dfree / max(1e-15, 1.0 - r_clip * r_clip))
    p_value = float(2 * ss.t.sf(abs(t_value), df=dfree))

    # Approximate Fisher-z interval for a partial correlation.
    fisher_df = n - k - 3
    if fisher_df > 0:
        z = np.arctanh(r_clip)
        se = 1.0 / np.sqrt(fisher_df)
        zcrit = float(ss.norm.ppf(0.975))
        ci_low, ci_high = np.tanh([z - zcrit * se, z + zcrit * se])
    else:
        ci_low, ci_high = np.nan, np.nan
    return {
        "partial_r": r,
        "CI95_low_Fisher_approx": float(ci_low),
        "CI95_high_Fisher_approx": float(ci_high),
        "t": float(t_value),
        "df": int(dfree),
        "p": p_value,
    }


def run_partial_correlations(data, selected_features, outcomes, strata):
    rows = []
    for stratum_name, stratum_value in strata:
        if stratum_name == "Overall":
            subset0 = data
        else:
            subset0 = data.loc[data["group"] == stratum_value]
        for outcome in outcomes:
            if outcome not in subset0.columns:
                continue
            for feature in selected_features:
                sub = subset0.dropna(
                    subset=["age", "gender", "edu", outcome, feature]
                ).copy()
                if len(sub) < 20:
                    continue
                cov = base_covariates(sub).to_numpy(float)
                result = partial_correlation(
                    sub[feature].to_numpy(float),
                    sub[outcome].to_numpy(float),
                    cov,
                )
                if result is None:
                    continue
                rows.append({
                    "stratum": stratum_name,
                    "group_code": stratum_value if stratum_name != "Overall" else "all",
                    "feature": feature,
                    "outcome": outcome,
                    "outcome_domain": OUTCOME_LABELS.get(outcome, "clinical"),
                    "n": int(len(sub)),
                    "n_CN": int((sub.group == 1).sum()),
                    "n_SCD": int((sub.group == 2).sum()),
                    "n_MCI": int((sub.group == 3).sum()),
                    "covariates": "age + sex + education",
                    **result,
                })
    return pd.DataFrame(rows)


def standardized_hc3_regression(sub, feature, outcome, include_group=True):
    x = sub[feature].to_numpy(float)
    y = sub[outcome].to_numpy(float)
    sx = float(np.std(x, ddof=1))
    sy = float(np.std(y, ddof=1))
    if len(sub) < 25 or sx == 0 or sy == 0:
        return None

    design = base_covariates(sub)
    if include_group:
        observed_groups = sorted(pd.Series(sub["group"].astype(int).unique()).tolist())
        for group_code in observed_groups[1:]:
            design[f"group_{group_code}"] = (sub["group"].to_numpy(int) == group_code).astype(float)
    design["X_standardized"] = (x - float(np.mean(x))) / sx
    y_z = (y - float(np.mean(y))) / sy
    fit = sm.OLS(y_z, design).fit(cov_type="HC3", use_t=True)
    term = extract_term(fit, "X_standardized")
    return {
        "beta_standardized": term["estimate"],
        "CI95_low_HC3": term["ci_low"],
        "CI95_high_HC3": term["ci_high"],
        "t_HC3": term["t"],
        "p_HC3": term["p"],
        "partial_R2_descriptive": float(
            max(0.0, fit.rsquared - sm.OLS(y_z, design.drop(columns=["X_standardized"])).fit().rsquared)
        ),
    }


def run_s2_sensitivity(data, selected_features, outcomes):
    rows = []
    for outcome in outcomes:
        for feature in selected_features:
            sub = data.dropna(
                subset=[feature, outcome, "age", "gender", "edu", "group"]
            ).copy()
            result = standardized_hc3_regression(sub, feature, outcome, include_group=True)
            if result is None:
                continue
            rows.append({
                "feature": feature,
                "outcome": outcome,
                "outcome_domain": OUTCOME_LABELS.get(outcome, "clinical"),
                "n": int(len(sub)),
                "n_CN": int((sub.group == 1).sum()),
                "n_SCD": int((sub.group == 2).sum()),
                "n_MCI": int((sub.group == 3).sum()),
                "covariates": "age + sex + education + diagnosis",
                **result,
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["q_BH_global"] = bh_adjust(result["p_HC3"])
        result["q_BH_within_outcome_24"] = np.nan
        for _, indices in result.groupby("outcome").groups.items():
            idx = list(indices)
            result.loc[idx, "q_BH_within_outcome_24"] = bh_adjust(result.loc[idx, "p_HC3"])
    return result


def run_biomarker_models(data, selected_features, biomarkers):
    rows = []
    for outcome in biomarkers:
        for feature in selected_features:
            sub = data.dropna(
                subset=[feature, outcome, "age", "gender", "edu", "group"]
            ).copy()
            result = standardized_hc3_regression(sub, feature, outcome, include_group=True)
            if result is None:
                continue
            rows.append({
                "feature": feature,
                "biomarker": outcome,
                "n": int(len(sub)),
                "n_CN": int((sub.group == 1).sum()),
                "n_SCD": int((sub.group == 2).sum()),
                "n_MCI": int((sub.group == 3).sum()),
                "covariates": "age + sex + education + diagnosis",
                "biomarker_scale": "input ln_ variable used as supplied; no additional log transform",
                **result,
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["q_BH_global_available_biomarkers"] = bh_adjust(result["p_HC3"])
        result["q_BH_within_biomarker_24"] = np.nan
        for _, indices in result.groupby("biomarker").groups.items():
            idx = list(indices)
            result.loc[idx, "q_BH_within_biomarker_24"] = bh_adjust(result.loc[idx, "p_HC3"])
    return result


def group_ancova(data, selected_features):
    omnibus = []
    adjusted_means = []
    pairwise = []
    for feature in selected_features:
        sub = data.dropna(subset=[feature, "group", "age", "gender", "edu"]).copy()
        if len(sub) < 35 or any((sub.group == g).sum() < 5 for g in (1, 2, 3)):
            continue
        y = sub[feature].to_numpy(float)
        design = add_diagnosis_dummies(base_covariates(sub), sub)
        fit = sm.OLS(y, design).fit(cov_type="HC3", use_t=True)
        joint = fit.f_test("G_SCD=0, G_MCI=0")
        reduced = sm.OLS(y, design.drop(columns=["G_SCD", "G_MCI"])).fit()
        ss_effect = max(0.0, float(np.sum(reduced.resid ** 2) - np.sum(fit.resid ** 2)))
        ss_error = float(np.sum(fit.resid ** 2))
        omnibus.append({
            "feature": feature,
            "n": int(len(sub)),
            "n_CN": int((sub.group == 1).sum()),
            "n_SCD": int((sub.group == 2).sum()),
            "n_MCI": int((sub.group == 3).sum()),
            "F_HC3": scalar(joint.fvalue),
            "df_num": 2,
            "df_denom": float(joint.df_denom),
            "p_HC3": scalar(joint.pvalue),
            "partial_eta2_classical_descriptive": (
                ss_effect / (ss_effect + ss_error) if ss_effect + ss_error > 0 else np.nan
            ),
        })

        sex2 = float((sub.gender == 2).mean())
        for group, label in GROUP_LABELS.items():
            contrast = np.array([
                1.0, 0.0, sex2, 0.0, float(group == 2), float(group == 3)
            ])
            # Design column order: const, age_c, gender_2, edu_c, G_SCD, G_MCI.
            test = fit.t_test(contrast)
            ci = np.asarray(test.conf_int()).reshape(-1, 2)[0]
            adjusted_means.append({
                "feature": feature,
                "group": label,
                "adjusted_mean": scalar(test.effect),
                "CI95_low_HC3": float(ci[0]),
                "CI95_high_HC3": float(ci[1]),
                "n": int((sub.group == group).sum()),
            })

        for label, contrast in (
            ("SCD-CN", np.array([0., 0., 0., 0., 1., 0.])),
            ("MCI-CN", np.array([0., 0., 0., 0., 0., 1.])),
            ("MCI-SCD", np.array([0., 0., 0., 0., -1., 1.])),
        ):
            test = fit.t_test(contrast)
            ci = np.asarray(test.conf_int()).reshape(-1, 2)[0]
            pairwise.append({
                "feature": feature,
                "pair": label,
                "n": int(len(sub)),
                "adjusted_mean_difference": scalar(test.effect),
                "CI95_low_HC3": float(ci[0]),
                "CI95_high_HC3": float(ci[1]),
                "t_HC3": scalar(test.tvalue),
                "p_HC3": scalar(test.pvalue),
            })

    omni = pd.DataFrame(omnibus)
    means = pd.DataFrame(adjusted_means)
    pairs = pd.DataFrame(pairwise)
    if not omni.empty:
        omni["q_BH_24"] = bh_adjust(omni["p_HC3"])
    if not pairs.empty:
        pairs["q_BH_all_72"] = bh_adjust(pairs["p_HC3"])
        pairs["q_Holm_within_feature_3"] = np.nan
        for _, indices in pairs.groupby("feature").groups.items():
            idx = list(indices)
            pairs.loc[idx, "q_Holm_within_feature_3"] = multipletests(
                pairs.loc[idx, "p_HC3"], method="holm"
            )[1]
    return omni, means, pairs


def add_status(df, p_col, q_col):
    if df.empty:
        return df
    out = df.copy()
    out["result_status"] = np.where(
        out[q_col] < 0.05, "FDR_significant",
        np.where(out[p_col] < 0.05, "nominal_p_lt_0.05", "not_significant")
    )
    return out


def execute(args):
    for path in (args.input66, args.input2952, args.network_map):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {args.output}. Choose a new output path "
            "or use --overwrite intentionally."
        )

    data, feature_map, available_columns = load_inputs(args)
    selected, selection_audit = load_stage3_selection(args, feature_map)
    selected_features = selected["feature"].tolist()
    available_primary = [x for x in PRIMARY_OUTCOMES if x in data.columns]
    available_biomarkers = [x for x in BIOMARKER_OUTCOMES if x in data.columns]
    has_old = OLD_OUTCOME in data.columns

    if not available_primary:
        raise ValueError(
            "None of MOCA, CMMS, TASKB is present in Z.csv. "
            "At least one independent clinical outcome is required."
        )

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    input_hashes = {
        p.name: sha256(p)
        for p in (args.input66, args.input2952, args.network_map)
    }
    metadata = {
        "analysis": "Study 3 revised clinical associations",
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "input_sha256": input_hashes,
        "stage3_audit": selection_audit,
        "selected_feature_count": len(selected_features),
        "selected_features": selected_features,
        "available_primary_outcomes": available_primary,
        "available_biomarker_outcomes": available_biomarkers,
        "old_available": has_old,
        "primary_partial_correlation_covariates": ["age", "gender", "edu"],
        "disease_stage_coding": {"CN": 0, "SCD": 1, "MCI": 2},
        "biomarker_model_covariates": ["age", "gender", "edu", "group"],
        "important_interpretation": [
            "The 24 features were selected in the same cohort using Old; all downstream associations remain exploratory/post-selection.",
            "MOCA, CMMS and TASKB are treated as non-target clinical outcomes, but the feature-selection process still used Old in these same participants.",
            "Old associations are saved separately and must not be described as independent validation.",
            "Positive/negative features are magnitudes of positive/negative normative Z deviation, not signs of Pearson FC.",
            "Partial-correlation confidence intervals use an approximate Fisher-z transformation.",
            "Biomarker columns with ln_ prefixes are used as supplied; the script does not log-transform them again.",
        ],
    }
    (output / "00_run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_csv(selected, output / "00_selected_24_direction_features.csv")
    save_csv(feature_map, output / "00_all_192_feature_definitions.csv")

    sample_rows = []
    for label, subset in (
        ("all_imaging_group_data", data.dropna(subset=["group"])),
        ("stage_trend_complete_case", data.dropna(subset=["age", "gender", "edu", "group"])),
    ):
        sample_rows.append({
            "analysis": label,
            "n": int(len(subset)),
            "n_CN": int((subset.group == 1).sum()),
            "n_SCD": int((subset.group == 2).sum()),
            "n_MCI": int((subset.group == 3).sum()),
        })
    for outcome in available_primary + ([OLD_OUTCOME] if has_old else []) + available_biomarkers:
        subset = data.dropna(subset=[outcome])
        sample_rows.append({
            "analysis": outcome,
            "n": int(len(subset)),
            "n_CN": int((subset.group == 1).sum()),
            "n_SCD": int((subset.group == 2).sum()),
            "n_MCI": int((subset.group == 3).sum()),
        })
    save_csv(pd.DataFrame(sample_rows), output / "00_sample_sizes.csv")

    # 1) Disease-stage trend and group ANCOVA.
    trend = disease_stage_trends(data, selected_features)
    save_csv(trend, output / "01_disease_stage_trends_HC3_FDR24.csv")

    ancova, adjusted_means, pairwise = group_ancova(data, selected_features)
    save_csv(ancova, output / "02_group_ANCOVA_HC3_FDR24.csv")
    save_csv(adjusted_means, output / "02_group_ANCOVA_adjusted_means.csv")
    save_csv(pairwise, output / "02_group_ANCOVA_pairwise_HC3_FDR72.csv")

    # 2) Partial correlations, matching the same-study manuscript approach.
    strata = [("Overall", None), ("CN", 1), ("SCD", 2), ("MCI", 3)]
    partial = run_partial_correlations(
        data, selected_features, available_primary, strata
    )
    overall = partial.loc[partial.stratum == "Overall"].copy() if not partial.empty else pd.DataFrame()
    by_group = partial.loc[partial.stratum != "Overall"].copy() if not partial.empty else pd.DataFrame()
    if not overall.empty:
        overall["q_BH_overall_feature_outcome_family"] = bh_adjust(overall["p"])
    if not by_group.empty:
        by_group["q_BH_all_diagnosis_stratified_tests"] = bh_adjust(by_group["p"])
        by_group["q_BH_within_group_outcome_24"] = np.nan
        for _, indices in by_group.groupby(["stratum", "outcome"]).groups.items():
            idx = list(indices)
            by_group.loc[idx, "q_BH_within_group_outcome_24"] = bh_adjust(by_group.loc[idx, "p"])
    save_csv(overall, output / "03_partial_correlations_overall_FDR.csv")
    save_csv(by_group, output / "04_partial_correlations_by_diagnosis_FDR.csv")

    # 3) S2 sensitivity: add diagnosis to the whole-sample model.
    s2 = run_s2_sensitivity(data, selected_features, available_primary)
    save_csv(s2, output / "05_overall_clinical_associations_S2_HC3_FDR.csv")

    # 4) Old target associations are separate because Old informed feature selection.
    old_partial = pd.DataFrame()
    if has_old:
        old_partial = run_partial_correlations(
            data, selected_features, [OLD_OUTCOME], strata
        )
        if not old_partial.empty:
            old_partial["q_BH_global"] = bh_adjust(old_partial["p"])
            old_partial["selection_warning"] = (
                "POST-SELECTION: features were selected using Old in this same cohort; "
                "not independent validation"
            )
        save_csv(
            old_partial,
            output / "06_OLD_target_associations_POSTSELECTION.csv"
        )

    # 5) Exploratory plasma biomarker associations.
    biomarkers = run_biomarker_models(data, selected_features, available_biomarkers)
    save_csv(biomarkers, output / "07_plasma_biomarker_associations_HC3_FDR.csv")

    # Consolidated nominal/FDR findings for rapid review. Keep each analysis family distinct.
    summary_frames = []
    for frame, family, pcol, qcol in (
        (trend, "disease_stage_trend", "p_HC3", "q_BH_within_model_24"),
        (ancova, "group_ANCOVA", "p_HC3", "q_BH_24"),
        (overall, "partial_correlation_overall", "p", "q_BH_overall_feature_outcome_family"),
        (by_group, "partial_correlation_by_diagnosis", "p", "q_BH_all_diagnosis_stratified_tests"),
        (s2, "overall_S2_association", "p_HC3", "q_BH_global"),
        (old_partial, "Old_POSTSELECTION", "p", "q_BH_global"),
        (biomarkers, "plasma_biomarker", "p_HC3", "q_BH_global_available_biomarkers"),
    ):
        if frame is None or frame.empty or pcol not in frame.columns or qcol not in frame.columns:
            continue
        tmp = frame.copy()
        tmp["analysis_family"] = family
        tmp["result_status"] = np.where(
            tmp[qcol] < 0.05, "FDR_significant",
            np.where(tmp[pcol] < 0.05, "nominal_p_lt_0.05", "not_significant")
        )
        summary_frames.append(tmp.loc[tmp["result_status"] != "not_significant"])
    consolidated = pd.concat(summary_frames, ignore_index=True, sort=False) if summary_frames else pd.DataFrame()
    save_csv(consolidated, output / "08_nominal_or_FDR_significant_results.csv")

    summary = {
        "n_participants_in_Z": int(len(data)),
        "n_selected_features": int(len(selected_features)),
        "n_primary_outcomes_available": int(len(available_primary)),
        "primary_outcomes_available": available_primary,
        "n_biomarkers_available": int(len(available_biomarkers)),
        "biomarkers_available": available_biomarkers,
        "old_outcome_available": bool(has_old),
        "n_stage_trend_models": int(len(trend)),
        "n_group_ANCOVA_models": int(len(ancova)),
        "n_overall_partial_correlations": int(len(overall)),
        "n_diagnosis_stratified_partial_correlations": int(len(by_group)),
        "n_S2_models": int(len(s2)),
        "n_Old_postselection_correlations": int(len(old_partial)),
        "n_biomarker_models": int(len(biomarkers)),
        "n_FDR_significant_in_consolidated_table": int(
            (consolidated.get("result_status", pd.Series(dtype=str)) == "FDR_significant").sum()
        ),
        "n_nominal_only_in_consolidated_table": int(
            (consolidated.get("result_status", pd.Series(dtype=str)) == "nominal_p_lt_0.05").sum()
        ),
        "note": (
            "All associations are exploratory/post-selection because the selected FC features "
            "were identified using Old in the same cohort. Do not interpret Old associations "
            "as independent validation."
        ),
    }
    (output / "09_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("[COMPLETE]", output, flush=True)
    print("[SUMMARY]", json.dumps(summary, ensure_ascii=False), flush=True)
    print("Primary review files:")
    print("  01_disease_stage_trends_HC3_FDR24.csv")
    print("  03_partial_correlations_overall_FDR.csv")
    print("  04_partial_correlations_by_diagnosis_FDR.csv")
    print("  05_overall_clinical_associations_S2_HC3_FDR.csv")
    print("  08_nominal_or_FDR_significant_results.csv")


def self_test():
    rng = np.random.default_rng(20261207)
    n = 120
    age = rng.normal(67, 7, n)
    edu = rng.normal(12, 3, n)
    gender = rng.choice([1, 2], n)
    group = np.repeat([1, 2, 3], 40)
    stage = group - 1
    x = rng.normal(size=n)
    y = -0.35 * x - 0.15 * stage + 0.01 * age + rng.normal(size=n)
    cov = np.column_stack([
        np.ones(n),
        age - age.mean(),
        (gender == 2).astype(float),
        edu - edu.mean(),
    ])
    pc = partial_correlation(x, y, cov)
    assert pc is not None and np.isfinite(pc["partial_r"]) and np.isfinite(pc["p"])

    df = pd.DataFrame({
        "group": group, "age": age, "edu": edu, "gender": gender,
        "X": x, "Y": y,
    })
    trend = disease_stage_trends(df, ["X"])
    assert len(trend) == 2
    anc, means, pairs = group_ancova(df, ["X"])
    assert len(anc) == 1 and len(means) == 3 and len(pairs) == 3
    reg = standardized_hc3_regression(df, "X", "Y", include_group=True)
    assert reg is not None and np.isfinite(reg["beta_standardized"])
    assert np.allclose(bh_adjust([0.01, 0.05, 0.20]), [0.03, 0.075, 0.20])
    print("PASS: partial correlation, stage trend, HC3 ANCOVA, HC3 regression, BH-FDR")


def parse_args():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input66", type=Path, default=root / "Z.csv")
    parser.add_argument("--input2952", type=Path, default=root / "FC_seed12_BNA246_Z.csv")
    parser.add_argument("--network-map", type=Path, default=root / "subregion_func_network_Yeo_updated.csv")
    parser.add_argument(
        "--stage3-output", type=Path,
        default=root / "Ridge_Yeo8_OLD_majority_seed_network_ablation_outputs",
    )
    parser.add_argument(
        "--output", type=Path,
        default=root / "Ridge_Yeo8_OLD_clinical_associations_REVISED_outputs",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.self_test:
        self_test()
    else:
        execute(arguments)