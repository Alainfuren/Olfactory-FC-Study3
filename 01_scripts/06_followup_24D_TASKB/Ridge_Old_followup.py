#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired exploratory follow-up to the archived Old/S2 Ridge analysis.

Run in the study data directory: python3 -u Ridge_Old_followup.py
Inputs: Z.csv, FC_seed12_BNA246_Z.csv, subregion_func_network_Yeo_updated.csv
and the archived Old__S2__OOF_all_repeats.csv (see --help).
Python 3.9+; numpy, pandas, scikit-learn. All computation is local.

This requested continuity analysis uses the archival outcome (15 for the one
known error, investigator-confirmed value 5). Never writes to the source files.
The two original models are read from their held-out predictions, never refit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Small dense matrices: avoid oversubscription, including on shared servers.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


SEEDS = [f"{area}_{side}" for area in ("AM", "EC", "HP", "IN", "OFC", "Pri")
         for side in ("l", "r")]
EDGE = re.compile(r"^(AM|EC|HP|IN|OFC|Pri|Pir)_([lr])-(\d+)$", re.I)
GROUPS = {1: "CN", 2: "SCD", 3: "MCI"}
ALPHAS = np.logspace(-2, 10, 25)
SPLIT_SEED = 20261121   # From the archived run metadata.
OOF_NAME = "Old__S2__OOF_all_repeats.csv"
OLD_RUN = "Ridge_Yeo8_ALL3_M0M1_PERM1000_outputs"
SPECIAL_ID_HASH = os.environ["STUDY3_HISTORICAL_SCORE_ID_HASH"]  # Supply only in the controlled local environment.
SCORE_NOTE = ("Historical-score sensitivity analysis: the investigator confirmed one "
              "archived Old=15 should be 5 and requested retention of 15 for this run.")
ARCHIVED_CSV_HASHES = {
    OOF_NAME: "cbc5e360daa3eca1d29c8f0bfcf4837b8d8522a56f697ac9b8de70509dcc92e8",
    "FC_seed12_BNA246_Z.csv": "8303f4c62f65ab91483536cdd0bb64297c5d85e428a16d8d949f7da919e4e3bf",
    "subregion_func_network_Yeo_updated.csv": "a6d8fb0b7b9ccbfe6ed76ea86da2d70ecd8238ecbe24211f0d269442fcb7032d",
}
CLINICAL_SIGNATURE = "5f5639a51446a88d804e2508fa289bc133d7015c11346f133c0d29460a262d72"


def write_csv(table, path):
    pd.DataFrame(table).to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")


def write_json(data, path):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def participants(path):
    table = pd.read_csv(path, encoding="utf-8-sig", dtype={"participant_id": "string"},
                        low_memory=False).dropna(how="all")
    table.columns = table.columns.str.strip()
    ids = table["participant_id"].str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"Missing or repeated participant_id in {path.name}")
    return table.assign(participant_id=ids).set_index("participant_id")


def read_data(root):
    z = participants(root / "Z.csv")
    for col in ("group", "age", "gender", "edu", "Old", "TASKB", "New"):
        if col == "New" and col not in z:
            continue
        z[col] = pd.to_numeric(z[col], errors="raise")
        if np.isinf(z[col].to_numpy(float)).any():
            raise ValueError(f"Infinite value in {col}")
    if not z.group.isin(GROUPS).all() or not z.gender.dropna().isin([1, 2]).all():
        raise ValueError("Expected group 1/2/3 and gender 1/2 (or missing gender).")
    special = [s for s in z.index if hashlib.sha256(s.encode()).hexdigest() == SPECIAL_ID_HASH]
    if len(special) != 1 or z.at[special[0], "Old"] not in (5, 15):
        raise ValueError("Cannot reconcile the investigator-identified Old record with this dataset.")
    score_on_disk = int(z.at[special[0], "Old"])
    # Keep the analysis outcome distinct from the input column for auditability.
    z["Old_analysis"] = z.Old.copy()
    z.loc[special, "Old_analysis"] = 15

    brain = participants(root / "FC_seed12_BNA246_Z.csv")
    if set(brain.index) != set(z.index):
        raise ValueError("Clinical and FC files contain different participant IDs.")
    brain = brain.loc[z.index]
    if "group" in brain and not np.array_equal(pd.to_numeric(brain.group), z.group):
        raise ValueError("Clinical and FC diagnosis labels disagree.")
    edges = {}
    for col in brain:
        match = EDGE.fullmatch(col)
        if match:
            region, side, label = match.groups()
            seed = region.lower().replace("pir", "pri") + "_" + side.lower()
            key = (seed, int(label))
            if key in edges:
                raise ValueError(f"Duplicate FC edge {col}")
            edges[key] = col
    expected = [(s.lower(), i) for s in SEEDS for i in range(1, 247)]
    if set(edges) != set(expected):
        raise ValueError("Expected all 12 x 246 seed-to-ROI FC-Z columns exactly once.")
    raw = brain[[edges[key] for key in expected]].to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("Missing/nonfinite FC-Z; the archived analysis used complete imaging.")
    raw = raw.reshape(len(z), len(SEEDS), 246)

    atlas = pd.read_csv(root / "subregion_func_network_Yeo_updated.csv", encoding="utf-8-sig")
    atlas.columns = atlas.columns.str.strip()
    atlas = atlas.sort_values("Label").reset_index(drop=True)
    if not np.array_equal(atlas.Label, np.arange(1, 247)):
        raise ValueError("Expected each atlas Label from 1 to 246 exactly once.")
    if not atlas.Yeo_7network.isin(range(1, 9)).all() or atlas.Yeo_7network.nunique() != 8:
        raise ValueError("Expected seven cortical networks and one subcortical group.")
    return z, np.maximum(raw, 0), np.maximum(-raw, 0), atlas, score_on_disk


def network_features(positive, negative, labels):
    """Order matches the archival code: seed, network, positive/negative magnitude."""
    blocks = []
    for network in range(1, 9):
        mask = labels == network
        blocks.append(np.stack((positive[:, :, mask].mean(axis=2),
                                negative[:, :, mask].mean(axis=2)), axis=-1))
    return np.stack(blocks, axis=2).reshape(len(positive), 192)


def archive_path(root, explicit):
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(explicit)
        return explicit
    for path in (root / "01Ridge" / OLD_RUN / "tasks" / OOF_NAME,
                 root / OLD_RUN / "tasks" / OOF_NAME, root / "tasks" / OOF_NAME,
                 root / OOF_NAME):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Copy {OOF_NAME} from 01Ridge/{OLD_RUN}/tasks/ "
                            "next to Z.csv, or pass --old-oof /path/to/the/file.")


def check_archive_inputs(root, archive):
    # The old OOF file contains no fold column. Identify the actual run before
    # reconstructing fold membership from the exporter order and archived seeds.
    for name, expected in ARCHIVED_CSV_HASHES.items():
        path = archive if name == OOF_NAME else root / name
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if data.startswith(b"\xef\xbb\xbf"):
            data = data[3:]
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{path.name} differs from the supplied historical archive. "
                             "Use its original CSV so the paired comparison uses the same run.")


def clinical_signature(work):
    h = hashlib.sha256()
    data = work[["group", "age", "gender", "edu", "Old_analysis"]]
    for subject, *values in data.itertuples(index=True, name=None):
        row = "\t".join([subject] + [format(float(x), ".12g") for x in values])
        h.update((row + "\n").encode("utf-8"))
    return h.hexdigest()


def historical_predictions(path, z):
    table = pd.read_csv(path, encoding="utf-8-sig", dtype={"participant_id": "string"})
    table["participant_id"] = table.participant_id.str.strip()
    if not (table.target.eq("Old") & table.setting.eq("S2")).all():
        raise ValueError("Archive must contain only Old/S2 out-of-fold predictions.")
    if table.duplicated(["repeat", "participant_id"]).any() or set(table.repeat) != set(range(1, 21)):
        raise ValueError("Archived file must contain unique participant x repeat rows for 20 repeats.")
    eligible = z[["Old_analysis", "group", "age", "gender", "edu"]].notna().all(axis=1)
    # The original exporter wrote rows in CV input order within each repeat.
    ids = table.loc[table.repeat.eq(1), "participant_id"].tolist()
    if set(ids) != set(z.index[eligible]):
        raise ValueError("Historical participants differ from the Old/S2 complete cases.")
    work = z.loc[ids].copy()
    positions = z.index.get_indexer(ids)
    p0, p1 = [], []
    for repeat, rows in table.groupby("repeat", sort=True):
        if set(rows.participant_id) != set(ids):
            raise ValueError(f"Different participants in archived repeat {repeat}.")
        rows = rows.set_index("participant_id").loc[ids]
        if not (np.array_equal(rows.y_true, work.Old_analysis) and
                np.array_equal(rows.group, work.group)):
            raise ValueError(f"Archived outcomes or diagnosis disagree in repeat {repeat}.")
        p0.append(rows.pred_M0.to_numpy(float))
        p1.append(rows.pred_M1.to_numpy(float))
    p0, p1 = np.array(p0), np.array(p1)
    if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
        raise ValueError("Nonfinite predictions in archive.")
    if clinical_signature(work) != CLINICAL_SIGNATURE:
        raise ValueError("The S2 covariates, outcome or participant order differ from "
                         "the supplied Old/S2 study. Check the clinical data version.")
    return work, positions, p0, p1


def covariates(table, taskb=False):
    cols = [table.age, table.gender.eq(2), table.edu, table.group.eq(2), table.group.eq(3)]
    if taskb:
        cols.append(table.TASKB)
    return np.column_stack(cols).astype(float)


@dataclass
class Fold:
    train: np.ndarray
    test: np.ndarray
    inner: list


def splits(groups, repeats):
    counts = pd.Series(groups).value_counts()
    if set(counts.index) != set(GROUPS) or min(counts - np.ceil(counts / 5)) < 5:
        raise ValueError("Too few cases in a diagnostic group for nested stratified 5-fold CV.")
    plan = []
    for repeat in range(1, repeats + 1):
        outer = StratifiedKFold(5, shuffle=True, random_state=SPLIT_SEED + repeat - 1)
        folds = []
        for fold, (tr, te) in enumerate(outer.split(groups, groups), start=1):
            inner = StratifiedKFold(5, shuffle=True, random_state=SPLIT_SEED + 100 * repeat + fold)
            inner_pairs = [(tr[a], tr[b]) for a, b in inner.split(groups[tr], groups[tr])]
            folds.append(Fold(tr, te, inner_pairs))
        plan.append(folds)
    return plan


def nuisance_design(cov, train, test):
    scaler = StandardScaler().fit(cov[train])
    c = np.column_stack((np.ones(len(train)), scaler.transform(cov[train])))
    v = np.column_stack((np.ones(len(test)), scaler.transform(cov[test])))
    return c, v


def ridge_factors(x, cov, train, test):
    """Fold-local FWL decomposition from the original Ridge model.

    For any training responses Y, prediction = H @ Y + Q @ diag(1/(d+a)) @ T @ Y.
    The intercept and nuisance covariates have zero penalty.
    """
    c, v = nuisance_design(cov, train, test)
    inverse = np.linalg.pinv(c)
    scaler = StandardScaler().fit(x[train])
    a, b = scaler.transform(x[train]), scaler.transform(x[test])
    nuisance = inverse @ a
    r, rv = a - c @ nuisance, b - v @ nuisance
    eigenvalues, vectors = np.linalg.eigh(r.T @ r)
    t = vectors.T @ r.T
    return v @ inverse, rv @ vectors, np.maximum(eigenvalues, 0), t - (t @ c) @ inverse


def predict_ridge(x, cov, y, train, test, alphas):
    h, q, d, t = ridge_factors(x, cov, train, test)
    weights = t @ y[train]
    return (h @ y[train])[:, None] + q @ (weights[:, None] / (d[:, None] + alphas))


def new_model(name, x, cov, y, plan, tuning=None):
    preds = np.full((len(plan), len(y)), np.nan)
    for rep, folds in enumerate(plan):
        for k, fold in enumerate(folds, start=1):
            if x is None:
                c, v = nuisance_design(cov, fold.train, fold.test)
                preds[rep, fold.test] = v @ np.linalg.lstsq(c, y[fold.train], rcond=None)[0]
                continue
            sse = np.zeros(len(ALPHAS))
            for tr, va in fold.inner:
                path = predict_ridge(x, cov, y, tr, va, ALPHAS)
                sse += np.square(y[va, None] - path).sum(axis=0)
            best = int(np.argmin(sse))
            pred = predict_ridge(x, cov, y, fold.train, fold.test, ALPHAS[best:best + 1])
            preds[rep, fold.test] = pred[:, 0]
            if tuning is not None:
                tuning.append(dict(model=name, repeat=rep + 1, fold=k, alpha=ALPHAS[best],
                                   at_grid_boundary=best in (0, len(ALPHAS) - 1)))
    if not np.isfinite(preds).all():
        raise ArithmeticError(f"Incomplete predictions in {name}.")
    return preds


def bootstrap_weights(groups, draws=2000):
    """Resample participants within diagnosis, keeping all repeats for each participant."""
    rng = np.random.default_rng(751306)
    weights = np.zeros((len(groups), draws))
    for group in GROUPS:
        idx = np.flatnonzero(groups == group)
        weights[idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws).T
    return weights


def error_gains(y, reference, candidate):
    base, new = y - reference, y - candidate
    return base**2 - new**2, np.abs(base) - np.abs(new)


def summarize_contrast(name, y, reference, candidate, weights, summary, repeats, before=None):
    sq, absolute = error_gains(y, reference, candidate)
    if before is not None:
        # Paired change in the imaging increment after TASKB adjustment.
        sq0, absolute0 = error_gains(y, *before)
        sq, absolute = sq - sq0, absolute - absolute0
    total_ss = np.square(y - y.mean()).sum()
    if total_ss <= 0:
        raise ValueError("Old has zero variance in the analysis sample.")
    dr2, dmae = sq.sum(axis=1) / total_ss, absolute.mean(axis=1)
    boot_ss = (y**2 @ weights) - (y @ weights)**2 / len(y)
    valid = boot_ss > 1e-12
    if not valid.any():
        raise ValueError("No bootstrap samples with nonzero outcome variance.")
    boot_r2 = np.median((sq @ weights[:, valid]) / boot_ss[valid], axis=0)
    boot_mae = np.median(absolute @ weights / len(y), axis=0)
    row = dict(contrast=name, n=len(y), n_repeats=len(dr2))
    for label, values, boot in (("delta_R2", dr2, boot_r2), ("MAE_gain", dmae, boot_mae)):
        row.update({label + "_median": np.median(values), label + "_q10_split": np.quantile(values, .1),
                    label + "_q90_split": np.quantile(values, .9), label + "_positive_repeats": int((values > 0).sum()),
                    label + "_fixed_OOF_boot_p025": np.quantile(boot, .025),
                    label + "_fixed_OOF_boot_p975": np.quantile(boot, .975)})
    summary.append(row)
    for r, (a, b) in enumerate(zip(dr2, dmae), start=1):
        repeats.append(dict(contrast=name, repeat=r, delta_R2=a, MAE_gain=b))


def subject_diagnostics(name, work, reference, candidate, out, summaries):
    sq, absolute = error_gains(work.Old_analysis.to_numpy(float), reference, candidate)
    gains = pd.DataFrame({"participant_id": work.index, "group": work.group.to_numpy(),
                          "mean_MAE_gain": absolute.mean(axis=0), "mean_MSE_gain": sq.mean(axis=0)})
    write_csv(gains, out / (name + "_subject_gains.csv"))
    for label, data in [("ALL", gains)] + [(GROUPS[g], d) for g, d in gains.groupby("group")]:
        a, s = data.mean_MAE_gain.to_numpy(), data.mean_MSE_gain.to_numpy()
        k = max(1, int(np.ceil(.05 * len(s))))
        magnitude = np.sort(np.abs(s))
        summaries.append(dict(contrast=name, group=label, n=len(s), mean_MAE_gain=a.mean(),
                              median_MAE_gain=np.median(a), q10_MAE_gain=np.quantile(a, .1),
                              q90_MAE_gain=np.quantile(a, .9), n_improved=(a > 0).sum(),
                              fraction_improved=(a > 0).mean(), mean_MSE_gain=s.mean(),
                              top5pct_n=k, top5pct_share_abs_MSE_change=(
                                  magnitude[-k:].sum() / magnitude.sum() if magnitude.sum() else np.nan)))


def missingness(z, global24, dest):
    required = ["Old_analysis", "age", "gender", "edu", "TASKB"]
    missing = z[required].isna()
    keep = ~missing.any(axis=1)
    patterns = missing.apply(lambda row: "|".join(row.index[row]) or "complete", axis=1)
    groups = z.group.map(GROUPS)
    patterns = pd.DataFrame({"group": groups, "missing_fields": patterns})
    write_csv(patterns.value_counts().rename("n").reset_index(), dest / "missing_patterns.csv")
    table = z[required + (["New"] if "New" in z else [])].copy()
    table["gender_code2_fraction"] = z.gender.eq(2).astype(float).where(z.gender.notna())
    table = table.drop(columns="gender")
    # Average |Z| over all 12 x 246 connections.
    table["mean_absolute_FC_Z"] = global24.reshape(len(z), 12, 2).sum(axis=2).mean(axis=1)
    coverage, distributions = [], []
    for label, mask in [("ALL", np.ones(len(z), dtype=bool))] + [(v, z.group.eq(k)) for k, v in GROUPS.items()]:
        subset = z.loc[mask]
        base = subset[["Old_analysis", "age", "gender", "edu"]].notna().all(axis=1)
        item = dict(group=label, n_total=len(subset), n_Old_S2=int(base.sum()),
                    n_common=int(keep[mask].sum()), n_excluded=int((~keep[mask]).sum()))
        item.update({"n_missing_" + c: int(subset[c].isna().sum()) for c in required})
        coverage.append(item)
        for member, status in ((True, "included"), (False, "excluded")):
            part = table.loc[mask & (keep == member)]
            for col in table:
                values = part[col].dropna()
                distributions.append(dict(group=label, membership=status, variable=col,
                                          n_in_stratum=len(part), n_observed=len(values),
                                          mean=values.mean(), sd=values.std(), median=values.median()))
    write_csv(coverage, dest / "cohort.csv")
    write_csv(distributions, dest / "included_excluded.csv")


def cortex_blocks(atlas):
    """Anatomical parcel pairs from labels like SFG_L_7_1 and SFG_R_7_1."""
    cortex = atlas.loc[atlas.Yeo_7network.ne(8), ["region"]].copy()
    keys = cortex.region.str.extract(r"^(.+)_([LR])_(.+)$")
    if keys.isna().any().any():
        raise ValueError("Cannot identify bilateral anatomy in atlas.region for the map benchmark.")
    keys.columns = ["area", "side", "parcel"]
    pairs = keys.assign(roi=keys.index).pivot(index=["area", "parcel"], columns="side", values="roi")
    if set(pairs.columns) != {"L", "R"}:
        raise ValueError("The atlas lacks left/right cortical parcel labels.")
    # A homologous partner can be assigned to atlas group 8. Keep those
    # unpaired cortical parcels fixed instead of moving the group-8 partner.
    pairs = pairs.dropna()
    return [a[["L", "R"]].to_numpy(int) for _, a in pairs.groupby(level="area", sort=True)]


def partition_benchmark(count, positive, negative, atlas, work, plan, clinical, global_pred,
                        real_pred, dest):
    if not count:
        return
    labels = atlas.Yeo_7network.to_numpy(int)
    blocks = cortex_blocks(atlas)
    rng = np.random.default_rng(610503)
    y = work.Old_analysis.to_numpy(float)
    denom = np.square(y - y.mean()).sum()
    reps = min(5, len(plan))
    def result(pred):
        sq, absolute = error_gains(y, global_pred[:reps], pred[:reps])
        return float(np.median(sq.sum(axis=1) / denom)), float(np.median(absolute.mean(axis=1)))

    actual, mae = result(real_pred)
    rows = [dict(map="observed_Yeo", cortex_fraction_relabelled=0., delta_R2=actual, MAE_gain=mae)]
    seen = {labels.tobytes()}
    for b in range(1, count + 1):
        for _ in range(1000):
            random_map = labels.copy()
            for block in blocks:
                # Jointly reassign L/R label-pairs within each anatomical macroregion.
                random_map[block] = labels[block[rng.permutation(len(block))]]
            if random_map.tobytes() not in seen:
                break
        else:
            raise ValueError("Could not generate another distinct anatomy-matched map.")
        seen.add(random_map.tobytes())
        x = network_features(positive, negative, random_map)
        pred = new_model("alternative_map", x, clinical, y, plan[:reps])
        delta, gain = result(pred)
        rows.append(dict(map=f"alternative_{b:03d}",
                         cortex_fraction_relabelled=np.mean(random_map[labels != 8] != labels[labels != 8]),
                         delta_R2=delta, MAE_gain=gain))
        if b == 1 or b % 5 == 0 or b == count:
            print(f"  Alternative maps {b}/{count}", flush=True)
    alternates = np.array([row["delta_R2"] for row in rows[1:]])
    write_csv(rows, dest / "map_results.csv")
    write_csv([dict(n_alternative_maps=count, matched_CV_repeats=reps, comparator="global24",
                    n_cortical_ROIs_unpaired_fixed=int((labels != 8).sum()) - sum(b.size for b in blocks),
                    observed_median_delta_R2=actual, observed_median_MAE_gain=mae,
                    alternatives_median=np.median(alternates), alternatives_q90=np.quantile(alternates, .9),
                    n_alternatives_at_least_observed=int(np.sum(alternates >= actual - 1e-12)),
                    fraction_alternatives_at_least_observed=np.mean(alternates >= actual - 1e-12))],
              dest / "map_benchmark.csv")


def conditional_permutation(count, x, cov, y, groups, plan, reference, candidate, dest):
    """New TASKB-adjusted test only. Re-tune alpha separately for every null response."""
    if not count:
        return
    n = len(y)
    c = np.column_stack((np.ones(n), cov))
    fitted = c @ np.linalg.lstsq(c, y, rcond=None)[0]
    resid = y - fitted
    rng = np.random.default_rng(810931)
    strata = [np.flatnonzero(groups == code) for code in GROUPS]
    responses = np.empty((n, count + 1))
    responses[:, 0] = y
    for b in range(1, count + 1):
        for ids in strata:
            responses[ids, b] = fitted[ids] + resid[rng.permutation(ids)]
    denom = np.square(responses - responses.mean(axis=0)).sum(axis=0)
    if np.any(denom <= 0):
        raise ValueError("Zero variance in the observed or permuted outcome.")
    reps = min(5, len(plan))
    stat = np.zeros(count + 1)
    for r, outer in enumerate(plan[:reps], start=1):
        for fold in outer:
            sse = np.zeros((len(ALPHAS), count + 1))
            for tr, va in fold.inner:
                h, q, d, t = ridge_factors(x, cov, tr, va)
                target = responses[va] - h @ responses[tr]
                weights = t @ responses[tr]
                for j, alpha in enumerate(ALPHAS):
                    residual = target - q @ (weights / (d[:, None] + alpha))
                    sse[j] += np.square(residual).sum(axis=0)
            alphas = ALPHAS[np.argmin(sse, axis=0)]
            h, q, d, t = ridge_factors(x, cov, fold.train, fold.test)
            ytr = responses[fold.train]
            error0 = responses[fold.test] - h @ ytr
            error1 = error0 - q @ ((t @ ytr) / (d[:, None] + alphas))
            stat += (np.square(error0).sum(axis=0) - np.square(error1).sum(axis=0)) / (denom * reps)
        print(f"  TASKB-adjusted permutations: split repeat {r}/{reps} ({count} outcomes)", flush=True)
    sq, _ = error_gains(y, reference[:reps], candidate[:reps])
    observed = float(np.mean(sq.sum(axis=1) / denom[0]))
    if not np.isclose(observed, stat[0], atol=1e-9, rtol=1e-7):
        raise ArithmeticError("Batched permutation operator disagrees with the direct observed fit.")
    extreme = int((stat[1:] >= observed - 1e-12).sum())
    write_csv([dict(contrast="Yeo192_given_TASKB", n=n, permutations=count, CV_repeats=reps,
                    observed_mean_delta_R2=observed, null_median=np.median(stat[1:]),
                    null_q95=np.quantile(stat[1:], .95), n_ge_observed=extreme,
                    p_one_sided_unadjusted=(1 + extreme) / (1 + count))],
              dest / "TASKB_conditional_permutation.csv")
    write_csv({"permutation": np.arange(1, count + 1), "mean_delta_R2": stat[1:]},
              dest / "TASKB_permutation_distribution.csv")


def normative_audit(path, cn_ids):
    """Optional ID-level check for the fits that actually generated the supplied Z values."""
    if path is None:
        return {"status": "no_scoring_fit_manifest", "n_study_CN": len(cn_ids)}
    m = pd.read_csv(path, dtype="string", encoding="utf-8-sig")[["fit_id", "role", "participant_id"]]
    for col in m:
        m[col] = m[col].str.strip()
    if (m.isna().any().any() or m.eq("").any().any() or m.duplicated().any()
            or not m.role.isin(["train", "scored"]).all()):
        raise ValueError("Invalid --norm-splits: expected unique fit_id,role,participant_id rows.")
    overlap, incomplete = 0, 0
    for _, data in m.groupby("fit_id"):
        train = set(data.loc[data.role.eq("train"), "participant_id"])
        scored = set(data.loc[data.role.eq("scored"), "participant_id"])
        overlap += len(train & scored)
        incomplete += int(not train or not scored)
    n_scored = m.loc[m.role.eq("scored"), "participant_id"].value_counts().reindex(cn_ids, fill_value=0)
    ok = not (overlap or incomplete) and n_scored.eq(1).all()
    return {"status": "supplied_ID_lists_consistent" if ok else "supplied_ID_lists_fail",
            "n_study_CN": len(cn_ids), "CN_scored_exactly_once": int(n_scored.eq(1).sum()),
            "within_fit_train_scored_overlap": overlap, "fits_missing_a_role": incomplete,
            "scope": "ID-level split audit only; linkage to the actual score-generating fits is required."}


def local_predictions(work, plan, models, path):
    rows = []
    for r, folds in enumerate(plan):
        fold_ids = np.zeros(len(work), dtype=int)
        for k, fold in enumerate(folds, start=1):
            fold_ids[fold.test] = k
        row = pd.DataFrame({"participant_id": work.index, "group": work.group.to_numpy(),
                            "Old_analysis": work.Old_analysis.to_numpy(), "repeat": r + 1,
                            "outer_fold": fold_ids})
        for name, pred in models.items():
            row[name] = pred[r]
        rows.append(row)
    write_csv(pd.concat(rows, ignore_index=True), path)


METHODS = """Old follow-up | exploratory | historical score version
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
"""


def run(args, out):
    root = args.data_dir.expanduser().resolve()
    archive = archive_path(root, args.old_oof)
    check_archive_inputs(root, archive)
    dest, private = out / "summary", out / "local_subject_data"
    dest.mkdir()
    private.mkdir()
    z, pos, neg, atlas, score_on_disk = read_data(root)
    labels = atlas.Yeo_7network.to_numpy(int)
    x192_all = network_features(pos, neg, labels)
    global24 = np.stack((pos.mean(axis=2), neg.mean(axis=2)), axis=-1).reshape(len(z), 24)
    sizes = np.bincount(labels, minlength=9)[1:]
    reconstructed = np.average(x192_all.reshape(len(z), 12, 8, 2), axis=2, weights=sizes)
    np.testing.assert_allclose(reconstructed.reshape(len(z), 24), global24, rtol=1e-12, atol=1e-12)
    work, positions, base, yeo = historical_predictions(archive, z)
    base, yeo = base[:args.repeats], yeo[:args.repeats]
    x24, x192 = global24[positions], x192_all[positions]
    y = work.Old_analysis.to_numpy(float)
    groups = work.group.to_numpy(int)
    plan = splits(groups, args.repeats)
    cov = covariates(work)
    print(f"Verified original Old/S2 archive: {len(work)} subjects, 20 repeats; using {args.repeats}.", flush=True)
    print("Score version: using archived 15; investigator-confirmed value is 5.", flush=True)
    print("Fitting new S2 + global24 model.", flush=True)
    tuning = []
    glob = new_model("S2_global24", x24, cov, y, plan, tuning)
    same = work.TASKB.notna().all()
    has_b = work.TASKB.notna().to_numpy()
    wb = work.loc[has_b]
    yb, gb = y[has_b], groups[has_b]
    cb = covariates(wb, taskb=True)
    plan_b = plan if same else splits(gb, args.repeats)
    print(f"Fitting three new TASKB-adjusted models on {len(wb)} common participants.", flush=True)
    adj = new_model("S2_TASKB", None, cb, yb, plan_b)
    adj24 = new_model("S2_TASKB_global24", x24[has_b], cb, yb, plan_b, tuning)
    adj192 = new_model("S2_TASKB_Yeo192", x192[has_b], cb, yb, plan_b, tuning)

    summary, repeats, group_rows, scores = [], [], [], []
    w = bootstrap_weights(groups)
    weights_b = w if same else bootstrap_weights(gb)
    for name, yy, ref, cand, weights in (
            ("Yeo192_vs_global24", y, glob, yeo, w),
            ("Yeo192_given_TASKB", yb, adj, adj192, weights_b),
            ("global24_vs_archived_S2", y, base, glob, w),
            ("archived_Yeo192_vs_archived_S2", y, base, yeo, w),
            ("global24_given_TASKB", yb, adj, adj24, weights_b),
            ("Yeo192_vs_global24_given_TASKB", yb, adj24, adj192, weights_b)):
        summarize_contrast(name, yy, ref, cand, weights, summary, repeats)
    if same:
        summarize_contrast("change_in_Yeo_gain_after_TASKB", y, adj, adj192, w,
                           summary, repeats, before=(base, yeo))
    original = {"archived_S2": base, "S2_global24": glob, "archived_S2_Yeo192": yeo}
    adjusted = {"S2_TASKB": adj, "S2_TASKB_global24": adj24, "S2_TASKB_Yeo192": adj192}
    for yy, models in ((y, original), (yb, adjusted)):
        for name, pred in models.items():
            err = yy - pred
            mse = np.square(err).mean(axis=1)
            scores.append(dict(model=name, n=len(yy), R2_median=np.median(1 - mse / yy.var()),
                               MAE_median=np.median(np.abs(err).mean(axis=1)),
                               RMSE_median=np.median(np.sqrt(mse))))
    for name, subjects, ref, cand in (
            ("archived_Yeo192_vs_S2", work, base, yeo), ("Yeo192_vs_global24", work, glob, yeo),
            ("Yeo192_given_TASKB", wb, adj, adj192)):
        subject_diagnostics(name, subjects, ref, cand, private, group_rows)
    local_predictions(work, plan, original, private / "OOF_S2.csv")
    local_predictions(wb, plan_b, adjusted, private / "OOF_S2_TASKB.csv")
    write_csv(tuning, dest / "alpha_new_fits.csv")
    write_csv(scores, dest / "model_metrics.csv")
    write_csv(summary, dest / "route_summary.csv")
    write_csv(repeats, dest / "paired_repeats.csv")
    write_csv(group_rows, dest / "subject_gains_by_group.csv")
    missingness(z, global24, dest)
    if args.maps:
        print(f"Benchmarking the real Yeo map against {args.maps} anatomical alternatives.", flush=True)
        partition_benchmark(args.maps, pos[positions], neg[positions], atlas, work, plan,
                            cov, glob, yeo, dest)
    if args.permutations:
        print("Testing the new imaging increment conditional on TASKB.", flush=True)
        conditional_permutation(args.permutations, x192[has_b], cb, yb, gb, plan_b, adj, adj192, dest)
    provenance = normative_audit(args.norm_splits, z.index[z.group.eq(1)])
    hashes = {p.name: file_hash(p) for p in [Path(__file__), root / "Z.csv", archive,
              root / "FC_seed12_BNA246_Z.csv", root / "subregion_func_network_Yeo_updated.csv"]}
    meta = dict(score_note=SCORE_NOTE, special_record_value_in_input=score_on_disk,
                special_record_value_used=15, investigator_confirmed_value=5, source_files_edited=False,
                archived_models=["S2", "S2_Yeo192"], archive_signature_verified=True,
                n_archive=len(work), n_TASKB=len(wb), same_cohort_and_folds=bool(same),
                repeats=args.repeats, outer_folds=5, inner_folds=5, split_seed=SPLIT_SEED,
                alphas=ALPHAS.tolist(), bootstrap_participants_within_diagnosis=2000,
                maps=args.maps, map_seed=610503, permutations=args.permutations, perm_seed=810931,
                roi_counts_by_network=sizes.tolist(), common_input_ROIs=246,
                normative_OOF_audit=provenance, new_score_column_present="New" in z,
                signal_detection_status="not_computed_unverified_scoring_key_and_trial_counts",
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                scikit_learn=sklearn.__version__, sha256=hashes)
    write_json(meta, dest / "run_info.json")
    (dest / "READ_ME.txt").write_text(METHODS, encoding="utf-8")
    # Only the explicitly separated aggregate directory is packaged for sharing.
    pending = out / "return_to_chat.zip.part"
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for item in sorted(dest.iterdir()):
            bundle.write(item, item.name)
    pending.rename(out / "return_to_chat.zip")
    print(f"Finished. Return this summary file:\n{out / 'return_to_chat.zip'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd(), help="Directory containing the three CSVs")
    parser.add_argument("--old-oof", type=Path, help="Archived original Old__S2__OOF_all_repeats.csv")
    parser.add_argument("--out", type=Path, help="New output directory (default: timestamped under --data-dir)")
    parser.add_argument("--repeats", type=int, default=20, choices=range(1, 21), metavar="1..20")
    parser.add_argument("--maps", type=int, default=39, help="Distinct alternative cortical maps; 0 skips")
    parser.add_argument("--permutations", type=int, default=1000, help="New TASKB test only; 0 skips")
    parser.add_argument("--norm-splits", type=Path, help="Optional actual normative scoring manifest CSV: "
                        "fit_id,role,participant_id, with roles train/scored and one scoring fit per CN")
    args = parser.parse_args()
    if min(args.maps, args.permutations) < 0:
        parser.error("--maps and --permutations must be nonnegative")
    now = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = (args.out or (args.data_dir / ("Ridge_Old_followup_" + now))).expanduser().resolve()
    if not args.data_dir.is_dir():
        parser.error(f"Data directory does not exist: {args.data_dir}")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {out}", flush=True)
    try:
        run(args, out)
    except Exception as exc:
        (out / "INCOMPLETE.txt").write_text(str(exc) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
