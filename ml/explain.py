"""Plain-language LightGBM ranking explanations and coverage-based bug localization."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "ml"
DEFAULT_DATA_DIR = REPO_ROOT / "data"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import dataset as ds_mod  # noqa: E402
import ranker as ranker_mod  # noqa: E402


_CONSTANT_SKIP_FEATURES = {
    "diff_size",
    "edited_line_uncovered",
    "changed_line_min_reach",
}


def _format_feature_reason(
    feat: str,
    val: float,
    regions_str: str,
    uncovered: bool = False,
    min_reach: int = 0,
) -> tuple[str, str] | None:
    """Translate ``(feature_name, val)`` into a deduplicated ``(concept_group, plain_phrase)``."""
    if feat in _CONSTANT_SKIP_FEATURES or feat.startswith("diff_reg_"):
        return None
    if feat in {
        "touches_changed_line",
        "changed_lines_hit_count",
        "changed_lines_hit_frac",
        "effective_line_hits",
        "effective_line_hit_frac",
    }:
        if uncovered:
            if "effective_" in feat and val > 0:
                return ("fallback_hit", "exercises nearby covered lines in the same chip block")
            return None
        if val > 0:
            return ("line_hit", f"runs the edited line(s) in {regions_str}")
        return ("line_hit", "does not execute the edited line(s)")
    if feat in {"fallback_line_hits", "fallback_line_hit_frac", "fallback_line_rarity_max"}:
        if val > 0:
            return ("fallback_hit", "exercises nearby covered lines in the same chip block")
        return None
    if feat in {
        "changed_line_rarity_sum",
        "changed_line_rarity_max",
        "effective_line_rarity_sum",
        "effective_line_rarity_max",
    }:
        if val > 0 and not uncovered and 0 < min_reach <= 12:
            return ("line_rarity", f"hits a rare line reached by only {min_reach} test(s)")
        return None
    if feat in {"instr_signal_overlap_count", "instr_signal_overlap_frac", "instr_signal_rarity_sum"}:
        if val > 0:
            return ("instr_signal", "executes instruction signals named on the edited line")
        return None
    if feat in {"changed_region_cov_sum", "changed_region_cov_max", "changed_region_cov_mean"}:
        return ("region_cov", f"covers {regions_str} ({val:.0%})")
    if feat == "hist_same_region_fail_rate":
        return ("hist_region", f"caught {val:.0%} of prior bugs in {regions_str}")
    if feat in {"hist_recent5_fail_rate", "hist_fail_rate"}:
        return ("hist_rate", f"has a {val:.0%} historical failure rate")
    if feat == "hist_runs_since_last_fail":
        phrase = f"failed {int(val)} commit(s) ago" if val <= 5 else "has not failed recently"
        return ("hist_recency", phrase)
    if feat == "hist_mean_runtime_s":
        return ("runtime", f"simulates quickly ({val:.3f}s)")
    if feat == "baseline_lines_covered":
        return ("breadth", f"exercises {int(val)} RTL lines overall")
    if feat.startswith("cov_reg_"):
        reg = feat.removeprefix("cov_reg_")
        return ("region_cov", f"exercises {reg} ({val:.0%})")
    if feat.startswith("op_"):
        op_name = feat.removeprefix("op_")
        return ("mutation_op", f"change is a {op_name} mutation")
    return (feat, f"{feat}={val:.2f}")


def explain_rankings(
    df: pd.DataFrame,
    model_bundle: dict[str, Any],
    top_k_reasons: int = 3,
    max_reason_rank: int = 10,
) -> pd.DataFrame:
    """Compute per-(change, test) TreeSHAP attributions and top-10 deduplicated plain-English reasons."""
    model = model_bundle["model"]
    features: list[str] = model_bundle["features"]
    x_mat = df[features].to_numpy(dtype=float)

    # LightGBM pred_contrib returns shape (n_rows, n_features + 1); last col is bias
    contribs = np.asarray(model.predict(x_mat, pred_contrib=True))[:, :-1]
    scores = model.predict(x_mat)

    extra_cols = [c for c in ("edited_line_uncovered", "changed_line_min_reach") if c in df.columns]
    work = df[
        [
            "commit_order",
            "change_id",
            "test_id",
            "failed",
            "hist_mean_runtime_s",
            "commit_num_failed",
            "changed_regions_str",
            *extra_cols,
        ]
    ].copy()
    if "edited_line_uncovered" not in work.columns:
        work["edited_line_uncovered"] = 0
    if "changed_line_min_reach" not in work.columns:
        work["changed_line_min_reach"] = 0
    work["lgbm_score"] = scores
    work["_orig_idx"] = np.arange(len(work))
    work = work.sort_values(
        ["commit_order", "lgbm_score", "hist_mean_runtime_s", "test_id"],
        ascending=[True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    work["rank"] = work.groupby("change_id", sort=False).cumcount() + 1

    reasons: list[str] = []
    top_drivers: list[str] = []
    for row_idx in range(len(work)):
        row = work.iloc[row_idx]
        rank_num = int(row["rank"])
        if rank_num > max_reason_rank:
            reasons.append("")
            top_drivers.append("")
            continue

        orig_idx = int(row["_orig_idx"])
        c_vec = contribs[orig_idx]
        x_vec = x_mat[orig_idx]
        regions_str = str(row["changed_regions_str"])
        is_uncovered = bool(int(row["edited_line_uncovered"]))
        min_reach = int(row["changed_line_min_reach"])

        # Pick strongest positive drivers first, deduplicated by concept group and phrase
        pos_order = [i for i in np.argsort(-c_vec) if c_vec[i] > 0.01]
        if not pos_order:
            pos_order = list(np.argsort(-np.abs(c_vec)))

        phrases: list[str] = []
        seen_concepts: set[str] = set()
        seen_phrases: set[str] = set()
        driver_names: list[str] = []
        for idx in pos_order:
            fname = features[idx]
            formatted = _format_feature_reason(
                fname,
                float(x_vec[idx]),
                regions_str,
                uncovered=is_uncovered,
                min_reach=min_reach,
            )
            if formatted is None:
                continue
            concept, phrase = formatted
            if concept in seen_concepts or phrase in seen_phrases:
                continue
            seen_concepts.add(concept)
            seen_phrases.add(phrase)
            phrases.append(phrase)
            driver_names.append(f"{fname}({c_vec[idx]:+.2f})")
            if len(phrases) >= top_k_reasons:
                break

        reason_text = (
            f"Ranked #{rank_num} because it " + "; ".join(phrases) + "."
            if phrases
            else f"Ranked #{rank_num} by baseline score."
        )
        reasons.append(reason_text)
        top_drivers.append(", ".join(driver_names))

    work["top_drivers"] = top_drivers
    work["explanation"] = reasons
    return work.drop(columns=["_orig_idx"]).reset_index(drop=True)


def localize_regions_for_commit(
    commit_df: pd.DataFrame,
    baseline_cov: dict[str, Any],
) -> list[tuple[str, float]]:
    """Rank RTL regions by Ochiai suspiciousness using failing vs. all test coverage."""
    failing_tests = commit_df[commit_df["failed"] == 1]["test_id"].tolist()
    all_tests = commit_df["test_id"].tolist()
    n_fail = len(failing_tests)
    if n_fail == 0:
        return []

    scored: list[tuple[str, float]] = []
    for reg in ds_mod.ACTIVE_REGIONS:
        fail_cov = sum(baseline_cov[t]["regions"].get(reg, 0.0) for t in failing_tests)
        tot_cov = sum(baseline_cov[t]["regions"].get(reg, 0.0) for t in all_tests)
        denom = math.sqrt(n_fail * tot_cov) if tot_cov > 0 else 0.0
        ochiai = (fail_cov / denom) if denom > 0 else 0.0
        scored.append((reg, round(ochiai, 4)))

    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


def evaluate_localization(
    test_df: pd.DataFrame,
    baseline_cov: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate Top-1 and Top-3 RTL region localization accuracy on failing commits."""
    rows: list[dict[str, Any]] = []
    for cid, grp in test_df[test_df["commit_num_failed"] > 0].groupby("change_id", sort=False):
        n_fail = int(grp["failed"].sum())
        true_regions = set(str(grp["changed_regions_str"].iloc[0]).split(","))
        ranked_regions = localize_regions_for_commit(grp, baseline_cov)
        top1 = ranked_regions[0][0]
        top3 = [r for r, _ in ranked_regions[:3]]
        rows.append(
            {
                "change_id": cid,
                "num_failed": n_fail,
                "bucket": "focused" if n_fail <= 15 else "broad",
                "true_region": ",".join(sorted(true_regions)),
                "pred_top1": top1,
                "pred_top3": ",".join(top3),
                "top1_hit": int(top1 in true_regions),
                "top3_hit": int(any(r in true_regions for r in top3)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """CLI entry point to generate explanations and evaluate bug localization."""
    parser = argparse.ArgumentParser(description="Explain ranker outputs and localize RTL bugs.")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    args = parser.parse_args()

    df = pd.read_parquet(DEFAULT_DATA_DIR / "dataset.parquet")
    sub = df[df["split"] == args.split].copy()
    with open(DEFAULT_DATA_DIR / "ranker_model.pkl", "rb") as f:
        bundle = pickle.load(f)
    baseline_cov = json.loads((DEFAULT_DATA_DIR / "baseline_coverage.json").read_text(encoding="utf-8"))

    exp_df = explain_rankings(sub, bundle)
    exp_df.to_parquet(DEFAULT_DATA_DIR / "test_explanations.parquet", index=False)

    loc_df = evaluate_localization(sub, baseline_cov)
    loc_df.to_csv(DEFAULT_DATA_DIR / "localization_eval.csv", index=False)

    print("=== Sample Plain-Language Explanations (First Failing Focused Commit) ===")
    focused_cids = sub[(sub["commit_num_failed"] > 0) & (sub["commit_num_failed"] <= 15)]["change_id"].unique()
    if len(focused_cids) > 0:
        sample = exp_df[exp_df["change_id"] == focused_cids[0]].head(5)
        for _, r in sample.iterrows():
            status = "FAIL" if r["failed"] else "PASS"
            print(f"  [{r['change_id']} | {status}] {r['test_id']}: {r['explanation']}")

    print("\n=== Bonus: Coverage-Based Bug Localization Accuracy (Chance: Top1=14.3%, Top3=42.9%) ===")
    for name, part in [("all", loc_df), ("focused", loc_df[loc_df["bucket"] == "focused"]), ("broad", loc_df[loc_df["bucket"] == "broad"])]:
        if part.empty:
            continue
        print(
            f"  {name:8s} (n={len(part):2d}): Top-1={part['top1_hit'].mean():.1%}, "
            f"Top-3={part['top3_hit'].mean():.1%}"
        )


if __name__ == "__main__":
    main()
