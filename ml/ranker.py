"""LightGBM learning-to-rank model and head-to-head baseline comparison."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "ml"
DEFAULT_DATA_DIR = REPO_ROOT / "data"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import baselines  # noqa: E402
import dataset as ds_mod  # noqa: E402

FEATURE_COLS: tuple[str, ...] = (
    "diff_size",
    "touches_changed_line",
    "changed_lines_hit_count",
    "changed_lines_hit_frac",
    "changed_line_min_reach",
    "changed_line_rarity_sum",
    "changed_line_rarity_max",
    "edited_line_uncovered",
    "fallback_line_hits",
    "fallback_line_hit_frac",
    "fallback_line_rarity_max",
    "effective_line_hits",
    "effective_line_hit_frac",
    "effective_line_rarity_sum",
    "effective_line_rarity_max",
    "instr_signal_overlap_count",
    "instr_signal_overlap_frac",
    "instr_signal_rarity_sum",
    "changed_region_cov_sum",
    "changed_region_cov_max",
    "changed_region_cov_mean",
    "baseline_lines_covered",
    "hist_fail_rate",
    "hist_recent5_fail_rate",
    "hist_runs_since_last_fail",
    "hist_same_region_fail_rate",
    "hist_mean_runtime_s",
    *[f"diff_reg_{r}" for r in ds_mod.ACTIVE_REGIONS],
    *[f"cov_reg_{r}" for r in ds_mod.ACTIVE_REGIONS],
)


def _assert_no_post_run_features(feature_cols: tuple[str, ...]) -> None:
    """Guard against post-run, target, or synthetic generator label columns."""
    forbidden = {
        "failed",
        "flaky",
        "commit_num_failed",
        "runtime_s",
        "split",
        "change_id",
        "test_id",
        "op_cond",
        "op_logic",
        "op_shift",
        "op_arith",
        "op_bit",
        "op_reset",
        "op_const",
    }
    overlap = forbidden.intersection(feature_cols)
    assert not overlap, f"Forbidden target/post-run/synthetic columns in features: {overlap}"


def prepare_ranking_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[int]]:
    """Filter to commits with at least one failure and return ``(sub, X, y, group_sizes)``."""
    sub = df[df["commit_num_failed"] > 0].copy()
    sub = sub.sort_values(["commit_order", "test_id"], kind="mergesort").reset_index(drop=True)
    x_mat = sub[list(FEATURE_COLS)].to_numpy(dtype=float)
    y_vec = sub["failed"].to_numpy(dtype=int)
    group_sizes = sub.groupby("change_id", sort=False).size().tolist()
    return sub, x_mat, y_vec, group_sizes


def train_ranker(
    train_df: pd.DataFrame,
    seed: int = 42,
) -> lgb.LGBMRanker:
    """Train a regularized LightGBM ``lambdarank`` model on failing train commits."""
    _assert_no_post_run_features(FEATURE_COLS)
    _, x_train, y_train, groups = prepare_ranking_groups(train_df)

    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(x_train, y_train, group=groups)
    return model


def predict_scores(model: lgb.LGBMRanker, df: pd.DataFrame) -> pd.Series:
    """Predict priority scores for every ``(change_id, test_id)`` row in ``df``."""
    x_mat = df[list(FEATURE_COLS)].to_numpy(dtype=float)
    preds = model.predict(x_mat)
    return pd.Series(preds, index=df.index)


def run_training_and_eval(
    data_dir: Path = DEFAULT_DATA_DIR,
    seed: int = 42,
) -> tuple[pd.DataFrame, lgb.LGBMRanker]:
    """Train LightGBM ranker, compare against baselines on ``test``, and save artifacts."""
    df = pd.read_parquet(data_dir / "dataset.parquet")
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    model = train_ranker(train_df, seed=seed)
    test_scores = predict_scores(model, test_df)

    base_table = baselines.evaluate_all_baselines(test_df)
    ml_rows = baselines.summarize_method(test_df, test_scores, "lgbm_ranker", seed=seed)
    comparison = pd.concat([base_table, pd.DataFrame(ml_rows)], ignore_index=True)

    cov_scores = baselines.score_changed_region_coverage(test_df)
    paired_df = pd.DataFrame(
        baselines.paired_comparison(
            test_df,
            test_scores,
            cov_scores,
            name_a="lgbm_ranker",
            name_b="changed_region_cov",
            seed=seed,
        )
    )
    paired_df.to_csv(data_dir / "paired_comparison.csv", index=False)

    # Save model, test predictions, and comparison metrics
    with open(data_dir / "ranker_model.pkl", "wb") as f:
        pickle.dump({"model": model, "features": list(FEATURE_COLS), "seed": seed}, f)

    pred_df = test_df[
        [
            "commit_order",
            "change_id",
            "test_id",
            "failed",
            "runtime_s",
            "hist_mean_runtime_s",
            "commit_num_failed",
            "changed_regions_str",
        ]
    ].copy()
    pred_df["lgbm_score"] = test_scores.to_numpy()
    pred_df["base_recent_score"] = baselines.score_recently_failed_first(test_df).to_numpy()
    pred_df["base_cov_score"] = baselines.score_changed_region_coverage(test_df).to_numpy()
    pred_df.to_parquet(data_dir / "test_predictions.parquet", index=False)
    comparison.to_csv(data_dir / "ranking_comparison.csv", index=False)

    return comparison, model


def main() -> None:
    """CLI entry point to train LightGBM ranker and print honest benchmark table."""
    parser = argparse.ArgumentParser(description="Train and evaluate LightGBM ranker.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    comparison, model = run_training_and_eval(seed=args.seed)
    for subset in ("all", "focused", "broad"):
        sub = comparison[comparison["subset"] == subset]
        print(f"\n=== Test Split Ranking Comparison ({subset}) ===")
        print(sub.to_string(index=False))

    paired = pd.read_csv(DEFAULT_DATA_DIR / "paired_comparison.csv")
    print("\n=== Paired Comparison: lgbm_ranker minus changed_region_cov (negative = faster) ===")
    print(paired.to_string(index=False))

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print("\n=== Top 10 LightGBM Split Features ===")
    print(importances.head(10).to_string())


if __name__ == "__main__":
    main()
