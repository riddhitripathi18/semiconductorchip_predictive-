"""Baseline test-prioritization heuristics, ranking metrics, and bootstrap CIs."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "dataset.parquet"


def score_default_order(df: pd.DataFrame) -> pd.Series:
    """Rank tests in fixed suite-discovery order (first defined runs first)."""
    within_rank = df.groupby("change_id", sort=False).cumcount()
    return pd.Series(-within_rank.to_numpy(dtype=float), index=df.index)


def score_random_order(df: pd.DataFrame, seed: int = 42) -> pd.Series:
    """Assign reproducible pseudo-random priority scores per commit."""
    rng = np.random.default_rng(seed)
    return pd.Series(rng.random(len(df)), index=df.index)


def score_recently_failed_first(df: pd.DataFrame) -> pd.Series:
    """Baseline (a): prioritize tests that failed most recently and frequently."""
    recency_bonus = 1.0 / df["hist_runs_since_last_fail"].clip(lower=1.0)
    return (
        df["hist_recent5_fail_rate"] * 100.0
        + recency_bonus * 10.0
        + df["hist_fail_rate"]
        - df["hist_mean_runtime_s"] * 0.01
    )


def score_changed_region_coverage(df: pd.DataFrame) -> pd.Series:
    """Baseline (b): prioritize tests covering modified RTL lines and regions."""
    return (
        df["touches_changed_line"] * 100.0
        + df["changed_region_cov_max"] * 10.0
        + df["changed_region_cov_sum"]
        - df["hist_mean_runtime_s"] * 0.01
    )


def per_commit_metrics(df: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    """Compute TTFF, runs-to-first-failure, and Recall@10%/20% per failing commit."""
    work = df[["change_id", "test_id", "failed", "runtime_s", "hist_mean_runtime_s", "commit_num_failed"]].copy()
    work["score"] = scores.to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    for cid, grp in work.groupby("change_id", sort=False):
        n_fail = int(grp["failed"].sum())
        if n_fail == 0:
            continue
        ranked = grp.sort_values(
            by=["score", "hist_mean_runtime_s", "test_id"],
            ascending=[False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)

        fail_positions = np.flatnonzero(ranked["failed"].to_numpy() == 1)
        first_idx = int(fail_positions[0])
        n_tests = len(ranked)
        top10 = max(1, math.ceil(0.10 * n_tests))
        top20 = max(1, math.ceil(0.20 * n_tests))

        rows.append(
            {
                "change_id": cid,
                "num_failed": n_fail,
                "bucket": "focused" if n_fail <= 15 else "broad",
                "runs_to_first_fail": first_idx + 1,
                "ttff_s": float(ranked["runtime_s"].iloc[: first_idx + 1].sum()),
                "recall_at_10pct": float(ranked["failed"].iloc[:top10].sum() / n_fail),
                "recall_at_20pct": float(ranked["failed"].iloc[:top20].sum() / n_fail),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(mean, ci_low_95, ci_high_95)`` via non-parametric bootstrap."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def summarize_method(
    df: pd.DataFrame,
    scores: pd.Series,
    method_name: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Summarize ranking metrics with 95% bootstrap CIs overall and by failure spread."""
    commit_df = per_commit_metrics(df, scores)
    summaries: list[dict[str, Any]] = []
    subsets = [
        ("all", commit_df),
        ("focused", commit_df[commit_df["bucket"] == "focused"]),
        ("broad", commit_df[commit_df["bucket"] == "broad"]),
    ]
    for subset_name, sub in subsets:
        if sub.empty:
            continue
        r_mean, r_lo, r_hi = bootstrap_ci(sub["runs_to_first_fail"].to_numpy(), n_boot=n_boot, seed=seed)
        t_mean, t_lo, t_hi = bootstrap_ci(sub["ttff_s"].to_numpy(), n_boot=n_boot, seed=seed)
        r10_mean, r10_lo, r10_hi = bootstrap_ci(sub["recall_at_10pct"].to_numpy(), n_boot=n_boot, seed=seed)
        r20_mean, r20_lo, r20_hi = bootstrap_ci(sub["recall_at_20pct"].to_numpy(), n_boot=n_boot, seed=seed)
        summaries.append(
            {
                "method": method_name,
                "subset": subset_name,
                "n_commits": len(sub),
                "runs_mean": round(r_mean, 2),
                "runs_ci95": f"[{r_lo:.2f}, {r_hi:.2f}]",
                "ttff_s_mean": round(t_mean, 4),
                "ttff_s_ci95": f"[{t_lo:.4f}, {t_hi:.4f}]",
                "recall10_mean": round(r10_mean, 3),
                "recall10_ci95": f"[{r10_lo:.3f}, {r10_hi:.3f}]",
                "recall20_mean": round(r20_mean, 3),
                "recall20_ci95": f"[{r20_lo:.3f}, {r20_hi:.3f}]",
            }
        )
    return summaries


def evaluate_all_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Run all non-ML baselines on ``df`` and return a tidy comparison table."""
    # Average random baseline across 50 seeds to avoid single-draw noise
    rand_rows: list[pd.DataFrame] = []
    for s in range(50):
        rand_rows.append(per_commit_metrics(df, score_random_order(df, seed=1000 + s)))
    rand_avg = (
        pd.concat(rand_rows, ignore_index=True)
        .groupby(["change_id", "num_failed", "bucket"], as_index=False)
        .mean(numeric_only=True)
    )

    records: list[dict[str, Any]] = []
    for subset_name, sub in [
        ("all", rand_avg),
        ("focused", rand_avg[rand_avg["bucket"] == "focused"]),
        ("broad", rand_avg[rand_avg["bucket"] == "broad"]),
    ]:
        if sub.empty:
            continue
        r_mean, r_lo, r_hi = bootstrap_ci(sub["runs_to_first_fail"].to_numpy())
        t_mean, t_lo, t_hi = bootstrap_ci(sub["ttff_s"].to_numpy())
        r10_mean, r10_lo, r10_hi = bootstrap_ci(sub["recall_at_10pct"].to_numpy())
        r20_mean, r20_lo, r20_hi = bootstrap_ci(sub["recall_at_20pct"].to_numpy())
        records.append(
            {
                "method": "random_expected",
                "subset": subset_name,
                "n_commits": len(sub),
                "runs_mean": round(r_mean, 2),
                "runs_ci95": f"[{r_lo:.2f}, {r_hi:.2f}]",
                "ttff_s_mean": round(t_mean, 4),
                "ttff_s_ci95": f"[{t_lo:.4f}, {t_hi:.4f}]",
                "recall10_mean": round(r10_mean, 3),
                "recall10_ci95": f"[{r10_lo:.3f}, {r10_hi:.3f}]",
                "recall20_mean": round(r20_mean, 3),
                "recall20_ci95": f"[{r20_lo:.3f}, {r20_hi:.3f}]",
            }
        )

    methods = [
        ("default_order", score_default_order(df)),
        ("recent_fail_first", score_recently_failed_first(df)),
        ("changed_region_cov", score_changed_region_coverage(df)),
    ]
    for name, scores in methods:
        records.extend(summarize_method(df, scores, name))

    return pd.DataFrame(records)


def paired_comparison(
    df: pd.DataFrame,
    scores_a: pd.Series,
    scores_b: pd.Series,
    name_a: str = "lgbm_ranker",
    name_b: str = "changed_region_cov",
    n_boot: int = 2000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare two rankers commit-by-commit with 95% bootstrap CI on the difference (A - B)."""
    m_a = per_commit_metrics(df, scores_a).rename(
        columns={"runs_to_first_fail": "runs_a", "ttff_s": "ttff_a"}
    )
    m_b = per_commit_metrics(df, scores_b).rename(
        columns={"runs_to_first_fail": "runs_b", "ttff_s": "ttff_b"}
    )
    merged = m_a.merge(m_b[["change_id", "runs_b", "ttff_b"]], on="change_id", how="inner")
    merged["runs_diff"] = merged["runs_a"] - merged["runs_b"]

    rows: list[dict[str, Any]] = []
    for subset_name, sub in [
        ("all", merged),
        ("focused", merged[merged["bucket"] == "focused"]),
        ("broad", merged[merged["bucket"] == "broad"]),
    ]:
        if sub.empty:
            continue
        diff_mean, diff_lo, diff_hi = bootstrap_ci(sub["runs_diff"].to_numpy(), n_boot=n_boot, seed=seed)
        wins = int((sub["runs_diff"] < 0).sum())
        ties = int((sub["runs_diff"] == 0).sum())
        losses = int((sub["runs_diff"] > 0).sum())
        rows.append(
            {
                "subset": subset_name,
                "n_commits": len(sub),
                "mean_a": round(float(sub["runs_a"].mean()), 2),
                "mean_b": round(float(sub["runs_b"].mean()), 2),
                "diff_mean_a_minus_b": round(diff_mean, 2),
                "diff_ci95": f"[{diff_lo:.2f}, {diff_hi:.2f}]",
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "comparator": f"{name_a} vs {name_b}",
            }
        )
    return rows


def main() -> None:
    """CLI entry point to evaluate all baselines on the held-out test split."""
    parser = argparse.ArgumentParser(description="Evaluate baseline test ranking heuristics.")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    args = parser.parse_args()

    df = pd.read_parquet(DEFAULT_DATASET)
    sub = df[df["split"] == args.split].copy()
    table = evaluate_all_baselines(sub)
    print(f"\n=== Baselines on split='{args.split}' ===")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
