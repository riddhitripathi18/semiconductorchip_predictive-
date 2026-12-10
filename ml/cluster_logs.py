"""Failure-log clustering and honest multi-bug Adjusted Rand Index evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "ml"
DEFAULT_DATA_DIR = REPO_ROOT / "data"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import baselines  # noqa: E402
import dataset as ds_mod  # noqa: E402

COV_COLS = [f"cov_reg_{r}" for r in ds_mod.ACTIVE_REGIONS]


def _pick_agglomerative_labels(x_mat: np.ndarray, max_k: int = 4) -> np.ndarray:
    """Cluster rows in ``x_mat`` using silhouette score (unsupervised, k >= 2)."""
    n_samples = len(x_mat)
    if n_samples < 3:
        return np.arange(n_samples)
    if np.allclose(x_mat, x_mat[0]):
        return np.zeros(n_samples, dtype=int)

    upper_k = min(max_k, n_samples - 1)
    best_labels = np.zeros(n_samples, dtype=int)
    best_sil = -1.0
    for k in range(2, upper_k + 1):
        labels = AgglomerativeClustering(n_clusters=k).fit_predict(x_mat)
        if len(set(labels)) < 2:
            continue
        sil = float(silhouette_score(x_mat, labels))
        if sil > best_sil:
            best_sil = sil
            best_labels = labels
    return best_labels


def cluster_commit_failures(
    commit_df: pd.DataFrame,
    method: str,
) -> np.ndarray:
    """Assign cluster IDs to failing tests of one multi-bug commit."""
    n = len(commit_df)
    if method == "single_cluster_trivial":
        return np.zeros(n, dtype=int)

    if method == "signature_only":
        codes, _ = pd.factorize(commit_df["failure_signature"])
        return codes

    if method == "tfidf_log_text":
        texts = commit_df["raw_error"].fillna("").tolist()
        if len(set(texts)) <= 1:
            return np.zeros(n, dtype=int)
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=128)
        x_tfidf = vec.fit_transform(texts).toarray()
        return _pick_agglomerative_labels(x_tfidf)

    if method == "signature_plus_coverage":
        sigs = commit_df[["failure_signature"]].fillna("unknown").to_numpy()
        sig_ohe = OneHotEncoder(sparse_output=False).fit_transform(sigs)
        cov_mat = commit_df[COV_COLS].to_numpy(dtype=float)
        if cov_mat.std() > 0:
            cov_scaled = StandardScaler().fit_transform(cov_mat)
        else:
            cov_scaled = cov_mat
        x_comb = np.hstack([sig_ohe * 1.5, cov_scaled])
        return _pick_agglomerative_labels(x_comb)

    if method == "coverage_only":
        cov_mat = commit_df[COV_COLS].to_numpy(dtype=float)
        cov_scaled = StandardScaler().fit_transform(cov_mat) if cov_mat.std() > 0 else cov_mat
        return _pick_agglomerative_labels(cov_scaled)

    raise ValueError(f"Unknown clustering method: {method}")


def evaluate_clustering(
    failures_df: pd.DataFrame,
    unambiguous_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate clustering methods per multi-bug commit using ARI and NMI."""
    multi_df = failures_df[failures_df["split"] == "multi_eval"].copy()
    if unambiguous_only:
        multi_df = multi_df[~multi_df["true_bug_id"].isin(["shared_both_bugs", "interaction_new"])].copy()

    methods = (
        "single_cluster_trivial",
        "signature_only",
        "tfidf_log_text",
        "coverage_only",
        "signature_plus_coverage",
    )

    per_commit_rows: list[dict[str, Any]] = []
    clustered_records: list[pd.DataFrame] = []

    for cid, grp in multi_df.groupby("change_id", sort=False):
        y_true_str = grp["true_bug_id"].to_numpy()
        if len(set(y_true_str)) < 2 or len(grp) < 3:
            continue
        y_true, _ = pd.factorize(y_true_str)

        commit_copy = grp.copy()
        for method in methods:
            y_pred = cluster_commit_failures(grp, method=method)
            ari = float(adjusted_rand_score(y_true, y_pred))
            nmi = float(normalized_mutual_info_score(y_true, y_pred))
            per_commit_rows.append(
                {
                    "change_id": cid,
                    "method": method,
                    "n_failures": len(grp),
                    "n_true_causes": len(set(y_true)),
                    "n_pred_clusters": len(set(y_pred)),
                    "ari": ari,
                    "nmi": nmi,
                }
            )
            if method == "signature_plus_coverage":
                commit_copy["pred_cluster"] = y_pred
                commit_copy["commit_ari"] = round(ari, 4)

        if "pred_cluster" in commit_copy:
            clustered_records.append(commit_copy)

    detail_df = pd.DataFrame(per_commit_rows)
    summary_rows: list[dict[str, Any]] = []
    for method in methods:
        sub = detail_df[detail_df["method"] == method]
        if sub.empty:
            continue
        ari_m, ari_lo, ari_hi = baselines.bootstrap_ci(sub["ari"].to_numpy())
        nmi_m, nmi_lo, nmi_hi = baselines.bootstrap_ci(sub["nmi"].to_numpy())
        summary_rows.append(
            {
                "method": method,
                "n_commits": len(sub),
                "ari_mean": round(ari_m, 3),
                "ari_ci95": f"[{ari_lo:.3f}, {ari_hi:.3f}]",
                "nmi_mean": round(nmi_m, 3),
                "nmi_ci95": f"[{nmi_lo:.3f}, {nmi_hi:.3f}]",
            }
        )

    clusters_out = pd.concat(clustered_records, ignore_index=True) if clustered_records else pd.DataFrame()
    return pd.DataFrame(summary_rows), clusters_out


def main() -> None:
    """CLI entry point to benchmark failure clustering on multi-bug commits."""
    parser = argparse.ArgumentParser(description="Cluster multi-bug simulation failure logs.")
    parser.add_argument("--unambiguous-only", action="store_true", help="Exclude shared/interaction failures.")
    args = parser.parse_args()

    fail_df = pd.read_parquet(DEFAULT_DATA_DIR / "failures.parquet")
    summary_all, clusters_df = evaluate_clustering(fail_df, unambiguous_only=False)
    summary_clean, _ = evaluate_clustering(fail_df, unambiguous_only=True)

    summary_all.to_csv(DEFAULT_DATA_DIR / "clustering_comparison.csv", index=False)
    if not clusters_df.empty:
        clusters_df.to_parquet(DEFAULT_DATA_DIR / "multi_bug_clusters.parquet", index=False)

    print("\n=== Failure-Log Clustering on ALL Multi-Bug Commits ===")
    print(summary_all.to_string(index=False))

    print("\n=== Failure-Log Clustering on Unambiguous 2-Cause Commits ===")
    print(summary_clean.to_string(index=False))


if __name__ == "__main__":
    main()
