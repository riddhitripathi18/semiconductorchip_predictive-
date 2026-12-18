"""Export generated pipeline artifacts into a compact JSON bundle for the React UI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "ml"
DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUT = REPO_ROOT / "frontend" / "public" / "dashboard_data.json"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import explain as explain_mod  # noqa: E402


def _first_fail_rank(df: pd.DataFrame, score_col: str | None) -> int:
    """Return 1-based position of the first failing test under ``score_col``."""
    if score_col is None:
        ordered = df.reset_index(drop=True)
    else:
        ordered = df.sort_values(
            [score_col, "hist_mean_runtime_s", "test_id"],
            ascending=[False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
    fails = ordered.index[ordered["failed"] == 1].tolist()
    return int(fails[0] + 1) if fails else len(ordered)


def build_dashboard_payload(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Assemble overview metrics, commit rankings, explanations, and clusters into JSON."""
    manifest = json.loads((data_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
    mutant_manifest = json.loads((data_dir / "mutants" / "manifest.json").read_text(encoding="utf-8"))
    baseline_cov = json.loads((data_dir / "baseline_coverage.json").read_text(encoding="utf-8"))

    dataset_df = pd.read_parquet(data_dir / "dataset.parquet")
    ranking_cmp = pd.read_csv(data_dir / "ranking_comparison.csv")
    predictions = pd.read_parquet(data_dir / "test_predictions.parquet")
    explanations = pd.read_parquet(data_dir / "test_explanations.parquet")
    localization = pd.read_csv(data_dir / "localization_eval.csv")
    clust_all = pd.read_csv(data_dir / "clustering_comparison.csv")
    clust_clean = pd.read_csv(data_dir / "clustering_comparison_unambiguous.csv")
    clusters_df = pd.read_parquet(data_dir / "multi_bug_clusters.parquet")

    mutant_lookup = {m["change_id"]: m for m in mutant_manifest["mutants"]}
    loc_lookup = {row["change_id"]: row for _, row in localization.iterrows()}

    loc_summary: list[dict[str, Any]] = []
    for name, part in [
        ("all", localization),
        ("focused", localization[localization["bucket"] == "focused"]),
        ("broad", localization[localization["bucket"] == "broad"]),
    ]:
        if not part.empty:
            loc_summary.append(
                {
                    "slice": name,
                    "commits": int(len(part)),
                    "top1_accuracy": round(float(part["top1_hit"].mean()), 4),
                    "top3_accuracy": round(float(part["top3_hit"].mean()), 4),
                }
            )

    failing_cids = (
        dataset_df[(dataset_df["split"] == "test") & (dataset_df["commit_num_failed"] > 0)]["change_id"]
        .unique()
        .tolist()
    )

    commits_payload: list[dict[str, Any]] = []
    for cid in failing_cids:
        c_preds = predictions[predictions["change_id"] == cid].copy()
        c_exps = explanations[explanations["change_id"] == cid][["test_id", "rank", "explanation", "top_drivers"]]
        merged = c_preds.merge(c_exps, on="test_id", how="left").sort_values("rank")

        mut_info = mutant_lookup.get(cid, {})
        mut = mut_info["mutations"][0] if mut_info.get("mutations") else {}
        c_rows = dataset_df[dataset_df["change_id"] == cid]
        reg_scores = [
            {"region": reg, "ochiai": score}
            for reg, score in explain_mod.localize_regions_for_commit(c_rows, baseline_cov)
        ]
        loc_row = loc_lookup.get(cid, {})
        n_fail = int(c_preds["failed"].sum())

        commits_payload.append(
            {
                "change_id": cid,
                "bucket": "focused" if n_fail <= 15 else "broad",
                "num_failed": n_fail,
                "region": mut.get("region", "unknown"),
                "line_no": int(mut.get("line_no", 0)),
                "op_type": mut.get("op_type", "unknown"),
                "before": mut.get("before", "").strip(),
                "after": mut.get("after", "").strip(),
                "first_fail_ranks": {
                    "default_order": _first_fail_rank(c_preds, None),
                    "recent_fail_first": _first_fail_rank(c_preds, "base_recent_score"),
                    "changed_region_cov": _first_fail_rank(c_preds, "base_cov_score"),
                    "lgbm_ranker": _first_fail_rank(c_preds, "lgbm_score"),
                },
                "top1_hit": int(loc_row.get("top1_hit", 0)),
                "top3_hit": int(loc_row.get("top3_hit", 0)),
                "localization": reg_scores,
                "edited_line_uncovered": int(c_rows["edited_line_uncovered"].max()) if "edited_line_uncovered" in c_rows.columns else 0,
                "tests": [
                    {
                        "rank": int(r["rank"]),
                        "test_id": str(r["test_id"]),
                        "failed": int(r["failed"]),
                        "runtime_s": round(float(r["runtime_s"]), 4),
                        "lgbm_score": round(float(r["lgbm_score"]), 4),
                        "base_cov_score": round(float(r["base_cov_score"]), 3),
                        "base_recent_score": round(float(r["base_recent_score"]), 3),
                        "explanation": str(r["explanation"]) if int(r["rank"]) <= 10 and pd.notna(r["explanation"]) else "",
                        "top_drivers": str(r["top_drivers"]) if int(r["rank"]) <= 10 and pd.notna(r["top_drivers"]) else "",
                    }
                    for _, r in merged.iterrows()
                ],
            }
        )

    multi_payload: list[dict[str, Any]] = []
    for cid, grp in clusters_df.groupby("change_id", sort=True):
        mut_info = mutant_lookup.get(cid, {})
        ordered_grp = grp.sort_values(["pred_cluster", "test_id"])
        multi_payload.append(
            {
                "change_id": str(cid),
                "bug_ids": mut_info.get("bug_ids", []),
                "changed_regions": mut_info.get("changed_regions", []),
                "commit_ari": round(float(grp["commit_ari"].iloc[0]), 3),
                "n_failures": int(len(grp)),
                "failures": [
                    {
                        "test_id": str(r["test_id"]),
                        "pred_cluster": int(r["pred_cluster"]),
                        "true_bug_id": str(r["true_bug_id"]),
                        "failure_signature": str(r["failure_signature"]),
                        "raw_error": str(r["raw_error"])[:400],
                    }
                    for _, r in ordered_grp.iterrows()
                ],
            }
        )

    paired_path = data_dir / "paired_comparison.csv"
    hold_cmp_path = data_dir / "holdout_comparison.csv"
    hold_sum_path = data_dir / "holdout_summary.json"
    return {
        "metadata": manifest,
        "ranking_comparison": ranking_cmp.to_dict(orient="records"),
        "paired_comparison": pd.read_csv(paired_path).to_dict(orient="records") if paired_path.exists() else [],
        "holdout_comparison": pd.read_csv(hold_cmp_path).to_dict(orient="records") if hold_cmp_path.exists() else [],
        "holdout_summary": json.loads(hold_sum_path.read_text(encoding="utf-8")) if hold_sum_path.exists() else None,
        "clustering_all": clust_all.to_dict(orient="records"),
        "clustering_unambiguous": clust_clean.to_dict(orient="records"),
        "localization_summary": loc_summary,
        "commits": commits_payload,
        "multi_bug_commits": multi_payload,
    }


def export_json(out_path: Path = DEFAULT_OUT, data_dir: Path = DATA_DIR) -> Path:
    """Write ``dashboard_data.json`` to ``out_path`` and return its path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_dashboard_payload(data_dir=data_dir)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    """CLI entry point to export dashboard data JSON for the React frontend."""
    parser = argparse.ArgumentParser(description="Export predictive verification data to JSON.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out = export_json(out_path=args.out)
    size_kb = out.stat().st_size / 1024
    print(f"Exported React dashboard JSON to {out} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
