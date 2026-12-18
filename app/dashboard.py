"""Local Streamlit dashboard for predictive verification ranking, clustering, and localization."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "ml"
DATA_DIR = REPO_ROOT / "data"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import explain as explain_mod  # noqa: E402


@st.cache_data
def load_artifacts(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Load generated pipeline outputs, models metadata, and manifest from disk."""
    return {
        "manifest": json.loads((data_dir / "pipeline_manifest.json").read_text(encoding="utf-8")),
        "mutant_manifest": json.loads((data_dir / "mutants" / "manifest.json").read_text(encoding="utf-8")),
        "baseline_cov": json.loads((data_dir / "baseline_coverage.json").read_text(encoding="utf-8")),
        "dataset": pd.read_parquet(data_dir / "dataset.parquet"),
        "ranking_cmp": pd.read_csv(data_dir / "ranking_comparison.csv"),
        "predictions": pd.read_parquet(data_dir / "test_predictions.parquet"),
        "explanations": pd.read_parquet(data_dir / "test_explanations.parquet"),
        "localization": pd.read_csv(data_dir / "localization_eval.csv"),
        "clust_all": pd.read_csv(data_dir / "clustering_comparison.csv"),
        "clust_clean": pd.read_csv(data_dir / "clustering_comparison_unambiguous.csv"),
        "clusters": pd.read_parquet(data_dir / "multi_bug_clusters.parquet"),
    }


def _first_fail_rank(df: pd.DataFrame, score_col: str | None) -> int:
    """Return 1-based position of the first failing test under ``score_col`` (or discovery order)."""
    if score_col is None:
        ordered = df.reset_index(drop=True)
    else:
        ordered = df.sort_values(
            [score_col, "hist_mean_runtime_s", "test_id"],
            ascending=[False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
    fails = ordered.index[ordered["failed"] == 1].tolist()
    return (fails[0] + 1) if fails else len(ordered)


def render_overview_tab(data: dict[str, Any]) -> None:
    """Render honest head-to-head ranking, clustering, and localization benchmarks."""
    st.subheader("1. Test Prioritization Benchmark (Held-Out Test Split)")
    subset = st.radio("Failure Spread Slice", ["all", "focused", "broad"], horizontal=True)
    cmp_df = data["ranking_cmp"]
    sub = cmp_df[cmp_df["subset"] == subset].copy()

    st.dataframe(sub, width="stretch", hide_index=True)
    st.bar_chart(sub.set_index("method")["runs_mean"], width="stretch")
    st.info(
        "Honest takeaway: both `changed_region_cov` (2.50 runs all / 3.09 focused) and `lgbm_ranker` "
        "(2.94 runs all / 3.82 focused) strongly beat `recent_fail_first` (8.62) and `default_order` (18.44), "
        "with overlapping 95% bootstrap CIs showing coverage overlap carries most of the prioritization signal."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("2. Failure-Log Clustering (Multi-Bug ARI)")
        eval_mode = st.selectbox("Clustering Eval Set", ["All 25 multi-bug commits", "Unambiguous 2-cause commits (n=11)"])
        c_df = data["clust_all"] if eval_mode.startswith("All") else data["clust_clean"]
        st.dataframe(c_df, width="stretch", hide_index=True)

    with col_b:
        st.subheader("3. Bonus: RTL Region Bug Localization")
        loc_df = data["localization"]
        summary_rows = []
        for name, part in [
            ("all", loc_df),
            ("focused (1-15 fails)", loc_df[loc_df["bucket"] == "focused"]),
            ("broad (>15 fails)", loc_df[loc_df["bucket"] == "broad"]),
        ]:
            if not part.empty:
                summary_rows.append(
                    {
                        "slice": name,
                        "commits": len(part),
                        "top1_accuracy": f"{part['top1_hit'].mean():.1%}",
                        "top3_accuracy": f"{part['top3_hit'].mean():.1%}",
                    }
                )
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
        st.caption("Random chance across 7 active PicoRV32 regions: Top-1 = 14.3%, Top-3 = 42.9%.")


def render_commit_explorer_tab(data: dict[str, Any]) -> None:
    """Render per-commit prioritized test queue, plain-English reasons, and region localization."""
    test_df = data["dataset"]
    failing_cids = (
        test_df[(test_df["split"] == "test") & (test_df["commit_num_failed"] > 0)]["change_id"]
        .unique()
        .tolist()
    )
    selected_cid = st.selectbox("Select Failing Held-Out Commit", failing_cids)

    mutant_lookup = {m["change_id"]: m for m in data["mutant_manifest"]["mutants"]}
    mut_info = mutant_lookup.get(selected_cid, {})
    if mut_info:
        mut = mut_info["mutations"][0]
        st.markdown(
            f"**True Mutated Region:** `{mut['region']}` (line `{mut['line_no']}`, `{mut['op_type']}`)"
        )
        st.code(f"- {mut['before'].strip()}\n+ {mut['after'].strip()}", language="verilog")

    preds = data["predictions"]
    commit_preds = preds[preds["change_id"] == selected_cid].copy()
    exps = data["explanations"]
    commit_exps = exps[exps["change_id"] == selected_cid][["test_id", "rank", "explanation", "top_drivers"]]

    merged = commit_preds.merge(commit_exps, on="test_id", how="left").sort_values("rank")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Default Order (1st Fail)", f"Run #{_first_fail_rank(commit_preds, None)}")
    c2.metric("Recent-Fail Baseline", f"Run #{_first_fail_rank(commit_preds, 'base_recent_score')}")
    c3.metric("Coverage Heuristic", f"Run #{_first_fail_rank(commit_preds, 'base_cov_score')}")
    c4.metric("LightGBM Ranker", f"Run #{_first_fail_rank(commit_preds, 'lgbm_score')}")

    st.subheader("Prioritized Regression Queue & Plain-English Reasons (Top 10)")
    commit_rows = test_df[test_df["change_id"] == selected_cid]
    if "edited_line_uncovered" in commit_rows.columns and int(commit_rows["edited_line_uncovered"].max()) == 1:
        st.warning("no test executes the edited line, so this ranking is generic")

    display = merged[["rank", "test_id", "failed", "runtime_s", "lgbm_score", "explanation"]].copy()
    display["status"] = display["failed"].map({1: "FAIL", 0: "PASS"})
    display["explanation"] = display.apply(
        lambda r: str(r["explanation"]) if int(r["rank"]) <= 10 and pd.notna(r["explanation"]) else "",
        axis=1,
    )
    st.dataframe(
        display[["rank", "test_id", "status", "runtime_s", "lgbm_score", "explanation"]],
        width="stretch",
        hide_index=True,
    )

    st.subheader("Suspected RTL Regions (Ochiai Localization)")
    ranked_regions = explain_mod.localize_regions_for_commit(commit_rows, data["baseline_cov"])
    reg_df = pd.DataFrame(ranked_regions, columns=["rtl_region", "ochiai_score"]).set_index("rtl_region")
    st.bar_chart(reg_df, width="stretch")


def render_clustering_tab(data: dict[str, Any]) -> None:
    """Render predicted failure-log clusters vs. true root causes on multi-bug commits."""
    clusters = data["clusters"]
    cids = sorted(clusters["change_id"].unique().tolist())
    selected_cid = st.selectbox("Select Multi-Bug Commit", cids)

    sub = clusters[clusters["change_id"] == selected_cid].copy()
    mutant_lookup = {m["change_id"]: m for m in data["mutant_manifest"]["mutants"]}
    mut_info = mutant_lookup.get(selected_cid, {})

    st.markdown(
        f"**Injected Bugs:** `{', '.join(mut_info.get('bug_ids', []))}` | "
        f"**Regions:** `{', '.join(mut_info.get('changed_regions', []))}` | "
        f"**Commit ARI (`signature_plus_coverage`):** `{sub['commit_ari'].iloc[0]:.3f}`"
    )
    st.dataframe(
        sub[["test_id", "pred_cluster", "true_bug_id", "failure_signature", "raw_error"]].sort_values("pred_cluster"),
        width="stretch",
        hide_index=True,
    )


def main() -> None:
    """Run the Streamlit predictive-verification dashboard."""
    st.set_page_config(page_title="Predictive Chip Verification", layout="wide")
    st.title("AI-Powered Predictive Verification Platform")

    data = load_artifacts()
    mf = data["manifest"]
    st.caption(
        f"Target: PicoRV32 (`{mf['rtl_pinned_commit'][:10]}`) | Seed: `{mf['seed']}` | "
        f"Dataset Rows: `{mf['dataset_rows']}` | LightGBM `{mf['packages']['lightgbm']}` | 100% Local"
    )

    tab1, tab2, tab3 = st.tabs(["Benchmarks & CIs", "Test Ranker & Explanations", "Multi-Bug Log Clusters"])
    with tab1:
        render_overview_tab(data)
    with tab2:
        render_commit_explorer_tab(data)
    with tab3:
        render_clustering_tab(data)


if __name__ == "__main__":
    main()
