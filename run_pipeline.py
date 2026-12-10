"""One-command reproducible pipeline for dataset, ranking, explainability, and clustering."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import pandas as pd
import sklearn

REPO_ROOT = Path(__file__).resolve().parent
ML_DIR = REPO_ROOT / "ml"
DEFAULT_DATA_DIR = REPO_ROOT / "data"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import cluster_logs  # noqa: E402
import dataset as ds_mod  # noqa: E402
import explain as explain_mod  # noqa: E402
import ranker as ranker_mod  # noqa: E402


def _git_head() -> str:
    """Return current local git HEAD short hash, or ``unknown`` if unavailable."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _run_simulation_stage(n_single: int, n_multi: int, workers: int, seed: int) -> None:
    """Invoke Verilator + cocotb simulation scripts using the active or .venv Python."""
    sim_py = REPO_ROOT / ".venv" / "bin" / "python.exe"
    py_exe = str(sim_py) if sim_py.exists() else sys.executable
    subprocess.run([py_exe, str(REPO_ROOT / "runner" / "run_regression.py"), "--baseline"], check=True, cwd=REPO_ROOT)
    subprocess.run(
        [
            py_exe,
            str(REPO_ROOT / "mutation" / "run_campaign.py"),
            "--n-single",
            str(n_single),
            "--n-multi",
            str(n_multi),
            "--workers",
            str(workers),
            "--seed",
            str(seed),
        ],
        check=True,
        cwd=REPO_ROOT,
    )


def run_all(
    seed: int = 42,
    train_frac: float = 0.6,
    with_sim: bool = False,
    n_single: int = 90,
    n_multi: int = 25,
    workers: int = 3,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """Execute the full predictive-verification ML pipeline and log metadata."""
    t0 = time.perf_counter()
    if with_sim:
        print("[1/5] Running Verilator baseline and mutation campaign...")
        _run_simulation_stage(n_single=n_single, n_multi=n_multi, workers=workers, seed=seed)

    print("[2/5] Building leakage-safe Parquet datasets...")
    df, fail_df = ds_mod.build_datasets(data_dir=data_dir, train_frac=train_frac, order_seed=seed)

    print("[3/5] Training LightGBM ranker and comparing against baselines...")
    comparison, model = ranker_mod.run_training_and_eval(data_dir=data_dir, seed=seed)

    print("[4/5] Generating TreeSHAP explanations and evaluating bug localization...")
    test_df = df[df["split"] == "test"].copy()
    bundle = {"model": model, "features": list(ranker_mod.FEATURE_COLS), "seed": seed}
    exp_df = explain_mod.explain_rankings(test_df, bundle)
    exp_df.to_parquet(data_dir / "test_explanations.parquet", index=False)

    baseline_cov = json.loads((data_dir / "baseline_coverage.json").read_text(encoding="utf-8"))
    loc_df = explain_mod.evaluate_localization(test_df, baseline_cov)
    loc_df.to_csv(data_dir / "localization_eval.csv", index=False)

    print("[5/5] Running multi-bug failure-log clustering evaluation...")
    clust_all, clusters_df = cluster_logs.evaluate_clustering(fail_df, unambiguous_only=False)
    clust_clean, _ = cluster_logs.evaluate_clustering(fail_df, unambiguous_only=True)
    clust_all.to_csv(data_dir / "clustering_comparison.csv", index=False)
    clust_clean.to_csv(data_dir / "clustering_comparison_unambiguous.csv", index=False)
    if not clusters_df.empty:
        clusters_df.to_parquet(data_dir / "multi_bug_clusters.parquet", index=False)

    elapsed = round(time.perf_counter() - t0, 2)
    manifest: dict[str, Any] = {
        "seed": seed,
        "train_frac": train_frac,
        "git_commit": _git_head(),
        "rtl_pinned_commit": "ef203c2b0a3fb793280f5114941416c425c5b461",
        "python_version": platform.python_version(),
        "packages": {
            "lightgbm": lgb.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "elapsed_s": elapsed,
        "dataset_rows": len(df),
        "failures_rows": len(fail_df),
    }
    (data_dir / "pipeline_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Pipeline finished in {elapsed}s. Metadata saved to data/pipeline_manifest.json.")
    return manifest


def main() -> None:
    """CLI entry point to reproduce dataset, models, and metrics in one command."""
    parser = argparse.ArgumentParser(description="Reproduce full predictive-verification pipeline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--with-sim", action="store_true", help="Also rerun Verilator simulations.")
    parser.add_argument("--n-single", type=int, default=90)
    parser.add_argument("--n-multi", type=int, default=25)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    run_all(
        seed=args.seed,
        train_frac=args.train_frac,
        with_sim=args.with_sim,
        n_single=args.n_single,
        n_multi=args.n_multi,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
