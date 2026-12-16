"""Local FastAPI backend for live model checking on uploaded CSV or Verilog files."""

from __future__ import annotations

import functools
import io
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "ml"
RUNNER_DIR = REPO_ROOT / "runner"
DATA_DIR = REPO_ROOT / "data"
BASE_RTL = REPO_ROOT / "rtl" / "picorv32" / "picorv32.v"

for _p in (str(ML_DIR), str(RUNNER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import coverage as cov_mod  # noqa: E402
import dataset as ds_mod  # noqa: E402
import explain as explain_mod  # noqa: E402
import ranker as ranker_mod  # noqa: E402

app = FastAPI(title="Predictive Verification Model Checker API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@functools.lru_cache(maxsize=1)
def _load_state() -> dict[str, Any]:
    """Load trained LightGBM bundle, baseline coverage, and latest history snapshot."""
    with open(DATA_DIR / "ranker_model.pkl", "rb") as f:
        bundle = pickle.load(f)
    baseline_cov = json.loads((DATA_DIR / "baseline_coverage.json").read_text(encoding="utf-8"))
    dataset_df = pd.read_parquet(DATA_DIR / "dataset.parquet")
    base_lines = BASE_RTL.read_text(encoding="utf-8").splitlines()
    return {
        "bundle": bundle,
        "baseline_cov": baseline_cov,
        "dataset": dataset_df,
        "base_lines": base_lines,
    }


def _latest_history_by_test(dataset_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return the most recent past history stats per ``test_id`` from ``dataset.parquet``."""
    singles = dataset_df[dataset_df["split"].isin(["train", "test"])].sort_values("commit_order")
    latest = singles.groupby("test_id", sort=False).last()
    out: dict[str, dict[str, float]] = {}
    for tid, row in latest.iterrows():
        out[str(tid)] = {
            "hist_fail_rate": float(row["hist_fail_rate"]),
            "hist_recent5_fail_rate": float(row["hist_recent5_fail_rate"]),
            "hist_runs_since_last_fail": float(row["hist_runs_since_last_fail"]),
            "hist_same_region_fail_rate": float(row["hist_same_region_fail_rate"]),
            "hist_mean_runtime_s": float(row["hist_mean_runtime_s"]),
        }
    return out


def _score_and_explain(df: pd.DataFrame, bundle: dict[str, Any]) -> dict[str, Any]:
    """Score ``df`` with the trained LightGBM ranker and build plain-English results."""
    work = df.copy()
    if "commit_order" not in work.columns:
        work["commit_order"] = 1
    if "change_id" not in work.columns:
        work["change_id"] = "uploaded_change"
    if "failed" not in work.columns:
        work["failed"] = 0
    if "commit_num_failed" not in work.columns:
        work["commit_num_failed"] = int(work["failed"].sum())
    if "changed_regions_str" not in work.columns:
        touched = [
            reg for reg in ds_mod.ACTIVE_REGIONS
            if f"diff_reg_{reg}" in work.columns and work[f"diff_reg_{reg}"].max() > 0
        ]
        work["changed_regions_str"] = ",".join(touched) if touched else "unknown"

    for col in bundle["features"]:
        if col not in work.columns:
            work[col] = 0.0

    exp_df = explain_mod.explain_rankings(work, bundle, top_k_reasons=2)
    has_ground_truth = "failed" in df.columns and int(df["failed"].sum()) > 0
    first_fail_rank = None
    if has_ground_truth:
        fails = exp_df.index[exp_df["failed"] == 1].tolist()
        first_fail_rank = int(fails[0] + 1) if fails else None

    rows = [
        {
            "rank": int(r["rank"]),
            "change_id": str(r["change_id"]),
            "test_id": str(r["test_id"]),
            "score": round(float(r["lgbm_score"]), 4),
            "failed": int(r["failed"]) if has_ground_truth else None,
            "explanation": str(r["explanation"]),
        }
        for _, r in exp_df.iterrows()
    ]
    return {
        "num_rows": len(rows),
        "has_ground_truth": has_ground_truth,
        "first_fail_rank": first_fail_rank,
        "changed_regions": str(work["changed_regions_str"].iloc[0]),
        "predictions": rows,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return model readiness and expected feature list."""
    state = _load_state()
    return {
        "status": "ok",
        "num_features": len(state["bundle"]["features"]),
        "features": state["bundle"]["features"],
    }


@app.get("/api/sample-csv", response_class=PlainTextResponse)
def sample_csv() -> str:
    """Return one held-out commit's 49 test rows as a downloadable sample CSV."""
    state = _load_state()
    df = state["dataset"]
    sample_cid = df[(df["split"] == "test") & (df["commit_num_failed"] > 0)]["change_id"].iloc[0]
    cols = ["change_id", "test_id", "failed", "changed_regions_str", *state["bundle"]["features"]]
    sub = df[df["change_id"] == sample_cid][cols]
    return sub.to_csv(index=False)


@app.post("/api/check-csv")
async def check_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """Score an uploaded CSV of test rows with the trained LightGBM ranker."""
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    if df.empty or "test_id" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must be non-empty and include a 'test_id' column.")

    state = _load_state()
    result = _score_and_explain(df, state["bundle"])
    result["source"] = f"csv:{file.filename}"
    return result


@app.post("/api/check-verilog")
async def check_verilog(file: UploadFile = File(...)) -> dict[str, Any]:
    """Diff an uploaded Verilog file against baseline PicoRV32 and rank tests to run."""
    raw = await file.read()
    new_lines = raw.decode("utf-8", errors="replace").splitlines()
    state = _load_state()
    base_lines: list[str] = state["base_lines"]

    max_len = max(len(base_lines), len(new_lines))
    changed_lines: set[int] = set()
    for idx in range(max_len):
        old_l = base_lines[idx] if idx < len(base_lines) else ""
        new_l = new_lines[idx] if idx < len(new_lines) else ""
        if old_l != new_l:
            changed_lines.add(idx + 1)

    if not changed_lines:
        raise HTTPException(status_code=400, detail="Uploaded Verilog file is identical to baseline picorv32.v.")

    changed_regions = {
        cov_mod.line_to_region(ln)
        for ln in changed_lines
        if cov_mod.line_to_region(ln) in ds_mod.ACTIVE_REGIONS
    }
    if not changed_regions:
        changed_regions = {cov_mod.line_to_region(ln) for ln in changed_lines}

    baseline_cov = state["baseline_cov"]
    history = _latest_history_by_test(state["dataset"])

    rows: list[dict[str, Any]] = []
    for test_id, cov_info in baseline_cov.items():
        cov_lines = set(cov_info.get("covered_lines", []))
        reg_cov = cov_info["regions"]
        line_hits = len(cov_lines & changed_lines)
        changed_cov_vals = [reg_cov.get(r, 0.0) for r in changed_regions if r in reg_cov]
        hist = history.get(test_id, {})
        row: dict[str, Any] = {
            "change_id": file.filename or "uploaded.v",
            "test_id": test_id,
            "diff_size": len(changed_lines),
            "touches_changed_line": int(line_hits > 0),
            "changed_lines_hit_count": line_hits,
            "changed_region_cov_sum": sum(changed_cov_vals),
            "changed_region_cov_max": max(changed_cov_vals) if changed_cov_vals else 0.0,
            "changed_region_cov_mean": sum(changed_cov_vals) / len(changed_cov_vals) if changed_cov_vals else 0.0,
            "baseline_lines_covered": len(cov_lines),
            "hist_fail_rate": hist.get("hist_fail_rate", 0.0),
            "hist_recent5_fail_rate": hist.get("hist_recent5_fail_rate", 0.0),
            "hist_runs_since_last_fail": hist.get("hist_runs_since_last_fail", 1.0),
            "hist_same_region_fail_rate": hist.get("hist_same_region_fail_rate", 0.0),
            "hist_mean_runtime_s": hist.get("hist_mean_runtime_s", 0.01),
            "changed_regions_str": ",".join(sorted(changed_regions)),
        }
        for reg in ds_mod.ACTIVE_REGIONS:
            row[f"diff_reg_{reg}"] = int(reg in changed_regions)
            row[f"cov_reg_{reg}"] = float(reg_cov.get(reg, 0.0))
        rows.append(row)

    result = _score_and_explain(pd.DataFrame(rows), state["bundle"])
    result["source"] = f"verilog:{file.filename}"
    result["changed_lines"] = sorted(changed_lines)[:20]
    return result
