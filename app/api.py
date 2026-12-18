"""Local FastAPI backend for live model checking on uploaded CSV or Verilog files."""

from __future__ import annotations

import functools
import hashlib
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
import explain as explain_mod  # noqa: E402
import features as feat_mod  # noqa: E402

UNCOVERED_WARNING = "no test executes the edited line, so this ranking is generic"

app = FastAPI(title="Predictive Verification Model Checker API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sha256_normalized(raw: bytes) -> str:
    """Return hex SHA256 digest of line-ending-normalized file bytes."""
    norm = b"\n".join(raw.decode("utf-8", errors="replace").encode("utf-8").splitlines())
    return hashlib.sha256(norm).hexdigest()


def _build_ground_truth_index(data_dir: Path = DATA_DIR) -> dict[str, dict[str, Any]]:
    """Index recorded cocotb ground truth by SHA256 and filename for holdout & campaign RTL files."""
    by_sha: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}

    holdout_gt = data_dir / "holdout_ground_truth.json"
    if holdout_gt.exists():
        bundle = json.loads(holdout_gt.read_text(encoding="utf-8"))
        for bid, entry in bundle.get("entries", {}).items():
            outcomes = {tid: int(v["failed"]) for tid, v in entry.get("test_outcomes", {}).items()}
            rec = {"change_id": bid, "outcomes": outcomes, "num_failed": sum(outcomes.values())}
            if entry.get("sha256"):
                by_sha[entry["sha256"]] = rec
            if entry.get("filename"):
                by_name[entry["filename"].lower()] = rec

    manifest_path = data_dir / "mutants" / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for m in manifest.get("mutants", []):
            cid = m["change_id"]
            rtl_path = REPO_ROOT / m["rtl_file"]
            run_path = data_dir / "runs" / f"{cid}_seed42.json"
            if not rtl_path.exists() or not run_path.exists():
                continue
            run_data = json.loads(run_path.read_text(encoding="utf-8"))
            outcomes = {r["test_id"]: int(r["failed"]) for r in run_data.get("results", [])}
            rec = {"change_id": cid, "outcomes": outcomes, "num_failed": sum(outcomes.values())}
            digest = _sha256_normalized(rtl_path.read_bytes())
            by_sha.setdefault(digest, rec)
            by_name.setdefault(rtl_path.name.lower(), rec)

    return {"by_sha": by_sha, "by_name": by_name}


@functools.lru_cache(maxsize=1)
def _load_state() -> dict[str, Any]:
    """Load trained LightGBM bundle, baseline coverage context, history, and ground-truth map."""
    with open(DATA_DIR / "ranker_model.pkl", "rb") as f:
        bundle = pickle.load(f)
    baseline_cov = json.loads((DATA_DIR / "baseline_coverage.json").read_text(encoding="utf-8"))
    dataset_df = pd.read_parquet(DATA_DIR / "dataset.parquet")
    base_lines = BASE_RTL.read_text(encoding="utf-8").splitlines()
    cov_ctx = feat_mod.CoverageContext(
        baseline_cov=baseline_cov,
        base_lines=base_lines,
        test_instrs=feat_mod.extract_test_instructions(),
    )
    return {
        "bundle": bundle,
        "baseline_cov": baseline_cov,
        "cov_ctx": cov_ctx,
        "dataset": dataset_df,
        "base_lines": base_lines,
        "gt_index": _build_ground_truth_index(DATA_DIR),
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


def _score_and_explain(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    *,
    has_ground_truth: bool,
) -> dict[str, Any]:
    """Score ``df`` with the trained LightGBM ranker and build Top-10 plain-English results."""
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
            reg for reg in feat_mod.ACTIVE_REGIONS
            if f"diff_reg_{reg}" in work.columns and work[f"diff_reg_{reg}"].max() > 0
        ]
        work["changed_regions_str"] = ",".join(touched) if touched else "unknown"

    for col in bundle["features"]:
        if col not in work.columns:
            work[col] = 0.0

    exp_df = explain_mod.explain_rankings(work, bundle, top_k_reasons=2, max_reason_rank=10)
    gt_num_failed = int(exp_df["failed"].sum()) if has_ground_truth else 0
    first_fail_rank = None
    if has_ground_truth and gt_num_failed > 0:
        fails = exp_df.index[exp_df["failed"] == 1].tolist()
        first_fail_rank = int(fails[0] + 1) if fails else None

    uncovered = bool(
        "edited_line_uncovered" in work.columns and int(work["edited_line_uncovered"].max()) == 1
    )

    rows = [
        {
            "rank": int(r["rank"]),
            "change_id": str(r["change_id"]),
            "test_id": str(r["test_id"]),
            "score": round(float(r["lgbm_score"]), 4),
            "failed": int(r["failed"]) if has_ground_truth else None,
            "explanation": str(r["explanation"]) if int(r["rank"]) <= 10 else "",
        }
        for _, r in exp_df.iterrows()
    ]
    return {
        "num_rows": len(rows),
        "has_ground_truth": has_ground_truth,
        "ground_truth_num_failed": gt_num_failed if has_ground_truth else None,
        "first_fail_rank": first_fail_rank,
        "edited_line_uncovered": uncovered,
        "uncovered_warning": UNCOVERED_WARNING if uncovered else "",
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
        "holdout_gt_loaded": len(state["gt_index"]["by_sha"]) > 0,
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
def check_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """Score an uploaded CSV of test rows with the trained LightGBM ranker."""
    raw = file.file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    if df.empty or "test_id" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must be non-empty and include a 'test_id' column.")

    state = _load_state()
    has_gt = "failed" in df.columns and df["failed"].notna().any()
    result = _score_and_explain(df, state["bundle"], has_ground_truth=bool(has_gt))
    result["source"] = f"csv:{file.filename}"
    return result


@app.post("/api/check-verilog")
def check_verilog(file: UploadFile = File(...)) -> dict[str, Any]:
    """Diff an uploaded Verilog file against baseline PicoRV32 and rank tests to run."""
    raw = file.file.read()
    new_lines = raw.decode("utf-8", errors="replace").splitlines()
    state = _load_state()
    base_lines: list[str] = state["base_lines"]
    cov_ctx: feat_mod.CoverageContext = state["cov_ctx"]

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
        if cov_mod.line_to_region(ln) in feat_mod.ACTIVE_REGIONS
    }
    if not changed_regions:
        changed_regions = {cov_mod.line_to_region(ln) for ln in changed_lines}

    commit_meta = cov_ctx.build_commit_metadata(changed_lines, new_lines=new_lines)
    history = _latest_history_by_test(state["dataset"])

    digest = _sha256_normalized(raw)
    fname_lower = Path(file.filename or "").name.lower()
    gt_rec = state["gt_index"]["by_sha"].get(digest) or state["gt_index"]["by_name"].get(fname_lower)
    gt_outcomes: dict[str, int] = gt_rec["outcomes"] if gt_rec else {}

    rows: list[dict[str, Any]] = []
    for test_id in state["baseline_cov"]:
        hist = history.get(test_id, {})
        dyn_feats = cov_ctx.test_feature_dict(test_id, changed_regions, commit_meta)
        row: dict[str, Any] = {
            "change_id": file.filename or "uploaded.v",
            "test_id": test_id,
            "failed": gt_outcomes.get(test_id, 0),
            "diff_size": len(changed_lines),
            "hist_fail_rate": hist.get("hist_fail_rate", 0.0),
            "hist_recent5_fail_rate": hist.get("hist_recent5_fail_rate", 0.0),
            "hist_runs_since_last_fail": hist.get("hist_runs_since_last_fail", 1.0),
            "hist_same_region_fail_rate": hist.get("hist_same_region_fail_rate", 0.0),
            "hist_mean_runtime_s": hist.get("hist_mean_runtime_s", 0.01),
            "changed_regions_str": ",".join(sorted(changed_regions)),
            **dyn_feats,
        }
        rows.append(row)

    result = _score_and_explain(pd.DataFrame(rows), state["bundle"], has_ground_truth=bool(gt_rec))
    result["source"] = f"verilog:{file.filename}"
    result["changed_lines"] = sorted(changed_lines)[:20]
    result["edited_signals"] = sorted(commit_meta["edited_signals"])
    return result
