"""Evaluate holdout mutated RTL files through cocotb and score the saved LightGBM ranker."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "ml"
RUNNER_DIR = REPO_ROOT / "runner"
TESTS_DIR = REPO_ROOT / "tests"
DEFAULT_DATA_DIR = REPO_ROOT / "data"
BASE_RTL = REPO_ROOT / "rtl" / "picorv32" / "picorv32.v"

DEFAULT_HOLDOUT_CANDIDATES: tuple[Path, ...] = (
    REPO_ROOT / "mutated_rtl",
    DEFAULT_DATA_DIR / "mutated_rtl",
    Path(r"C:\Users\riddh\Downloads\holdout_test_set\holdout_test_set\mutated_rtl"),
)

for _p in (str(ML_DIR), str(RUNNER_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))


def resolve_rtl_dir(explicit_dir: Path | None) -> Path:
    """Locate the directory containing the 45 holdout ``.v`` files."""
    if explicit_dir is not None:
        return explicit_dir
    for cand in DEFAULT_HOLDOUT_CANDIDATES:
        if cand.is_dir():
            return cand
    raise FileNotFoundError("Could not locate mutated_rtl directory; pass --rtl-dir explicitly.")


def _sha256_bytes(data: bytes) -> str:
    """Return hex SHA256 digest for normalized line endings of a Verilog file."""
    norm = b"\n".join(data.decode("utf-8", errors="replace").encode("utf-8").splitlines())
    return hashlib.sha256(norm).hexdigest()


def _diff_changed_lines(base_lines: list[str], rtl_lines: list[str]) -> list[int]:
    """Return 1-based line numbers where ``rtl_lines`` differs from ``base_lines``."""
    max_len = max(len(base_lines), len(rtl_lines))
    changed: list[int] = []
    for idx in range(max_len):
        old_l = base_lines[idx] if idx < len(base_lines) else ""
        new_l = rtl_lines[idx] if idx < len(rtl_lines) else ""
        if old_l != new_l:
            changed.append(idx + 1)
    return changed


def _run_holdout_worker(task: tuple[str, str, tuple[int, ...], str]) -> dict[str, Any]:
    """Compile one holdout RTL file once and run all ``seeds`` against the cocotb suite."""
    bug_id, rtl_path_str, seeds, out_runs_str = task
    import run_regression as reg
    import tb_helpers

    rtl_path = Path(rtl_path_str)
    runs_dir = Path(out_runs_str)
    runs_dir.mkdir(parents=True, exist_ok=True)

    if all((runs_dir / f"{bug_id}_seed{s}.json").exists() for s in seeds):
        first = json.loads((runs_dir / f"{bug_id}_seed{seeds[0]}.json").read_text(encoding="utf-8"))
        return {
            "change_id": bug_id,
            "rtl_file": str(rtl_path),
            "skipped": True,
            "num_failed": first["num_failed"],
            "wall_time_s": 0.0,
        }

    t0 = time.perf_counter()
    test_names = reg.discover_test_names()
    verilator_ver = reg._get_verilator_version()

    with tempfile.TemporaryDirectory(prefix=f"holdout_{bug_id}_") as tmp_dir:
        work_dir = Path(tmp_dir)
        build_dir = work_dir / "sim_build"
        build_ok = True
        build_err = ""
        try:
            tb_helpers.build_picorv32(
                build_dir=build_dir,
                rtl_path=rtl_path,
                coverage=False,
                always=True,
            )
        except Exception as exc:
            build_ok = False
            build_err = str(exc)

        first_num_failed = 0
        for idx, seed in enumerate(seeds):
            out_json = runs_dir / f"{bug_id}_seed{seed}.json"
            if out_json.exists():
                if idx == 0:
                    first_num_failed = int(json.loads(out_json.read_text(encoding="utf-8"))["num_failed"])
                continue

            if not build_ok:
                records = [
                    {
                        "test_id": name,
                        "passed": False,
                        "failed": 1,
                        "runtime_s": 0.0,
                        "sim_time_ns": 0.0,
                        "failure_category": "build_error",
                        "failure_signature": "verilator_build_error",
                        "raw_error": build_err[:500],
                    }
                    for name in test_names
                ]
                log_text = build_err
            else:
                xml_path = work_dir / f"results_seed{seed}.xml"
                log_path = work_dir / f"sim_seed{seed}.log"
                log_text, _ = reg._run_batch(
                    build_dir=build_dir,
                    results_xml=xml_path,
                    log_path=log_path,
                    seed=seed,
                )
                if xml_path.exists():
                    records = reg.parse_results_xml(xml_path, log_text)
                else:
                    records = [
                        {
                            "test_id": name,
                            "passed": False,
                            "failed": 1,
                            "runtime_s": 0.0,
                            "sim_time_ns": 0.0,
                            "failure_category": "env_error",
                            "failure_signature": "missing_results_xml",
                            "raw_error": log_text[-500:],
                        }
                        for name in test_names
                    ]

            n_fail = sum(r["failed"] for r in records)
            if idx == 0:
                first_num_failed = n_fail
            payload = {
                "change_id": bug_id,
                "seed": seed,
                "rtl_path": str(rtl_path),
                "verilator_version": verilator_ver,
                "num_tests": len(records),
                "num_failed": n_fail,
                "results": records,
            }
            out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "change_id": bug_id,
        "rtl_file": str(rtl_path),
        "skipped": False,
        "num_failed": first_num_failed,
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }


def run_holdout_simulations(
    rtl_dir: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    seeds: tuple[int, ...] = (42, 101),
    workers: int = 4,
) -> dict[str, Any]:
    """Run every ``.v`` file in ``rtl_dir`` through Verilator + cocotb and record outcomes."""
    import coverage as cov_mod

    rtl_files = sorted(rtl_dir.glob("*.v"))
    base_lines = BASE_RTL.read_text(encoding="utf-8", errors="replace").splitlines()
    runs_dir = data_dir / "holdout_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(p.stem, str(p), seeds, str(runs_dir)) for p in rtl_files]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_holdout_worker, task): task[0] for task in tasks}
        for idx, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            tag = "cached" if res["skipped"] else f"{res['wall_time_s']}s"
            print(f"[{idx:02d}/{len(tasks)}] {res['change_id']}: num_failed={res['num_failed']} ({tag})", flush=True)

    # Record static metadata + sha256 hashes + aggregated ground-truth outcomes
    gt_entries: dict[str, Any] = {}
    sha_to_id: dict[str, str] = {}
    for p in rtl_files:
        bid = p.stem
        raw = p.read_bytes()
        digest = _sha256_bytes(raw)
        lines = raw.decode("utf-8", errors="replace").splitlines()
        changed_lines = _diff_changed_lines(base_lines, lines)
        changed_regions = sorted({cov_mod.line_to_region(ln) for ln in changed_lines})

        per_test: dict[str, list[dict[str, Any]]] = {}
        for s in seeds:
            run_data = json.loads((runs_dir / f"{bid}_seed{s}.json").read_text(encoding="utf-8"))
            for rec in run_data["results"]:
                per_test.setdefault(rec["test_id"], []).append(rec)

        test_outcomes: dict[str, dict[str, Any]] = {}
        for tid, items in per_test.items():
            fails = [int(x["failed"]) for x in items]
            rts = [float(x["runtime_s"]) for x in items]
            test_outcomes[tid] = {
                "failed": int(any(fails)),
                "runtime_s": sum(rts) / len(rts),
                "flaky": int(min(fails) != max(fails)),
            }

        gt_entries[bid] = {
            "change_id": bid,
            "filename": p.name,
            "sha256": digest,
            "changed_lines": changed_lines,
            "changed_regions": changed_regions,
            "num_failed": sum(v["failed"] for v in test_outcomes.values()),
            "failing_tests": sorted(t for t, v in test_outcomes.items() if v["failed"]),
            "test_outcomes": test_outcomes,
        }
        sha_to_id[digest] = bid

    gt_bundle = {
        "rtl_dir": str(rtl_dir),
        "seeds": list(seeds),
        "num_files": len(rtl_files),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sha_to_id": sha_to_id,
        "entries": gt_entries,
    }
    (data_dir / "holdout_ground_truth.json").write_text(json.dumps(gt_bundle, indent=2), encoding="utf-8")
    return gt_bundle


def score_holdout_set(
    data_dir: Path = DEFAULT_DATA_DIR,
    rtl_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build holdout features without training/tuning and evaluate ranking metrics with CIs."""
    import pandas as pd

    import baselines
    import coverage as cov_mod
    import features as feat_mod

    gt_bundle = json.loads((data_dir / "holdout_ground_truth.json").read_text(encoding="utf-8"))
    with open(data_dir / "ranker_model.pkl", "rb") as f:
        bundle = pickle.load(f)

    baseline_cov = json.loads((data_dir / "baseline_coverage.json").read_text(encoding="utf-8"))
    dataset_df = pd.read_parquet(data_dir / "dataset.parquet")
    cov_ctx = feat_mod.CoverageContext.from_disk(baseline_cov)

    singles = dataset_df[dataset_df["split"].isin(["train", "test"])].sort_values("commit_order")
    latest = singles.groupby("test_id", sort=False).last()
    hist_by_test = {
        str(tid): {
            "hist_fail_rate": float(r["hist_fail_rate"]),
            "hist_recent5_fail_rate": float(r["hist_recent5_fail_rate"]),
            "hist_runs_since_last_fail": float(r["hist_runs_since_last_fail"]),
            "hist_same_region_fail_rate": float(r["hist_same_region_fail_rate"]),
            "hist_mean_runtime_s": float(r["hist_mean_runtime_s"]),
        }
        for tid, r in latest.iterrows()
    }

    resolved_rtl_dir = Path(gt_bundle["rtl_dir"]) if rtl_dir is None else rtl_dir
    rows: list[dict[str, Any]] = []
    uncaught_bugs: list[dict[str, Any]] = []

    for order_idx, (bid, info) in enumerate(sorted(gt_bundle["entries"].items()), start=1):
        changed_lines = set(info["changed_lines"])
        changed_regions = set(info["changed_regions"])
        rtl_file = resolved_rtl_dir / info["filename"]
        new_lines = rtl_file.read_text(encoding="utf-8", errors="replace").splitlines() if rtl_file.exists() else None
        commit_meta = cov_ctx.build_commit_metadata(changed_lines, new_lines=new_lines)

        n_failed = int(info["num_failed"])
        if n_failed == 0:
            uncaught_bugs.append(
                {
                    "change_id": bid,
                    "filename": info["filename"],
                    "changed_lines": info["changed_lines"],
                    "changed_regions": info["changed_regions"],
                    "edited_line_uncovered": int(commit_meta["edited_line_uncovered"]),
                    "edited_signals": sorted(commit_meta["edited_signals"]),
                }
            )

        for tid, outcome in info["test_outcomes"].items():
            h = hist_by_test[tid]
            dyn_feats = cov_ctx.test_feature_dict(tid, changed_regions, commit_meta)
            rows.append(
                {
                    "commit_order": order_idx,
                    "change_id": bid,
                    "test_id": tid,
                    "failed": int(outcome["failed"]),
                    "commit_num_failed": n_failed,
                    "runtime_s": float(outcome["runtime_s"]),
                    "diff_size": len(changed_lines),
                    "changed_regions_str": ",".join(sorted(changed_regions)),
                    **h,
                    **dyn_feats,
                }
            )

    hold_df = pd.DataFrame(rows)
    model = bundle["model"]
    features = bundle["features"]
    hold_df["lgbm_score"] = model.predict(hold_df[features].to_numpy(dtype=float))

    caught_df = hold_df[hold_df["commit_num_failed"] > 0].copy()
    base_cmp = baselines.evaluate_all_baselines(caught_df)
    ml_rows = baselines.summarize_method(caught_df, caught_df["lgbm_score"], "lgbm_ranker", seed=seed)
    cmp_df = pd.concat([base_cmp, pd.DataFrame(ml_rows)], ignore_index=True)

    paired_df = pd.DataFrame(
        baselines.paired_comparison(
            caught_df,
            caught_df["lgbm_score"],
            baselines.score_changed_region_coverage(caught_df),
            name_a="lgbm_ranker",
            name_b="changed_region_cov",
            seed=seed,
        )
    )

    cmp_df.to_csv(data_dir / "holdout_comparison.csv", index=False)
    paired_df.to_csv(data_dir / "holdout_paired.csv", index=False)
    hold_df.to_parquet(data_dir / "holdout_predictions.parquet", index=False)

    summary = {
        "total_files": len(gt_bundle["entries"]),
        "caught_commits": int(caught_df["change_id"].nunique()),
        "uncaught_commits": len(uncaught_bugs),
        "uncaught_bugs": uncaught_bugs,
    }
    (data_dir / "holdout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"comparison": cmp_df, "paired": paired_df, "summary": summary}


def main() -> None:
    """CLI entrypoint for holdout Verilator simulation and/or ranker scoring."""
    parser = argparse.ArgumentParser(description="Run and score the 45-file mutated_rtl holdout set.")
    parser.add_argument("--rtl-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sim-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.score_only:
        rtl_dir = resolve_rtl_dir(args.rtl_dir)
        run_holdout_simulations(rtl_dir=rtl_dir, workers=args.workers)

    if not args.sim_only:
        res = score_holdout_set(rtl_dir=args.rtl_dir, seed=args.seed)
        print(
            f"\nHoldout summary: total={res['summary']['total_files']}, "
            f"caught={res['summary']['caught_commits']}, uncaught={res['summary']['uncaught_commits']}"
        )
        for subset in ("all", "focused", "broad"):
            sub = res["comparison"][res["comparison"]["subset"] == subset]
            if not sub.empty:
                print(f"\n=== Holdout Ranking Comparison ({subset}) ===")
                print(sub.to_string(index=False))
        print("\n=== Holdout Paired Comparison: lgbm_ranker vs changed_region_cov ===")
        print(res["paired"].to_string(index=False))
        print("\n=== Uncaught Bugs (0 failing tests in cocotb suite) ===")
        for u in res["summary"]["uncaught_bugs"]:
            print(f"  {u['change_id']} ({u['filename']}): lines={u['changed_lines']}, region={u['changed_regions']}, uncovered_by_suite={bool(u['edited_line_uncovered'])}")


if __name__ == "__main__":
    main()
