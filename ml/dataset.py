"""Leakage-safe dataset builder for test ranking and failure-log clustering."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO_ROOT / "runner"
DEFAULT_DATA_DIR = REPO_ROOT / "data"

if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

import coverage as cov_mod  # noqa: E402

ACTIVE_REGIONS: tuple[str, ...] = tuple(
    name
    for name, _, _ in cov_mod.PICORV32_REGIONS
    if name not in {"ports_and_pcpi", "formal_and_aux"}
)


def _op_group(op_type: str) -> str:
    """Map fine-grained mutation operator names to coarse categories."""
    if op_type.startswith("cond_"):
        return "cond"
    if op_type.startswith("logic_"):
        return "logic"
    if op_type.startswith("shift_"):
        return "shift"
    if op_type.startswith("arith_"):
        return "arith"
    if op_type.startswith("bit_"):
        return "bit"
    if op_type.startswith("reset_"):
        return "reset"
    return "const"


def _load_json(path: Path) -> Any:
    """Load and parse a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _aggregate_commit_runs(
    change_id: str,
    seeds: list[int],
    runs_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Aggregate per-test outcomes across ``seeds`` for a single commit."""
    per_test: dict[str, list[dict[str, Any]]] = {}
    for seed in seeds:
        run_path = runs_dir / f"{change_id}_seed{seed}.json"
        if not run_path.exists():
            continue
        run_data = _load_json(run_path)
        for rec in run_data["results"]:
            per_test.setdefault(rec["test_id"], []).append(rec)

    aggregated: dict[str, dict[str, Any]] = {}
    for test_id, items in per_test.items():
        fail_flags = [int(x["failed"]) for x in items]
        design_fails = [
            int(x["failed"] and x["failure_category"] == "design_bug")
            for x in items
        ]
        runtimes = [float(x["runtime_s"]) for x in items]
        first_fail = next((x for x in items if x["failed"]), items[0])
        aggregated[test_id] = {
            "failed": int(any(fail_flags)),
            "design_failed": int(any(design_fails)),
            "flaky": int(min(fail_flags) != max(fail_flags)),
            "runtime_s": sum(runtimes) / len(runtimes),
            "failure_category": first_fail["failure_category"],
            "failure_signature": first_fail["failure_signature"],
            "raw_error": first_fail["raw_error"],
        }
    return aggregated


def _resolve_multi_bug_cause(
    entry: dict[str, Any],
    test_id: str,
) -> str:
    """Resolve ground-truth bug ID for a failing test on a multi-bug commit."""
    bug_map: dict[str, list[str]] = entry.get("bug_test_map", {})
    matching = [bug_id for bug_id, tests in bug_map.items() if test_id in tests]
    if len(matching) == 1:
        return matching[0]
    if len(matching) > 1:
        return "shared_both_bugs"
    return "interaction_new"


def build_datasets(
    data_dir: Path = DEFAULT_DATA_DIR,
    train_frac: float = 0.6,
    order_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build leakage-safe ``dataset.parquet`` and ``failures.parquet`` tables."""
    manifest = _load_json(data_dir / "mutants" / "manifest.json")
    baseline_cov = _load_json(data_dir / "baseline_coverage.json")
    baseline_run = _load_json(data_dir / "runs" / "baseline_seed42.json")
    seeds: list[int] = manifest.get("seeds", [42, 101])
    runs_dir = data_dir / "runs"

    baseline_rt: dict[str, float] = {
        rec["test_id"]: float(rec["runtime_s"]) for rec in baseline_run["results"]
    }
    test_covered_lines: dict[str, set[int]] = {
        tid: set(info.get("covered_lines", [])) for tid, info in baseline_cov.items()
    }

    single_entries = [e for e in manifest["mutants"] if e["kind"] == "single_bug"]
    multi_entries = [e for e in manifest["mutants"] if e["kind"] == "multi_bug"]

    # Assign reproducible simulated chronological commit order across regions
    rng = random.Random(order_seed)
    ordered_singles = list(single_entries)
    rng.shuffle(ordered_singles)

    n_train = int(len(ordered_singles) * train_frac)

    # Past-only historical state (strictly updated AFTER emitting each commit's rows)
    past_fail_history: dict[str, list[int]] = {tid: [] for tid in baseline_cov}
    past_runtimes: dict[str, list[float]] = {
        tid: [baseline_rt.get(tid, 0.01)] for tid in baseline_cov
    }
    past_region_fails: dict[tuple[str, str], list[int]] = {}

    dataset_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    def _emit_commit(
        entry: dict[str, Any],
        commit_order: int,
        split_name: str,
        update_history: bool,
    ) -> None:
        cid = entry["change_id"]
        agg = _aggregate_commit_runs(cid, seeds=seeds, runs_dir=runs_dir)
        changed_lines = set(entry["changed_lines"])
        changed_regions = set(entry["changed_regions"])
        op_groups = {_op_group(m["op_type"]) for m in entry["mutations"]}
        total_failed = sum(v["design_failed"] for v in agg.values())

        for test_id, outcome in agg.items():
            cov_info = baseline_cov[test_id]
            reg_cov: dict[str, float] = cov_info["regions"]
            cov_lines = test_covered_lines[test_id]

            # Past-only stats computed strictly BEFORE seeing this commit's outcome
            hist_list = past_fail_history.get(test_id, [])
            hist_n = len(hist_list)
            hist_fail_rate = sum(hist_list) / hist_n if hist_n > 0 else 0.0
            recent5 = hist_list[-5:]
            hist_recent5_fail_rate = sum(recent5) / len(recent5) if recent5 else 0.0

            runs_since_fail = hist_n + 1
            for rev_idx, flag in enumerate(reversed(hist_list), start=1):
                if flag == 1:
                    runs_since_fail = rev_idx
                    break

            reg_hist: list[int] = []
            for reg in changed_regions:
                reg_hist.extend(past_region_fails.get((test_id, reg), []))
            hist_same_region_fail_rate = (
                sum(reg_hist) / len(reg_hist) if reg_hist else 0.0
            )

            rt_list = past_runtimes.get(test_id, [0.01])
            hist_mean_runtime = sum(rt_list) / len(rt_list)

            changed_cov_vals = [reg_cov.get(r, 0.0) for r in changed_regions]
            line_hits = len(cov_lines & changed_lines)

            row: dict[str, Any] = {
                "commit_order": commit_order,
                "split": split_name,
                "change_id": cid,
                "kind": entry["kind"],
                "test_id": test_id,
                "failed": outcome["design_failed"],
                "flaky": outcome["flaky"],
                "commit_num_failed": total_failed,
                "runtime_s": outcome["runtime_s"],
                "diff_size": int(entry["diff_size"]),
                "touches_changed_line": int(line_hits > 0),
                "changed_lines_hit_count": line_hits,
                "changed_region_cov_sum": sum(changed_cov_vals),
                "changed_region_cov_max": max(changed_cov_vals) if changed_cov_vals else 0.0,
                "changed_region_cov_mean": (
                    sum(changed_cov_vals) / len(changed_cov_vals) if changed_cov_vals else 0.0
                ),
                "baseline_lines_covered": len(cov_lines),
                "hist_fail_rate": hist_fail_rate,
                "hist_recent5_fail_rate": hist_recent5_fail_rate,
                "hist_runs_since_last_fail": runs_since_fail,
                "hist_same_region_fail_rate": hist_same_region_fail_rate,
                "hist_mean_runtime_s": hist_mean_runtime,
                "changed_regions_str": ",".join(sorted(changed_regions)),
            }
            for reg in ACTIVE_REGIONS:
                row[f"diff_reg_{reg}"] = int(reg in changed_regions)
                row[f"cov_reg_{reg}"] = float(reg_cov.get(reg, 0.0))
            for grp in ("cond", "logic", "shift", "arith", "bit", "reset", "const"):
                row[f"op_{grp}"] = int(grp in op_groups)

            dataset_rows.append(row)

            if outcome["failed"]:
                true_bug = (
                    entry["bug_ids"][0]
                    if entry["kind"] == "single_bug"
                    else _resolve_multi_bug_cause(entry, test_id)
                )
                fail_row: dict[str, Any] = {
                    "commit_order": commit_order,
                    "split": split_name,
                    "change_id": cid,
                    "kind": entry["kind"],
                    "test_id": test_id,
                    "true_bug_id": true_bug,
                    "failure_category": outcome["failure_category"],
                    "failure_signature": outcome["failure_signature"],
                    "raw_error": outcome["raw_error"],
                    "changed_regions_str": ",".join(sorted(changed_regions)),
                }
                for reg in ACTIVE_REGIONS:
                    fail_row[f"cov_reg_{reg}"] = float(reg_cov.get(reg, 0.0))
                failure_rows.append(fail_row)

        if update_history:
            for test_id, outcome in agg.items():
                past_fail_history[test_id].append(outcome["design_failed"])
                past_runtimes[test_id].append(outcome["runtime_s"])
                for reg in changed_regions:
                    past_region_fails.setdefault((test_id, reg), []).append(
                        outcome["design_failed"]
                    )

    for order_idx, entry in enumerate(ordered_singles, start=1):
        split = "train" if order_idx <= n_train else "test"
        _emit_commit(entry, commit_order=order_idx, split_name=split, update_history=True)

    for m_idx, entry in enumerate(multi_entries, start=len(ordered_singles) + 1):
        _emit_commit(entry, commit_order=m_idx, split_name="multi_eval", update_history=False)

    dataset_df = pd.DataFrame(dataset_rows)
    failures_df = pd.DataFrame(failure_rows)

    verify_no_leakage(dataset_df, manifest=manifest)
    dataset_df.to_parquet(data_dir / "dataset.parquet", index=False)
    failures_df.to_parquet(data_dir / "failures.parquet", index=False)
    return dataset_df, failures_df


def verify_no_leakage(
    df: pd.DataFrame,
    manifest: dict[str, Any] | None = None,
) -> None:
    """Assert commit-level splits, disjoint RTL lines, and strict t-1 history across all commits."""
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]
    multi_df = df[df["split"] == "multi_eval"]

    train_cids = set(train_df["change_id"])
    test_cids = set(test_df["change_id"])
    multi_cids = set(multi_df["change_id"])

    assert train_cids.isdisjoint(test_cids), "Leakage: train and test share change_id!"
    assert train_cids.isdisjoint(multi_cids), "Leakage: train and multi_eval share change_id!"
    assert test_cids.isdisjoint(multi_cids), "Leakage: test and multi_eval share change_id!"
    assert train_df["commit_order"].max() < test_df["commit_order"].min(), (
        "Leakage: train commit_order overlaps test commit_order!"
    )

    if manifest is not None:
        by_id = {m["change_id"]: m for m in manifest.get("mutants", [])}
        tr_lines = {ln for cid in train_cids if cid in by_id for ln in by_id[cid]["changed_lines"]}
        te_lines = {ln for cid in test_cids if cid in by_id for ln in by_id[cid]["changed_lines"]}
        assert tr_lines.isdisjoint(te_lines), f"Leakage: shared changed_lines across splits: {tr_lines & te_lines}"

    singles = df[df["split"].isin(["train", "test"])].sort_values(["commit_order", "test_id"])
    hist_f: dict[str, list[int]] = {}
    for _, grp in singles.groupby("commit_order", sort=True):
        for _, r in grp.iterrows():
            past = hist_f.get(str(r["test_id"]), [])
            exp_rate = sum(past) / len(past) if past else 0.0
            exp_rec5 = sum(past[-5:]) / len(past[-5:]) if past else 0.0
            assert abs(float(r["hist_fail_rate"]) - exp_rate) < 1e-9, "Leakage in hist_fail_rate!"
            assert abs(float(r["hist_recent5_fail_rate"]) - exp_rec5) < 1e-9, "Leakage in hist_recent5!"
        for _, r in grp.iterrows():
            hist_f.setdefault(str(r["test_id"]), []).append(int(r["failed"]))


def main() -> None:
    """CLI entry point to build and verify ``data/dataset.parquet`` and ``data/failures.parquet``."""
    parser = argparse.ArgumentParser(description="Build leakage-safe ML datasets.")
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--order-seed", type=int, default=42)
    args = parser.parse_args()

    df, fail_df = build_datasets(train_frac=args.train_frac, order_seed=args.order_seed)
    for split in ("train", "test", "multi_eval"):
        sub = df[df["split"] == split]
        c_total = sub["change_id"].nunique()
        c_fail = sub[sub["commit_num_failed"] > 0]["change_id"].nunique()
        c_focused = sub[(sub["commit_num_failed"] > 0) & (sub["commit_num_failed"] <= 15)]["change_id"].nunique()
        c_broad = sub[sub["commit_num_failed"] > 15]["change_id"].nunique()
        print(
            f"Split [{split:10s}]: rows={len(sub):4d}, commits={c_total:2d}, "
            f"failing={c_fail:2d} (focused={c_focused:2d}, broad={c_broad:2d})"
        )
    print(f"Total flaky test-commit pairs: {int(df['flaky'].sum())}")
    multi_f = fail_df[fail_df["split"] == "multi_eval"]
    print(
        f"Failures table: {len(fail_df)} rows total | multi_eval={len(multi_f)} rows, "
        f"unambiguous_single_cause={(~multi_f['true_bug_id'].isin(['shared_both_bugs', 'interaction_new'])).sum()}"
    )


if __name__ == "__main__":
    main()
