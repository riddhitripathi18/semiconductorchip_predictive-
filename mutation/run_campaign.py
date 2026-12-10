"""Resumable parallel mutation campaign runner for PicoRV32."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MUTATION_DIR = REPO_ROOT / "mutation"
RUNNER_DIR = REPO_ROOT / "runner"
TESTS_DIR = REPO_ROOT / "tests"
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_RTL = REPO_ROOT / "rtl" / "picorv32" / "picorv32.v"

for _p in (str(MUTATION_DIR), str(RUNNER_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mutate  # noqa: E402
import run_regression as reg  # noqa: E402
import tb_helpers  # noqa: E402


def _all_seeds_done(change_id: str, seeds: tuple[int, ...], runs_dir: Path) -> bool:
    """Return True if JSON outputs already exist for every seed of ``change_id``."""
    return all((runs_dir / f"{change_id}_seed{s}.json").exists() for s in seeds)


def _run_one_mutant_worker(task: tuple[str, str, tuple[int, ...], str]) -> dict[str, Any]:
    """Compile one mutated RTL file once and run all ``seeds`` against it."""
    change_id, rtl_rel, seeds, data_dir_str = task
    rtl_path = REPO_ROOT / rtl_rel
    data_dir = Path(data_dir_str)
    runs_dir = data_dir / "runs"
    logs_dir = data_dir / "logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if _all_seeds_done(change_id, seeds, runs_dir):
        first = json.loads((runs_dir / f"{change_id}_seed{seeds[0]}.json").read_text(encoding="utf-8"))
        return {
            "change_id": change_id,
            "skipped": True,
            "num_failed": first["num_failed"],
            "build_error": any(r["failure_category"] == "build_error" for r in first["results"]),
            "failing_tests": [r["test_id"] for r in first["results"] if r["failed"]],
            "wall_time_s": 0.0,
        }

    t_start = time.perf_counter()
    test_names = reg.discover_test_names()
    verilator_ver = reg._get_verilator_version()

    with tempfile.TemporaryDirectory(prefix=f"camp_{change_id}_") as tmp_dir:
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

        first_records: list[dict[str, Any]] = []
        for seed in seeds:
            out_json = runs_dir / f"{change_id}_seed{seed}.json"
            log_path = logs_dir / f"{change_id}_seed{seed}.log"
            if out_json.exists():
                if not first_records:
                    first_records = json.loads(out_json.read_text(encoding="utf-8"))["results"]
                continue

            if not build_ok:
                log_path.write_text(build_err, encoding="utf-8")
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
            else:
                xml_path = work_dir / f"results_seed{seed}.xml"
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

            payload = {
                "change_id": change_id,
                "seed": seed,
                "rtl_path": str(rtl_path),
                "verilator_version": verilator_ver,
                "wall_time_s": round(time.perf_counter() - t_start, 3),
                "num_tests": len(records),
                "num_failed": sum(r["failed"] for r in records),
                "log_file": str(log_path.relative_to(REPO_ROOT)),
                "results": records,
            }
            out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            if not first_records:
                first_records = records

    return {
        "change_id": change_id,
        "skipped": False,
        "num_failed": sum(r["failed"] for r in first_records),
        "build_error": any(r["failure_category"] == "build_error" for r in first_records),
        "failing_tests": [r["test_id"] for r in first_records if r["failed"]],
        "wall_time_s": round(time.perf_counter() - t_start, 2),
    }


def _run_pool(
    entries: list[dict[str, Any]],
    seeds: tuple[int, ...],
    workers: int,
    data_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Execute regression runs for ``entries`` using a process pool."""
    tasks = [(e["change_id"], e["rtl_file"], seeds, str(data_dir)) for e in entries]
    outcomes: dict[str, dict[str, Any]] = {}
    total = len(tasks)
    done = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_one_mutant_worker, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            res = fut.result()
            done += 1
            outcomes[res["change_id"]] = res
            tag = "skip" if res["skipped"] else ("BUILD_ERR" if res["build_error"] else f"fail={res['num_failed']}")
            print(f"  [{done}/{total}] {res['change_id']}: {tag} ({res['wall_time_s']}s)", flush=True)
    return outcomes


def _build_smart_multi_entries(
    single_entries: list[dict[str, Any]],
    single_outcomes: dict[str, dict[str, Any]],
    n_multi: int,
    seed: int,
    rtl_lines: list[str],
    mutants_dir: Path,
) -> list[dict[str, Any]]:
    """Pair valid, failing single-bug mutants from distinct regions into multi-bug commits."""
    detectable = [
        e
        for e in single_entries
        if not single_outcomes[e["change_id"]]["build_error"]
        and 0 < single_outcomes[e["change_id"]]["num_failed"] < 49
    ]
    if len(detectable) < 2:
        detectable = [
            e
            for e in single_entries
            if not single_outcomes[e["change_id"]]["build_error"]
            and single_outcomes[e["change_id"]]["num_failed"] > 0
        ]
    if len(detectable) < 2:
        return []

    rng = random.Random(seed + 2026)
    seen_pairs: set[tuple[str, str]] = set()
    multi_entries: list[dict[str, Any]] = []

    for idx in range(1, n_multi + 1):
        chosen: tuple[dict[str, Any], dict[str, Any]] | None = None
        for _ in range(40):
            a, b = rng.sample(detectable, 2)
            pair_key = tuple(sorted((a["change_id"], b["change_id"])))
            if pair_key in seen_pairs:
                continue
            if a["changed_lines"][0] == b["changed_lines"][0]:
                continue
            # Prefer distinct RTL regions and non-identical failure sets
            fail_a = set(single_outcomes[a["change_id"]]["failing_tests"])
            fail_b = set(single_outcomes[b["change_id"]]["failing_tests"])
            if a["changed_regions"][0] != b["changed_regions"][0] and fail_a != fail_b:
                chosen = (a, b)
                seen_pairs.add(pair_key)
                break
        if chosen is None:
            for _ in range(20):
                a, b = rng.sample(detectable, 2)
                pair_key = tuple(sorted((a["change_id"], b["change_id"])))
                if pair_key not in seen_pairs and a["changed_lines"][0] != b["changed_lines"][0]:
                    chosen = (a, b)
                    seen_pairs.add(pair_key)
                    break
        if chosen is None:
            break

        a, b = chosen
        site_a = mutate.MutationSite(**a["mutations"][0])
        site_b = mutate.MutationSite(**b["mutations"][0])
        change_id = f"multi_{idx:03d}"
        mut_path = mutants_dir / f"{change_id}.v"
        mut_path.write_text(mutate.apply_mutations(rtl_lines, [site_a, site_b]), encoding="utf-8")

        multi_entries.append(
            {
                "change_id": change_id,
                "kind": "multi_bug",
                "bug_ids": [a["change_id"], b["change_id"]],
                "bug_test_map": {
                    a["change_id"]: single_outcomes[a["change_id"]]["failing_tests"],
                    b["change_id"]: single_outcomes[b["change_id"]]["failing_tests"],
                },
                "rtl_file": str(mut_path.relative_to(REPO_ROOT)),
                "changed_lines": sorted([site_a.line_no, site_b.line_no]),
                "changed_regions": sorted({site_a.region, site_b.region}),
                "diff_size": 2,
                "mutations": [asdict(site_a), asdict(site_b)],
            }
        )
    return multi_entries


def run_campaign(
    n_single: int = 90,
    n_multi: int = 25,
    seeds: tuple[int, ...] = (42, 101),
    workers: int = 3,
    seed: int = 42,
    clean_mutants: bool = False,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """Generate and execute single-bug and smart multi-bug mutation regressions."""
    mutants_dir = data_dir / "mutants"
    if clean_mutants and mutants_dir.exists():
        for old_file in mutants_dir.glob("*"):
            if old_file.is_file():
                old_file.unlink(missing_ok=True)

    print(f"Stage 1: Generating {n_single} single-bug mutants...")
    manifest = mutate.generate_mutants(
        n_single=n_single,
        n_multi=0,
        seed=seed,
        rtl_path=DEFAULT_RTL,
        cov_path=data_dir / "baseline_coverage.json",
        out_dir=mutants_dir,
    )
    single_entries = manifest["mutants"]

    print(f"Stage 2: Running {len(single_entries)} single-bug mutants (seeds={seeds}, workers={workers})...")
    single_outcomes = _run_pool(single_entries, seeds=seeds, workers=workers, data_dir=data_dir)

    rtl_lines = DEFAULT_RTL.read_text(encoding="utf-8").splitlines()
    multi_entries = _build_smart_multi_entries(
        single_entries=single_entries,
        single_outcomes=single_outcomes,
        n_multi=n_multi,
        seed=seed,
        rtl_lines=rtl_lines,
        mutants_dir=mutants_dir,
    )

    print(f"Stage 3: Running {len(multi_entries)} smart multi-bug commits...")
    multi_outcomes = _run_pool(multi_entries, seeds=seeds, workers=workers, data_dir=data_dir) if multi_entries else {}

    manifest["mutants"] = single_entries + multi_entries
    manifest["num_multi"] = len(multi_entries)
    manifest["seeds"] = list(seeds)
    (mutants_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Summary stats
    valid_single = [o for o in single_outcomes.values() if not o["build_error"]]
    build_errs = sum(1 for o in single_outcomes.values() if o["build_error"])
    undetected = sum(1 for o in valid_single if o["num_failed"] == 0)
    focused = sum(1 for o in valid_single if 0 < o["num_failed"] <= 15)
    broad = sum(1 for o in valid_single if o["num_failed"] > 15)
    summary = {
        "single_total": len(single_entries),
        "single_build_errors": build_errs,
        "single_undetected": undetected,
        "single_focused_1_to_15": focused,
        "single_broad_gt_15": broad,
        "multi_total": len(multi_entries),
        "multi_failing": sum(1 for o in multi_outcomes.values() if not o["build_error"] and o["num_failed"] > 0),
    }
    print("Campaign complete:", summary)
    return summary


def main() -> None:
    """CLI entry point for the mutation simulation campaign."""
    parser = argparse.ArgumentParser(description="Run full PicoRV32 mutation campaign.")
    parser.add_argument("--n-single", type=int, default=90)
    parser.add_argument("--n-multi", type=int, default=25)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101])
    parser.add_argument("--clean-mutants", action="store_true")
    args = parser.parse_args()

    run_campaign(
        n_single=args.n_single,
        n_multi=args.n_multi,
        seeds=tuple(args.seeds),
        workers=args.workers,
        seed=args.seed,
        clean_mutants=args.clean_mutants,
    )


if __name__ == "__main__":
    main()
