"""Regression runner and simulation log parser for PicoRV32 cocotb tests."""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = REPO_ROOT / "tests"
RUNNER_DIR = REPO_ROOT / "runner"
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_RTL = REPO_ROOT / "rtl" / "picorv32" / "picorv32.v"

for _p in (str(TESTS_DIR), str(RUNNER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import coverage as cov_mod  # noqa: E402
import tb_helpers  # noqa: E402
from cocotb_tools.runner import get_runner  # noqa: E402

_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_INT_RE = re.compile(r"\b\d+\b")
_TIME_RE = re.compile(r"^\s*\d+\.\d+ns\s+", re.MULTILINE)
_PATH_RE = re.compile(r"[A-Za-z]:[/\\][^\s:'\"]+|/[^\s:'\"]+")


def discover_test_names(test_file: Path = TESTS_DIR / "test_isa_suite.py") -> list[str]:
    """Return ordered ``@cocotb.test`` function names defined in ``test_file``."""
    tree = ast.parse(test_file.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            has_cocotb = any(
                isinstance(d, ast.Call)
                and isinstance(d.func, ast.Attribute)
                and d.func.attr == "test"
                for d in node.decorator_list
            )
            if has_cocotb:
                names.append(node.name)
    return names


def classify_failure(message: str, log_snippet: str) -> str:
    """Classify a failing test into ``design_bug``, ``testbench_bug``, or ``env_error``."""
    combined = f"{message}\n{log_snippet}"
    if any(tok in combined for tok in ("SystemExit", "ImportError", "DLL load failed", "FileNotFoundError")):
        return "env_error"
    if any(tok in combined for tok in ("TypeError", "NameError", "KeyError", "AttributeError", "SyntaxError")):
        return "testbench_bug"
    return "design_bug"


def extract_failure_signature(message: str, log_snippet: str) -> str:
    """Normalize addresses, numbers, timestamps, and paths into a failure template."""
    lines = [ln.strip() for ln in log_snippet.splitlines() if ln.strip()]
    key_line = ""
    for ln in reversed(lines):
        if any(tag in ln for tag in ("AssertionError", "ERROR", "failed with", "did not trap", "Expected")):
            key_line = ln
            break
    raw = key_line or message.strip() or "unknown_failure"
    norm = _TIME_RE.sub("", raw)
    norm = _PATH_RE.sub("<PATH>", norm)
    norm = _HEX_RE.sub("<HEX>", norm)
    norm = _INT_RE.sub("<N>", norm)
    return norm[:220]


def _extract_test_log_slice(full_log: str, test_name: str) -> str:
    """Extract the log section belonging to ``test_name`` from a batch cocotb log."""
    start_marker = f"running test_isa_suite.{test_name}"
    start_idx = full_log.find(start_marker)
    if start_idx == -1:
        return ""
    end_idx = full_log.find("running test_isa_suite.", start_idx + len(start_marker))
    if end_idx == -1:
        end_idx = full_log.find("TEST                             STATUS", start_idx)
    slice_text = full_log[start_idx:] if end_idx == -1 else full_log[start_idx:end_idx]
    return slice_text.strip()


def parse_results_xml(results_xml: Path, full_log: str) -> list[dict[str, Any]]:
    """Parse per-test pass/fail, timing, failure category, and signature from XML + log."""
    tree = ET.parse(results_xml)
    records: list[dict[str, Any]] = []
    for tc in tree.findall(".//testcase"):
        name = tc.attrib["name"]
        failure_el = tc.find("failure")
        passed = failure_el is None
        log_slice = _extract_test_log_slice(full_log, name)

        if passed:
            category = "none"
            signature = ""
            raw_error = ""
        else:
            msg = failure_el.attrib.get("message", "")
            category = classify_failure(msg, log_slice)
            signature = extract_failure_signature(msg, log_slice)
            raw_error = log_slice or msg

        records.append(
            {
                "test_id": name,
                "passed": passed,
                "failed": int(not passed),
                "runtime_s": float(tc.attrib.get("time", 0.0)),
                "sim_time_ns": float(tc.attrib.get("sim_time_ns", 0.0)),
                "failure_category": category,
                "failure_signature": signature,
                "raw_error": raw_error,
            }
        )
    return records


def _get_verilator_version() -> str:
    """Return installed Verilator version string, or ``unknown`` if unavailable."""
    try:
        out = subprocess.check_output(["verilator", "--version"], text=True, stderr=subprocess.STDOUT)
        return out.strip().splitlines()[0]
    except Exception:
        return "unknown"


def _run_batch(
    build_dir: Path,
    results_xml: Path,
    log_path: Path,
    seed: int,
    testcase: str | None = None,
    coverage_dat: Path | None = None,
) -> tuple[str, int]:
    """Execute one Verilator + cocotb simulation run and return ``(log_text, exit_code)``."""
    runner = get_runner("verilator")
    plusargs: list[str] = []
    if coverage_dat is not None:
        coverage_dat.parent.mkdir(parents=True, exist_ok=True)
        plusargs.append(f"+verilator+coverage+file+{coverage_dat.as_posix()}")

    exit_code = 0
    try:
        runner.test(
            hdl_toplevel="picorv32",
            hdl_toplevel_lang="verilog",
            test_module="test_isa_suite",
            test_dir=TESTS_DIR,
            build_dir=build_dir,
            testcase=testcase,
            seed=seed,
            plusargs=plusargs,
            extra_env=tb_helpers.verilator_env(),
            results_xml=str(results_xml),
            log_file=log_path,
        )
    except SystemExit as exc:
        exit_code = int(exc.code) if isinstance(exc.code, int) else 1
    except Exception:
        exit_code = 1

    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    return log_text, exit_code


def run_snapshot(
    change_id: str,
    rtl_path: Path = DEFAULT_RTL,
    seed: int = 42,
    collect_coverage: bool = False,
    data_dir: Path = DEFAULT_DATA_DIR,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile ``rtl_path``, run the full test suite, and save structured results."""
    t_start = time.perf_counter()
    runs_dir = data_dir / "runs"
    logs_dir = data_dir / "logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    tmp_ctx = None
    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"verif_{change_id}_")
        active_work = Path(tmp_ctx.name)
    else:
        active_work = work_dir
        active_work.mkdir(parents=True, exist_ok=True)

    try:
        build_dir = active_work / "sim_build"
        build_ok = True
        build_error = ""
        try:
            tb_helpers.build_picorv32(
                build_dir=build_dir,
                rtl_path=rtl_path,
                coverage=collect_coverage,
                always=True,
            )
        except Exception as exc:
            build_ok = False
            build_error = str(exc)

        test_names = discover_test_names()
        records: list[dict[str, Any]] = []
        coverage_map: dict[str, dict[str, Any]] = {}
        batch_log_path = logs_dir / f"{change_id}_seed{seed}.log"

        if not build_ok:
            batch_log_path.write_text(build_error, encoding="utf-8")
            for name in test_names:
                records.append(
                    {
                        "test_id": name,
                        "passed": False,
                        "failed": 1,
                        "runtime_s": 0.0,
                        "sim_time_ns": 0.0,
                        "failure_category": "build_error",
                        "failure_signature": "verilator_build_error",
                        "raw_error": build_error[:500],
                    }
                )
        elif collect_coverage:
            log_chunks: list[str] = []
            for idx, name in enumerate(test_names, start=1):
                xml_i = active_work / f"{name}.xml"
                log_i = active_work / f"{name}.log"
                cov_i = active_work / "cov" / f"{name}.dat"
                log_text, _ = _run_batch(
                    build_dir=build_dir,
                    results_xml=xml_i,
                    log_path=log_i,
                    seed=seed,
                    testcase=name,
                    coverage_dat=cov_i,
                )
                log_chunks.append(f"=== [{idx}/{len(test_names)}] {name} ===\n{log_text}")
                if xml_i.exists():
                    records.extend(parse_results_xml(xml_i, log_text))
                else:
                    records.append(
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
                    )
                if cov_i.exists():
                    covered, coverable = cov_mod.parse_verilator_cov(cov_i, rtl_path.name)
                    coverage_map[name] = {
                        "covered_lines": sorted(covered),
                        "total_coverable": len(coverable),
                        "regions": cov_mod.region_coverage_vector(covered, coverable),
                    }
            batch_log_path.write_text("\n\n".join(log_chunks), encoding="utf-8")
        else:
            results_xml = active_work / "results.xml"
            log_text, _ = _run_batch(
                build_dir=build_dir,
                results_xml=results_xml,
                log_path=batch_log_path,
                seed=seed,
            )
            if results_xml.exists():
                records = parse_results_xml(results_xml, log_text)
            else:
                for name in test_names:
                    records.append(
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
                    )

        payload: dict[str, Any] = {
            "change_id": change_id,
            "seed": seed,
            "rtl_path": str(rtl_path),
            "verilator_version": _get_verilator_version(),
            "wall_time_s": round(time.perf_counter() - t_start, 3),
            "num_tests": len(records),
            "num_failed": sum(r["failed"] for r in records),
            "log_file": str(batch_log_path.relative_to(REPO_ROOT)),
            "results": records,
        }
        out_path = runs_dir / f"{change_id}_seed{seed}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if coverage_map:
            cov_out = (
                data_dir / "baseline_coverage.json"
                if change_id == "baseline"
                else data_dir / f"{change_id}_coverage.json"
            )
            cov_out.write_text(json.dumps(coverage_map, indent=2), encoding="utf-8")

        return payload
    finally:
        if tmp_ctx is not None:
            shutil.rmtree(tmp_ctx.name, ignore_errors=True)


def main() -> None:
    """CLI entry point for running baseline or target RTL regressions."""
    parser = argparse.ArgumentParser(description="Run PicoRV32 cocotb regression.")
    parser.add_argument("--change-id", default="baseline", help="Identifier for this RTL version.")
    parser.add_argument("--rtl", type=Path, default=DEFAULT_RTL, help="Path to picorv32.v.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed passed to cocotb.")
    parser.add_argument("--collect-coverage", action="store_true", help="Collect per-test Verilator line coverage.")
    parser.add_argument("--baseline", action="store_true", help="Shortcut for clean baseline with coverage.")
    args = parser.parse_args()

    change_id = "baseline" if args.baseline else args.change_id
    collect_cov = True if args.baseline else args.collect_coverage

    summary = run_snapshot(
        change_id=change_id,
        rtl_path=args.rtl,
        seed=args.seed,
        collect_coverage=collect_cov,
    )
    print(
        f"[{summary['change_id']} seed={summary['seed']}] "
        f"tests={summary['num_tests']} failed={summary['num_failed']} "
        f"wall={summary['wall_time_s']}s"
    )


if __name__ == "__main__":
    main()
