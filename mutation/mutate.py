"""Realistic RTL mutation injector for PicoRV32 (single-bug and multi-bug commits)."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO_ROOT / "runner"
DEFAULT_RTL = REPO_ROOT / "rtl" / "picorv32" / "picorv32.v"
DEFAULT_COV = REPO_ROOT / "data" / "baseline_coverage.json"
DEFAULT_OUT = REPO_ROOT / "data" / "mutants"

if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

import coverage as cov_mod  # noqa: E402

# Regions inside the active picorv32 core suitable for realistic mutations
MUTATABLE_REGIONS = {
    "memory_interface",
    "instruction_decoder",
    "alu_and_next_pc",
    "register_file",
    "fsm_fetch_decode",
    "fsm_exec_shift",
    "fsm_lsu_misalign",
}

_SKIP_PREFIXES = (
    "//",
    "/*",
    "*",
    "`",
    "parameter",
    "localparam",
    "reg ",
    "wire ",
    "input ",
    "output ",
    "integer ",
    "genvar ",
    "module ",
    "endmodule",
)

# (op_type, compiled_regex, replacement)
_MUTATION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("cond_eq_to_ne", re.compile(r"(?<![=!<>])==(?!=)"), "!="),
    ("cond_ne_to_eq", re.compile(r"!=(?!=)"), "=="),
    ("cond_ge_to_gt", re.compile(r">="), ">"),
    ("cond_lt_to_le", re.compile(r"(?<![<])<(?![<=])"), "<="),
    ("logic_and_to_or", re.compile(r"&&"), "||"),
    ("logic_or_to_and", re.compile(r"\|\|"), "&&"),
    ("shift_arith_to_logic", re.compile(r">>>"), ">>"),
    ("shift_l_to_r", re.compile(r"<<"), ">>"),
    ("shift_r_to_l", re.compile(r"(?<!>)>>(?!>)"), "<<"),
    ("arith_add_to_sub", re.compile(r"(?<=\s)\+(?=\s)"), "-"),
    ("arith_sub_to_add", re.compile(r"(?<=\s)-(?=\s)"), "+"),
    ("bit_xor_to_or", re.compile(r"(?<=\s)\^(?=\s)"), "|"),
    ("bit_and_to_or", re.compile(r"(?<=\s)&(?=\s)"), "|"),
    ("bit_or_to_xor", re.compile(r"(?<=\s)\|(?=\s)"), "^"),
    ("reset_drop", re.compile(r"if\s*\(\s*!resetn\s*\)"), "if (1'b0)"),
    ("reset_always_en", re.compile(r"\bresetn\s*&&"), "1'b1 &&"),
    ("const_1_to_0", re.compile(r"<=\s*1\s*;"), "<= 0;"),
    ("const_0_to_1", re.compile(r"<=\s*0\s*;"), "<= 1;"),
)


@dataclass(frozen=True)
class MutationSite:
    """One concrete single-line RTL edit inside ``picorv32.v``."""

    line_no: int
    region: str
    op_type: str
    before: str
    after: str


def _is_candidate_line(line: str) -> bool:
    """Return True if ``line`` is executable RTL logic (not comment/decl/macro)."""
    stripped = line.strip()
    if not stripped or stripped.startswith(_SKIP_PREFIXES):
        return False
    if "`debug" in stripped or "$display" in stripped or "assert(" in stripped:
        return False
    if "//" in stripped:
        code_part = stripped.split("//", 1)[0].strip()
        if not code_part:
            return False
    return True


def _load_covered_lines(cov_path: Path) -> set[int]:
    """Return union of all lines hit across the baseline test suite."""
    if not cov_path.exists():
        return set()
    data = json.loads(cov_path.read_text(encoding="utf-8"))
    union: set[int] = set()
    for entry in data.values():
        union.update(entry.get("covered_lines", []))
    return union


def find_candidate_sites(
    rtl_lines: list[str],
    covered_lines: set[int] | None = None,
) -> list[MutationSite]:
    """Scan ``rtl_lines`` for realistic single-line mutation candidates."""
    candidates: list[MutationSite] = []
    for idx, raw_line in enumerate(rtl_lines):
        line_no = idx + 1
        region = cov_mod.line_to_region(line_no)
        if region not in MUTATABLE_REGIONS:
            continue
        if covered_lines and line_no not in covered_lines:
            continue
        if not _is_candidate_line(raw_line):
            continue

        code_only = raw_line.split("//", 1)[0]
        comment_suffix = raw_line[len(code_only):]
        for op_type, pattern, repl in _MUTATION_RULES:
            if op_type in {"cond_lt_to_le", "const_1_to_0", "const_0_to_1"} and "<=" in code_only and op_type == "cond_lt_to_le":
                continue
            new_code, count = pattern.subn(repl, code_only, count=1)
            if count == 0 or new_code == code_only:
                continue
            # Avoid changing non-blocking assignment `<=` accidentally or breaking slice syntax
            if op_type == "cond_lt_to_le" and ("<" not in code_only or "<=" in code_only):
                continue
            candidates.append(
                MutationSite(
                    line_no=line_no,
                    region=region,
                    op_type=op_type,
                    before=raw_line,
                    after=new_code + comment_suffix,
                )
            )
    return candidates


def select_stratified_sites(
    candidates: list[MutationSite],
    n_single: int,
    seed: int = 42,
) -> list[MutationSite]:
    """Sample up to ``n_single`` unique-line sites balanced across RTL regions."""
    rng = random.Random(seed)
    by_region: dict[str, list[MutationSite]] = {}
    for site in candidates:
        by_region.setdefault(site.region, []).append(site)
    for bucket in by_region.values():
        rng.shuffle(bucket)

    selected: list[MutationSite] = []
    used_lines: set[int] = set()
    regions = sorted(by_region)
    while len(selected) < n_single and any(by_region.values()):
        progressed = False
        for reg in regions:
            bucket = by_region[reg]
            while bucket:
                site = bucket.pop()
                if site.line_no not in used_lines:
                    used_lines.add(site.line_no)
                    selected.append(site)
                    progressed = True
                    break
            if len(selected) >= n_single:
                break
        if not progressed:
            break
    return selected


def apply_mutations(rtl_lines: list[str], sites: list[MutationSite]) -> str:
    """Apply non-overlapping ``sites`` to ``rtl_lines`` and return mutated Verilog text."""
    lines = list(rtl_lines)
    seen_lines: set[int] = set()
    for site in sites:
        if site.line_no in seen_lines:
            raise ValueError(f"Overlapping mutation at line {site.line_no}")
        seen_lines.add(site.line_no)
        lines[site.line_no - 1] = site.after
    return "\n".join(lines) + "\n"


def generate_mutants(
    n_single: int = 80,
    n_multi: int = 20,
    seed: int = 42,
    rtl_path: Path = DEFAULT_RTL,
    cov_path: Path = DEFAULT_COV,
    out_dir: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    """Generate single-bug and multi-bug RTL mutant files plus ``manifest.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rtl_lines = rtl_path.read_text(encoding="utf-8").splitlines()
    covered_lines = _load_covered_lines(cov_path)
    candidates = find_candidate_sites(rtl_lines, covered_lines=covered_lines)
    single_sites = select_stratified_sites(candidates, n_single=n_single, seed=seed)

    entries: list[dict[str, Any]] = []
    for idx, site in enumerate(single_sites, start=1):
        change_id = f"mut_{idx:03d}"
        mut_path = out_dir / f"{change_id}.v"
        mut_path.write_text(apply_mutations(rtl_lines, [site]), encoding="utf-8")
        entries.append(
            {
                "change_id": change_id,
                "kind": "single_bug",
                "bug_ids": [change_id],
                "rtl_file": str(mut_path.relative_to(REPO_ROOT)),
                "changed_lines": [site.line_no],
                "changed_regions": [site.region],
                "diff_size": 1,
                "mutations": [asdict(site)],
            }
        )

    rng = random.Random(seed + 1000)
    for m_idx in range(1, n_multi + 1):
        if len(single_sites) < 2:
            break
        pair = rng.sample(single_sites, 2)
        # Prefer pairs in distinct RTL regions so multi-bug regressions hit distinct subsystems
        for _ in range(10):
            if pair[0].region != pair[1].region:
                break
            pair = rng.sample(single_sites, 2)

        idx_a = single_sites.index(pair[0]) + 1
        idx_b = single_sites.index(pair[1]) + 1
        change_id = f"multi_{m_idx:03d}"
        mut_path = out_dir / f"{change_id}.v"
        mut_path.write_text(apply_mutations(rtl_lines, pair), encoding="utf-8")
        entries.append(
            {
                "change_id": change_id,
                "kind": "multi_bug",
                "bug_ids": [f"mut_{idx_a:03d}", f"mut_{idx_b:03d}"],
                "rtl_file": str(mut_path.relative_to(REPO_ROOT)),
                "changed_lines": sorted(s.line_no for s in pair),
                "changed_regions": sorted({s.region for s in pair}),
                "diff_size": len(pair),
                "mutations": [asdict(s) for s in pair],
            }
        )

    manifest = {
        "seed": seed,
        "base_rtl": str(rtl_path.relative_to(REPO_ROOT)),
        "num_candidates": len(candidates),
        "num_single": len(single_sites),
        "num_multi": sum(1 for e in entries if e["kind"] == "multi_bug"),
        "mutants": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    """CLI entry point to generate RTL mutants and print region summary."""
    parser = argparse.ArgumentParser(description="Generate PicoRV32 RTL mutants.")
    parser.add_argument("--n-single", type=int, default=80, help="Number of single-bug mutants.")
    parser.add_argument("--n-multi", type=int, default=20, help="Number of multi-bug commits.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    manifest = generate_mutants(n_single=args.n_single, n_multi=args.n_multi, seed=args.seed)
    region_counts: dict[str, int] = {}
    for entry in manifest["mutants"]:
        if entry["kind"] == "single_bug":
            reg = entry["changed_regions"][0]
            region_counts[reg] = region_counts.get(reg, 0) + 1
    print(
        f"Generated {manifest['num_single']} single-bug + {manifest['num_multi']} multi-bug "
        f"mutants from {manifest['num_candidates']} candidate sites."
    )
    print("Region spread:", region_counts)


if __name__ == "__main__":
    main()
