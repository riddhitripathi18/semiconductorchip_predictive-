"""Verilator coverage (.dat) parser and PicoRV32 functional region mapper."""

from __future__ import annotations

import re
from pathlib import Path

# Functional RTL regions mapped directly to line ranges in rtl/picorv32/picorv32.v
PICORV32_REGIONS: tuple[tuple[str, int, int], ...] = (
    ("ports_and_pcpi", 1, 348),
    ("memory_interface", 349, 643),
    ("instruction_decoder", 644, 1169),
    ("alu_and_next_pc", 1170, 1302),
    ("register_file", 1303, 1399),
    ("fsm_fetch_decode", 1400, 1804),
    ("fsm_exec_shift", 1805, 1853),
    ("fsm_lsu_misalign", 1854, 1976),
    ("formal_and_aux", 1977, 3050),
)

_COV_LINE_RE = re.compile(r"^C\s+'([^']+)'\s+(\d+)\s*$")


def _expand_line_spec(spec: str) -> list[int]:
    """Expand a Verilator line-range spec such as ``1037-1039,1045`` into line numbers."""
    lines: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            lines.extend(range(int(start_s), int(end_s) + 1))
        elif part.isdigit():
            lines.append(int(part))
    return lines


def _extract_tokens(meta: str) -> dict[str, str]:
    """Parse key-value pairs from a Verilator SystemC::Coverage-3 metadata string."""
    tokens: dict[str, str] = {}
    if "\x01" in meta:
        for chunk in meta.split("\x01"):
            if "\x02" in chunk:
                key, val = chunk.split("\x02", 1)
                tokens[key] = val
        return tokens

    parts = meta.strip().split()
    idx = 0
    while idx + 1 < len(parts):
        key = parts[idx]
        if key in {"f", "l", "n", "t", "page", "o", "S", "h"}:
            tokens[key] = parts[idx + 1]
            idx += 2
        else:
            idx += 1
    return tokens


def parse_verilator_cov(
    dat_path: Path, filename_suffix: str = "picorv32.v"
) -> tuple[set[int], set[int]]:
    """Return ``(covered_lines, coverable_lines)`` from a Verilator ``.dat`` file."""
    covered: set[int] = set()
    coverable: set[int] = set()

    for raw_line in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _COV_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        meta, hits_s = match.group(1), match.group(2)
        tokens = _extract_tokens(meta)
        src_file = tokens.get("f", "").replace("\\", "/")
        if not src_file.endswith(filename_suffix):
            continue

        if "S" in tokens:
            line_nums = _expand_line_spec(tokens["S"])
        elif "l" in tokens and tokens["l"].isdigit():
            line_nums = [int(tokens["l"])]
        else:
            continue

        coverable.update(line_nums)
        if int(hits_s) > 0:
            covered.update(line_nums)

    return covered, coverable


def line_to_region(line_no: int) -> str:
    """Map a 1-based line number in ``picorv32.v`` to its functional RTL region."""
    for name, start, end in PICORV32_REGIONS:
        if start <= line_no <= end:
            return name
    return "unknown"


def region_coverage_vector(
    covered_lines: set[int], coverable_lines: set[int]
) -> dict[str, float]:
    """Compute per-region line-coverage ratios (``0.0``..``1.0``) for ML features."""
    totals: dict[str, int] = {name: 0 for name, _, _ in PICORV32_REGIONS}
    hits: dict[str, int] = {name: 0 for name, _, _ in PICORV32_REGIONS}

    for line_no in coverable_lines:
        region = line_to_region(line_no)
        if region in totals:
            totals[region] += 1
            if line_no in covered_lines:
                hits[region] += 1

    return {
        name: round(hits[name] / totals[name], 4) if totals[name] > 0 else 0.0
        for name, _, _ in PICORV32_REGIONS
    }
