"""Shared RTL structure, line coverage rarity, fallback, and instruction-signal feature extraction."""

from __future__ import annotations

import ast
import functools
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = REPO_ROOT / "runner"
TESTS_DIR = REPO_ROOT / "tests"
DEFAULT_RTL = REPO_ROOT / "rtl" / "picorv32" / "picorv32.v"
DEFAULT_TESTS = TESTS_DIR / "test_isa_suite.py"

if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

import coverage as cov_mod  # noqa: E402

ACTIVE_REGIONS: tuple[str, ...] = tuple(
    name
    for name, _, _ in cov_mod.PICORV32_REGIONS
    if name not in {"ports_and_pcpi", "formal_and_aux"}
)

_INSTR_TOKEN_RE = re.compile(r"\binstr_([a-z0-9]+)\b")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")

# Composite decoder/ALU/LSU signals in PicoRV32 -> underlying RV32I mnemonics
_COMPOSITE_SIGNAL_MAP: dict[str, tuple[str, ...]] = {
    "is_lui_auipc_jal": ("lui", "auipc", "jal"),
    "is_lui_auipc_jal_jalr_addi_add_sub": ("lui", "auipc", "jal", "jalr", "addi", "add", "sub"),
    "alu_add_sub": ("lui", "auipc", "jal", "jalr", "addi", "add", "sub"),
    "is_slti_blt_slt": ("slti", "blt", "slt"),
    "alu_lts": ("slti", "blt", "slt", "bge"),
    "is_sltiu_bltu_sltu": ("sltiu", "bltu", "sltu"),
    "alu_ltu": ("sltiu", "bltu", "sltu", "bgeu"),
    "is_lbu_lhu_lw": ("lbu", "lhu", "lw"),
    "is_lb_lh_lw_lbu_lhu": ("lb", "lh", "lw", "lbu", "lhu"),
    "is_sb_sh_sw": ("sb", "sh", "sw"),
    "mem_wstrb": ("sb", "sh", "sw"),
    "mem_la_wstrb": ("sb", "sh", "sw"),
    "is_beq_bne_blt_bge_bltu_bgeu": ("beq", "bne", "blt", "bge", "bltu", "bgeu"),
    "is_compare": ("beq", "bne", "blt", "bge", "bltu", "bgeu", "slti", "slt", "sltiu", "sltu"),
    "alu_eq": ("beq", "bne"),
    "alu_shr": ("srl", "srli", "sra", "srai"),
    "alu_shl": ("sll", "slli"),
    "is_rdcycle_rdcycleh_rdinstr_rdinstrh": ("rdcycle", "rdinstret"),
}


@dataclass(frozen=True)
class RtlStructure:
    """Line-to-always-block and line-to-case-arm maps for ``picorv32.v``."""

    always_of_line: dict[int, int]
    lines_in_always: dict[int, list[int]]
    arm_of_line: dict[int, int]
    lines_in_arm: dict[int, list[int]]
    arm_header_line: dict[int, int]


def _strip_comments(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Strip ``//`` and ``/* ... */`` comments from one Verilog source line."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if in_block_comment:
            end_idx = line.find("*/", i)
            if end_idx == -1:
                return "", True
            in_block_comment = False
            i = end_idx + 2
        elif line.startswith("/*", i):
            in_block_comment = True
            i += 2
        elif line.startswith("//", i):
            break
        else:
            out.append(line[i])
            i += 1
    return "".join(out), in_block_comment


def parse_rtl_structure(rtl_lines: list[str]) -> RtlStructure:
    """Partition Verilog lines into enclosing ``always`` blocks and ``case`` arms."""
    always_of_line: dict[int, int] = {}
    lines_in_always: dict[int, list[int]] = {}
    arm_of_line: dict[int, int] = {}
    lines_in_arm: dict[int, list[int]] = {}
    arm_header_line: dict[int, int] = {}

    always_id = 0
    arm_id = 0
    in_always = False
    always_begin_depth = 0
    pending_always_stmt = False
    case_stack: list[tuple[int, int | None]] = []  # (begin_depth_at_case, current_arm_id)
    in_block_comment = False

    for idx, raw in enumerate(rtl_lines):
        ln = idx + 1
        code, in_block_comment = _strip_comments(raw, in_block_comment)
        stripped = code.strip()
        if not stripped or stripped.startswith("`"):
            if in_always:
                always_of_line[ln] = always_id
                lines_in_always.setdefault(always_id, []).append(ln)
            continue

        n_begin = len(re.findall(r"\bbegin\b", stripped))
        n_end = len(re.findall(r"\bend\b", stripped))

        if not in_always and re.match(r"^always\b", stripped):
            always_id += 1
            in_always = True
            always_begin_depth = 0
            pending_always_stmt = n_begin == 0
            always_of_line[ln] = always_id
            lines_in_always.setdefault(always_id, []).append(ln)
            always_begin_depth += n_begin - n_end
            if pending_always_stmt and ";" in stripped and n_begin == 0:
                in_always = False
                pending_always_stmt = False
            elif not pending_always_stmt and always_begin_depth <= 0:
                in_always = False
            continue

        if in_always:
            always_of_line[ln] = always_id
            lines_in_always.setdefault(always_id, []).append(ln)

            if re.match(r"^(case|casex|casez)\b", stripped):
                case_stack.append((always_begin_depth, None))
            elif re.match(r"^endcase\b", stripped):
                if case_stack:
                    case_stack.pop()
            elif case_stack:
                top_depth, cur_arm = case_stack[-1]
                # A case-arm label appears directly inside the case at top_depth
                if always_begin_depth == top_depth and re.match(r"^[^=;]+:\s*(begin\b.*)?$", stripped):
                    arm_id += 1
                    cur_arm = arm_id
                    case_stack[-1] = (top_depth, cur_arm)
                    arm_header_line[cur_arm] = ln
                if cur_arm is not None:
                    arm_of_line[ln] = cur_arm
                    lines_in_arm.setdefault(cur_arm, []).append(ln)

            always_begin_depth += n_begin - n_end
            if n_begin > 0:
                pending_always_stmt = False
            if pending_always_stmt and ";" in stripped and always_begin_depth <= 0:
                in_always = False
                pending_always_stmt = False
            elif not pending_always_stmt and always_begin_depth <= 0:
                in_always = False
                case_stack.clear()

    return RtlStructure(
        always_of_line=always_of_line,
        lines_in_always=lines_in_always,
        arm_of_line=arm_of_line,
        lines_in_arm=lines_in_arm,
        arm_header_line=arm_header_line,
    )


def _str_const(node: ast.AST) -> str | None:
    """Return string literal value if ``node`` is a string constant AST node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


@functools.lru_cache(maxsize=4)
def extract_test_instructions(test_file: Path = DEFAULT_TESTS) -> dict[str, set[str]]:
    """Statically extract the RISC-V mnemonics executed by each test in ``test_isa_suite.py``."""
    tree = ast.parse(test_file.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}

    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        is_cocotb = any(
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and d.func.attr == "test"
            for d in fn.decorator_list
        )
        if not is_cocotb:
            continue

        # Every _run_program / _store_result_and_halt test uses li (lui+addi) + sw + ebreak
        ops: set[str] = set()
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")

            if name in {"_assert_r_op", "_assert_i_op", "_assert_branch"} and len(node.args) >= 2:
                op = _str_const(node.args[1])
                if op:
                    ops.add(op)
                ops.update({"lui", "addi", "sw"})
            elif name in {"encode_r", "encode_i_alu", "encode_load", "encode_store", "encode_branch"} and node.args:
                op = _str_const(node.args[0])
                if op:
                    ops.add(op)
            elif name in {"lui", "auipc", "jal", "jalr"}:
                ops.add(name)
            elif name == "nop":
                ops.add("addi")
            elif name == "li":
                ops.update({"lui", "addi"})
            elif name == "_store_result_and_halt":
                ops.update({"lui", "addi", "sw"})
            elif name == "csrrs":
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Attribute):
                    if node.args[1].attr == "CSR_CYCLE":
                        ops.add("rdcycle")
                    elif node.args[1].attr == "CSR_INSTRET":
                        ops.add("rdinstret")
                else:
                    ops.update({"rdcycle", "rdinstret"})

        out[fn.name] = ops
    return out


def extract_line_instruction_signals(
    changed_lines: set[int],
    base_lines: list[str],
    rtl_struct: RtlStructure,
    new_lines: list[str] | None = None,
) -> set[str]:
    """Collect RV32I mnemonics from ``instr_*`` and composite signals near ``changed_lines``."""
    texts: list[str] = []
    for ln in sorted(changed_lines):
        if 1 <= ln <= len(base_lines):
            texts.append(base_lines[ln - 1])
        if new_lines is not None and 1 <= ln <= len(new_lines):
            texts.append(new_lines[ln - 1])
        arm_id = rtl_struct.arm_of_line.get(ln)
        if arm_id is not None:
            hdr_ln = rtl_struct.arm_header_line.get(arm_id)
            if hdr_ln and 1 <= hdr_ln <= len(base_lines):
                texts.append(base_lines[hdr_ln - 1])

    signals: set[str] = set()
    combined = "\n".join(texts)
    for m in _INSTR_TOKEN_RE.finditer(combined):
        tok = m.group(1)
        signals.add("rdinstret" if tok == "rdinstr" else tok)
    for ident in _IDENT_RE.findall(combined):
        if ident in _COMPOSITE_SIGNAL_MAP:
            signals.update(_COMPOSITE_SIGNAL_MAP[ident])
    return signals


def find_fallback_covered_lines(
    uncovered_lines: set[int],
    union_covered: set[int],
    rtl_struct: RtlStructure,
    max_per_line: int = 3,
) -> set[int]:
    """Find nearest covered lines in the same case arm, else always block, else region."""
    fallback: set[int] = set()
    for ln in sorted(uncovered_lines):
        candidates: list[int] = []
        arm_id = rtl_struct.arm_of_line.get(ln)
        if arm_id is not None:
            candidates = [c for c in rtl_struct.lines_in_arm.get(arm_id, []) if c in union_covered]
        if not candidates:
            always_id = rtl_struct.always_of_line.get(ln)
            if always_id is not None:
                candidates = [c for c in rtl_struct.lines_in_always.get(always_id, []) if c in union_covered]
        if not candidates:
            reg = cov_mod.line_to_region(ln)
            candidates = [c for c in union_covered if cov_mod.line_to_region(c) == reg]

        candidates.sort(key=lambda c: (abs(c - ln), c))
        fallback.update(candidates[:max_per_line])
    return fallback


class CoverageContext:
    """Cached pre-run baseline RTL, coverage reachability, and test instruction metadata."""

    def __init__(
        self,
        baseline_cov: dict[str, Any],
        base_lines: list[str],
        test_instrs: dict[str, set[str]],
    ) -> None:
        """Precompute per-line reach counts and per-instruction rarity."""
        self.baseline_cov = baseline_cov
        self.base_lines = base_lines
        self.rtl_struct = parse_rtl_structure(base_lines)
        self.test_instrs = test_instrs

        self.test_covered_lines: dict[str, set[int]] = {
            tid: set(info.get("covered_lines", [])) for tid, info in baseline_cov.items()
        }
        self.line_reach_count: dict[int, int] = {}
        self.union_covered: set[int] = set()
        for cov_set in self.test_covered_lines.values():
            self.union_covered.update(cov_set)
            for ln in cov_set:
                self.line_reach_count[ln] = self.line_reach_count.get(ln, 0) + 1

        self.instr_test_count: dict[str, int] = {}
        for ops in test_instrs.values():
            for op in ops:
                self.instr_test_count[op] = self.instr_test_count.get(op, 0) + 1

    @classmethod
    def from_disk(
        cls,
        baseline_cov: dict[str, Any],
        rtl_path: Path = DEFAULT_RTL,
        test_file: Path = DEFAULT_TESTS,
    ) -> "CoverageContext":
        """Build a ``CoverageContext`` from ``picorv32.v`` and ``test_isa_suite.py``."""
        base_lines = rtl_path.read_text(encoding="utf-8", errors="replace").splitlines()
        test_instrs = extract_test_instructions(test_file)
        return cls(baseline_cov=baseline_cov, base_lines=base_lines, test_instrs=test_instrs)

    def build_commit_metadata(
        self,
        changed_lines: set[int],
        new_lines: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute static pre-run properties of one commit's edited RTL lines."""
        n_changed = max(1, len(changed_lines))
        reach_counts = [self.line_reach_count.get(ln, 0) for ln in changed_lines]
        covered_changed = {ln for ln in changed_lines if self.line_reach_count.get(ln, 0) > 0}
        edited_uncovered = int(len(covered_changed) == 0)

        min_reach = min((c for c in reach_counts if c > 0), default=0)
        fallback_lines = (
            find_fallback_covered_lines(changed_lines, self.union_covered, self.rtl_struct)
            if edited_uncovered
            else set()
        )
        edited_signals = extract_line_instruction_signals(
            changed_lines,
            self.base_lines,
            self.rtl_struct,
            new_lines=new_lines,
        )
        return {
            "changed_lines": changed_lines,
            "n_changed": n_changed,
            "edited_line_uncovered": edited_uncovered,
            "changed_line_min_reach": min_reach,
            "fallback_lines": fallback_lines,
            "edited_signals": edited_signals,
        }

    def test_feature_dict(
        self,
        test_id: str,
        changed_regions: set[str],
        commit_meta: dict[str, Any],
    ) -> dict[str, float | int]:
        """Return all line, rarity, fallback, signal-overlap, and region coverage features for one test."""
        cov_info = self.baseline_cov[test_id]
        reg_cov: dict[str, float] = cov_info["regions"]
        cov_lines = self.test_covered_lines[test_id]
        changed_lines: set[int] = commit_meta["changed_lines"]
        n_changed: int = commit_meta["n_changed"]

        direct_hits = cov_lines & changed_lines
        line_hits = len(direct_hits)
        rarity_weights = [1.0 / self.line_reach_count[ln] for ln in direct_hits if self.line_reach_count.get(ln, 0) > 0]

        fb_lines: set[int] = commit_meta["fallback_lines"]
        fb_hits = cov_lines & fb_lines if fb_lines else set()
        fb_rarity = [1.0 / self.line_reach_count[ln] for ln in fb_hits if self.line_reach_count.get(ln, 0) > 0]
        uncovered = int(commit_meta["edited_line_uncovered"])

        eff_hits = len(fb_hits) if uncovered else line_hits
        eff_frac = (len(fb_hits) / len(fb_lines) if fb_lines else 0.0) if uncovered else (line_hits / n_changed)
        eff_rarity_weights = fb_rarity if uncovered else rarity_weights

        edited_signals: set[str] = commit_meta["edited_signals"]
        test_ops = self.test_instrs.get(test_id, set())
        sig_hits = edited_signals & test_ops if edited_signals else set()
        sig_rarity = [
            1.0 / self.instr_test_count[op]
            for op in sig_hits
            if self.instr_test_count.get(op, 0) > 0
        ]

        changed_cov_vals = [reg_cov.get(r, 0.0) for r in changed_regions if r in reg_cov]
        feats: dict[str, float | int] = {
            "touches_changed_line": int(line_hits > 0),
            "changed_lines_hit_count": line_hits,
            "changed_lines_hit_frac": line_hits / n_changed,
            "changed_line_min_reach": int(commit_meta["changed_line_min_reach"]),
            "changed_line_rarity_sum": sum(rarity_weights),
            "changed_line_rarity_max": max(rarity_weights) if rarity_weights else 0.0,
            "edited_line_uncovered": uncovered,
            "fallback_line_hits": len(fb_hits),
            "fallback_line_hit_frac": len(fb_hits) / len(fb_lines) if fb_lines else 0.0,
            "fallback_line_rarity_max": max(fb_rarity) if fb_rarity else 0.0,
            "effective_line_hits": eff_hits,
            "effective_line_hit_frac": eff_frac,
            "effective_line_rarity_sum": sum(eff_rarity_weights),
            "effective_line_rarity_max": max(eff_rarity_weights) if eff_rarity_weights else 0.0,
            "instr_signal_overlap_count": len(sig_hits),
            "instr_signal_overlap_frac": len(sig_hits) / len(edited_signals) if edited_signals else 0.0,
            "instr_signal_rarity_sum": sum(sig_rarity),
            "changed_region_cov_sum": sum(changed_cov_vals),
            "changed_region_cov_max": max(changed_cov_vals) if changed_cov_vals else 0.0,
            "changed_region_cov_mean": (
                sum(changed_cov_vals) / len(changed_cov_vals) if changed_cov_vals else 0.0
            ),
            "baseline_lines_covered": len(cov_lines),
        }
        for reg in ACTIVE_REGIONS:
            feats[f"diff_reg_{reg}"] = int(reg in changed_regions)
            feats[f"cov_reg_{reg}"] = float(reg_cov.get(reg, 0.0))
        return feats
