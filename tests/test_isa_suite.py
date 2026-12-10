"""Diverse RV32I and PicoRV32 hardware-corner-case cocotb test suite."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

import rv32_asm as asm
import tb_helpers

RESULT_ADDR = 0x0000_0100
DATA_ADDR = 0x0000_0200


async def _run_program(
    dut: Any,
    words: list[int],
    *,
    wait_cycles: int = 0,
    max_cycles: int = 1000,
    initial_mem: dict[int, int] | None = None,
) -> dict[int, int]:
    """Assemble ``words``, reset PicoRV32, run until ``trap == 1``, and return memory."""
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    mem = asm.assemble(words)
    if initial_mem:
        mem.update(initial_mem)

    await tb_helpers.reset_dut(dut)
    cocotb.start_soon(tb_helpers.run_memory_responder(dut, mem, wait_cycles=wait_cycles))

    for _ in range(max_cycles):
        await RisingEdge(dut.clk)
        if int(dut.trap.value) == 1:
            break

    assert int(dut.trap.value) == 1, f"PicoRV32 did not trap within {max_cycles} cycles"
    return mem


def _store_result_and_halt(reg: int = 3, addr: int = RESULT_ADDR) -> list[int]:
    """Emit instructions to store ``reg`` into ``addr`` and halt with ``ebreak``."""
    return [
        *asm.li(30, addr),
        asm.encode_store("sw", 30, reg, 0),
        asm.ebreak(),
    ]


async def _assert_r_op(dut: Any, op: str, a: int, b: int, expected: int) -> None:
    """Execute ``op x3, x1, x2`` and assert ``mem[RESULT_ADDR] == expected``."""
    prog = [
        *asm.li(1, a),
        *asm.li(2, b),
        asm.encode_r(op, 3, 1, 2),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == (expected & 0xFFFF_FFFF)


async def _assert_i_op(dut: Any, op: str, a: int, imm: int, expected: int) -> None:
    """Execute ``op x3, x1, imm`` and assert ``mem[RESULT_ADDR] == expected``."""
    prog = [
        *asm.li(1, a),
        asm.encode_i_alu(op, 3, 1, imm),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == (expected & 0xFFFF_FFFF)


async def _assert_branch(
    dut: Any, op: str, a: int, b: int, *, expect_taken: bool
) -> None:
    """Verify whether conditional branch ``op x1, x2`` is taken or falls through."""
    prog = [
        *asm.li(1, a),
        *asm.li(2, b),
        asm.encode_i_alu("addi", 3, 0, 1),  # default: taken marker = 1
        asm.encode_branch(op, 1, 2, 8),     # skip next insn if taken
        asm.encode_i_alu("addi", 3, 0, 2),  # fall-through overwrites marker = 2
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    expected = 1 if expect_taken else 2
    assert mem.get(RESULT_ADDR) == expected


# --- Arithmetic & x0 ---

@cocotb.test()
async def test_add_basic(dut: Any) -> None:
    """Verify basic R-type addition."""
    await _assert_r_op(dut, "add", 15, 27, 42)


@cocotb.test()
async def test_add_wraparound(dut: Any) -> None:
    """Verify 32-bit unsigned addition wraparound."""
    await _assert_r_op(dut, "add", 0xFFFF_FFFF, 1, 0)


@cocotb.test()
async def test_sub_basic(dut: Any) -> None:
    """Verify basic R-type subtraction."""
    await _assert_r_op(dut, "sub", 100, 58, 42)


@cocotb.test()
async def test_sub_underflow(dut: Any) -> None:
    """Verify 32-bit subtraction borrow wraparound."""
    await _assert_r_op(dut, "sub", 0, 1, 0xFFFF_FFFF)


@cocotb.test()
async def test_addi_negative(dut: Any) -> None:
    """Verify sign-extended negative immediate in ADDI."""
    await _assert_i_op(dut, "addi", 10, -25, 0xFFFF_FFF1)


@cocotb.test()
async def test_x0_immutable(dut: Any) -> None:
    """Verify writes to x0 leave x0 hardwired to zero."""
    prog = [
        asm.encode_i_alu("addi", 0, 0, 99),
        asm.encode_r("add", 3, 0, 0),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0


# --- Bitwise Logic ---

@cocotb.test()
async def test_and_mask(dut: Any) -> None:
    """Verify R-type bitwise AND."""
    await _assert_r_op(dut, "and", 0xF0F0_AA55, 0x0FF0_FF0F, 0x00F0_AA05)


@cocotb.test()
async def test_andi_mask(dut: Any) -> None:
    """Verify I-type bitwise ANDI."""
    await _assert_i_op(dut, "andi", 0x1234_5678, 0x0FF, 0x78)


@cocotb.test()
async def test_or_combine(dut: Any) -> None:
    """Verify R-type bitwise OR."""
    await _assert_r_op(dut, "or", 0xA000_0050, 0x0B00_000C, 0xAB00_005C)


@cocotb.test()
async def test_ori_combine(dut: Any) -> None:
    """Verify I-type bitwise ORI."""
    await _assert_i_op(dut, "ori", 0x1234_5000, 0x5A5, 0x1234_55A5)


@cocotb.test()
async def test_xor_toggle(dut: Any) -> None:
    """Verify R-type bitwise XOR."""
    await _assert_r_op(dut, "xor", 0xAAAA_5555, 0xFFFF_00FF, 0x5555_55AA)


@cocotb.test()
async def test_xori_invert(dut: Any) -> None:
    """Verify bitwise NOT via XORI with -1."""
    await _assert_i_op(dut, "xori", 0x1234_5678, -1, 0xEDCB_A987)


# --- Comparisons ---

@cocotb.test()
async def test_slt_signed_neg_vs_pos(dut: Any) -> None:
    """Verify signed SLT treats 0xFFFFFFFB (-5) as less than 3."""
    await _assert_r_op(dut, "slt", 0xFFFF_FFFB, 3, 1)


@cocotb.test()
async def test_sltu_unsigned_neg_vs_pos(dut: Any) -> None:
    """Verify unsigned SLTU treats 0xFFFFFFFB as greater than 3."""
    await _assert_r_op(dut, "sltu", 0xFFFF_FFFB, 3, 0)


@cocotb.test()
async def test_slti_boundary(dut: Any) -> None:
    """Verify signed SLTI comparison against negative immediate."""
    await _assert_i_op(dut, "slti", 0xFFFF_FFF0, -10, 1)


@cocotb.test()
async def test_sltiu_zero_neq(dut: Any) -> None:
    """Verify SLTIU with 1 acts as == 0 test."""
    await _assert_i_op(dut, "sltiu", 0, 1, 1)


# --- Shifts ---

@cocotb.test()
async def test_sll_shift(dut: Any) -> None:
    """Verify R-type logical left shift."""
    await _assert_r_op(dut, "sll", 0x0000_000F, 8, 0x0000_0F00)


@cocotb.test()
async def test_slli_shift(dut: Any) -> None:
    """Verify immediate logical left shift."""
    await _assert_i_op(dut, "slli", 0x1, 31, 0x8000_0000)


@cocotb.test()
async def test_srl_logical(dut: Any) -> None:
    """Verify R-type logical right shift fills MSB with zeros."""
    await _assert_r_op(dut, "srl", 0x8000_0000, 4, 0x0800_0000)


@cocotb.test()
async def test_srli_logical(dut: Any) -> None:
    """Verify immediate logical right shift."""
    await _assert_i_op(dut, "srli", 0xF000_0000, 16, 0x0000_F000)


@cocotb.test()
async def test_sra_arithmetic(dut: Any) -> None:
    """Verify R-type arithmetic right shift preserves sign bit."""
    await _assert_r_op(dut, "sra", 0x8000_0000, 4, 0xF800_0000)


@cocotb.test()
async def test_srai_arithmetic(dut: Any) -> None:
    """Verify immediate arithmetic right shift preserves sign bit."""
    await _assert_i_op(dut, "srai", 0x8000_0000, 31, 0xFFFF_FFFF)


@cocotb.test()
async def test_shift_zero(dut: Any) -> None:
    """Verify shifting by 0 leaves the value unchanged."""
    await _assert_r_op(dut, "sll", 0xCAFE_BABE, 0, 0xCAFE_BABE)


# --- Upper Immediates ---

@cocotb.test()
async def test_lui_upper(dut: Any) -> None:
    """Verify LUI loads upper 20 bits with low 12 bits zeroed."""
    prog = [asm.lui(3, 0xABCDE), *_store_result_and_halt(3)]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0xABCDE000


@cocotb.test()
async def test_auipc_pc_relative(dut: Any) -> None:
    """Verify AUIPC adds current PC to upper immediate."""
    prog = [
        asm.nop(),          # 0x00
        asm.nop(),          # 0x04
        asm.auipc(3, 0x1),  # 0x08 -> x3 = 0x08 + 0x1000 = 0x1008
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0x0000_1008


# --- Conditional Branches ---

@cocotb.test()
async def test_beq_taken(dut: Any) -> None:
    """Verify BEQ branches when operands are equal."""
    await _assert_branch(dut, "beq", 123, 123, expect_taken=True)


@cocotb.test()
async def test_beq_not_taken(dut: Any) -> None:
    """Verify BEQ falls through when operands differ."""
    await _assert_branch(dut, "beq", 123, 124, expect_taken=False)


@cocotb.test()
async def test_bne_taken(dut: Any) -> None:
    """Verify BNE branches when operands differ."""
    await _assert_branch(dut, "bne", 123, 124, expect_taken=True)


@cocotb.test()
async def test_blt_signed(dut: Any) -> None:
    """Verify signed BLT branches on -1 < 1."""
    await _assert_branch(dut, "blt", 0xFFFF_FFFF, 1, expect_taken=True)


@cocotb.test()
async def test_bge_signed(dut: Any) -> None:
    """Verify signed BGE branches on 5 >= -5."""
    await _assert_branch(dut, "bge", 5, 0xFFFF_FFFB, expect_taken=True)


@cocotb.test()
async def test_bltu_unsigned(dut: Any) -> None:
    """Verify unsigned BLTU does NOT branch on 0xFFFFFFFF < 1."""
    await _assert_branch(dut, "bltu", 0xFFFF_FFFF, 1, expect_taken=False)


@cocotb.test()
async def test_bgeu_unsigned(dut: Any) -> None:
    """Verify unsigned BGEU branches on 0xFFFFFFFF >= 1."""
    await _assert_branch(dut, "bgeu", 0xFFFF_FFFF, 1, expect_taken=True)


@cocotb.test()
async def test_loop_sum_1_to_10(dut: Any) -> None:
    """Verify backward branch loop summing integers 1..10 equals 55."""
    prog = [
        asm.encode_i_alu("addi", 1, 0, 1),    # x1 = i = 1
        asm.encode_i_alu("addi", 2, 0, 11),   # x2 = limit = 11
        asm.encode_i_alu("addi", 3, 0, 0),    # x3 = sum = 0
        # loop @ byte 0x0C:
        asm.encode_r("add", 3, 3, 1),         # sum += i
        asm.encode_i_alu("addi", 1, 1, 1),    # i += 1
        asm.encode_branch("blt", 1, 2, -8),   # if i < 11 goto loop
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 55


# --- Jumps ---

@cocotb.test()
async def test_jal_forward_and_link(dut: Any) -> None:
    """Verify JAL jumps forward and saves PC+4 in link register."""
    prog = [
        asm.jal(3, 8),                       # 0x00: x3 = 0x04, goto 0x08
        asm.encode_i_alu("addi", 3, 0, 99),  # 0x04: skipped
        *_store_result_and_halt(3),          # 0x08
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0x0000_0004


@cocotb.test()
async def test_jalr_indirect_and_lsb_clear(dut: Any) -> None:
    """Verify JALR clears target LSB and saves return address."""
    prog = [
        asm.encode_i_alu("addi", 1, 0, 0x10),  # 0x00: base = 0x10
        asm.jalr(3, 1, 1),                     # 0x04: target=(0x10+1)&~1=0x10, x3=0x08
        asm.encode_i_alu("addi", 3, 0, 99),    # 0x08: skipped
        asm.nop(),                             # 0x0C: skipped
        *_store_result_and_halt(3),            # 0x10
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0x0000_0008


# --- Loads & Stores ---

@cocotb.test()
async def test_sw_lw_roundtrip(dut: Any) -> None:
    """Verify full-word store followed by load round-trip."""
    prog = [
        *asm.li(1, 0xCAFE_BABE),
        *asm.li(2, DATA_ADDR),
        asm.encode_store("sw", 2, 1, 0),
        asm.encode_load("lw", 3, 2, 0),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0xCAFE_BABE


@cocotb.test()
async def test_sb_lb_signed_bytes(dut: Any) -> None:
    """Verify SB + LB sign-extends bit 7 across byte lanes."""
    prog = [
        *asm.li(2, DATA_ADDR),
        asm.encode_i_alu("addi", 1, 0, 0x85),
        asm.encode_store("sb", 2, 1, 2),
        asm.encode_load("lb", 3, 2, 2),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0xFFFF_FF85


@cocotb.test()
async def test_sb_lbu_unsigned_bytes(dut: Any) -> None:
    """Verify SB + LBU zero-extends byte lanes."""
    prog = [
        *asm.li(2, DATA_ADDR),
        asm.encode_i_alu("addi", 1, 0, 0x85),
        asm.encode_store("sb", 2, 1, 3),
        asm.encode_load("lbu", 3, 2, 3),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0x0000_0085


@cocotb.test()
async def test_sh_lh_signed_halfwords(dut: Any) -> None:
    """Verify SH + LH sign-extends bit 15 on upper halfword lane."""
    prog = [
        *asm.li(2, DATA_ADDR),
        *asm.li(1, 0x8001),
        asm.encode_store("sh", 2, 1, 2),
        asm.encode_load("lh", 3, 2, 2),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0xFFFF_8001


@cocotb.test()
async def test_sh_lhu_unsigned_halfwords(dut: Any) -> None:
    """Verify SH + LHU zero-extends upper halfword lane."""
    prog = [
        *asm.li(2, DATA_ADDR),
        *asm.li(1, 0x8001),
        asm.encode_store("sh", 2, 1, 0),
        asm.encode_load("lhu", 3, 2, 0),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 0x0000_8001


@cocotb.test()
async def test_byte_lane_preservation(dut: Any) -> None:
    """Verify SB modifies only the targeted byte without corrupting neighbors."""
    prog = [
        *asm.li(2, DATA_ADDR),
        asm.encode_i_alu("addi", 1, 0, 0xAA),
        asm.encode_store("sb", 2, 1, 1),
        asm.encode_load("lw", 3, 2, 0),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog, initial_mem={DATA_ADDR: 0x1122_3344})
    assert mem.get(RESULT_ADDR) == 0x1122_AA44


# --- Hazards, Stalls, Counters, Traps & Reset ---

@cocotb.test()
async def test_mem_wait_states_stall(dut: Any) -> None:
    """Verify CPU handles multi-cycle memory wait states cleanly."""
    prog = [
        *asm.li(1, 19),
        *asm.li(2, 23),
        asm.encode_r("add", 3, 1, 2),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog, wait_cycles=3, max_cycles=1500)
    assert mem.get(RESULT_ADDR) == 42


@cocotb.test()
async def test_alu_back_to_back_hazard(dut: Any) -> None:
    """Verify back-to-back RAW dependencies across sequential ALU ops."""
    prog = [
        asm.encode_i_alu("addi", 1, 0, 5),
        asm.encode_i_alu("addi", 2, 1, 7),
        asm.encode_r("add", 3, 1, 2),
        asm.encode_r("sub", 3, 3, 1),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 12


@cocotb.test()
async def test_load_use_hazard(dut: Any) -> None:
    """Verify load value is immediately available to the next ALU instruction."""
    prog = [
        *asm.li(1, DATA_ADDR),
        asm.encode_load("lw", 2, 1, 0),
        asm.encode_i_alu("addi", 3, 2, 10),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog, initial_mem={DATA_ADDR: 32})
    assert mem.get(RESULT_ADDR) == 42


@cocotb.test()
async def test_rdcycle_counter_increments(dut: Any) -> None:
    """Verify RDCYCLE hardware counter increases across instructions."""
    prog = [
        asm.csrrs(1, asm.CSR_CYCLE),
        asm.nop(),
        asm.nop(),
        asm.csrrs(2, asm.CSR_CYCLE),
        asm.encode_r("sub", 3, 2, 1),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR, 0) > 0


@cocotb.test()
async def test_rdinstret_counter(dut: Any) -> None:
    """Verify RDINSTRET counter increments across retired instructions."""
    prog = [
        asm.csrrs(1, asm.CSR_INSTRET),
        asm.nop(),
        asm.nop(),
        asm.csrrs(2, asm.CSR_INSTRET),
        asm.encode_r("sub", 3, 2, 1),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == 3


@cocotb.test()
async def test_illegal_insn_traps(dut: Any) -> None:
    """Verify an illegal opcode traps immediately before reaching later stores."""
    prog = [
        0x0000_0000,  # illegal instruction
        *_store_result_and_halt(0),
    ]
    mem = await _run_program(dut, prog)
    assert RESULT_ADDR not in mem


@cocotb.test()
async def test_mid_run_reset_recovery(dut: Any) -> None:
    """Verify asserting resetn=0 mid-program restarts execution cleanly from 0x0."""
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    prog = [
        asm.nop(),
        asm.nop(),
        asm.encode_i_alu("addi", 3, 0, 77),
        *_store_result_and_halt(3),
    ]
    mem = asm.assemble(prog)
    await tb_helpers.reset_dut(dut)
    cocotb.start_soon(tb_helpers.run_memory_responder(dut, mem))

    for _ in range(10):
        await RisingEdge(dut.clk)

    # Assert reset mid-execution and clear memory result
    mem.pop(RESULT_ADDR, None)
    await tb_helpers.reset_dut(dut, cycles=5)

    for _ in range(400):
        await RisingEdge(dut.clk)
        if int(dut.trap.value) == 1:
            break

    assert int(dut.trap.value) == 1
    assert mem.get(RESULT_ADDR) == 77


@cocotb.test()
async def test_random_alu_mix(dut: Any) -> None:
    """Seed-driven randomized ALU verification against a Python reference."""
    a = random.getrandbits(32)
    b = random.getrandbits(32)
    expected = ((a + b) ^ (a - b)) & 0xFFFF_FFFF
    prog = [
        *asm.li(1, a),
        *asm.li(2, b),
        asm.encode_r("add", 4, 1, 2),
        asm.encode_r("sub", 5, 1, 2),
        asm.encode_r("xor", 3, 4, 5),
        *_store_result_and_halt(3),
    ]
    mem = await _run_program(dut, prog)
    assert mem.get(RESULT_ADDR) == expected


def test_isa_suite_passes(tmp_path: Path) -> None:
    """Build PicoRV32 once with Verilator and assert all 49 cocotb tests pass."""
    build_dir = tmp_path / "sim_build"
    results_xml = tmp_path / "results.xml"
    tb_helpers.build_picorv32(build_dir, coverage=False)
    tb_helpers.run_cocotb_module(
        test_module="test_isa_suite",
        build_dir=build_dir,
        results_xml=results_xml,
        seed=42,
    )
    tree = ET.parse(results_xml)
    testcases = tree.findall(".//testcase")
    failures = [tc.attrib.get("name") for tc in testcases if tc.find("failure") is not None]
    assert len(testcases) == 49, f"Expected 49 cocotb tests, found {len(testcases)}"
    assert not failures, f"Failed cocotb tests: {failures}"
