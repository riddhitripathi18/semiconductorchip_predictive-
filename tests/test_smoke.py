"""First cocotb + Verilator smoke test on PicoRV32."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import cocotb
import cocotb_tools.config
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from cocotb_tools.runner import get_runner

REPO_ROOT = Path(__file__).resolve().parent.parent
PICORV32_V = REPO_ROOT / "rtl" / "picorv32" / "picorv32.v"


async def reset_dut(dut: Any, cycles: int = 5) -> None:
    """Drive safe default inputs and hold active-low reset for ``cycles`` clocks."""
    dut.resetn.value = 0
    dut.mem_ready.value = 0
    dut.mem_rdata.value = 0
    dut.pcpi_wr.value = 0
    dut.pcpi_rd.value = 0
    dut.pcpi_wait.value = 0
    dut.pcpi_ready.value = 0
    dut.irq.value = 0
    for _ in range(cycles):
        await RisingEdge(dut.clk)
    dut.resetn.value = 1


async def run_memory_responder(dut: Any, mem: dict[int, int]) -> None:
    """Serve PicoRV32 instruction fetches and data reads/writes from ``mem``."""
    while True:
        await RisingEdge(dut.clk)
        dut.mem_ready.value = 0
        if int(dut.resetn.value) == 0:
            continue
        if int(dut.mem_valid.value) == 1:
            addr = int(dut.mem_addr.value)
            wstrb = int(dut.mem_wstrb.value)
            if wstrb == 0:
                dut.mem_rdata.value = mem.get(addr, 0)
            else:
                old_word = mem.get(addr, 0)
                wdata = int(dut.mem_wdata.value)
                new_word = old_word
                for byte_idx in range(4):
                    if wstrb & (1 << byte_idx):
                        mask = 0xFF << (8 * byte_idx)
                        new_word = (new_word & ~mask) | (wdata & mask)
                mem[addr] = new_word
            dut.mem_ready.value = 1
            await RisingEdge(dut.clk)
            dut.mem_ready.value = 0


@cocotb.test()
async def smoke_addi_sw_ebreak(dut: Any) -> None:
    """Execute ADDI + SW + EBREAK on PicoRV32 and verify memory write and trap."""
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())

    # Tiny RV32I program: x1 = 42; x2 = 0x100; mem[x2] = x1; EBREAK
    mem: dict[int, int] = {
        0x0000_0000: 0x02A00093,  # addi x1, x0, 42
        0x0000_0004: 0x10000113,  # addi x2, x0, 0x100
        0x0000_0008: 0x00112023,  # sw   x1, 0(x2)
        0x0000_000C: 0x00100073,  # ebreak
    }

    await reset_dut(dut)
    cocotb.start_soon(run_memory_responder(dut, mem))

    for _ in range(200):
        await RisingEdge(dut.clk)
        if int(dut.trap.value) == 1:
            break

    assert int(dut.trap.value) == 1, "PicoRV32 did not reach EBREAK trap within 200 cycles"
    assert mem.get(0x0000_0100) == 42, f"Expected mem[0x100] == 42, got {mem.get(0x0000_0100)}"


def test_picorv32_smoke(tmp_path: Path) -> None:
    """Build PicoRV32 with Verilator and run the cocotb smoke test."""
    runner = get_runner("verilator")
    build_dir = tmp_path / "sim_build"
    build_args = ["-Wno-lint"]
    extra_env: dict[str, str] = {}
    if sys.platform == "win32":
        build_args += ["-LDFLAGS", "-lgpi"]
        libs_dir = str(cocotb_tools.config.libs_dir)
        extra_env["PATH"] = f"{libs_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        # GCC 16 on MSYS2 UCRT64 hits a missing libstdc++ move-ctor symbol under -Os,
        # and ld.exe misparses -Wl,-export_dynamic as entry point -e xport_dynamic.
        os.environ.setdefault("MAKEFLAGS", "OPT_FAST=-O2 OPT_GLOBAL=-O2 CFG_LDFLAGS_DYNAMIC=")

    runner.build(
        sources=[PICORV32_V],
        hdl_toplevel="picorv32",
        build_dir=build_dir,
        build_args=build_args,
        always=True,
    )
    runner.test(
        hdl_toplevel="picorv32",
        test_module="test_smoke",
        test_dir=REPO_ROOT / "tests",
        build_dir=build_dir,
        extra_env=extra_env,
        results_xml=str(tmp_path / "results.xml"),
    )
