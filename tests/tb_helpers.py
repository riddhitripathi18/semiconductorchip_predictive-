"""Shared cocotb and Verilator testbench helpers for PicoRV32."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import cocotb_tools.config
from cocotb.triggers import RisingEdge
from cocotb_tools.runner import get_runner

REPO_ROOT = Path(__file__).resolve().parent.parent
PICORV32_V = REPO_ROOT / "rtl" / "picorv32" / "picorv32.v"


def verilator_build_args(coverage: bool = False) -> list[str]:
    """Return Verilator compiler flags, including coverage and Windows linker flags."""
    args = ["-Wno-lint"]
    if coverage:
        args.append("--coverage-line")
    if sys.platform == "win32":
        args += ["-LDFLAGS", "-lgpi"]
    return args


def verilator_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return environment variables needed to build and run Verilator + cocotb."""
    env: dict[str, str] = {}
    if sys.platform == "win32":
        libs_dir = str(cocotb_tools.config.libs_dir)
        env["PATH"] = f"{libs_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        # GCC 16 on MSYS2 UCRT64 hits a missing libstdc++ move-ctor symbol under -Os,
        # and ld.exe misparses -Wl,-export_dynamic as entry point -e xport_dynamic.
        os.environ.setdefault(
            "MAKEFLAGS", "OPT_FAST=-O2 OPT_GLOBAL=-O2 CFG_LDFLAGS_DYNAMIC="
        )
    if extra_env:
        env.update(extra_env)
    return env


def build_picorv32(
    build_dir: Path,
    rtl_path: Path = PICORV32_V,
    coverage: bool = False,
    parameters: dict[str, object] | None = None,
    always: bool = False,
) -> None:
    """Compile the PicoRV32 Verilog source into a Verilator cocotb binary."""
    verilator_env()
    runner = get_runner("verilator")
    runner.build(
        sources=[rtl_path],
        hdl_toplevel="picorv32",
        build_dir=build_dir,
        build_args=verilator_build_args(coverage=coverage),
        parameters=parameters or {},
        always=always,
    )


def run_cocotb_module(
    test_module: str | list[str],
    build_dir: Path,
    results_xml: Path,
    test_dir: Path | None = None,
    testcase: str | list[str] | None = None,
    seed: int | None = None,
    coverage_dat: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> Path:
    """Run a cocotb test module against a prebuilt Verilator binary."""
    runner = get_runner("verilator")
    plusargs: list[str] = []
    if coverage_dat is not None:
        coverage_dat.parent.mkdir(parents=True, exist_ok=True)
        plusargs.append(f"+verilator+coverage+file+{coverage_dat.as_posix()}")

    return runner.test(
        hdl_toplevel="picorv32",
        hdl_toplevel_lang="verilog",
        test_module=test_module,
        test_dir=test_dir or (REPO_ROOT / "tests"),
        build_dir=build_dir,
        testcase=testcase,
        seed=seed,
        plusargs=plusargs,
        extra_env=verilator_env(extra_env),
        results_xml=str(results_xml),
    )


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


async def run_memory_responder(
    dut: Any,
    mem: dict[int, int],
    wait_cycles: int = 0,
) -> None:
    """Serve PicoRV32 instruction fetches and byte-masked writes with optional stalls."""
    while True:
        await RisingEdge(dut.clk)
        dut.mem_ready.value = 0
        if int(dut.resetn.value) == 0:
            continue
        if int(dut.mem_valid.value) == 1:
            for _ in range(wait_cycles):
                await RisingEdge(dut.clk)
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
