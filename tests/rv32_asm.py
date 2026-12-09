"""Minimal pure-Python RISC-V (RV32I) machine-code assembler for cocotb tests."""

from __future__ import annotations

# Standard RISC-V CSR addresses supported by PicoRV32 (ENABLE_COUNTERS=1)
CSR_CYCLE = 0xC00
CSR_INSTRET = 0xC02
CSR_CYCLEH = 0xC80
CSR_INSTRETH = 0xC82

_R_OPS: dict[str, tuple[int, int]] = {
    "add": (0x0, 0x00),
    "sub": (0x0, 0x20),
    "sll": (0x1, 0x00),
    "slt": (0x2, 0x00),
    "sltu": (0x3, 0x00),
    "xor": (0x4, 0x00),
    "srl": (0x5, 0x00),
    "sra": (0x5, 0x20),
    "or": (0x6, 0x00),
    "and": (0x7, 0x00),
}

_I_ALU_OPS: dict[str, int] = {
    "addi": 0x0,
    "slti": 0x2,
    "sltiu": 0x3,
    "xori": 0x4,
    "ori": 0x6,
    "andi": 0x7,
}

_SHIFT_I_OPS: dict[str, tuple[int, int]] = {
    "slli": (0x1, 0x00),
    "srli": (0x5, 0x00),
    "srai": (0x5, 0x20),
}

_LOAD_OPS: dict[str, int] = {
    "lb": 0x0,
    "lh": 0x1,
    "lw": 0x2,
    "lbu": 0x4,
    "lhu": 0x5,
}

_STORE_OPS: dict[str, int] = {
    "sb": 0x0,
    "sh": 0x1,
    "sw": 0x2,
}

_BRANCH_OPS: dict[str, int] = {
    "beq": 0x0,
    "bne": 0x1,
    "blt": 0x4,
    "bge": 0x5,
    "bltu": 0x6,
    "bgeu": 0x7,
}


def _reg(idx: int) -> int:
    """Validate and mask a 5-bit RISC-V general-purpose register index."""
    if not 0 <= idx < 32:
        raise ValueError(f"Register index out of range [0, 31]: {idx}")
    return idx


def encode_r(op: str, rd: int, rs1: int, rs2: int) -> int:
    """Encode an R-type RV32I arithmetic/logic instruction."""
    funct3, funct7 = _R_OPS[op]
    return (
        ((funct7 & 0x7F) << 25)
        | (_reg(rs2) << 20)
        | (_reg(rs1) << 15)
        | (funct3 << 12)
        | (_reg(rd) << 7)
        | 0x33
    )


def encode_i(opcode: int, funct3: int, rd: int, rs1: int, imm: int) -> int:
    """Encode a generic I-type instruction with a 12-bit immediate."""
    return (
        ((imm & 0xFFF) << 20)
        | (_reg(rs1) << 15)
        | ((funct3 & 0x7) << 12)
        | (_reg(rd) << 7)
        | (opcode & 0x7F)
    )


def encode_i_alu(op: str, rd: int, rs1: int, imm: int) -> int:
    """Encode an I-type ALU immediate or shift-immediate instruction."""
    if op in _I_ALU_OPS:
        return encode_i(0x13, _I_ALU_OPS[op], rd, rs1, imm)
    if op in _SHIFT_I_OPS:
        funct3, funct7 = _SHIFT_I_OPS[op]
        return encode_i(0x13, funct3, rd, rs1, ((funct7 & 0x7F) << 5) | (imm & 0x1F))
    raise KeyError(f"Unknown I-type ALU op: {op}")


def encode_load(op: str, rd: int, rs1: int, offset: int = 0) -> int:
    """Encode a load instruction (``lb``, ``lh``, ``lw``, ``lbu``, ``lhu``)."""
    return encode_i(0x03, _LOAD_OPS[op], rd, rs1, offset)


def encode_store(op: str, rs1: int, rs2: int, offset: int = 0) -> int:
    """Encode a store instruction (``sb``, ``sh``, ``sw``)."""
    imm12 = offset & 0xFFF
    return (
        (((imm12 >> 5) & 0x7F) << 25)
        | (_reg(rs2) << 20)
        | (_reg(rs1) << 15)
        | (_STORE_OPS[op] << 12)
        | ((imm12 & 0x1F) << 7)
        | 0x23
    )


def encode_branch(op: str, rs1: int, rs2: int, byte_offset: int) -> int:
    """Encode a conditional branch instruction with a signed byte offset."""
    if byte_offset % 2 != 0:
        raise ValueError(f"Branch offset must be even, got {byte_offset}")
    imm = byte_offset & 0x1FFF
    return (
        (((imm >> 12) & 0x1) << 31)
        | (((imm >> 5) & 0x3F) << 25)
        | (_reg(rs2) << 20)
        | (_reg(rs1) << 15)
        | (_BRANCH_OPS[op] << 12)
        | (((imm >> 1) & 0xF) << 8)
        | (((imm >> 11) & 0x1) << 7)
        | 0x63
    )


def encode_u(opcode: int, rd: int, imm20: int) -> int:
    """Encode a U-type instruction (``lui`` or ``auipc``)."""
    return ((imm20 & 0xFFFFF) << 12) | (_reg(rd) << 7) | (opcode & 0x7F)


def lui(rd: int, imm20: int) -> int:
    """Encode ``lui rd, imm20``."""
    return encode_u(0x37, rd, imm20)


def auipc(rd: int, imm20: int) -> int:
    """Encode ``auipc rd, imm20``."""
    return encode_u(0x17, rd, imm20)


def jal(rd: int, byte_offset: int) -> int:
    """Encode ``jal rd, byte_offset`` with a signed 21-bit byte offset."""
    if byte_offset % 2 != 0:
        raise ValueError(f"JAL offset must be even, got {byte_offset}")
    imm = byte_offset & 0x1FFFFF
    return (
        (((imm >> 20) & 0x1) << 31)
        | (((imm >> 1) & 0x3FF) << 21)
        | (((imm >> 11) & 0x1) << 20)
        | (((imm >> 12) & 0xFF) << 12)
        | (_reg(rd) << 7)
        | 0x6F
    )


def jalr(rd: int, rs1: int, offset: int = 0) -> int:
    """Encode ``jalr rd, offset(rs1)``."""
    return encode_i(0x67, 0x0, rd, rs1, offset)


def csrrs(rd: int, csr: int, rs1: int = 0) -> int:
    """Encode ``csrrs rd, csr, rs1`` (reads CSR when ``rs1 == 0``)."""
    return encode_i(0x73, 0x2, rd, rs1, csr)


def nop() -> int:
    """Encode ``nop`` (``addi x0, x0, 0``)."""
    return 0x0000_0013


def ebreak() -> int:
    """Encode ``ebreak`` (triggers PicoRV32 trap)."""
    return 0x0010_0073


def li(rd: int, value: int) -> list[int]:
    """Load an arbitrary 32-bit integer into ``rd`` using 1 or 2 instructions."""
    val32 = value & 0xFFFF_FFFF
    signed_lo = val32 & 0xFFF
    if signed_lo >= 0x800:
        signed_lo -= 0x1000
    upper = ((val32 - signed_lo) >> 12) & 0xFFFFF
    if upper == 0:
        return [encode_i_alu("addi", rd, 0, signed_lo)]
    if signed_lo == 0:
        return [lui(rd, upper)]
    return [lui(rd, upper), encode_i_alu("addi", rd, rd, signed_lo)]


def assemble(words: list[int], base_addr: int = 0) -> dict[int, int]:
    """Pack a sequence of 32-bit instruction words into a byte-addressed dict."""
    return {base_addr + 4 * idx: word & 0xFFFF_FFFF for idx, word in enumerate(words)}
