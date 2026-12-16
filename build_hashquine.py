#!/usr/bin/env python3
"""
build_hashquine.py — Builds a 16,400-byte PDF 1.7 + NES ROM (Mapper 0 NROM-128
with 8 KB CHR-RAM) SHA-256 (`sha256sum`) polyglot hashquine with `5eaf00d`
vanity prefix, optimized for fast rendering across GitHub's CSP-restricted
uncached PDF.js fallback (~11s vs ~29s/80s), cached/Wasm PDF.js (~0.4-2.2s),
Google Chrome (PDFium, ~5s), Ghostscript (~3.3s), Poppler (~4.2s), and NES (~50 frames).

Architecture (16,400 bytes = 16 B iNES header + 16,384 B PRG-ROM + 0 B CHR-ROM):
  * Bytes     0 ..    15 : iNES 1.0 header (Mapper 0 NROM-128: 16 KB PRG, 8 KB CHR-RAM)
  * Bytes    16 .. 11368 : PDF 1.7 document, 16-byte whitespace offset absorbers,
                           Flate-compressed fused-carry [lo, hi] 16-bit-limb 3-block
                           SHA-256 /FunctionType 4 + 448-segment 7-segment hex decoder,
                           and 7 cm-multiplexed 64-knot /ShadingType 2 objects hitting
                           PDF.js's localShadingPatternCache while aligning 4:1 with
                           Chrome PDFium's 256-entry axial shading LUT
  * Bytes 13082 .. 15431 : Compact MOS 6502 3-block SHA-256 + 1bpp-to-2bpp CHR-RAM
                           font unpacker + 2C02 PPU display engine ($F30A..$FC37)
  * Bytes 15550 .. 16255 : Polyglot-aligned PDF xref, trailer, and `5 0 obj`
                           (/FunctionType 0) stream header with word-aligned 16-byte
                           vanity nonce at bytes 16,224..16,239 (W[8..11] of Block 253)
  * Bytes 16256 .. 16355 : 100-byte raw /FunctionType 0 sample stream encoding the
                           256-bit Merkle-Damgard SHA-256 midstate of bytes 0..16,255
                           (mapped simultaneously into CPU PRG-ROM at $FF70..$FFD3)
  * Bytes 16356 .. 16399 : 44-byte constant PDF stream footer (`endstream endobj`,
                           `startxref`, `%%EOF`) + 6-byte 6502 hardware vectors at
                           $FFFA..$FFFF (NMI=$F30A, RESET=$F330, IRQ=$F325)
"""
import hashlib
import os
import shutil
import struct
import sys
import zlib

DEFAULT_NONCE = b"MBDJOABAAAAAAABA"

K_SHA256 = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]

# Standard unambiguous 7-segment hex masks (bit 0=a top, 1=b, 2=c, 3=d, 4=e, 5=f, 6=g mid)
SEG7_HEX = [
    0b0111111,  # 0: a b c d e f
    0b0000110,  # 1: b c
    0b1011011,  # 2: a b d e g
    0b1001111,  # 3: a b c d g
    0b1100110,  # 4: b c f g
    0b1101101,  # 5: a c d f g
    0b1111101,  # 6: a c d e f g
    0b0000111,  # 7: a b c
    0b1111111,  # 8: a b c d e f g
    0b1101111,  # 9: a b c d f g
    0b1110111,  # A: a b c e f g
    0b1111100,  # b: c d e f g
    0b0111001,  # C: a d e f
    0b1011110,  # d: b c d e g
    0b1111001,  # E: a d e f g
    0b1110001,  # F: a e f g
]

# PDF 7-segment page geometry constants (shared with verify_hashquine.py)
PDF_PAGE_W   = 760.0
PDF_PAGE_H   = 220.0
PDF_X_STRIP0 = 28.0
PDF_PITCH_X  = 22.0
PDF_ROW_BY   = (104.0, 56.0)
PDF_SEG_OFFSETS = (
    (11.0, 28.5),  # seg 0 (a: top horiz)
    (17.5, 21.5),  # seg 1 (b: upper-right vert)
    (17.5,  7.5),  # seg 2 (c: lower-right vert)
    (11.0,  0.5),  # seg 3 (d: bottom horiz)
    ( 4.5,  7.5),  # seg 4 (e: lower-left vert)
    ( 4.5, 21.5),  # seg 5 (f: upper-left vert)
    (11.0, 14.5),  # seg 6 (g: middle horiz)
)


# =============================================================================
# 1. Merkle-Damgard SHA-256 Midstate & 25-Channel Guard-Banded Sample Packing
# =============================================================================

def sha256_midstate(data_64n: bytes) -> list[int]:
    assert len(data_64n) % 64 == 0
    h = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ]
    for off in range(0, len(data_64n), 64):
        w = list(struct.unpack(">16I", data_64n[off : off + 64]))
        for t in range(16, 64):
            s0 = (((w[t - 15] >> 7) | (w[t - 15] << 25))
                  ^ ((w[t - 15] >> 18) | (w[t - 15] << 14))
                  ^ (w[t - 15] >> 3)) & 0xFFFFFFFF
            s1 = (((w[t - 2] >> 17) | (w[t - 2] << 15))
                  ^ ((w[t - 2] >> 19) | (w[t - 2] << 13))
                  ^ (w[t - 2] >> 10)) & 0xFFFFFFFF
            w.append((w[t - 16] + s0 + w[t - 7] + s1) & 0xFFFFFFFF)
        a, b, c, d, e, f, g, hh = h
        for t in range(64):
            S1 = (((e >> 6) | (e << 26)) ^ ((e >> 11) | (e << 21)) ^ ((e >> 25) | (e << 7))) & 0xFFFFFFFF
            ch = ((e & f) ^ ((~e) & g)) & 0xFFFFFFFF
            t1 = (hh + S1 + ch + K_SHA256[t] + w[t]) & 0xFFFFFFFF
            S0 = (((a >> 2) | (a << 30)) ^ ((a >> 13) | (a << 19)) ^ ((a >> 22) | (a << 10))) & 0xFFFFFFFF
            maj = ((a & b) ^ (a & c) ^ (b & c)) & 0xFFFFFFFF
            t2 = (S0 + maj) & 0xFFFFFFFF
            hh, g, f, e, d, c, b, a = g, f, e, (d + t1) & 0xFFFFFFFF, c, b, a, (t1 + t2) & 0xFFFFFFFF
        h = [(x + y) & 0xFFFFFFFF for x, y in zip(h, [a, b, c, d, e, f, g, hh])]
    return h


def h_to_s24(h_words: list[int]) -> list[int]:
    s = []
    for w in h_words:
        c0 = (w >> 21) & 0x7FF
        c1 = (w >> 10) & 0x7FF
        c2 = w & 0x3FF
        s.extend([c0 << 5, c1 << 5, c2 << 6])
    return s


def pack_samples_100b(h_words: list[int]) -> bytes:
    s24 = h_to_s24(h_words)
    return struct.pack(">50H", *([0] + s24 + [65535] + s24))


# =============================================================================
# 2. Fused-Carry Wasm-Compilable [lo, hi] 16-Bit-Limb /FunctionType 4 Compiler
#    - Word layout on PS stack: [..., word_lo, word_hi] (word_hi on top)
#    - Fuses 4-term and 5-term 32-bit additions (max limb sum 5*65535 = 327,675
#      < 2^19 << 2^24, 100% exact in PDFium float32, GS/Poppler int32, PDF.js)
#      into a single carry propagation per round / schedule step
#    - Zero dynamic `index`, `copy`, or `roll` operands (WasmCompiler-ready)
#    - Zero `bitshift` and zero `exp` (compatible with PDF.js v3..v6+)
# =============================================================================

def ps_add32_top() -> str:
    return "exch 4 -1 roll add dup 65535 and 4 1 roll 65536 idiv add add 65535 and"

def ps_get_word_lh(w_depth: int) -> str:
    idx = 2 * w_depth + 1
    return f"{idx} index {idx} index"

def rot_1limb(d_shr: int, d_mask: int, r: int) -> str:
    return f"{d_shr} index {1 << r} idiv {d_mask + 1} index {(1 << r) - 1} and {1 << (16 - r)} mul or"

def sigma_lo(w_depth: int, extra: int, terms: list[tuple[str, int]]) -> str:
    dh = 2 * w_depth + extra
    dl = 2 * w_depth + 1 + extra
    ops = []
    for i, (kind, k) in enumerate(terms):
        ch = dh + (1 if i > 0 else 0)
        cl = dl + (1 if i > 0 else 0)
        if kind == "rot":
            ops.append(rot_1limb(cl, ch, k) if k < 16 else rot_1limb(ch, cl, k - 16))
        else:
            ops.append(rot_1limb(cl, ch, k))
        if i > 0:
            ops.append("xor")
    return " ".join(ops)

def sigma_hi(w_depth: int, extra: int, terms: list[tuple[str, int]]) -> str:
    dh = 2 * w_depth + extra
    dl = 2 * w_depth + 1 + extra
    ops = []
    for i, (kind, k) in enumerate(terms):
        ch = dh + (1 if i > 0 else 0)
        cl = dl + (1 if i > 0 else 0)
        if kind == "rot":
            ops.append(rot_1limb(ch, cl, k) if k < 16 else rot_1limb(cl, ch, k - 16))
        else:
            ops.append(f"{ch} index {1 << k} idiv")
        if i > 0:
            ops.append("xor")
    return " ".join(ops)

def ch_limb(de: int, df: int, dg: int) -> str:
    return f"{dg} index dup {df + 2} index xor {de + 2} index and xor"

def maj_limb(da: int, db: int, dc: int) -> str:
    return f"{da} index {db + 1} index and {da + 1} index {db + 2} index xor {dc + 2} index and or"

S1_TERMS = [("rot", 6),  ("rot", 11), ("rot", 25)]
S0_TERMS = [("rot", 2),  ("rot", 13), ("rot", 22)]
s0_TERMS = [("rot", 7),  ("rot", 18), ("shr", 3)]
s1_TERMS = [("rot", 17), ("rot", 19), ("shr", 10)]

ROUND_A_AND_SHIFT = " ".join([
    "1 index",
    sigma_lo(7, 1, S0_TERMS), "add",
    maj_limb(15 + 1, 13 + 1, 11 + 1), "add",
    "dup 65535 and exch 65536 idiv",
    "2 index add",
    sigma_hi(7, 2, S0_TERMS), "add",
    maj_limb(14 + 2, 12 + 2, 10 + 2), "add",
    "65535 and",
    "18 2 roll 10 -2 roll",
    ps_add32_top(),
    "8 2 roll",
])

def emit_round_const_kw(kw: int) -> str:
    kw_lo = kw & 0xFFFF
    kw_hi = (kw >> 16) & 0xFFFF
    lo_add = f"{kw_lo} add" if kw_lo else ""
    hi_add = f"{kw_hi} add" if kw_hi else ""
    t1_ops = " ".join(x for x in [
        "exch", lo_add,
        sigma_lo(2, 2, S1_TERMS), "add",
        ch_limb(5 + 2, 3 + 2, 1 + 2), "add",
        "dup 65535 and 3 1 roll 65536 idiv add",
        hi_add,
        sigma_hi(2, 2, S1_TERMS), "add",
        ch_limb(4 + 2, 2 + 2, 0 + 2), "add",
        "65535 and",
    ] if x)
    return f"{t1_ops} {ROUND_A_AND_SHIFT}"

def emit_round_wt_on_top(kt: int) -> str:
    kt_lo = kt & 0xFFFF
    kt_hi = (kt >> 16) & 0xFFFF
    lo_add = f"{kt_lo} add" if kt_lo else ""
    hi_add = f"{kt_hi} add" if kt_hi else ""
    t1_ops = " ".join(x for x in [
        "exch 4 -1 roll add", lo_add,
        sigma_lo(2, 3, S1_TERMS), "add",
        ch_limb(5 + 3, 3 + 3, 1 + 3), "add",
        "dup 65535 and 4 1 roll 65536 idiv add add",
        hi_add,
        sigma_hi(2, 2, S1_TERMS), "add",
        ch_limb(4 + 2, 2 + 2, 0 + 2), "add",
        "65535 and",
    ] if x)
    return f"{t1_ops} {ROUND_A_AND_SHIFT}"

def split_dyn_lh_32() -> tuple[str, str, str]:
    h1 = [" ".join(ps_get_word_lh(23) for _ in range(8))]
    h2 = []
    sched_step = " ".join([
        f"{2*23 + 1} index {2*14 + 1 + 1} index add",
        sigma_lo(22, 1, s0_TERMS), "add",
        sigma_lo(9,  1, s1_TERMS), "add",
        "dup 65535 and exch 65536 idiv",
        f"{2*23 + 2} index add {2*14 + 2} index add",
        sigma_hi(22, 2, s0_TERMS), "add",
        sigma_hi(9,  2, s1_TERMS), "add",
        "65535 and",
        "2 copy 20 2 roll 52 -2 roll pop pop",
    ])
    for t in range(64):
        if t < 16:
            op = f"{ps_get_word_lh(23 - t)} {emit_round_wt_on_top(K_SHA256[t])}"
        else:
            op = f"{sched_step} {emit_round_wt_on_top(K_SHA256[t])}"
        (h1 if t < 32 else h2).append(op)
    pop_w = "48 16 roll " + ("pop " * 32)
    add_h = " ".join(f"{32 - 2*k} -2 roll 18 -2 roll {ps_add32_top()}" for k in range(8))
    return " ".join(h1), " ".join(h2), f"{pop_w} {add_h}"

def split_const_lh_32(block_64b: bytes) -> tuple[str, str]:
    w = list(struct.unpack(">16I", block_64b))
    for t in range(16, 64):
        s0 = (((w[t - 15] >> 7) | (w[t - 15] << 25)) ^ ((w[t - 15] >> 18) | (w[t - 15] << 14)) ^ (w[t - 15] >> 3)) & 0xFFFFFFFF
        s1 = (((w[t - 2] >> 17) | (w[t - 2] << 15)) ^ ((w[t - 2] >> 19) | (w[t - 2] << 13)) ^ (w[t - 2] >> 10)) & 0xFFFFFFFF
        w.append((w[t - 16] + s0 + w[t - 7] + s1) & 0xFFFFFFFF)
    h1 = [" ".join(ps_get_word_lh(7) for _ in range(8))]
    h2 = []
    for t in range(64):
        kw = (K_SHA256[t] + w[t]) & 0xFFFFFFFF
        (h1 if t < 32 else h2).append(emit_round_const_kw(kw))
    add_h = " ".join(f"{32 - 2*k} -2 roll 18 -2 roll {ps_add32_top()}" for k in range(8))
    h2.append(add_h)
    return " ".join(h1), " ".join(h2)

def compile_3block_448seg_ps(tail_44b: bytes) -> str:
    assert len(tail_44b) == 44
    conv = []
    for k in range(23, -1, -1):
        if (k % 3) == 2:
            conv.append("1023.984375 mul 0.5 add cvi 64 mul 25 1 roll")
        else:
            conv.append("2047.96875 mul 0.5 add cvi 32 mul 25 1 roll")
    conv.append("449 mul 0.5 add cvi 25 1 roll")

    build_254 = []
    pushed = 0
    def get_s(j: int, extra: int = 0) -> str:
        return f"{23 - j + pushed + extra} index"
    for i in range(8):
        build_254.append(f"{get_s(3*i+1, 0)} 2016 and 32 mul {get_s(3*i+2, 1)} 64 idiv or"); pushed += 1
        build_254.append(f"{get_s(3*i, 0)} {get_s(3*i+1, 1)} 2048 idiv or"); pushed += 1
    w254_halves = [None] + list(range(24)) + ["FFFF"] + list(range(6))
    for w_idx in range(16):
        for item in (w254_halves[2 * w_idx + 1], w254_halves[2 * w_idx]):
            if item is None: build_254.append("0")
            elif item == "FFFF": build_254.append("65535")
            else: build_254.append(get_s(item))
            pushed += 1
    build_254.append("72 48 roll " + ("pop " * 24))

    dyn_h1, dyn_h2, dyn_tail = split_dyn_lh_32()
    pop_w = "48 16 roll " + ("pop " * 32)
    extract_s6_23 = []
    p2 = 0
    for i in range(2, 8):
        extract_s6_23.append(f"{30 - 2*i + p2} index 65504 and"); p2 += 1
        extract_s6_23.append(f"{30 - 2*i + p2} index 31 and 2048 mul {31 - 2*i + p2 + 1} index 1024 idiv 32 mul or"); p2 += 1
        extract_s6_23.append(f"{31 - 2*i + p2} index 1023 and 64 mul"); p2 += 1
    swap_9_pairs = " ".join(["18 -2 roll exch"] * 9)
    raw_14 = struct.unpack(">14H", tail_44b[0:28])
    const_14_lh = []
    for k in range(0, 14, 2):
        const_14_lh.extend([str(raw_14[k + 1]), str(raw_14[k])])
    add_h = " ".join(f"{32 - 2*k} -2 roll 18 -2 roll {ps_add32_top()}" for k in range(8))
    b254_to_255 = " ".join([pop_w, " ".join(extract_s6_23), swap_9_pairs, "50 18 roll", add_h, "34 16 roll", " ".join(const_14_lh)])

    blk256 = tail_44b[28:44] + b"\x80" + (b"\x00" * 39) + struct.pack(">Q", 16400 * 8)
    c256_h1, c256_h2 = split_const_lh_32(blk256)

    def limb_depth(be_limb: int) -> int:
        w = be_limb // 2
        return (16 - 2 * w) if (be_limb % 2 == 0) else (17 - 2 * w)

    def limb_tree(lo: int, hi: int) -> str:
        if lo == hi:
            return f"pop {limb_depth(lo)} index"
        mid = (lo + hi) // 2
        return f"dup {mid + 1} lt {{ {limb_tree(lo, mid)} }} {{ {limb_tree(mid + 1, hi)} }} ifelse"

    seg_to_pow2 = (
        "dup 3 lt { dup 1 lt { pop 1 } { 1 eq { 2 } { 4 } ifelse } ifelse } "
        "{ dup 5 lt { 3 eq { 8 } { 16 } ifelse } { 5 eq { 32 } { 64 } ifelse } ifelse } ifelse"
    )

    def seg_tree(lo: int, hi: int) -> str:
        if lo == hi:
            return f"pop {SEG7_HEX[lo]} exch idiv 1 and"
        mid = (lo + hi) // 2
        return f"dup {mid + 1} lt {{ {seg_tree(lo, mid)} }} {{ {seg_tree(mid + 1, hi)} }} ifelse"

    nib_extract = (
        "exch 3 and dup 2 lt { 0 eq { 4096 idiv } { 256 idiv } ifelse } "
        "{ 2 eq { 16 idiv } { 0 add } ifelse } ifelse 15 and"
    )

    epilogue = " ".join([
        "16 index 1 sub dup 7 mod",
        seg_to_pow2,
        "exch 7 idiv",
        "dup 4 idiv",
        limb_tree(0, 15),
        nib_extract,
        "19 2 roll " + ("pop " * 17),
        seg_tree(0, 15),
        "1 eq { 0.06 0.09 0.16 } { 0.925 0.938 0.968 } ifelse",
    ])

    # 6-stage balanced early-exit (`slot == 0` skips all 192 SHA-256 rounds in 6 branches,
    # while keeping every jump < 33 KB for Ghostscript's 16-bit Type 4 jump offset):
    z65 = "0 " * 65
    st1 = f"24 index 449 mul 0.5 lt {{ {'pop '*25} {z65} }} {{ {' '.join(conv)} {' '.join(build_254)} {dyn_h1} }} ifelse"
    st2 = f"64 index 0 eq {{ {'pop '*16} }} {{ {dyn_h2} {b254_to_255} }} ifelse"
    st3 = f"48 index 0 eq {{ {'0 '*16} }} {{ {dyn_h1} }} ifelse"
    st4 = f"64 index 0 eq {{ {'pop '*48} }} {{ {dyn_h2} {dyn_tail} }} ifelse"
    st5 = f"16 index 0 eq {{ {'0 '*16} }} {{ {c256_h1} }} ifelse"
    st6 = f"32 index 0 eq {{ {'pop '*33} 0.955 0.965 0.988 }} {{ {c256_h2} {epilogue} }} ifelse"
    return "{ " + " ".join((st1, st2, st3, st4, st5, st6)) + " }"


# =============================================================================
# 3. MOS 6502 Assembler & Compact NROM-128 + CHR-RAM Engine ($F30A..$FC37)
# =============================================================================

OPCODES_6502 = {
    "ADC": {"IMM":0x69,"ZP":0x65,"ZPX":0x75,"ABS":0x6D,"ABSX":0x7D,"ABSY":0x79,"INDX":0x61,"INDY":0x71},
    "AND": {"IMM":0x29,"ZP":0x25,"ZPX":0x35,"ABS":0x2D,"ABSX":0x3D,"ABSY":0x39,"INDX":0x21,"INDY":0x31},
    "ASL": {"IMP":0x0A,"ZP":0x06,"ZPX":0x16,"ABS":0x0E,"ABSX":0x1E},
    "BCC": {"REL":0x90}, "BCS": {"REL":0xB0}, "BEQ": {"REL":0xF0}, "BMI": {"REL":0x30},
    "BNE": {"REL":0xD0}, "BPL": {"REL":0x10}, "BVC": {"REL":0x50}, "BVS": {"REL":0x70},
    "BIT": {"ZP":0x24,"ABS":0x2C}, "BRK": {"IMP":0x00},
    "CLC": {"IMP":0x18}, "CLD": {"IMP":0xD8}, "CLI": {"IMP":0x58}, "CLV": {"IMP":0xB8},
    "CMP": {"IMM":0xC9,"ZP":0xC5,"ZPX":0xD5,"ABS":0xCD,"ABSX":0xDD,"ABSY":0xD9,"INDX":0xC1,"INDY":0xD1},
    "CPX": {"IMM":0xE0,"ZP":0xE4,"ABS":0xEC}, "CPY": {"IMM":0xC0,"ZP":0xC4,"ABS":0xCC},
    "DEC": {"ZP":0xC6,"ZPX":0xD6,"ABS":0xCE,"ABSX":0xDE}, "DEX": {"IMP":0xCA}, "DEY": {"IMP":0x88},
    "EOR": {"IMM":0x49,"ZP":0x45,"ZPX":0x55,"ABS":0x4D,"ABSX":0x5D,"ABSY":0x59,"INDX":0x41,"INDY":0x51},
    "INC": {"ZP":0xE6,"ZPX":0xF6,"ABS":0xEE,"ABSX":0xFE}, "INX": {"IMP":0xE8}, "INY": {"IMP":0xC8},
    "JMP": {"ABS":0x4C,"IND":0x6C}, "JSR": {"ABS":0x20},
    "LDA": {"IMM":0xA9,"ZP":0xA5,"ZPX":0xB5,"ABS":0xAD,"ABSX":0xBD,"ABSY":0xB9,"INDX":0xA1,"INDY":0xB1},
    "LDX": {"IMM":0xA2,"ZP":0xA6,"ZPY":0xB6,"ABS":0xAE,"ABSY":0xBE},
    "LDY": {"IMM":0xA0,"ZP":0xA4,"ZPX":0xB4,"ABS":0xAC,"ABSX":0xBC},
    "LSR": {"IMP":0x4A,"ZP":0x46,"ZPX":0x56,"ABS":0x4E,"ABSX":0x5E}, "NOP": {"IMP":0xEA},
    "ORA": {"IMM":0x09,"ZP":0x05,"ZPX":0x15,"ABS":0x0D,"ABSX":0x1D,"ABSY":0x19,"INDX":0x01,"INDY":0x11},
    "PHA": {"IMP":0x48}, "PHP": {"IMP":0x08}, "PLA": {"IMP":0x68}, "PLP": {"IMP":0x28},
    "ROL": {"IMP":0x2A,"ZP":0x26,"ZPX":0x36,"ABS":0x2E,"ABSX":0x3E},
    "ROR": {"IMP":0x6A,"ZP":0x66,"ZPX":0x76,"ABS":0x6E,"ABSX":0x7E},
    "RTI": {"IMP":0x40}, "RTS": {"IMP":0x60},
    "SBC": {"IMM":0xE9,"ZP":0xE5,"ZPX":0xF5,"ABS":0xED,"ABSX":0xFD,"ABSY":0xF9,"INDX":0xE1,"INDY":0xF1},
    "SEC": {"IMP":0x38}, "SED": {"IMP":0xF8}, "SEI": {"IMP":0x78},
    "STA": {"ZP":0x85,"ZPX":0x95,"ABS":0x8D,"ABSX":0x9D,"ABSY":0x99,"INDX":0x81,"INDY":0x91},
    "STX": {"ZP":0x86,"ZPY":0x96,"ABS":0x8E}, "STY": {"ZP":0x84,"ZPX":0x94,"ABS":0x8C},
    "TAX": {"IMP":0xAA}, "TAY": {"IMP":0xA8}, "TSX": {"IMP":0xBA},
    "TXA": {"IMP":0x8A}, "TXS": {"IMP":0x9A}, "TYA": {"IMP":0x98},
}

class Asm6502:
    def __init__(self, org: int = 0xF30A):
        self.org = org
        self.items = []

    def label(self, name: str): self.items.append(("label", name))
    def db(self, data): self.items.append(("bytes", bytes(data)))
    def op(self, mnem: str, mode: str = "IMP", operand=0):
        self.items.append(("op", mnem, mode, operand))

    def assemble(self) -> tuple[bytes, dict[str, int]]:
        labels = {}
        pc = self.org
        for it in self.items:
            if it[0] == "label":
                labels[it[1]] = pc
            elif it[0] == "bytes":
                pc += len(it[1])
            elif it[0] == "op":
                m = it[2]
                pc += 1 + (0 if m == "IMP" else (2 if m in ("ABS", "ABSX", "ABSY", "IND") else 1))

        def resolve(expr) -> int:
            if isinstance(expr, int):
                return expr
            s = expr.strip()
            if s.startswith("<"): return resolve(s[1:]) & 0xFF
            if s.startswith(">"): return (resolve(s[1:]) >> 8) & 0xFF
            if "+" in s:
                a, b = s.split("+", 1); return resolve(a) + resolve(b)
            if "-" in s:
                a, b = s.split("-", 1); return resolve(a) - resolve(b)
            return int(s, 0) if (s[0].isdigit() or s.startswith("0x")) else labels[s]

        out = bytearray()
        pc = self.org
        for it in self.items:
            if it[0] == "label":
                continue
            elif it[0] == "bytes":
                out.extend(it[1]); pc += len(it[1])
            elif it[0] == "op":
                _, mnem, m, operand = it
                out.append(OPCODES_6502[mnem][m])
                if m == "IMP":
                    pc += 1
                elif m == "REL":
                    rel = resolve(operand) - (pc + 2)
                    assert -128 <= rel <= 127, f"Branch {operand} out of range: {rel}"
                    out.append(rel & 0xFF); pc += 2
                elif m in ("IMM", "ZP", "ZPX", "ZPY", "INDX", "INDY"):
                    out.append(resolve(operand) & 0xFF); pc += 2
                else:
                    out.extend(struct.pack("<H", resolve(operand) & 0xFFFF)); pc += 3
        return bytes(out), labels


FONT_GLYPHS_8X8 = {
    0x01: [0x00,0x00,0x00,0x0F,0x08,0x08,0x08,0x08],
    0x02: [0x00,0x00,0x00,0xFF,0x00,0x00,0x00,0x00],
    0x03: [0x00,0x00,0x00,0xF0,0x10,0x10,0x10,0x10],
    0x04: [0x08,0x08,0x08,0x08,0x08,0x08,0x08,0x08],
    0x05: [0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10],
    0x06: [0x08,0x08,0x08,0x0F,0x00,0x00,0x00,0x00],
    0x07: [0x10,0x10,0x10,0xF0,0x00,0x00,0x00,0x00],
    ord(' '): [0,0,0,0,0,0,0,0],
    ord('-'): [0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x00],
    ord('$'): [0x10,0x3E,0x50,0x3C,0x12,0x7C,0x10,0x00],
    ord('+'): [0x00,0x10,0x10,0x7C,0x10,0x10,0x00,0x00],
    ord('0'): [0x3C,0x66,0x6E,0x76,0x66,0x66,0x3C,0x00],
    ord('1'): [0x18,0x38,0x18,0x18,0x18,0x18,0x7E,0x00],
    ord('2'): [0x3C,0x66,0x06,0x1C,0x30,0x60,0x7E,0x00],
    ord('3'): [0x3C,0x66,0x06,0x1C,0x06,0x66,0x3C,0x00],
    ord('4'): [0x0C,0x1C,0x3C,0x6C,0x7E,0x0C,0x0C,0x00],
    ord('5'): [0x7E,0x60,0x7C,0x06,0x06,0x66,0x3C,0x00],
    ord('6'): [0x1C,0x30,0x60,0x7C,0x66,0x66,0x3C,0x00],
    ord('7'): [0x7E,0x06,0x0C,0x18,0x30,0x30,0x30,0x00],
    ord('8'): [0x3C,0x66,0x66,0x3C,0x66,0x66,0x3C,0x00],
    ord('9'): [0x3C,0x66,0x66,0x3E,0x06,0x0C,0x38,0x00],
    ord('a'): [0x00,0x00,0x3C,0x06,0x3E,0x66,0x3E,0x00],
    ord('b'): [0x60,0x60,0x7C,0x66,0x66,0x66,0x7C,0x00],
    ord('c'): [0x00,0x00,0x3C,0x66,0x60,0x66,0x3C,0x00],
    ord('d'): [0x06,0x06,0x3E,0x66,0x66,0x66,0x3E,0x00],
    ord('e'): [0x00,0x00,0x3C,0x66,0x7E,0x60,0x3C,0x00],
    ord('f'): [0x1C,0x36,0x30,0x7C,0x30,0x30,0x30,0x00],
    ord('h'): [0x60,0x60,0x7C,0x66,0x66,0x66,0x66,0x00],
    ord('i'): [0x18,0x00,0x38,0x18,0x18,0x18,0x3C,0x00],
    ord('m'): [0x00,0x00,0x6C,0xFE,0xD6,0xC6,0xC6,0x00],
    ord('n'): [0x00,0x00,0x7C,0x66,0x66,0x66,0x66,0x00],
    ord('q'): [0x00,0x00,0x3E,0x66,0x66,0x3E,0x06,0x06],
    ord('s'): [0x00,0x00,0x3E,0x60,0x3C,0x06,0x7C,0x00],
    ord('u'): [0x00,0x00,0x66,0x66,0x66,0x66,0x3E,0x00],
    ord('A'): [0x18,0x3C,0x66,0x66,0x7E,0x66,0x66,0x00],
    ord('B'): [0x7C,0x66,0x66,0x7C,0x66,0x66,0x7C,0x00],
    ord('C'): [0x3C,0x66,0x60,0x60,0x60,0x66,0x3C,0x00],
    ord('D'): [0x78,0x6C,0x66,0x66,0x66,0x6C,0x78,0x00],
    ord('E'): [0x7E,0x60,0x60,0x78,0x60,0x60,0x7E,0x00],
    ord('F'): [0x7E,0x60,0x60,0x78,0x60,0x60,0x60,0x00],
    ord('G'): [0x3C,0x66,0x60,0x6E,0x66,0x66,0x3E,0x00],
    ord('H'): [0x66,0x66,0x66,0x7E,0x66,0x66,0x66,0x00],
    ord('I'): [0x3C,0x18,0x18,0x18,0x18,0x18,0x3C,0x00],
    ord('K'): [0x66,0x6C,0x78,0x70,0x78,0x6C,0x66,0x00],
    ord('L'): [0x60,0x60,0x60,0x60,0x60,0x60,0x7E,0x00],
    ord('M'): [0xC6,0xEE,0xFE,0xD6,0xC6,0xC6,0xC6,0x00],
    ord('N'): [0x66,0x76,0x7E,0x7E,0x6E,0x66,0x66,0x00],
    ord('O'): [0x3C,0x66,0x66,0x66,0x66,0x66,0x3C,0x00],
    ord('P'): [0x7C,0x66,0x66,0x7C,0x60,0x60,0x60,0x00],
    ord('Q'): [0x3C,0x66,0x66,0x66,0x6E,0x3C,0x0E,0x00],
    ord('R'): [0x7C,0x66,0x66,0x7C,0x6C,0x66,0x66,0x00],
    ord('S'): [0x3C,0x66,0x60,0x3C,0x06,0x66,0x3C,0x00],
    ord('T'): [0x7E,0x18,0x18,0x18,0x18,0x18,0x18,0x00],
    ord('U'): [0x66,0x66,0x66,0x66,0x66,0x66,0x3C,0x00],
    ord('V'): [0x66,0x66,0x66,0x66,0x66,0x3C,0x18,0x00],
    ord('Y'): [0x66,0x66,0x66,0x3C,0x18,0x18,0x18,0x00],
}


def build_nes_prg_f30a() -> bytes:
    a = Asm6502(org=0xF30A)
    H_ZP = 0x00
    ST_A, ST_B, ST_C, ST_D = 0x20, 0x24, 0x28, 0x2C
    ST_E, ST_F, ST_G, ST_H = 0x30, 0x34, 0x38, 0x3C
    T1, T2, R0, R1, R2     = 0x40, 0x44, 0x48, 0x4C, 0x50
    BPTR, BCNT, RND, TMPB  = 0x54, 0x56, 0x57, 0x58
    SHCNT, PREV_ROW        = 0x59, 0x5A
    W_B0, W_B1, W_B2, W_B3 = 0x0200, 0x0240, 0x0280, 0x02C0
    TAIL_BUF, HEX_OUT      = 0x0300, 0x0500

    # $F30A: NMI handler
    a.label("nmi")
    a.op("PHA")
    a.op("BIT", "ABS", 0x2002)
    a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x2005); a.op("STA", "ABS", 0x2005)
    a.op("PLA"); a.op("RTI")
    a.db(b"\xEA" * (0xF325 - (0xF30A + 14)))

    # $F325: IRQ handler
    a.label("irq")
    a.op("RTI")
    a.db(b"\xEA" * (0xF330 - 0xF326))

    # $F330: RESET entry
    a.label("reset")
    a.op("SEI"); a.op("CLD")
    a.op("LDX", "IMM", 0x40); a.op("STX", "ABS", 0x4017)
    a.op("LDX", "IMM", 0xFF); a.op("TXS")
    a.op("INX")
    a.op("STX", "ABS", 0x2000); a.op("STX", "ABS", 0x2001); a.op("STX", "ABS", 0x4010)

    a.op("TXA")
    a.label("clr_ram")
    for page in range(0x0000, 0x0600, 0x0100):
        a.op("STA", "ABSX", page)
    a.op("INX"); a.op("BNE", "REL", "clr_ram")

    a.op("BIT", "ABS", 0x2002)
    a.label("vb1"); a.op("BIT", "ABS", 0x2002); a.op("BPL", "REL", "vb1")
    a.label("vb2"); a.op("BIT", "ABS", 0x2002); a.op("BPL", "REL", "vb2")

    # 1. Clear 2 KB CHR-RAM ($0000..$07FF) and unpack 1bpp font to 2bpp with drop shadow
    a.op("BIT", "ABS", 0x2002)
    a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x2006); a.op("STA", "ABS", 0x2006)
    a.op("LDY", "IMM", 8); a.op("LDX", "IMM", 0)
    a.label("clr_chr")
    a.op("STA", "ABS", 0x2007); a.op("INX"); a.op("BNE", "REL", "clr_chr")
    a.op("DEY"); a.op("BNE", "REL", "clr_chr")

    a.op("LDA", "IMM", "<font_tbl"); a.op("STA", "ZP", BPTR)
    a.op("LDA", "IMM", ">font_tbl"); a.op("STA", "ZP", BPTR + 1)
    a.label("font_next")
    a.op("LDY", "IMM", 0); a.op("LDA", "INDY", BPTR); a.op("BEQ", "REL", "font_done")
    a.op("TAX")
    a.op("LSR"); a.op("LSR"); a.op("LSR"); a.op("LSR"); a.op("STA", "ABS", 0x2006)
    a.op("TXA"); a.op("ASL"); a.op("ASL"); a.op("ASL"); a.op("ASL"); a.op("STA", "ABS", 0x2006)
    a.op("LDY", "IMM", 1)
    a.label("font_p0")
    a.op("LDA", "INDY", BPTR); a.op("STA", "ABS", 0x2007)
    a.op("INY"); a.op("CPY", "IMM", 9); a.op("BNE", "REL", "font_p0")
    a.op("LDA", "IMM", 0); a.op("STA", "ZP", PREV_ROW)
    a.op("LDY", "IMM", 1)
    a.label("font_p1")
    a.op("LDA", "INDY", BPTR); a.op("TAX"); a.op("LSR"); a.op("ORA", "INDY", BPTR)
    a.op("ORA", "ZP", PREV_ROW); a.op("STA", "ABS", 0x2007)
    a.op("TXA"); a.op("LSR"); a.op("STA", "ZP", PREV_ROW)
    a.op("INY"); a.op("CPY", "IMM", 9); a.op("BNE", "REL", "font_p1")
    a.op("LDA", "ZP", BPTR); a.op("CLC"); a.op("ADC", "IMM", 9); a.op("STA", "ZP", BPTR)
    a.op("BCC", "REL", "font_next"); a.op("INC", "ZP", BPTR + 1); a.op("JMP", "ABS", "font_next")
    a.label("font_done")

    # 2. Copy 144 tail bytes directly from CPU PRG-ROM $FF70..$FFFF (file bytes 16,256..16,399)
    a.op("LDX", "IMM", 0)
    a.label("cp_tail")
    a.op("LDA", "ABSX", 0xFF70); a.op("STA", "ABSX", TAIL_BUF)
    a.op("INX"); a.op("CPX", "IMM", 144); a.op("BNE", "REL", "cp_tail")

    # SHA-256 padding for 16,400 bytes (131,200 bits = 0x00020080) in $0300..$03BF
    a.op("LDA", "IMM", 0x80); a.op("STA", "ABS", 0x0390)
    a.op("LDA", "IMM", 0x02); a.op("STA", "ABS", 0x03BD)
    a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x03BE)
    a.op("LDA", "IMM", 0x80); a.op("STA", "ABS", 0x03BF)

    # 3. Unpack 256-bit Merkle-Damgard midstate H[0..7] from $0302..$0331
    a.op("LDA", "IMM", 0x02); a.op("STA", "ZP", BPTR)
    a.op("LDA", "IMM", 0x03); a.op("STA", "ZP", BPTR + 1)
    a.op("LDX", "IMM", 0)
    a.label("unpack_h")
    a.op("LDY", "IMM", 0); a.op("LDA", "INDY", BPTR); a.op("STA", "ZPX", H_ZP + 0)
    a.op("LDY", "IMM", 2); a.op("LDA", "INDY", BPTR); a.op("LSR"); a.op("LSR"); a.op("LSR")
    a.op("LDY", "IMM", 1); a.op("ORA", "INDY", BPTR); a.op("STA", "ZPX", H_ZP + 1)
    a.op("LDY", "IMM", 2); a.op("LDA", "INDY", BPTR); a.op("AND", "IMM", 0x07)
    for _ in range(5): a.op("ASL")
    a.op("STA", "ZP", TMPB)
    a.op("LDY", "IMM", 3); a.op("LDA", "INDY", BPTR); a.op("LSR"); a.op("LSR"); a.op("LSR")
    a.op("ORA", "ZP", TMPB); a.op("STA", "ZP", TMPB)
    a.op("LDY", "IMM", 4); a.op("LDA", "INDY", BPTR)
    for _ in range(6): a.op("LSR")
    a.op("ORA", "ZP", TMPB); a.op("STA", "ZPX", H_ZP + 2)
    a.op("LDY", "IMM", 4); a.op("LDA", "INDY", BPTR); a.op("ASL"); a.op("ASL"); a.op("STA", "ZP", TMPB)
    a.op("LDY", "IMM", 5); a.op("LDA", "INDY", BPTR)
    for _ in range(6): a.op("LSR")
    a.op("ORA", "ZP", TMPB); a.op("STA", "ZPX", H_ZP + 3)
    a.op("CLC"); a.op("LDA", "ZP", BPTR); a.op("ADC", "IMM", 6); a.op("STA", "ZP", BPTR)
    for _ in range(4): a.op("INX")
    a.op("CPX", "IMM", 32); a.op("BNE", "REL", "unpack_h")

    # 4. Subroutine-driven 3-block SHA-256 compression
    def call_copy32(dst, src):
        a.op("LDX", "IMM", src); a.op("LDY", "IMM", dst); a.op("JSR", "ABS", "copy32_xy")
    def call_add32(dst, src):
        a.op("LDX", "IMM", src); a.op("LDY", "IMM", dst); a.op("JSR", "ABS", "add32_xy")
    def call_xor32(dst, src):
        a.op("LDX", "IMM", src); a.op("LDY", "IMM", dst); a.op("JSR", "ABS", "xor32_xy")
    def call_rotr_n(n):
        a.op("LDY", "IMM", n); a.op("JSR", "ABS", "rotr_y_r0")

    a.op("LDA", "IMM", 0x00); a.op("STA", "ZP", BPTR)
    a.op("LDA", "IMM", 0x03); a.op("STA", "ZP", BPTR + 1)
    a.op("LDA", "IMM", 3);    a.op("STA", "ZP", BCNT)

    a.label("block_loop")
    a.op("LDX", "IMM", 0); a.op("LDY", "IMM", 0)
    a.label("load_w16")
    for wb in (W_B0, W_B1, W_B2, W_B3):
        a.op("LDA", "INDY", BPTR); a.op("STA", "ABSX", wb); a.op("INY")
    a.op("INX"); a.op("CPX", "IMM", 16); a.op("BNE", "REL", "load_w16")

    a.op("LDX", "IMM", 16)
    a.label("sched_loop")
    a.op("STX", "ZP", RND)
    for idx_b, wb in enumerate((W_B0, W_B1, W_B2, W_B3)):
        a.op("LDA", "ABSX", wb - 15); a.op("STA", "ZP", R0 + idx_b)
    a.op("JSR", "ABS", "calc_s0")
    a.op("LDX", "ZP", RND)
    for idx_b, wb in enumerate((W_B0, W_B1, W_B2, W_B3)):
        a.op("LDA", "ABSX", wb - 2); a.op("STA", "ZP", R0 + idx_b)
    a.op("JSR", "ABS", "calc_s1")
    call_add32(R1, R2)
    a.op("LDX", "ZP", RND); a.op("CLC")
    for idx_b, wb in ((3, W_B3), (2, W_B2), (1, W_B1), (0, W_B0)):
        a.op("LDA", "ZP", R1 + idx_b); a.op("ADC", "ABSX", wb - 16); a.op("STA", "ZP", R1 + idx_b)
    a.op("CLC")
    for idx_b, wb in ((3, W_B3), (2, W_B2), (1, W_B1), (0, W_B0)):
        a.op("LDA", "ZP", R1 + idx_b); a.op("ADC", "ABSX", wb - 7); a.op("STA", "ABSX", wb)
    a.op("INX"); a.op("CPX", "IMM", 64)
    a.op("BEQ", "REL", "sched_done"); a.op("JMP", "ABS", "sched_loop"); a.label("sched_done")

    a.op("LDX", "IMM", 31)
    a.label("init_ah")
    a.op("LDA", "ZPX", H_ZP); a.op("STA", "ZPX", ST_A)
    a.op("DEX"); a.op("BPL", "REL", "init_ah")

    a.op("LDX", "IMM", 0)
    a.label("round_loop")
    a.op("STX", "ZP", RND); a.op("CLC")
    for idx_b, kb in ((3, "K_B3"), (2, "K_B2"), (1, "K_B1"), (0, "K_B0")):
        a.op("LDA", "ZP", ST_H + idx_b); a.op("ADC", "ABSX", kb); a.op("STA", "ZP", T1 + idx_b)
    a.op("CLC")
    for idx_b, wb in ((3, W_B3), (2, W_B2), (1, W_B1), (0, W_B0)):
        a.op("LDA", "ZP", T1 + idx_b); a.op("ADC", "ABSX", wb); a.op("STA", "ZP", T1 + idx_b)
    a.op("JSR", "ABS", "calc_S1_Ch")
    a.op("JSR", "ABS", "calc_S0_Maj")
    a.op("LDX", "IMM", 27)
    a.label("sh_st")
    a.op("LDA", "ZPX", ST_A); a.op("STA", "ZPX", ST_B)
    a.op("DEX"); a.op("BPL", "REL", "sh_st")
    call_add32(ST_E, T1)
    call_copy32(ST_A, T1)
    call_add32(ST_A, T2)

    a.op("LDX", "ZP", RND); a.op("INX"); a.op("CPX", "IMM", 64)
    a.op("BEQ", "REL", "round_done"); a.op("JMP", "ABS", "round_loop"); a.label("round_done")

    a.op("LDX", "IMM", 0)
    a.label("add_back_h")
    a.op("STX", "ZP", TMPB)
    a.op("TXA"); a.op("TAY"); a.op("CLC"); a.op("ADC", "IMM", ST_A); a.op("TAX")
    a.op("JSR", "ABS", "add32_xy")
    a.op("LDA", "ZP", TMPB); a.op("CLC"); a.op("ADC", "IMM", 4); a.op("TAX")
    a.op("CPX", "IMM", 32); a.op("BNE", "REL", "add_back_h")

    a.op("CLC"); a.op("LDA", "ZP", BPTR); a.op("ADC", "IMM", 64); a.op("STA", "ZP", BPTR)
    a.op("DEC", "ZP", BCNT); a.op("BEQ", "REL", "blocks_done")
    a.op("JMP", "ABS", "block_loop")
    a.label("blocks_done")

    # 5. Format 64 hex chars & program 2C02 PPU
    a.op("LDX", "IMM", 0); a.op("LDY", "IMM", 0)
    a.label("hex_loop")
    a.op("LDA", "ZPX", H_ZP); a.op("LSR"); a.op("LSR"); a.op("LSR"); a.op("LSR")
    a.op("JSR", "ABS", "nib_hex"); a.op("STA", "ABSY", HEX_OUT); a.op("INY")
    a.op("LDA", "ZPX", H_ZP); a.op("AND", "IMM", 0x0F)
    a.op("JSR", "ABS", "nib_hex"); a.op("STA", "ABSY", HEX_OUT); a.op("INY")
    a.op("INX"); a.op("CPX", "IMM", 32); a.op("BNE", "REL", "hex_loop")

    a.op("BIT", "ABS", 0x2002)
    a.op("LDA", "IMM", 0x3F); a.op("STA", "ABS", 0x2006); a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x2006)
    a.op("LDX", "IMM", 0)
    a.label("pal_lp")
    a.op("LDA", "ABSX", "pal_data"); a.op("STA", "ABS", 0x2007)
    a.op("INX"); a.op("CPX", "IMM", 16); a.op("BNE", "REL", "pal_lp")

    a.op("LDA", "IMM", 0x20); a.op("STA", "ABS", 0x2006); a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x2006)
    a.op("LDA", "IMM", 0x20); a.op("LDY", "IMM", 4); a.op("LDX", "IMM", 0)
    a.label("nt_clr")
    a.op("STA", "ABS", 0x2007); a.op("INX"); a.op("BNE", "REL", "nt_clr")
    a.op("DEY"); a.op("BNE", "REL", "nt_clr")

    a.op("LDA", "IMM", 0x23); a.op("STA", "ABS", 0x2006); a.op("LDA", "IMM", 0xC0); a.op("STA", "ABS", 0x2006)
    a.op("LDX", "IMM", 0)
    a.label("attr_lp")
    a.op("LDA", "IMM", 0x00)
    a.op("CPX", "IMM", 16); a.op("BCC", "REL", "attr_w")
    a.op("CPX", "IMM", 40); a.op("BCS", "REL", "attr_w")
    a.op("LDA", "IMM", 0x55)
    a.label("attr_w")
    a.op("STA", "ABS", 0x2007); a.op("INX"); a.op("CPX", "IMM", 64); a.op("BNE", "REL", "attr_lp")

    a.op("LDA", "IMM", "<ui_scr"); a.op("STA", "ZP", BPTR)
    a.op("LDA", "IMM", ">ui_scr"); a.op("STA", "ZP", BPTR + 1)
    a.label("ui_nxt")
    a.op("LDY", "IMM", 0); a.op("LDA", "INDY", BPTR); a.op("BEQ", "REL", "ui_dn")
    a.op("STA", "ABS", 0x2006); a.op("INY")
    a.op("LDA", "INDY", BPTR); a.op("STA", "ABS", 0x2006); a.op("INY")
    a.op("LDA", "INDY", BPTR); a.op("TAX"); a.op("INY")
    a.label("ui_ch")
    a.op("LDA", "INDY", BPTR); a.op("STA", "ABS", 0x2007); a.op("INY")
    a.op("DEX"); a.op("BNE", "REL", "ui_ch")
    a.op("TYA"); a.op("CLC"); a.op("ADC", "ZP", BPTR); a.op("STA", "ZP", BPTR)
    a.op("BCC", "REL", "ui_nxt"); a.op("INC", "ZP", BPTR + 1); a.op("JMP", "ABS", "ui_nxt")
    a.label("ui_dn")

    a.op("LDX", "IMM", 0)
    for r_idx, ppu_addr in enumerate((0x2168, 0x21A8, 0x21E8, 0x2228)):
        a.op("LDA", "IMM", ppu_addr >> 8); a.op("STA", "ABS", 0x2006)
        a.op("LDA", "IMM", ppu_addr & 0xFF); a.op("STA", "ABS", 0x2006)
        a.op("LDY", "IMM", 16)
        lbl = f"wh_{r_idx}"; a.label(lbl)
        a.op("LDA", "ABSX", HEX_OUT); a.op("STA", "ABS", 0x2007)
        a.op("INX"); a.op("DEY"); a.op("BNE", "REL", lbl)

    a.op("BIT", "ABS", 0x2002)
    a.label("vb_on"); a.op("BIT", "ABS", 0x2002); a.op("BPL", "REL", "vb_on")
    a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x2005); a.op("STA", "ABS", 0x2005)
    a.op("LDA", "IMM", 0x80); a.op("STA", "ABS", 0x2000)
    a.op("LDA", "IMM", 0x0A); a.op("STA", "ABS", 0x2001)
    a.label("spin"); a.op("JMP", "ABS", "spin")

    a.label("copy32_xy")
    a.op("LDA", "IMM", 4); a.op("STA", "ZP", SHCNT)
    a.label("cp32_lp")
    a.op("LDA", "ZPX", 0); a.op("STA", "ABSY", 0x0000)
    a.op("INX"); a.op("INY"); a.op("DEC", "ZP", SHCNT); a.op("BNE", "REL", "cp32_lp")
    a.op("RTS")

    a.label("xor32_xy")
    a.op("LDA", "IMM", 4); a.op("STA", "ZP", SHCNT)
    a.label("xr32_lp")
    a.op("LDA", "ABSY", 0x0000); a.op("EOR", "ZPX", 0); a.op("STA", "ABSY", 0x0000)
    a.op("INX"); a.op("INY"); a.op("DEC", "ZP", SHCNT); a.op("BNE", "REL", "xr32_lp")
    a.op("RTS")

    a.label("add32_xy")
    a.op("INX"); a.op("INX"); a.op("INX")
    a.op("INY"); a.op("INY"); a.op("INY")
    a.op("CLC"); a.op("LDA", "IMM", 4); a.op("STA", "ZP", SHCNT)
    a.label("ad32_lp")
    a.op("LDA", "ABSY", 0x0000); a.op("ADC", "ZPX", 0); a.op("STA", "ABSY", 0x0000)
    a.op("DEX"); a.op("DEY"); a.op("DEC", "ZP", SHCNT); a.op("BNE", "REL", "ad32_lp")
    a.op("RTS")

    a.label("nib_hex")
    a.op("CMP", "IMM", 10); a.op("BCC", "REL", "nib_d")
    a.op("CLC"); a.op("ADC", "IMM", ord('a') - 10); a.op("RTS")
    a.label("nib_d"); a.op("CLC"); a.op("ADC", "IMM", ord('0')); a.op("RTS")

    a.label("rotr_y_r0")
    a.label("ry_lp")
    a.op("LDA", "ZP", R0 + 3); a.op("LSR")
    for i in range(4): a.op("ROR", "ZP", R0 + i)
    a.op("DEY"); a.op("BNE", "REL", "ry_lp")
    a.op("RTS")

    a.label("shr1_r0")
    a.op("LSR", "ZP", R0 + 0)
    for i in (1, 2, 3): a.op("ROR", "ZP", R0 + i)
    a.op("RTS")

    a.label("calc_s0")
    call_copy32(R2, R0)
    for _ in range(3): a.op("JSR", "ABS", "shr1_r0")
    call_copy32(R1, R0); call_copy32(R0, R2)
    call_rotr_n(7); call_xor32(R1, R0)
    call_rotr_n(11); call_xor32(R1, R0)
    a.op("RTS")

    a.label("calc_s1")
    call_copy32(T1, R0)
    for _ in range(10): a.op("JSR", "ABS", "shr1_r0")
    call_copy32(R2, R0); call_copy32(R0, T1)
    call_rotr_n(17); call_xor32(R2, R0)
    call_rotr_n(2);  call_xor32(R2, R0)
    a.op("RTS")

    a.label("calc_S1_Ch")
    call_copy32(R0, ST_E)
    call_rotr_n(6);  call_copy32(R1, R0)
    call_rotr_n(5);  call_xor32(R1, R0)
    call_rotr_n(14); call_xor32(R1, R0)
    call_add32(T1, R1)
    a.op("LDX", "IMM", 3)
    a.label("ch_lp")
    a.op("LDA", "ZPX", ST_F); a.op("EOR", "ZPX", ST_G); a.op("AND", "ZPX", ST_E); a.op("EOR", "ZPX", ST_G); a.op("STA", "ZPX", R1)
    a.op("DEX"); a.op("BPL", "REL", "ch_lp")
    call_add32(T1, R1); a.op("RTS")

    a.label("calc_S0_Maj")
    call_copy32(R0, ST_A)
    call_rotr_n(2);  call_copy32(T2, R0)
    call_rotr_n(11); call_xor32(T2, R0)
    call_rotr_n(9);  call_xor32(T2, R0)
    a.op("LDX", "IMM", 3)
    a.label("maj_lp")
    a.op("LDA", "ZPX", ST_A); a.op("AND", "ZPX", ST_B); a.op("STA", "ZP", TMPB)
    a.op("LDA", "ZPX", ST_A); a.op("EOR", "ZPX", ST_B); a.op("AND", "ZPX", ST_C); a.op("ORA", "ZP", TMPB); a.op("STA", "ZPX", R1)
    a.op("DEX"); a.op("BPL", "REL", "maj_lp")
    call_add32(T2, R1); a.op("RTS")

    a.label("K_B0"); a.db([(w >> 24) & 0xFF for w in K_SHA256])
    a.label("K_B1"); a.db([(w >> 16) & 0xFF for w in K_SHA256])
    a.label("K_B2"); a.db([(w >>  8) & 0xFF for w in K_SHA256])
    a.label("K_B3"); a.db([ w        & 0xFF for w in K_SHA256])

    a.label("pal_data")
    a.db([0x0F,0x01,0x11,0x21, 0x0F,0x0F,0x01,0x30, 0x0F,0x0F,0x1A,0x2A, 0x0F,0x0F,0x00,0x10])

    ui = bytearray()
    def add_str(row, col, tb):
        ad = 0x2000 + row * 32 + col
        ui.extend([ad >> 8, ad & 0xFF, len(tb)]); ui.extend(tb)

    ui_texts = [
        (3,  3, b"SHA-256 HASHQUINE POLYGLOT"),
        (5,  4, b"16400B PDF + NES NROM-128"),
        (7,  4, b"$ sha256sum hashquine"),
        (22, 3, b"256-BIT MIDSTATE + 3 BLOCKS"),
        (24, 4, b"COMPUTED LIVE ON MOS 6502"),
    ]
    for r, c, t in ui_texts:
        add_str(r, c, t)
    add_str(9, 6, bytes([1]) + bytes([2] * 18) + bytes([3]))
    for r in range(10, 19):
        add_str(r, 6, bytes([4]))
        add_str(r, 25, bytes([5]))
    add_str(19, 6, bytes([6]) + bytes([2] * 18) + bytes([7]))
    ui.append(0)
    a.label("ui_scr"); a.db(ui)

    used_codes = set(b"0123456789abcdef") | {1, 2, 3, 4, 5, 6, 7}
    for _, _, t in ui_texts:
        used_codes.update(t)
    used_codes.discard(ord(' '))
    ftbl = bytearray()
    for code in sorted(used_codes):
        ftbl.append(code)
        ftbl.extend(FONT_GLYPHS_8X8[code])
    ftbl.append(0)
    a.label("font_tbl"); a.db(ftbl)

    code, labels = a.assemble()
    assert labels["nmi"] == 0xF30A and labels["irq"] == 0xF325 and labels["reset"] == 0xF330
    return code


# =============================================================================
# 4. Exact 16,400-Byte PDF 1.7 + NES NROM-128 Polyglot Builder
# =============================================================================

def make_vert_early_knots() -> tuple[list, str, str]:
    """
    Build 96-knot vertical shading grid (64 active bars + 32 `"0 0"` early-exit
    center-gap knots covering the 10-pt masked whitespace between left [3,6] and
    right [16,19] vertical bars), saving ~27% of all vertical shading evaluations
    while keeping >= 0.84 pt guard across both exact engines and Chrome's 256-LUT.
    """
    L = 704.0
    reqs = []
    for c in range(32):
        for lo, hi in ((3.0, 6.0), (16.0, 19.0)):
            x0, x1 = 22 * c + lo, 22 * c + hi
            t0 = min(x0 / L, int((x0 / L) * 255) / 256.0)
            t1 = max(x1 / L, int((x1 / L) * 255) / 256.0)
            reqs.append((t0, t1))
    cur_t = 0.0
    knots = []
    pad = 0.0012
    for idx, (t0, t1) in enumerate(reqs):
        a0 = max(cur_t, t0 - pad)
        a1 = min(1.0 if idx == 63 else reqs[idx + 1][0] - pad, t1 + pad)
        if a0 - cur_t >= 0.0055:
            knots.append((cur_t, a0, None))
            cur_t = a0
        knots.append((cur_t, a1, idx))
        cur_t = a1
    if 1.0 - cur_t >= 0.0055:
        knots.append((cur_t, 1.0, None))
    else:
        knots[-1] = (knots[-1][0], 1.0, knots[-1][2])
    bnds_str = " ".join(f"{k[0]:.3f}".lstrip("0").rstrip("0") for k in knots[1:])
    fns_str  = " ".join(["5 0 R"] * len(knots))
    return knots, fns_str, bnds_str


def build_polyglot(nonce_16b: bytes = DEFAULT_NONCE) -> bytes:
    assert len(nonce_16b) == 16, "Nonce must be exact 16 ASCII bytes"
    XREF_POS = 15550
    # 6-byte 6502 hardware vectors at 16,394..16,399 ($FFFA..$FFFF):
    #   NMI = $F30A (`\n\xf3`), RESET = $F330 (`0\xf3`), IRQ = $F325 (`%\xf3`)
    tail_44b = f"endstream endobj\nstartxref\n{XREF_POS}\n%%EOF".encode() + b"\n\xf30\xf3%\xf3"
    assert len(tail_44b) == 44

    ps_src = compile_3block_448seg_ps(tail_44b)
    ps_comp = zlib.compress(ps_src.encode(), 9)

    cmds = [
        "/G gs",
        "0.09 0.11 0.17 rg 0 0 760 220 re f",
        "0.22 0.27 0.38 RG 1.5 w 14 14 732 192 re S",
        "0.955 0.965 0.988 rg 22 42 716 106 re f",
        "0.78 0.82 0.90 RG 1 w 22 42 716 106 re S",
        "BT /F1 13 Tf 0.55 0.78 1.00 rg 24 174 Td (SHA-256 HASHQUINE  //  16,400-BYTE PDF 1.7 + NES NROM-128 POLYGLOT) Tj ET",
        "BT /F2 10 Tf 0.62 0.68 0.78 rg 24 157 Td ($ sha256sum hashquine) Tj ET",
        "BT /F2 8.8 Tf 0.45 0.52 0.64 rg 24 24 Td (Computed dynamically at render time from 256-bit Merkle-Damgard midstate + 3 SHA-256 blocks in 16-bit limbs) Tj ET",
    ]

    # Pack all 10 display bands (448 segments) into 7 /ShadingType 2 objects (/S0../S6):
    #   * /S0../S2 each multiplex 2 horizontal bands via `2 0 0 1 {28,-676} 0 cm`
    #     (reusing PDF.js's `localShadingPatternCache` + `(4*i - 0.5)/256` Chrome LUT alignment)
    #   * /S3../S6 render the 4 vertical bands with 32 `"0 0"` early-exit center-gap knots
    fns_64  = " ".join(["5 0 R"] * 64)
    bnds_64 = " ".join(f"{(4*i - 0.5)/256:.5f}".lstrip("0").rstrip("0") for i in range(1, 64))
    v_knots, fns_v, bnds_v = make_vert_early_knots()

    horiz_bands = [
        (0, int(PDF_ROW_BY[0]) + 27, 0),
        (0, int(PDF_ROW_BY[0]) + 13, 6),
        (0, int(PDF_ROW_BY[0]) - 1,  3),
        (1, int(PDF_ROW_BY[1]) + 27, 0),
        (1, int(PDF_ROW_BY[1]) + 13, 6),
        (1, int(PDF_ROW_BY[1]) - 1,  3),
    ]

    sh_dicts = []
    for pair_idx in range(3):
        enc = []
        for half in range(2):
            r2, y0, seg_i = horiz_bands[2 * pair_idx + half]
            for col_32 in range(32):
                slot = (r2 * 32 + col_32) * 7 + seg_i + 1
                enc.append(f"{slot} {slot}")
            tx = 28 if half == 0 else -676
            cmds.append(f"q 30 {y0} 700 3 re W n 2 0 0 1 {tx} 0 cm /S{pair_idx} sh Q")
        sh_dicts.append(
            f"/S{pair_idx}<</ShadingType 2/ColorSpace 7 0 R/Coords 10 0 R"
            f"/Function<</FunctionType 3/Domain[0 1]/Functions 8 0 R/Bounds 9 0 R/Encode[{' '.join(enc)}]>>>>"
        )

    vert_bands = [
        (0, int(PDF_ROW_BY[0]) + 17, (5, 1)),
        (0, int(PDF_ROW_BY[0]) + 3,  (4, 2)),
        (1, int(PDF_ROW_BY[1]) + 17, (5, 1)),
        (1, int(PDF_ROW_BY[1]) + 3,  (4, 2)),
    ]
    for v_idx, (r2, y0, seg_pair) in enumerate(vert_bands):
        s_k = 3 + v_idx
        slots_64 = []
        for col_32 in range(32):
            for seg_i in seg_pair:
                slots_64.append((r2 * 32 + col_32) * 7 + seg_i + 1)
        enc = ["0 0" if k[2] is None else f"{slots_64[k[2]]} {slots_64[k[2]]}" for k in v_knots]
        cmds.append(f"q 28 {y0} 704 9 re W n 1 0 0 1 28 0 cm /S{s_k} sh Q")
        sh_dicts.append(
            f"/S{s_k}<</ShadingType 2/ColorSpace 7 0 R/Coords 10 0 R"
            f"/Function<</FunctionType 3/Domain[0 1]/Functions 11 0 R/Bounds 12 0 R/Encode[{' '.join(enc)}]>>>>"
        )

    cell_mask = (
        "-3 43 6 104 re "
        "-6 54 12 5 re -6 68 12 5 re -6 82 12 5 re "
        "-6 102 12 5 re -6 116 12 5 re -6 130 12 5 re "
        "6 58 10 11 re 6 72 10 11 re 6 106 10 11 re 6 120 10 11 re f"
    )
    right_edge_mask = (
        "-3 43 6 104 re "
        "-6 54 12 5 re -6 68 12 5 re -6 82 12 5 re "
        "-6 102 12 5 re -6 116 12 5 re -6 130 12 5 re f"
    )
    cmds.append("q 0.955 0.965 0.988 rg 1 0 0 1 28 0 cm")
    for _ in range(32):
        cmds.append(cell_mask)
        cmds.append("1 0 0 1 22 0 cm")
    cmds.append(right_edge_mask + " Q")

    cs_comp = zlib.compress(("\n".join(cmds) + "\n").encode(), 9)
    cnames = " ".join(["/Cyan", "/Magenta", "/Yellow", "/Black"] + [f"/a{i}" for i in range(4, 25)])
    dom25 = "0 1 " * 25

    # 16-byte iNES 1.0 Header (Mapper 0 NROM-128: 1x16KB PRG-ROM, 0x8KB CHR-ROM -> 8KB CHR-RAM)
    buf = bytearray(b"NES\x1a\x01\x00\x00\x00" + b"\x00" * 8)
    assert len(buf) == 16

    # PDF Header at byte 16 ($C000 in PRG-ROM)
    buf.extend(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")

    objs = {
        1: b"1 0 obj\n<</Type/Catalog/Pages 2 0 R>>\nendobj\n",
        2: b"2 0 obj\n<</Type/Pages/Kids[3 0 R]/Count 1>>\nendobj\n",
        3: (
            f"3 0 obj\n<</Type/Page/Parent 2 0 R/MediaBox[0 0 760 220]/Resources<<"
            f"/ExtGState<</G<</SM 1.0>>>>"
            f"/Font<</F1<</Subtype/Type1/BaseFont/Helvetica-Bold>>/F2<</Subtype/Type1/BaseFont/Courier-Bold>>>>"
            f"/Shading<<{''.join(sh_dicts)}>>"
            f">>/Contents 6 0 R>>\nendobj\n"
        ).encode(),
        4: f"4 0 obj\n<</FunctionType 4/Domain[{dom25}]/Range[0 1 0 1 0 1]/Filter/FlateDecode/Length {len(ps_comp)}>>\nstream\n".encode() + ps_comp + b"\nendstream\nendobj\n",
        6: f"6 0 obj\n<</Filter/FlateDecode/Length {len(cs_comp)}>>\nstream\n".encode() + cs_comp + b"\nendstream\nendobj\n",
        7: f"7 0 obj\n[/DeviceN[{cnames}]/DeviceRGB 4 0 R]\nendobj\n".encode(),
        8: f"8 0 obj\n[{fns_64}]\nendobj\n".encode(),
        9: f"9 0 obj\n[{bnds_64}]\nendobj\n".encode(),
        10: b"10 0 obj\n[0 0 704 0]\nendobj\n",
        11: f"11 0 obj\n[{fns_v}]\nendobj\n".encode(),
        12: f"12 0 obj\n[{bnds_v}]\nendobj\n".encode(),
    }

    offs = {}
    for oid in (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12):
        offs[oid] = len(buf)
        buf.extend(b" " * 15 + b"\n")
        buf.extend(objs[oid])

    # Place compact 6502 NROM-128 + CHR-RAM engine at PRG-ROM $F30A (file offset 13,082)
    PRG_F30A_OFFSET = 16 + 0x330A  # 13,082
    assert len(buf) <= PRG_F30A_OFFSET, f"PDF objects overflowed $F30A: {len(buf)}"
    buf.extend(b"\x00" * (PRG_F30A_OFFSET - len(buf)))
    buf.extend(build_nes_prg_f30a())
    assert len(buf) <= XREF_POS, f"6502 engine overflowed XREF_POS: {len(buf)}"
    buf.extend(b"\x00" * (XREF_POS - len(buf)))
    buf.extend(b" " * 15 + b"\n")

    # Suffix `)     >>\nstream\n` is exact 16 bytes -> 16,240..16,255,
    # placing nonce_16b at exact word-aligned offsets 16,224..16,239 (W[8..11] of Block 253)!
    obj5_hdr_core = (
        f"5 0 obj\n<</FunctionType 0/Domain[0 449]/Range[{dom25}]/Size[2]/BitsPerSample 16/Length 100/V(".encode()
        + nonce_16b
        + b")     >>\nstream\n"
    )
    offs[5] = 16256 - len(obj5_hdr_core) - 16

    xr = bytearray(b"xref\n0 13\n0000000000 65535 f \n")
    for i in range(1, 13):
        xr.extend(f"{offs[i]:010d} 00000 n \n".encode())
    xr.extend(b"trailer\n<</Size 13/Root 1 0 R>>\n")
    buf.extend(xr)
    assert len(buf) < offs[5]
    buf.extend(b"%" * (offs[5] - 1 - len(buf)) + b"\n")
    buf.extend(b" " * 15 + b"\n")
    buf.extend(obj5_hdr_core)
    assert len(buf) == 16256  # Exact 254-block Merkle-Damgard boundary!
    assert buf[16224:16240] == nonce_16b

    # Inject 256-bit Merkle-Damgard midstate into the final 144 bytes (3 SHA-256 blocks)
    h_mid = sha256_midstate(bytes(buf))
    buf.extend(pack_samples_100b(h_mid))
    buf.extend(tail_44b)
    assert len(buf) == 16400
    return bytes(buf)


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    nonce = sys.argv[1].encode("ascii") if len(sys.argv) > 1 else DEFAULT_NONCE
    polyglot = build_polyglot(nonce)
    digest = hashlib.sha256(polyglot).hexdigest()

    pdf_path = os.path.join(out_dir, "hashquine.pdf")
    nes_path = os.path.join(out_dir, "hashquine.nes")
    with open(pdf_path, "wb") as f:
        f.write(polyglot)
    shutil.copyfile(pdf_path, nes_path)

    print(f"Built 16,400-byte PDF + NES SHA-256 hashquine:")
    print(f"  {digest}  hashquine.pdf")
    print(f"  {digest}  hashquine.nes")


if __name__ == "__main__":
    main()
