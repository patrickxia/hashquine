#!/usr/bin/env python3
"""
build_hashquine.py — Builds a 40,976-byte PDF 1.7 + NES ROM (Mapper 0 NROM-256)
SHA-256 (`sha256sum`) polyglot hashquine with `5eaf00d` vanity prefix, optimized
for fast rendering across Google Chrome (PDFium), Poppler, Ghostscript, and NES.

Architecture (40,976 bytes = 16 B iNES header + 32,768 B PRG-ROM + 8,192 B CHR-ROM):
  * Bytes     0 ..    15 : iNES 1.0 header (Mapper 0 NROM-256: 32 KB PRG, 8 KB CHR)
  * Bytes    16 .. ~11.2K: PDF 1.7 document, 16-byte whitespace offset absorbers,
                           Flate-compressed /FunctionType 4 16-bit-limb 3-block SHA-256
                           calculator + 5x7 monospace hex font, and 28x128-column
                           scanline /ShadingType 2 strips (aligned 2:1 with PDFium's
                           256-entry axial LUT and spacer early-exit)
  * Bytes 28688 .. 32783 : MOS 6502 3-block SHA-256 + 2C02 PPU display engine
                           ($F000..$FFFF, with NMI/RESET/IRQ vectors at $FFFA..$FFFF)
  * Bytes 32784 .. 34831 : 128-tile 8x8 2bpp NES CHR-ROM ASCII & box-drawing font
                           (PPU $0000..$07FF)
  * Bytes 39800 .. 40831 : Polyglot-aligned PDF xref, trailer, and `5 0 obj`
                           (/FunctionType 0) stream header with word-aligned 16-byte
                           vanity nonce at bytes 40,800..40,815
  * Bytes 40832 .. 40931 : 100-byte raw /FunctionType 0 sample stream encoding the
                           256-bit Merkle-Damgard SHA-256 midstate of bytes 0..40,831
                           (mapped simultaneously into NES CHR-ROM at PPU $1F70..$1FD3)
  * Bytes 40932 .. 40975 : 44-byte constant PDF stream footer (`endstream`, `startxref`,
                           `%%EOF`) completing the final 3 SHA-256 compression blocks
"""
import hashlib
import os
import shutil
import struct
import sys
import zlib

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

# 5x7 monospace lowercase hexadecimal font for PDF vector scanlines ('0'..'9', 'a'..'f')
HEX_FONT_5X7 = {
    0x0: ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    0x1: ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    0x2: ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    0x3: ["01110", "10001", "00001", "00110", "00001", "10001", "01110"],
    0x4: ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    0x5: ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    0x6: ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    0x7: ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    0x8: ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    0x9: ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    0xa: ["00000", "00000", "01110", "00001", "01111", "10001", "01111"],
    0xb: ["10000", "10000", "11110", "10001", "10001", "10001", "11110"],
    0xc: ["00000", "00000", "01110", "10001", "10000", "10001", "01110"],
    0xd: ["00001", "00001", "01111", "10001", "10001", "10001", "01111"],
    0xe: ["00000", "00000", "01110", "10001", "11111", "10000", "01110"],
    0xf: ["00110", "01001", "01000", "11100", "01000", "01000", "01000"],
}

# PDF scanline geometry constants (shared with verify_hashquine.py)
PDF_COL_W  = 1.34
PDF_ROW_H  = 2.05
PDF_X_BASE = 38.0
PDF_Q_W    = 128 * PDF_COL_W  # 171.52 pt per 16-char quarter (4 quarters = 686.08 pt)
PDF_TOP_Y  = 95.0
PDF_DOMAIN_EPS = 0.000005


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
    """
    Split each 32-bit midstate word into (11, 11, 10)-bit chunks left-shifted by (5, 5, 6)
    into 16-bit big-endian samples (32x/64x guard band for 16.16 fixed-point colorants).
    """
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
# 2. PDF /FunctionType 4 Compiler (16-Bit Limbs, 3 SHA-256 Blocks, 6-Stage Early Exit)
# =============================================================================

def ps_add32() -> str:
    return "3 -1 roll add dup -16 bitshift 4 2 roll add add 65535 and exch 65535 and"

def ps_xor32() -> str:
    return "3 -1 roll xor 3 1 roll xor exch"

def ps_rotr32(k: int) -> str:
    ops = []
    if k >= 16:
        ops.append("exch")
        k -= 16
    if k == 0:
        return " ".join(ops)
    m = (1 << k) - 1
    shr, shl = -k, 16 - k
    ops.append(
        f"2 copy {m} and {shl} bitshift exch {shr} bitshift or "
        f"3 1 roll {shr} bitshift exch {m} and {shl} bitshift or"
    )
    return " ".join(ops)

def ps_shr32(k: int) -> str:
    m = (1 << k) - 1
    shr, shl = -k, 16 - k
    return f"{shr} bitshift exch dup {shr} bitshift 3 1 roll {m} and {shl} bitshift or"

def ps_s0() -> str:
    return f"2 copy {ps_rotr32(7)} 4 2 roll 2 copy {ps_rotr32(18)} 6 -2 roll {ps_xor32()} 4 2 roll {ps_shr32(3)} {ps_xor32()}"

def ps_s1() -> str:
    return f"2 copy {ps_rotr32(17)} 4 2 roll 2 copy {ps_rotr32(19)} 6 -2 roll {ps_xor32()} 4 2 roll {ps_shr32(10)} {ps_xor32()}"

def ps_S0() -> str:
    return f"2 copy {ps_rotr32(2)} 4 2 roll 2 copy {ps_rotr32(13)} 6 -2 roll {ps_xor32()} 4 2 roll {ps_rotr32(22)} {ps_xor32()}"

def ps_S1() -> str:
    return f"2 copy {ps_rotr32(6)} 4 2 roll 2 copy {ps_rotr32(11)} 6 -2 roll {ps_xor32()} 4 2 roll {ps_rotr32(25)} {ps_xor32()}"

def ps_ch16() -> str:
    return "dup 3 1 roll xor 3 -1 roll and xor"

def ps_ch32() -> str:
    return f"6 -1 roll 5 -1 roll 4 -1 roll {ps_ch16()} 4 1 roll {ps_ch16()}"

def ps_maj16() -> str:
    return "3 1 roll 2 copy and 4 1 roll xor and or"

def ps_maj32() -> str:
    return f"6 -1 roll 5 -1 roll 4 -1 roll {ps_maj16()} 4 1 roll {ps_maj16()}"

def ps_get_word(w_depth: int) -> str:
    idx = 2 * w_depth + 1
    return f"{idx} index {idx} index"

def emit_round_wt_top(kt: int) -> str:
    kh, kl = (kt >> 16) & 0xFFFF, kt & 0xFFFF
    return " ".join([
        f"{kh} {kl} {ps_add32()}",
        ps_add32(),
        f"{ps_get_word(3)} {ps_S1()} {ps_add32()}",
        f"{ps_get_word(3)} {ps_get_word(3)} {ps_get_word(3)} {ps_ch32()} {ps_add32()}",
        f"{ps_get_word(7)} {ps_S0()}",
        f"{ps_get_word(8)} {ps_get_word(8)} {ps_get_word(8)} {ps_maj32()} {ps_add32()}",
        f"{ps_get_word(1)} {ps_add32()}",
        "18 2 roll",
        f"10 -2 roll {ps_add32()}",
        "8 2 roll",
    ])

def split_dynamic_block() -> tuple[str, str, str]:
    """
    Split a 64-round dynamic SHA-256 block into two 32-round halves so every
    conditional branch stays well under Ghostscript's 65,535-byte Type 4 jump offset.
    """
    h1 = [" ".join(ps_get_word(23) for _ in range(8))]
    h2 = []
    for grp in range(8):
        r_ops = []
        for t in range(grp * 8, (grp + 1) * 8):
            if t < 16:
                r_ops.append(f"{ps_get_word(23 - t)} {emit_round_wt_top(K_SHA256[t])}")
            else:
                r_ops.append(" ".join([
                    ps_get_word(23),
                    f"{ps_get_word(23)} {ps_s0()} {ps_add32()}",
                    f"{ps_get_word(15)} {ps_add32()}",
                    f"{ps_get_word(10)} {ps_s1()} {ps_add32()}",
                    "2 copy 20 2 roll 52 -2 roll pop pop",
                    emit_round_wt_top(K_SHA256[t]),
                ]))
        if grp < 4:
            h1.append(" ".join(r_ops))
        else:
            h2.append(" ".join(r_ops))
    pop_w = "48 16 roll " + ("pop " * 32)
    add_h = " ".join(f"{32 - 2*k} -2 roll 18 -2 roll {ps_add32()}" for k in range(8))
    return " ".join(h1), " ".join(h2), f"{pop_w} {add_h}"

def split_const_block(block_64b: bytes) -> tuple[str, str]:
    w = list(struct.unpack(">16I", block_64b))
    for t in range(16, 64):
        s0 = (((w[t - 15] >> 7) | (w[t - 15] << 25)) ^ ((w[t - 15] >> 18) | (w[t - 15] << 14)) ^ (w[t - 15] >> 3)) & 0xFFFFFFFF
        s1 = (((w[t - 2] >> 17) | (w[t - 2] << 15)) ^ ((w[t - 2] >> 19) | (w[t - 2] << 13)) ^ (w[t - 2] >> 10)) & 0xFFFFFFFF
        w.append((w[t - 16] + s0 + w[t - 7] + s1) & 0xFFFFFFFF)
    h1 = [" ".join(ps_get_word(7) for _ in range(8))]
    h2 = []
    for grp in range(8):
        r_ops = []
        for t in range(grp * 8, (grp + 1) * 8):
            kw = (K_SHA256[t] + w[t]) & 0xFFFFFFFF
            kwh, kwl = (kw >> 16) & 0xFFFF, kw & 0xFFFF
            r_ops.append(" ".join([
                f"{kwh} {kwl}",
                ps_add32(),
                f"{ps_get_word(3)} {ps_S1()} {ps_add32()}",
                f"{ps_get_word(3)} {ps_get_word(3)} {ps_get_word(3)} {ps_ch32()} {ps_add32()}",
                f"{ps_get_word(7)} {ps_S0()}",
                f"{ps_get_word(8)} {ps_get_word(8)} {ps_get_word(8)} {ps_maj32()} {ps_add32()}",
                f"{ps_get_word(1)} {ps_add32()}",
                "18 2 roll",
                f"10 -2 roll {ps_add32()}",
                "8 2 roll",
            ]))
        if grp < 4:
            h1.append(" ".join(r_ops))
        else:
            h2.append(" ".join(r_ops))
    add_h = " ".join(f"{32 - 2*k} -2 roll 18 -2 roll {ps_add32()}" for k in range(8))
    h2.append(add_h)
    return " ".join(h1), " ".join(h2)

def compile_3block_28strip_ps(tail_44b: bytes) -> str:
    """
    Compile the 3-block SHA-256 + 28x128-column scanline renderer into a 6-stage
    PDF /FunctionType 4 program:
      * 28 strips (7 rows x 4 quarters of 16 chars), 128 sub-columns per strip
        (5 glyph columns + 3 spacer columns per char = 3,584 sub-columns total).
      * 128 sub-columns per strip divides Chrome PDFium's 256-step axial LUT by 2
        (exact 2 LUT samples per sub-column, zero aliasing).
      * Spacer sub-columns (col >= 5, 37.5% of all samples) short-circuit via a
        top-of-stack boolean monad without running any SHA-256 rounds.
      * Multi-scale continuous triangle-wave paper tint triggers Ghostscript
        adaptive subdivision down to 1-column resolution while remaining smooth.
    """
    assert len(tail_44b) == 44
    conv = []
    for k in range(23, -1, -1):
        if (k % 3) == 2:
            conv.append("1023.984375 mul 0.5 add cvi 6 bitshift 25 1 roll")
        else:
            conv.append("2047.96875 mul 0.5 add cvi 5 bitshift 25 1 roll")
    # Fixed-point x10 = clamp(int(t * 3584 * 1024), 0, 3670015), where idx = x10 >> 10:
    conv.append("3670016 mul cvi dup 3670015 gt { pop 3670015 } if 25 1 roll")

    build_638 = []
    pushed = 0
    def get_s(j: int, extra: int = 0) -> str:
        return f"{23 - j + pushed + extra} index"

    for i in range(8):
        build_638.append(f"{get_s(3*i, 0)} {get_s(3*i+1, 1)} -11 bitshift or")
        pushed += 1
        build_638.append(f"{get_s(3*i+1, 0)} 2016 and 5 bitshift {get_s(3*i+2, 1)} -6 bitshift or")
        pushed += 1

    for item in ([None] + list(range(24)) + ["FFFF"] + list(range(6))):
        if item is None:
            build_638.append("0")
        elif item == "FFFF":
            build_638.append("65535")
        else:
            build_638.append(get_s(item))
        pushed += 1
    build_638.append("72 48 roll " + ("pop " * 24))

    dyn_h1, dyn_h2, dyn_tail = split_dynamic_block()
    pop_w = "48 16 roll " + ("pop " * 32)
    extract_s6_23 = []
    p2 = 0
    for i in range(2, 8):
        extract_s6_23.append(f"{31 - 2*i + p2} index 65504 and")
        p2 += 1
        extract_s6_23.append(f"{31 - 2*i + p2} index 31 and 11 bitshift {30 - 2*i + p2 + 1} index -10 bitshift 5 bitshift or")
        p2 += 1
        extract_s6_23.append(f"{30 - 2*i + p2} index 1023 and 6 bitshift")
        p2 += 1
    add_h = " ".join(f"{32 - 2*k} -2 roll 18 -2 roll {ps_add32()}" for k in range(8))
    const_14_limbs = " ".join(str(x) for x in struct.unpack(">14H", tail_44b[0:28]))
    b638_to_639 = " ".join([pop_w, " ".join(extract_s6_23), "50 18 roll", add_h, "34 16 roll", const_14_limbs])

    blk640 = tail_44b[28:44] + b"\x80" + (b"\x00" * 39) + struct.pack(">Q", 40976 * 8)
    c640_h1, c640_h2 = split_const_block(blk640)

    # Continuous period-(2, 4, 1) fixed-point triangle-wave on BOTH paper and ink
    # matched to the 32-knot (4-column) /FunctionType 3 stitching grid so Ghostscript
    # subdivides every 4-column knot -> 2-column -> 1-column with zero collinear skips.
    tri_wave = (
        "dup 2047 and 1024 sub abs 0.000039 mul "
        "exch dup 4095 and 2048 sub abs 0.0000195 mul "
        "exch 1023 and 512 sub abs 0.000070 mul"
    )
    tri_paper = f"{tri_wave} 3 -1 roll 0.936 add 3 -1 roll 0.946 add 3 -1 roll 0.958 add"
    tri_ink   = f"{tri_wave} 3 -1 roll 0.040 add 3 -1 roll 0.060 add 3 -1 roll 0.110 add"

    top3_map = {d: int("".join(HEX_FONT_5X7[d])[:15], 2) for d in range(16)}
    bot4_map = {d: int("".join(HEX_FONT_5X7[d])[15:], 2) for d in range(16)}
    def build_digit_tree(lo_d: int, hi_d: int) -> str:
        if lo_d == hi_d:
            t3, b4 = top3_map[lo_d], bot4_map[lo_d]
            return f"pop dup 15 lt {{ 14 exch sub neg {t3} exch bitshift 1 and }} {{ 34 exch sub neg {b4} exch bitshift 1 and }} ifelse"
        mid = (lo_d + hi_d) // 2
        return f"dup {mid + 1} lt {{ {build_digit_tree(lo_d, mid)} }} {{ {build_digit_tree(mid + 1, hi_d)} }} ifelse"

    decode_coord = (
        "-10 bitshift "
        "dup -7 bitshift dup -2 bitshift 5 mul "
        "2 index 7 and add "
        "exch 3 and 4 bitshift "
        "2 index 127 and -3 bitshift add "
        "3 -1 roll pop"
    )

    glyph_branch = " ".join([
        "16 index",
        decode_coord,
        "dup -2 bitshift 15 exch sub 2 add index",
        "exch 3 and 3 exch sub -4 mul bitshift 15 and",
        "19 3 roll " + ("pop " * 16),
        build_digit_tree(0, 15),
        f"1 eq {{ {tri_ink} }} {{ {tri_paper} }} ifelse",
    ])

    stages = [
        "true { " + " ".join(conv) + " } if",
        f"24 index -10 bitshift 7 and 5 ge {{ {'pop '*24} false }} {{ {' '.join(build_638)} {dyn_h1} true }} ifelse",
        f"{{ {dyn_h2} {b638_to_639} true }} {{ false }} ifelse",
        f"{{ {dyn_h1} true }} {{ false }} ifelse",
        f"{{ {dyn_h2} {dyn_tail} true }} {{ false }} ifelse",
        f"{{ {c640_h1} true }} {{ false }} ifelse",
        f"{{ {c640_h2} {glyph_branch} }} {{ {tri_paper} }} ifelse",
    ]
    for si, st in enumerate(stages):
        assert len(st) < 95000, f"Stage {si} exceeds Ghostscript 16-bit jump budget: {len(st)}"
    return "{ " + " ".join(stages) + " }"


# =============================================================================
# 3. MOS 6502 Assembler, NES 3-Block SHA-256 Engine ($E000..$FFFF) & 2bpp CHR Font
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
    def __init__(self, org: int = 0xE000):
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
    ord('.'): [0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00],
    ord(':'): [0x00,0x18,0x18,0x00,0x18,0x18,0x00,0x00],
    ord('/'): [0x02,0x04,0x08,0x10,0x20,0x40,0x00,0x00],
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

def build_chr_font_2kb() -> bytes:
    chr_buf = bytearray(2048)
    for code, rows in FONT_GLYPHS_8X8.items():
        base = code * 16
        for y in range(8):
            fg = rows[y]
            prev = rows[y - 1] if y > 0 else 0
            sh = ((fg >> 1) | (prev >> 1)) & (~fg) & 0xFF
            chr_buf[base + y]     = fg
            chr_buf[base + 8 + y] = fg | sh
    return bytes(chr_buf)

def build_nes_prg_f000() -> bytes:
    a = Asm6502(org=0xF000)
    H_ZP = 0x00
    ST_A, ST_B, ST_C, ST_D = 0x20, 0x24, 0x28, 0x2C
    ST_E, ST_F, ST_G, ST_H = 0x30, 0x34, 0x38, 0x3C
    T1, T2, R0, R1, R2     = 0x40, 0x44, 0x48, 0x4C, 0x50
    BPTR, BCNT, RND, TMPB  = 0x54, 0x56, 0x57, 0x58
    W_B0, W_B1, W_B2, W_B3 = 0x0200, 0x0240, 0x0280, 0x02C0
    TAIL_BUF, HEX_OUT      = 0x0300, 0x0500

    def copy32_zp(dst, src):
        for i in range(4):
            a.op("LDA", "ZP", src + i); a.op("STA", "ZP", dst + i)

    def add32_zp(dst, src):
        a.op("CLC")
        for i in (3, 2, 1, 0):
            a.op("LDA", "ZP", dst + i); a.op("ADC", "ZP", src + i); a.op("STA", "ZP", dst + i)

    def xor32_zp(dst, src):
        for i in range(4):
            a.op("LDA", "ZP", dst + i); a.op("EOR", "ZP", src + i); a.op("STA", "ZP", dst + i)

    a.label("reset")
    a.op("SEI"); a.op("CLD")
    a.op("LDX", "IMM", 0x40); a.op("STX", "ABS", 0x4017)
    a.op("LDX", "IMM", 0xFF); a.op("TXS")
    a.op("INX")
    a.op("STX", "ABS", 0x2000); a.op("STX", "ABS", 0x2001); a.op("STX", "ABS", 0x4010)

    a.op("TXA")
    a.label("clr_ram")
    for page in range(0x0000, 0x0800, 0x0100):
        a.op("STA", "ABSX", page)
    a.op("INX"); a.op("BNE", "REL", "clr_ram")

    a.op("BIT", "ABS", 0x2002)
    a.label("vb1"); a.op("BIT", "ABS", 0x2002); a.op("BPL", "REL", "vb1")
    a.label("vb2"); a.op("BIT", "ABS", 0x2002); a.op("BPL", "REL", "vb2")

    # Read 144 tail bytes from CHR-ROM $1F70..$1FFF (file bytes 40,832..40,975) via PPU $2007
    a.op("BIT", "ABS", 0x2002)
    a.op("LDA", "IMM", 0x1F); a.op("STA", "ABS", 0x2006)
    a.op("LDA", "IMM", 0x70); a.op("STA", "ABS", 0x2006)
    a.op("LDA", "ABS", 0x2007) # prime 1-byte PPU read buffer

    a.op("LDX", "IMM", 0)
    a.label("rd_chr_144")
    a.op("LDA", "ABS", 0x2007); a.op("STA", "ABSX", TAIL_BUF)
    a.op("INX"); a.op("CPX", "IMM", 144); a.op("BNE", "REL", "rd_chr_144")

    # SHA-256 padding for 40,976 bytes (327,808 bits = 0x00050080) in 3-block buffer ($0300..$03BF)
    a.op("LDA", "IMM", 0x80); a.op("STA", "ABS", 0x0390)
    a.op("LDA", "IMM", 0x05); a.op("STA", "ABS", 0x03BD)
    a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x03BE)
    a.op("LDA", "IMM", 0x80); a.op("STA", "ABS", 0x03BF)

    # Unpack 256-bit Merkle-Damgard midstate H[0..7] from $0302..$0331 (s0..s23)
    a.op("LDA", "IMM", 0x02); a.op("STA", "ZP", BPTR)
    a.op("LDA", "IMM", 0x03); a.op("STA", "ZP", BPTR + 1)
    a.op("LDX", "IMM", 0)
    a.label("unpack_h_loop")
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
    a.op("CPX", "IMM", 32)
    a.op("BEQ", "REL", "unpack_h_done"); a.op("JMP", "ABS", "unpack_h_loop"); a.label("unpack_h_done")

    # Execute final 3 SHA-256 compression blocks ($0300..$03BF)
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
    add32_zp(R1, R2)

    a.op("LDX", "ZP", RND)
    a.op("CLC")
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
    a.op("STX", "ZP", RND)
    a.op("CLC")
    for idx_b, kb in ((3, "K_B3"), (2, "K_B2"), (1, "K_B1"), (0, "K_B0")):
        a.op("LDA", "ZP", ST_H + idx_b); a.op("ADC", "ABSX", kb); a.op("STA", "ZP", T1 + idx_b)
    a.op("CLC")
    for idx_b, wb in ((3, W_B3), (2, W_B2), (1, W_B1), (0, W_B0)):
        a.op("LDA", "ZP", T1 + idx_b); a.op("ADC", "ABSX", wb); a.op("STA", "ZP", T1 + idx_b)

    a.op("JSR", "ABS", "calc_S1_and_Ch_add_T1")
    a.op("JSR", "ABS", "calc_S0_and_Maj_to_T2")
    a.op("JSR", "ABS", "shift_state_regs")

    a.op("LDX", "ZP", RND); a.op("INX"); a.op("CPX", "IMM", 64)
    a.op("BEQ", "REL", "round_done"); a.op("JMP", "ABS", "round_loop"); a.label("round_done")

    a.op("LDX", "IMM", 0)
    a.label("add_back_h")
    a.op("CLC")
    for i in (3, 2, 1, 0):
        a.op("LDA", "ZPX", H_ZP + i); a.op("ADC", "ZPX", ST_A + i); a.op("STA", "ZPX", H_ZP + i)
    for _ in range(4): a.op("INX")
    a.op("CPX", "IMM", 32); a.op("BNE", "REL", "add_back_h")

    a.op("CLC"); a.op("LDA", "ZP", BPTR); a.op("ADC", "IMM", 64); a.op("STA", "ZP", BPTR)
    a.op("LDA", "ZP", BPTR + 1); a.op("ADC", "IMM", 0); a.op("STA", "ZP", BPTR + 1)
    a.op("DEC", "ZP", BCNT); a.op("BEQ", "REL", "blocks_done")
    a.op("JMP", "ABS", "block_loop")
    a.label("blocks_done")

    # Format 32-byte digest into 64 lowercase ASCII hex characters at $0500..$053F
    a.op("LDX", "IMM", 0); a.op("LDY", "IMM", 0)
    a.label("hex_loop")
    a.op("LDA", "ZPX", H_ZP); a.op("LSR"); a.op("LSR"); a.op("LSR"); a.op("LSR")
    a.op("JSR", "ABS", "nib_to_hex"); a.op("STA", "ABSY", HEX_OUT); a.op("INY")
    a.op("LDA", "ZPX", H_ZP); a.op("AND", "IMM", 0x0F)
    a.op("JSR", "ABS", "nib_to_hex"); a.op("STA", "ABSY", HEX_OUT); a.op("INY")
    a.op("INX"); a.op("CPX", "IMM", 32); a.op("BNE", "REL", "hex_loop")

    # Program PPU palettes, nametable, attributes, and 4x16 hex display
    a.op("BIT", "ABS", 0x2002)
    a.op("LDA", "IMM", 0x3F); a.op("STA", "ABS", 0x2006)
    a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x2006)
    a.op("LDX", "IMM", 0)
    a.label("pal_loop")
    a.op("LDA", "ABSX", "palette_data"); a.op("STA", "ABS", 0x2007)
    a.op("INX"); a.op("CPX", "IMM", 16); a.op("BNE", "REL", "pal_loop")

    a.op("LDA", "IMM", 0x20); a.op("STA", "ABS", 0x2006)
    a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x2006)
    a.op("LDA", "IMM", 0x20); a.op("LDY", "IMM", 4); a.op("LDX", "IMM", 0)
    a.label("nt_clr")
    a.op("STA", "ABS", 0x2007); a.op("INX"); a.op("BNE", "REL", "nt_clr")
    a.op("DEY"); a.op("BNE", "REL", "nt_clr")

    a.op("LDA", "IMM", 0x23); a.op("STA", "ABS", 0x2006)
    a.op("LDA", "IMM", 0xC0); a.op("STA", "ABS", 0x2006)
    a.op("LDX", "IMM", 0)
    a.label("attr_loop")
    a.op("LDA", "ABSX", "attr_table"); a.op("STA", "ABS", 0x2007)
    a.op("INX"); a.op("CPX", "IMM", 64); a.op("BNE", "REL", "attr_loop")

    a.op("LDA", "IMM", "<ui_script"); a.op("STA", "ZP", BPTR)
    a.op("LDA", "IMM", ">ui_script"); a.op("STA", "ZP", BPTR + 1)
    a.label("ui_next_str")
    a.op("LDY", "IMM", 0); a.op("LDA", "INDY", BPTR); a.op("BEQ", "REL", "ui_done")
    a.op("STA", "ABS", 0x2006); a.op("INY")
    a.op("LDA", "INDY", BPTR); a.op("STA", "ABS", 0x2006); a.op("INY")
    a.op("LDA", "INDY", BPTR); a.op("TAX"); a.op("INY")
    a.label("ui_chr_loop")
    a.op("LDA", "INDY", BPTR); a.op("STA", "ABS", 0x2007); a.op("INY")
    a.op("DEX"); a.op("BNE", "REL", "ui_chr_loop")
    a.op("TYA"); a.op("CLC"); a.op("ADC", "ZP", BPTR); a.op("STA", "ZP", BPTR)
    a.op("LDA", "ZP", BPTR + 1); a.op("ADC", "IMM", 0); a.op("STA", "ZP", BPTR + 1)
    a.op("JMP", "ABS", "ui_next_str")
    a.label("ui_done")

    a.op("LDX", "IMM", 0)
    for r_idx, ppu_addr in enumerate((0x2168, 0x21A8, 0x21E8, 0x2228)):
        a.op("LDA", "IMM", (ppu_addr >> 8) & 0xFF); a.op("STA", "ABS", 0x2006)
        a.op("LDA", "IMM", ppu_addr & 0xFF);        a.op("STA", "ABS", 0x2006)
        a.op("LDY", "IMM", 16)
        lbl = f"wr_hash_row_{r_idx}"
        a.label(lbl)
        a.op("LDA", "ABSX", HEX_OUT); a.op("STA", "ABS", 0x2007)
        a.op("INX"); a.op("DEY"); a.op("BNE", "REL", lbl)

    a.op("BIT", "ABS", 0x2002)
    a.label("vb_on"); a.op("BIT", "ABS", 0x2002); a.op("BPL", "REL", "vb_on")
    a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x2005); a.op("STA", "ABS", 0x2005)
    a.op("LDA", "IMM", 0x80); a.op("STA", "ABS", 0x2000)
    a.op("LDA", "IMM", 0x0A); a.op("STA", "ABS", 0x2001)

    a.label("forever"); a.op("JMP", "ABS", "forever")

    a.label("nmi")
    a.op("PHA"); a.op("BIT", "ABS", 0x2002)
    a.op("LDA", "IMM", 0x00); a.op("STA", "ABS", 0x2005); a.op("STA", "ABS", 0x2005)
    a.op("PLA")
    a.label("irq"); a.op("RTI")

    a.label("nib_to_hex")
    a.op("CMP", "IMM", 10); a.op("BCC", "REL", "nib_digit")
    a.op("CLC"); a.op("ADC", "IMM", ord('a') - 10); a.op("RTS")
    a.label("nib_digit")
    a.op("CLC"); a.op("ADC", "IMM", ord('0')); a.op("RTS")

    a.label("rotr1_r0")
    a.op("LDA", "ZP", R0 + 3); a.op("LSR")
    for i in range(4): a.op("ROR", "ZP", R0 + i)
    a.op("RTS")

    a.label("rotr8_r0")
    a.op("LDA", "ZP", R0 + 3); a.op("PHA")
    a.op("LDA", "ZP", R0 + 2); a.op("STA", "ZP", R0 + 3)
    a.op("LDA", "ZP", R0 + 1); a.op("STA", "ZP", R0 + 2)
    a.op("LDA", "ZP", R0 + 0); a.op("STA", "ZP", R0 + 1)
    a.op("PLA");               a.op("STA", "ZP", R0 + 0)
    a.op("RTS")

    a.label("shr1_r0")
    a.op("LSR", "ZP", R0 + 0)
    for i in (1, 2, 3): a.op("ROR", "ZP", R0 + i)
    a.op("RTS")

    a.label("calc_s0")
    copy32_zp(R2, R0)
    for _ in range(3): a.op("JSR", "ABS", "shr1_r0")
    copy32_zp(R1, R0); copy32_zp(R0, R2)
    for _ in range(7): a.op("JSR", "ABS", "rotr1_r0")
    xor32_zp(R1, R0); a.op("JSR", "ABS", "rotr8_r0")
    for _ in range(3): a.op("JSR", "ABS", "rotr1_r0")
    xor32_zp(R1, R0); a.op("RTS")

    a.label("calc_s1")
    copy32_zp(T1, R0)
    a.op("LDA", "ZP", R0 + 2); a.op("STA", "ZP", R0 + 3)
    a.op("LDA", "ZP", R0 + 1); a.op("STA", "ZP", R0 + 2)
    a.op("LDA", "ZP", R0 + 0); a.op("STA", "ZP", R0 + 1)
    a.op("LDA", "IMM", 0);     a.op("STA", "ZP", R0 + 0)
    a.op("JSR", "ABS", "shr1_r0"); a.op("JSR", "ABS", "shr1_r0")
    copy32_zp(R2, R0); copy32_zp(R0, T1)
    a.op("JSR", "ABS", "rotr8_r0"); a.op("JSR", "ABS", "rotr8_r0"); a.op("JSR", "ABS", "rotr1_r0")
    xor32_zp(R2, R0)
    a.op("JSR", "ABS", "rotr1_r0"); a.op("JSR", "ABS", "rotr1_r0")
    xor32_zp(R2, R0); a.op("RTS")

    a.label("calc_S1_and_Ch_add_T1")
    copy32_zp(R0, ST_E)
    for _ in range(6): a.op("JSR", "ABS", "rotr1_r0")
    copy32_zp(R1, R0)
    for _ in range(5): a.op("JSR", "ABS", "rotr1_r0")
    xor32_zp(R1, R0); a.op("JSR", "ABS", "rotr8_r0")
    for _ in range(6): a.op("JSR", "ABS", "rotr1_r0")
    xor32_zp(R1, R0); add32_zp(T1, R1)
    for i in range(4):
        a.op("LDA", "ZP", ST_F + i); a.op("EOR", "ZP", ST_G + i)
        a.op("AND", "ZP", ST_E + i); a.op("EOR", "ZP", ST_G + i)
        a.op("STA", "ZP", R1 + i)
    add32_zp(T1, R1); a.op("RTS")

    a.label("calc_S0_and_Maj_to_T2")
    copy32_zp(R0, ST_A)
    a.op("JSR", "ABS", "rotr1_r0"); a.op("JSR", "ABS", "rotr1_r0")
    copy32_zp(T2, R0); a.op("JSR", "ABS", "rotr8_r0")
    for _ in range(3): a.op("JSR", "ABS", "rotr1_r0")
    xor32_zp(T2, R0); a.op("JSR", "ABS", "rotr8_r0"); a.op("JSR", "ABS", "rotr1_r0")
    xor32_zp(T2, R0)
    for i in range(4):
        a.op("LDA", "ZP", ST_A + i); a.op("AND", "ZP", ST_B + i); a.op("STA", "ZP", TMPB)
        a.op("LDA", "ZP", ST_A + i); a.op("EOR", "ZP", ST_B + i); a.op("AND", "ZP", ST_C + i)
        a.op("ORA", "ZP", TMPB);     a.op("STA", "ZP", R1 + i)
    add32_zp(T2, R1); a.op("RTS")

    a.label("shift_state_regs")
    copy32_zp(ST_H, ST_G); copy32_zp(ST_G, ST_F); copy32_zp(ST_F, ST_E)
    copy32_zp(ST_E, ST_D); add32_zp(ST_E, T1)
    copy32_zp(ST_D, ST_C); copy32_zp(ST_C, ST_B); copy32_zp(ST_B, ST_A)
    copy32_zp(ST_A, T1);   add32_zp(ST_A, T2)
    a.op("RTS")

    a.label("K_B0"); a.db([(w >> 24) & 0xFF for w in K_SHA256])
    a.label("K_B1"); a.db([(w >> 16) & 0xFF for w in K_SHA256])
    a.label("K_B2"); a.db([(w >>  8) & 0xFF for w in K_SHA256])
    a.label("K_B3"); a.db([ w        & 0xFF for w in K_SHA256])

    a.label("palette_data")
    a.db([
        0x0F, 0x01, 0x11, 0x21,
        0x0F, 0x0F, 0x01, 0x30,
        0x0F, 0x0F, 0x1A, 0x2A,
        0x0F, 0x0F, 0x00, 0x10,
    ])

    a.label("attr_table")
    a.db([0x00] * 16 + [0x55] * 24 + [0x00] * 24)

    ui = bytearray()
    def add_str(row: int, col: int, text_bytes: bytes):
        addr = 0x2000 + row * 32 + col
        ui.extend([addr >> 8, addr & 0xFF, len(text_bytes)])
        ui.extend(text_bytes)

    add_str(3,  4, b"SHA-256 HASHQUINE POLYGLOT")
    add_str(5,  6, b"PDF 1.7  +  NES NROM-256")
    add_str(7,  4, b"$ sha256sum hashquine")
    add_str(9,  6, bytes([0x01]) + bytes([0x02] * 18) + bytes([0x03]))
    for r in range(10, 19):
        add_str(r, 6,  bytes([0x04]))
        add_str(r, 25, bytes([0x05]))
    add_str(19, 6, bytes([0x06]) + bytes([0x02] * 18) + bytes([0x07]))
    add_str(22, 4, b"256-BIT M-D MIDSTATE + 3 BLK")
    add_str(24, 5, b"COMPUTED LIVE ON MOS 6502")
    ui.append(0x00)
    a.label("ui_script"); a.db(ui)

    code, labels = a.assemble()
    assert len(code) <= 0x0FFA
    prg_f000 = bytearray(code)
    prg_f000.extend(b"\xFF" * (0x0FFA - len(prg_f000)))
    prg_f000.extend(struct.pack("<HHH", labels["nmi"], labels["reset"], labels["irq"]))
    assert len(prg_f000) == 0x1000
    return bytes(prg_f000)


# =============================================================================
# 4. Assemble Complete 40,976-Byte PDF + NES ROM Polyglot
# =============================================================================

DEFAULT_NONCE = b"NBCNDGAAAAAAAADA"

def build_polyglot(nonce_16b: bytes = DEFAULT_NONCE) -> bytes:
    assert len(nonce_16b) == 16
    XREF_POS = 39800
    tail_44b = f"\nendstream\nendobj\nstartxref\n{XREF_POS}\n%%EOF\n%%%\n".encode()
    assert len(tail_44b) == 44

    ps_src = compile_3block_28strip_ps(tail_44b)
    ps_comp = zlib.compress(ps_src.encode(), 9)

    sh_dicts = []
    cmds = [
        "/GS0 gs",
        "0.09 0.11 0.17 rg 0 0 760 200 re f",
        "0.22 0.27 0.38 RG 1.5 w 16 16 728 168 re S",
        "0.955 0.965 0.986 rg 24 44 712 84 re f",
        "0.78 0.82 0.90 RG 1 w 24 44 712 84 re S",
        "BT /F1 13 Tf 0.55 0.78 1.00 rg 26 152 Td (SHA-256 HASHQUINE  //  PDF 1.7 + NES NROM-256 POLYGLOT) Tj ET",
        "BT /F2 10 Tf 0.62 0.68 0.78 rg 26 136 Td ($ sha256sum hashquine) Tj ET",
        "BT /F2 9 Tf 0.45 0.52 0.64 rg 26 26 Td (Computed dynamically at render time from 256-bit Merkle-Damgard midstate + 3 SHA-256 blocks in 16-bit limbs) Tj ET",
    ]

    K_STITCH = 32
    keps = 0.000004
    fns_32 = " ".join(["5 0 R"] * K_STITCH)
    bnds_32 = " ".join(f"{i / K_STITCH:.5f}".lstrip("0") for i in range(1, K_STITCH))

    for s_idx in range(28):
        r = s_idx >> 2
        q = s_idx & 3
        s_lo = s_idx / 28.0
        s_hi = (s_idx + 1) / 28.0
        xs = PDF_X_BASE + q * PDF_Q_W
        xe = xs + PDF_Q_W
        gy = PDF_TOP_Y - r * PDF_ROW_H
        enc = " ".join(
            f"{(s_lo + (i / K_STITCH) * (s_hi - s_lo) + keps):.6f}".lstrip("0") + " "
            + f"{(s_lo + ((i + 1) / K_STITCH) * (s_hi - s_lo) - keps):.6f}".lstrip("0")
            for i in range(K_STITCH)
        )
        sh_dicts.append(
            f"/S{s_idx}<</ShadingType 2/ColorSpace 7 0 R/Domain[0 1]"
            f"/Coords[{xs:.2f} 0 {xe:.2f} 0]/Extend[false false]"
            f"/Function<</FunctionType 3/Domain[0 1]/Functions 8 0 R/Bounds 9 0 R/Encode[{enc}]>>>>"
        )
        cmds.append(f"q {xs:.3f} {gy:.3f} {PDF_Q_W:.3f} {PDF_ROW_H + 0.04:.3f} re W n /S{s_idx} sh Q")

    cs_comp = zlib.compress(("\n".join(cmds) + "\n").encode(), 9)
    cnames = " ".join(["/Cyan", "/Magenta", "/Yellow", "/Black"] + [f"/C{i}" for i in range(4, 25)])
    dom25 = "0 1 " * 25

    # 16-byte iNES 1.0 Header (Mapper 0 NROM-256: 2x16KB PRG-ROM, 1x8KB CHR-ROM)
    buf = bytearray(b"NES\x1a\x02\x01\x00\x00" + b"\x00" * 8)
    assert len(buf) == 16

    # PDF Header at byte 16 ($8000 in PRG-ROM)
    buf.extend(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")

    objs = {
        1: b"1 0 obj\n<</Type/Catalog/Pages 2 0 R>>\nendobj\n",
        2: b"2 0 obj\n<</Type/Pages/Kids[3 0 R]/Count 1>>\nendobj\n",
        3: (
            f"3 0 obj\n<</Type/Page/Parent 2 0 R/MediaBox[0 0 760 200]/Resources<<"
            f"/ExtGState<</GS0<</Type/ExtGState/SM 0.012>>>>"
            f"/Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica-Bold>>/F2<</Type/Font/Subtype/Type1/BaseFont/Courier-Bold>>>>"
            f"/Shading<<{''.join(sh_dicts)}>>"
            f">>/Contents 6 0 R>>\nendobj\n"
        ).encode(),
        4: f"4 0 obj\n<</FunctionType 4/Domain[{dom25}]/Range[0 1 0 1 0 1]/Filter/FlateDecode/Length {len(ps_comp)}>>\nstream\n".encode() + ps_comp + b"\nendstream\nendobj\n",
        6: f"6 0 obj\n<</Filter/FlateDecode/Length {len(cs_comp)}>>\nstream\n".encode() + cs_comp + b"\nendstream\nendobj\n",
        7: f"7 0 obj\n[/DeviceN[{cnames}]/DeviceRGB 4 0 R]\nendobj\n".encode(),
        8: f"8 0 obj\n[{fns_32}]\nendobj\n".encode(),
        9: f"9 0 obj\n[{bnds_32}]\nendobj\n".encode(),
    }

    # 16-byte whitespace absorbers before every object & xref so both 0-based (Poppler/GS)
    # and %PDF-header-relative (+16, QPDF/PDFium/Acrobat) xref offsets resolve cleanly!
    offs = {}
    for oid in (1, 2, 3, 4, 6, 7, 8, 9):
        offs[oid] = len(buf)
        buf.extend(b" " * 15 + b"\n")
        buf.extend(objs[oid])

    # Place 6502 engine + vectors at PRG-ROM $F000..$FFFF (file offsets 28,688 .. 32,783)
    PRG_F000_OFFSET = 16 + 0x7000  # 28,688
    assert len(buf) <= PRG_F000_OFFSET, f"PDF objects overflowed $F000: {len(buf)}"
    buf.extend(b"\x00" * (PRG_F000_OFFSET - len(buf)))
    buf.extend(build_nes_prg_f000())
    assert len(buf) == 16 + 32768  # 32,784 (end of PRG-ROM!)

    # Place 2 KB NES CHR-ROM font at CHR-ROM $0000..$07FF (file offsets 32,784 .. 34,831)
    buf.extend(build_chr_font_2kb())
    assert len(buf) == 32784 + 2048  # 34,832

    # Pad upper CHR-ROM up to XREF_POS (39,800)
    buf.extend(b"\x00" * (XREF_POS - len(buf)))
    assert len(buf) == XREF_POS
    buf.extend(b" " * 15 + b"\n")

    # Suffix after 16-byte nonce is `)     >>\nstream\n` (exact 16 bytes -> 40,816..40,831),
    # placing nonce_16b at exact word-aligned offsets 40,800..40,815 (W[8..11] of Block 637)!
    obj5_hdr_core = (
        f"5 0 obj\n<</FunctionType 0/Domain[0 1]/Range[{dom25}]/Size[2]/BitsPerSample 16/Length 100/V(".encode()
        + nonce_16b
        + b")     >>\nstream\n"
    )
    offs[5] = 40832 - len(obj5_hdr_core) - 16

    xr = bytearray(b"xref\n0 10\n0000000000 65535 f \n")
    for i in range(1, 10):
        xr.extend(f"{offs[i]:010d} 00000 n \n".encode())
    xr.extend(b"trailer\n<</Size 10/Root 1 0 R>>\n")
    buf.extend(xr)
    assert len(buf) < offs[5]
    buf.extend(b"%" * (offs[5] - 1 - len(buf)) + b"\n")
    buf.extend(b" " * 15 + b"\n")
    buf.extend(obj5_hdr_core)
    assert len(buf) == 40832  # Exact 638-block Merkle-Damgard boundary!
    assert buf[40800:40816] == nonce_16b

    # Inject 256-bit Merkle-Damgard midstate into the final 144 bytes (3 SHA-256 blocks)
    h_mid = sha256_midstate(bytes(buf))
    buf.extend(pack_samples_100b(h_mid))
    buf.extend(tail_44b)
    assert len(buf) == 40976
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

    print(f"Built 40,976-byte PDF + NES SHA-256 hashquine:")
    print(f"  {digest}  hashquine.pdf")
    print(f"  {digest}  hashquine.nes")


if __name__ == "__main__":
    main()
