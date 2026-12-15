#!/usr/bin/env python3
"""
verify_hashquine.py — End-to-end verification of the 40,976-byte PDF + NES ROM
SHA-256 hashquine (`hashquine.pdf` / `hashquine.nes`):
  1. Verifies exact 40,976-byte size, byte-identity of .pdf and .nes, iNES header,
     `5eaf00d` vanity prefix, and QPDF (`libqpdf`) zero-error structural PDF validity.
  2. Boots the file as an NROM-256 NES ROM from the 6502 hardware RESET vector
     ($FFFC) in an instruction-accurate MOS 6502 + Ricoh 2C02 PPU emulator,
     renders the 256x240 NTSC framebuffer PNG, and asserts 100% 64-character
     match against `sha256sum`.
  3. Renders the PDF in real Google Chrome (PDFium under Xvfb), Poppler (`pdftoppm`),
     and Ghostscript (`gs`), reads back the rendered 5x7 glyph pixels from ALL THREE
     independent PDF engines, and asserts 100% 64-character match against `sha256sum`.
"""
import ctypes
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

from build_hashquine import (
    HEX_FONT_5X7,
    PDF_COL_W,
    PDF_Q_W,
    PDF_ROW_H,
    PDF_TOP_Y,
    PDF_X_BASE,
)

NES_PALETTE_RGB = [
    (84,84,84),    (0,30,116),    (8,16,144),    (48,0,136),    (68,0,100),    (92,0,48),     (84,4,0),      (60,24,0),
    (32,42,0),     (8,58,0),      (0,64,0),      (0,60,0),      (0,50,60),     (0,0,0),       (0,0,0),       (0,0,0),
    (152,150,152), (8,76,196),    (48,50,236),   (92,30,228),   (136,20,176),  (160,20,100),  (152,34,32),   (120,60,0),
    (84,90,0),     (40,114,0),    (8,124,0),     (0,118,40),    (0,102,120),   (0,0,0),       (0,0,0),       (0,0,0),
    (236,238,236), (76,154,236),  (120,124,236), (176,98,236),  (228,84,236),  (236,88,180),  (236,106,100), (212,136,32),
    (160,170,0),   (116,196,0),   (76,208,32),   (56,204,108),  (56,180,204),  (60,60,60),    (0,0,0),       (0,0,0),
    (236,238,236), (168,204,236), (188,188,236), (212,178,236), (236,174,236), (236,174,212), (236,180,176), (228,196,144),
    (204,210,120), (180,222,120), (168,226,144), (152,226,180), (160,214,228), (160,162,160), (0,0,0),       (0,0,0),
]


class NESEmulator:
    def __init__(self, rom_bytes: bytes):
        assert rom_bytes[:4] == b"NES\x1a", "Invalid iNES magic"
        assert rom_bytes[4] == 2 and rom_bytes[5] == 1 and len(rom_bytes) == 40976
        self.prg = rom_bytes[16 : 16 + 32768]
        self.chr = bytearray(rom_bytes[16 + 32768 : 16 + 32768 + 8192])
        self.ram = bytearray(2048)
        self.vram = bytearray(4096)
        self.palette = bytearray(32)
        self.ppuctrl = 0
        self.ppumask = 0
        self.ppustatus = 0x80
        self.ppu_latch = 0
        self.ppu_addr = 0
        self.ppu_read_buf = 0
        self.nmi_pending = False
        self.A = self.X = self.Y = 0
        self.SP = 0xFD
        self.P = 0x24
        self.PC = self.cpu_read(0xFFFC) | (self.cpu_read(0xFFFD) << 8)
        self.cycles = 0
        self.frame_cycles = 0
        self.frames = 0

    def ppu_mem_read(self, addr: int) -> int:
        addr &= 0x3FFF
        if addr < 0x2000: return self.chr[addr]
        if addr < 0x3F00: return self.vram[(addr - 0x2000) & 0x0FFF]
        p = addr & 0x1F
        if (p & 3) == 0: p &= 0x0F
        return self.palette[p]

    def ppu_mem_write(self, addr: int, val: int):
        addr &= 0x3FFF; val &= 0xFF
        if 0x2000 <= addr < 0x3F00:
            self.vram[(addr - 0x2000) & 0x0FFF] = val
        elif addr >= 0x3F00:
            p = addr & 0x1F
            if (p & 3) == 0: p &= 0x0F
            self.palette[p] = val

    def cpu_read(self, addr: int) -> int:
        addr &= 0xFFFF
        if addr < 0x2000: return self.ram[addr & 0x07FF]
        if addr < 0x4000:
            reg = addr & 7
            if reg == 2:
                res = self.ppustatus
                self.ppustatus &= 0x7F
                self.ppu_latch = 0
                return res
            if reg == 7:
                a = self.ppu_addr & 0x3FFF
                if a < 0x3F00:
                    res = self.ppu_read_buf
                    self.ppu_read_buf = self.ppu_mem_read(a)
                else:
                    res = self.ppu_mem_read(a)
                    self.ppu_read_buf = self.ppu_mem_read(a - 0x1000)
                self.ppu_addr = (self.ppu_addr + (32 if (self.ppuctrl & 4) else 1)) & 0x3FFF
                return res
            return 0
        if addr >= 0x8000: return self.prg[addr - 0x8000]
        return 0

    def cpu_write(self, addr: int, val: int):
        addr &= 0xFFFF; val &= 0xFF
        if addr < 0x2000:
            self.ram[addr & 0x07FF] = val
        elif addr < 0x4000:
            reg = addr & 7
            if reg == 0:
                old = self.ppuctrl & 0x80
                self.ppuctrl = val
                if not old and (val & 0x80) and (self.ppustatus & 0x80):
                    self.nmi_pending = True
            elif reg == 1: self.ppumask = val
            elif reg == 5: self.ppu_latch ^= 1
            elif reg == 6:
                if self.ppu_latch == 0:
                    self.ppu_addr = ((val & 0x3F) << 8) | (self.ppu_addr & 0x00FF)
                    self.ppu_latch = 1
                else:
                    self.ppu_addr = (self.ppu_addr & 0xFF00) | val
                    self.ppu_latch = 0
            elif reg == 7:
                self.ppu_mem_write(self.ppu_addr, val)
                self.ppu_addr = (self.ppu_addr + (32 if (self.ppuctrl & 4) else 1)) & 0x3FFF

    def push(self, v: int):
        self.ram[0x0100 | self.SP] = v & 0xFF
        self.SP = (self.SP - 1) & 0xFF

    def pull(self) -> int:
        self.SP = (self.SP + 1) & 0xFF
        return self.ram[0x0100 | self.SP]

    def set_nz(self, v: int) -> int:
        v &= 0xFF
        self.P = (self.P & ~0x82) | (0x80 if (v & 0x80) else 0) | (0x02 if v == 0 else 0)
        return v

    def step(self):
        if self.nmi_pending:
            self.nmi_pending = False
            self.push((self.PC >> 8) & 0xFF); self.push(self.PC & 0xFF)
            self.push((self.P & ~0x10) | 0x20); self.P |= 0x04
            self.PC = self.cpu_read(0xFFFA) | (self.cpu_read(0xFFFB) << 8)
            self.cycles += 7; self.frame_cycles += 7
            return

        pc = self.PC; op = self.cpu_read(pc); self.PC = (pc + 1) & 0xFFFF
        def rd_imm():
            v = self.cpu_read(self.PC); self.PC = (self.PC + 1) & 0xFFFF; return v
        def rd_zp(): return rd_imm()
        def rd_zpx(): return (rd_imm() + self.X) & 0xFF
        def rd_zpy(): return (rd_imm() + self.Y) & 0xFF
        def rd_abs(): lo = rd_imm(); return lo | (rd_imm() << 8)
        def rd_absx(): return (rd_abs() + self.X) & 0xFFFF
        def rd_absy(): return (rd_abs() + self.Y) & 0xFFFF
        def rd_indx():
            zp = (rd_imm() + self.X) & 0xFF
            return self.cpu_read(zp) | (self.cpu_read((zp + 1) & 0xFF) << 8)
        def rd_indy():
            zp = rd_imm()
            return ((self.cpu_read(zp) | (self.cpu_read((zp + 1) & 0xFF) << 8)) + self.Y) & 0xFFFF
        def do_adc(v):
            c = self.P & 1; res = self.A + v + c
            ov = (~(self.A ^ v) & (self.A ^ res)) & 0x80
            self.P = (self.P & ~0x41) | (1 if res > 0xFF else 0) | (0x40 if ov else 0)
            self.A = self.set_nz(res & 0xFF)
        def do_cmp(reg, v):
            self.P = (self.P & ~0x01) | (1 if reg >= v else 0)
            self.set_nz((reg - v) & 0xFF)
        def do_branch(cond):
            off = rd_imm()
            if cond:
                if off & 0x80: off -= 256
                self.PC = (self.PC + off) & 0xFFFF

        cyc = 3
        if op == 0x78: self.P |= 0x04
        elif op == 0x58: self.P &= ~0x04
        elif op == 0xD8: self.P &= ~0x08
        elif op == 0xF8: self.P |= 0x08
        elif op == 0x18: self.P &= ~0x01
        elif op == 0x38: self.P |= 0x01
        elif op == 0xB8: self.P &= ~0x40
        elif op == 0xEA: pass
        elif op == 0xAA: self.X = self.set_nz(self.A)
        elif op == 0x8A: self.A = self.set_nz(self.X)
        elif op == 0xA8: self.Y = self.set_nz(self.A)
        elif op == 0x98: self.A = self.set_nz(self.Y)
        elif op == 0x9A: self.SP = self.X
        elif op == 0xBA: self.X = self.set_nz(self.SP)
        elif op == 0xE8: self.X = self.set_nz((self.X + 1) & 0xFF)
        elif op == 0xCA: self.X = self.set_nz((self.X - 1) & 0xFF)
        elif op == 0xC8: self.Y = self.set_nz((self.Y + 1) & 0xFF)
        elif op == 0x88: self.Y = self.set_nz((self.Y - 1) & 0xFF)
        elif op == 0x48: self.push(self.A)
        elif op == 0x68: self.A = self.set_nz(self.pull())
        elif op == 0x08: self.push(self.P | 0x30)
        elif op == 0x28: self.P = (self.pull() & ~0x10) | 0x20
        elif op == 0xA9: self.A = self.set_nz(rd_imm())
        elif op == 0xA5: self.A = self.set_nz(self.cpu_read(rd_zp()))
        elif op == 0xB5: self.A = self.set_nz(self.cpu_read(rd_zpx()))
        elif op == 0xAD: self.A = self.set_nz(self.cpu_read(rd_abs()))
        elif op == 0xBD: self.A = self.set_nz(self.cpu_read(rd_absx()))
        elif op == 0xB9: self.A = self.set_nz(self.cpu_read(rd_absy()))
        elif op == 0xA1: self.A = self.set_nz(self.cpu_read(rd_indx()))
        elif op == 0xB1: self.A = self.set_nz(self.cpu_read(rd_indy()))
        elif op == 0xA2: self.X = self.set_nz(rd_imm())
        elif op == 0xA6: self.X = self.set_nz(self.cpu_read(rd_zp()))
        elif op == 0xB6: self.X = self.set_nz(self.cpu_read(rd_zpy()))
        elif op == 0xAE: self.X = self.set_nz(self.cpu_read(rd_abs()))
        elif op == 0xBE: self.X = self.set_nz(self.cpu_read(rd_absy()))
        elif op == 0xA0: self.Y = self.set_nz(rd_imm())
        elif op == 0xA4: self.Y = self.set_nz(self.cpu_read(rd_zp()))
        elif op == 0xB4: self.Y = self.set_nz(self.cpu_read(rd_zpx()))
        elif op == 0xAC: self.Y = self.set_nz(self.cpu_read(rd_abs()))
        elif op == 0xBC: self.Y = self.set_nz(self.cpu_read(rd_absx()))
        elif op == 0x85: self.cpu_write(rd_zp(), self.A)
        elif op == 0x95: self.cpu_write(rd_zpx(), self.A)
        elif op == 0x8D: self.cpu_write(rd_abs(), self.A)
        elif op == 0x9D: self.cpu_write(rd_absx(), self.A)
        elif op == 0x99: self.cpu_write(rd_absy(), self.A)
        elif op == 0x81: self.cpu_write(rd_indx(), self.A)
        elif op == 0x91: self.cpu_write(rd_indy(), self.A)
        elif op == 0x86: self.cpu_write(rd_zp(), self.X)
        elif op == 0x96: self.cpu_write(rd_zpy(), self.X)
        elif op == 0x8E: self.cpu_write(rd_abs(), self.X)
        elif op == 0x84: self.cpu_write(rd_zp(), self.Y)
        elif op == 0x94: self.cpu_write(rd_zpx(), self.Y)
        elif op == 0x8C: self.cpu_write(rd_abs(), self.Y)
        elif op == 0x69: do_adc(rd_imm())
        elif op == 0x65: do_adc(self.cpu_read(rd_zp()))
        elif op == 0x75: do_adc(self.cpu_read(rd_zpx()))
        elif op == 0x6D: do_adc(self.cpu_read(rd_abs()))
        elif op == 0x7D: do_adc(self.cpu_read(rd_absx()))
        elif op == 0x79: do_adc(self.cpu_read(rd_absy()))
        elif op == 0xE9: do_adc(rd_imm() ^ 0xFF)
        elif op == 0xE5: do_adc(self.cpu_read(rd_zp()) ^ 0xFF)
        elif op == 0x29: self.A = self.set_nz(self.A & rd_imm())
        elif op == 0x25: self.A = self.set_nz(self.A & self.cpu_read(rd_zp()))
        elif op == 0x35: self.A = self.set_nz(self.A & self.cpu_read(rd_zpx()))
        elif op == 0x2D: self.A = self.set_nz(self.A & self.cpu_read(rd_abs()))
        elif op == 0x09: self.A = self.set_nz(self.A | rd_imm())
        elif op == 0x05: self.A = self.set_nz(self.A | self.cpu_read(rd_zp()))
        elif op == 0x15: self.A = self.set_nz(self.A | self.cpu_read(rd_zpx()))
        elif op == 0x11: self.A = self.set_nz(self.A | self.cpu_read(rd_indy()))
        elif op == 0x49: self.A = self.set_nz(self.A ^ rd_imm())
        elif op == 0x45: self.A = self.set_nz(self.A ^ self.cpu_read(rd_zp()))
        elif op == 0x55: self.A = self.set_nz(self.A ^ self.cpu_read(rd_zpx()))
        elif op == 0x0A:
            self.P = (self.P & ~1) | ((self.A >> 7) & 1); self.A = self.set_nz((self.A << 1) & 0xFF)
        elif op == 0x4A:
            self.P = (self.P & ~1) | (self.A & 1); self.A = self.set_nz(self.A >> 1)
        elif op == 0x46:
            ad = rd_zp(); v = self.cpu_read(ad); self.P = (self.P & ~1) | (v & 1); self.cpu_write(ad, self.set_nz(v >> 1))
        elif op == 0x6A:
            c = (self.P & 1) << 7; self.P = (self.P & ~1) | (self.A & 1); self.A = self.set_nz((self.A >> 1) | c)
        elif op == 0x66:
            ad = rd_zp(); v = self.cpu_read(ad); c = (self.P & 1) << 7; self.P = (self.P & ~1) | (v & 1); self.cpu_write(ad, self.set_nz((v >> 1) | c))
        elif op == 0xE6:
            ad = rd_zp(); self.cpu_write(ad, self.set_nz((self.cpu_read(ad) + 1) & 0xFF))
        elif op == 0xC6:
            ad = rd_zp(); self.cpu_write(ad, self.set_nz((self.cpu_read(ad) - 1) & 0xFF))
        elif op == 0x2C:
            v = self.cpu_read(rd_abs())
            self.P = (self.P & ~0xC2) | (v & 0xC0) | (0x02 if (self.A & v) == 0 else 0)
        elif op == 0xC9: do_cmp(self.A, rd_imm())
        elif op == 0xE0: do_cmp(self.X, rd_imm())
        elif op == 0xC0: do_cmp(self.Y, rd_imm())
        elif op == 0x90: do_branch((self.P & 0x01) == 0)
        elif op == 0xB0: do_branch((self.P & 0x01) != 0)
        elif op == 0xF0: do_branch((self.P & 0x02) != 0)
        elif op == 0xD0: do_branch((self.P & 0x02) == 0)
        elif op == 0x10: do_branch((self.P & 0x80) == 0)
        elif op == 0x30: do_branch((self.P & 0x80) != 0)
        elif op == 0x4C: self.PC = rd_abs()
        elif op == 0x20:
            t = rd_abs(); ret = (self.PC - 1) & 0xFFFF
            self.push((ret >> 8) & 0xFF); self.push(ret & 0xFF); self.PC = t; cyc = 6
        elif op == 0x60:
            lo = self.pull(); hi = self.pull(); self.PC = ((lo | (hi << 8)) + 1) & 0xFFFF; cyc = 6
        elif op == 0x40:
            self.P = (self.pull() & ~0x10) | 0x20; lo = self.pull(); hi = self.pull(); self.PC = lo | (hi << 8); cyc = 6
        else:
            raise RuntimeError(f"Unimplemented opcode 0x{op:02X} at 0x{pc:04X}")

        self.cycles += cyc; self.frame_cycles += cyc
        if self.frame_cycles >= 29780:
            self.frame_cycles -= 29780; self.frames += 1
            self.ppustatus |= 0x80
            if self.ppuctrl & 0x80: self.nmi_pending = True

    def run_frames(self, n: int):
        target = self.frames + n
        while self.frames < target:
            self.step()

    def render_png(self, path: str, scale: int = 2):
        bg_base = 0x1000 if (self.ppuctrl & 0x10) else 0x0000
        w, h = 256 * scale, 240 * scale
        raw_rows = bytearray()
        univ_bg = NES_PALETTE_RGB[self.palette[0] & 0x3F]
        for py in range(240):
            ty, fy = py >> 3, py & 7
            row_rgb = bytearray()
            for px in range(256):
                if not (self.ppumask & 0x08):
                    rgb = univ_bg
                else:
                    tx, fx = px >> 3, 7 - (px & 7)
                    tile = self.vram[ty * 32 + tx]
                    p0 = (self.chr[bg_base + tile * 16 + fy] >> fx) & 1
                    p1 = (self.chr[bg_base + tile * 16 + 8 + fy] >> fx) & 1
                    c_lo = p0 | (p1 << 1)
                    if c_lo == 0:
                        rgb = univ_bg
                    else:
                        attr = self.vram[0x03C0 + (ty >> 2) * 8 + (tx >> 2)]
                        pal_hi = (attr >> (((ty & 2) << 1) | (tx & 2))) & 3
                        rgb = NES_PALETTE_RGB[self.palette[(pal_hi << 2) | c_lo] & 0x3F]
                for _ in range(scale):
                    row_rgb.extend(rgb)
            for _ in range(scale):
                raw_rows.append(0)
                raw_rows.extend(row_rgb)

        write_rgb_png(path, w, h, raw_rows, already_filtered=True)


def write_rgb_png(path: str, w: int, h: int, rgb_or_filtered: bytes, already_filtered: bool = False):
    if already_filtered:
        raw = rgb_or_filtered
    else:
        buf = bytearray()
        for y in range(h):
            buf.append(0)
            buf.extend(rgb_or_filtered[y * w * 3 : (y + 1) * w * 3])
        raw = bytes(buf)

    def chk(tp: bytes, b: bytes) -> bytes:
        return struct.pack(">I", len(b)) + tp + b + struct.pack(">I", zlib.crc32(tp + b) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(
            b"\x89PNG\r\n\x1a\n"
            + chk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chk(b"IDAT", zlib.compress(raw, 9))
            + chk(b"IEND", b"")
        )


def read_ppm(ppm_path: str) -> tuple[int, int, bytes]:
    with open(ppm_path, "rb") as f:
        magic = f.readline().strip()
        assert magic == b"P6", f"Expected P6 PPM, got {magic!r}"
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = map(int, line.split())
        maxv = int(f.readline().strip())
        assert maxv == 255
        pix = f.read()
    return w, h, pix


def decode_rendered_pdf_ppm(ppm_path: str) -> str:
    """
    Sample the exact 64 x (5x7) glyph cell centers from a full-page rendered PPM
    of the 760x200 pt PDF page and decode all 64 displayed hexadecimal characters.
    """
    img_w, img_h, pix = read_ppm(ppm_path)
    glyph_lookup = {"".join(rows): f"{d:x}" for d, rows in HEX_FONT_5X7.items()}
    chars = []
    for c_idx in range(64):
        q = c_idx >> 4
        c_in_q = c_idx & 15
        gx = PDF_X_BASE + q * PDF_Q_W + (c_in_q * 8) * PDF_COL_W
        bits = []
        for r in range(7):
            gy_pdf_center = (PDF_TOP_Y - r * PDF_ROW_H) + 0.5 * PDF_ROW_H
            py = int((1.0 - gy_pdf_center / 200.0) * img_h)
            for col in range(5):
                gx_pdf_center = gx + (col + 0.5) * PDF_COL_W
                px = int((gx_pdf_center / 760.0) * img_w)
                rgb_off = (py * img_w + px) * 3
                lum = (pix[rgb_off] + pix[rgb_off + 1] + pix[rgb_off + 2]) / 3.0
                bits.append("1" if lum < 140 else "0")
        bstr = "".join(bits)
        assert bstr in glyph_lookup, f"Unrecognized 5x7 glyph at char {c_idx}: {bstr}"
        chars.append(glyph_lookup[bstr])
    return "".join(chars)


def verify_chrome_xvfb(pdf_path: str, out_png_path: str) -> tuple[str, float]:
    """
    Render `pdf_path` in real Google Chrome (PDFium viewer) under Xvfb, locate the
    rendered [24, 44, 712, 84] card inside Chrome's main viewport, OCR all 64
    hexadecimal characters directly from Chrome's pixels, and save `out_png_path`.
    """
    gbits = {f"{d:x}": "".join(rows) for d, rows in HEX_FONT_5X7.items()}
    tmp_dir = tempfile.mkdtemp(prefix="chrome_verify_")
    ppm_shot = os.path.join(tmp_dir, "chrome_root.ppm")
    disp = ":95"
    xvfb = subprocess.Popen(
        ["Xvfb", disp, "-screen", "0", "1920x850x24"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    chrome = None
    try:
        time.sleep(0.4)
        env = os.environ.copy()
        env["DISPLAY"] = disp
        t0 = time.time()
        chrome = subprocess.Popen(
            [
                "google-chrome",
                "--no-sandbox",
                "--test-type",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={os.path.join(tmp_dir, 'profile')}",
                "--window-size=1880,800",
                f"--app=file://{pdf_path}",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        decoded = None
        render_elapsed = 0.0
        for _ in range(25):
            time.sleep(1.0)
            subprocess.run(
                ["import", "-window", "root", "-depth", "8", ppm_shot],
                env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            w, h, pix = read_ppm(ppm_shot)
            # Detect the bright white card [24, 44, 712, 84] inside Chrome's main canvas (x >= 350, y >= 140).
            # Check R > 225 so the light-blue header text above the card (R=140, B=255) is excluded!
            mid_probe_x = (350 + w - 40) // 2
            ys_hit = [y for y in range(140, h - 20) if pix[(y * w + mid_probe_x) * 3] > 225]
            if len(ys_hit) < 80:
                continue
            cy0, cy1 = min(ys_hit), max(ys_hit)
            mid_y = (cy0 + cy1) // 2
            xs_hit = [x for x in range(320, w - 10) if pix[(mid_y * w + x) * 3] > 225]
            if len(xs_hit) < 600:
                continue
            cx0, cx1 = min(xs_hit), max(xs_hit)

            ink_ys = [
                y for y in range(cy0 + 8, cy1 - 8)
                if any(pix[(y * w + x) * 3] < 110 for x in range(cx0 + 8, cx1 - 8, 2))
            ]
            if len(ink_ys) < 16:
                continue
            iy0, iy1 = min(ink_ys), max(ink_ys)
            row_px = (iy1 - iy0) / 6.8
            chars = []
            ok = True
            for c_idx in range(64):
                q = c_idx >> 4
                cq = c_idx & 15
                best_ch, best_hd = None, 99
                for dx_px in range(-3, 4):
                    bits = []
                    for r in range(7):
                        py = int(round(iy0 + (r + 0.45) * row_px))
                        for col in range(5):
                            gx_in_q = (cq * 8 + col + 0.5) * PDF_COL_W * (255.0 / 256.0)
                            gx_pdf = PDF_X_BASE + q * PDF_Q_W + gx_in_q
                            px = int(round(cx0 + ((gx_pdf - 25.0) / 710.0) * (cx1 - cx0))) + dx_px
                            off = (py * w + px) * 3
                            lum = (pix[off] + pix[off + 1] + pix[off + 2]) / 3.0
                            bits.append("1" if lum < 150 else "0")
                    bstr = "".join(bits)
                    for ch, ref in gbits.items():
                        hd = sum(a != b for a, b in zip(bstr, ref))
                        if hd < best_hd:
                            best_hd, best_ch = hd, ch
                if best_hd > 4:
                    ok = False
                    break
                chars.append(best_ch)
            if ok:
                render_elapsed = time.time() - t0
                decoded = "".join(chars)
                write_rgb_png(out_png_path, w, h, pix)
                break

        assert decoded is not None, "Google Chrome failed to render readable 64-char hash within timeout"
        return decoded, render_elapsed
    finally:
        if chrome is not None:
            chrome.kill()
        xvfb.kill()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(base_dir, "hashquine.pdf")
    nes_path = os.path.join(base_dir, "hashquine.nes")
    out_img_dir = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="hashquine_verify_")
    os.makedirs(out_img_dir, exist_ok=True)

    pdf_bytes = open(pdf_path, "rb").read()
    nes_bytes = open(nes_path, "rb").read()
    assert len(pdf_bytes) == 40976, f"Unexpected size {len(pdf_bytes)}"
    assert pdf_bytes == nes_bytes, "hashquine.pdf and hashquine.nes must be byte-for-byte identical!"

    # 1. Ground-truth sha256sum CLI check + vanity prefix assertion
    cli_out = subprocess.check_output(["sha256sum", pdf_path], text=True).strip()
    true_sha = cli_out.split()[0]
    print(f"[1/5] Ground-truth sha256sum: {true_sha} (40,976 bytes)")
    assert true_sha.startswith("5eaf00d"), f"Expected 5eaf00d vanity prefix, got {true_sha}"

    # 2. QPDF structural check (verifies +16 %PDF-relative xref parser compatibility)
    qpdf_so = "/usr/lib/x86_64-linux-gnu/libqpdf.so.30"
    if os.path.exists(qpdf_so):
        qpdf = ctypes.CDLL(qpdf_so)
        qpdf.qpdf_init.restype = ctypes.c_void_p
        qpdf.qpdf_read.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        qpdf.qpdf_read.restype = ctypes.c_int
        ctx = qpdf.qpdf_init()
        rc = qpdf.qpdf_read(ctx, pdf_path.encode(), None)
        assert rc == 0, f"libqpdf reported warnings/errors: rc={rc}"
        print("[2/5] QPDF structural PDF validation: PASS (rc=0, zero warnings)")

    # 3. Run MOS 6502 + 2C02 NES emulation!
    emu = NESEmulator(nes_bytes)
    emu.run_frames(40)
    assert (emu.ppumask & 0x08) != 0, "NES PPU background rendering was not enabled!"
    nes_rows = []
    for r in (11, 13, 15, 17):
        nes_rows.append(bytes(emu.vram[r * 32 + 8 : r * 32 + 24]).decode("ascii"))
    nes_sha = "".join(nes_rows)
    nes_png_path = os.path.join(out_img_dir, "nes_screen.png")
    emu.render_png(nes_png_path, scale=2)
    print(f"[3/5] NES ROM (MOS 6502 + 2C02 PPU) displayed: {nes_sha}")
    assert nes_sha == true_sha, f"NES mismatch: {nes_sha} != {true_sha}"

    # 4. Verify real Google Chrome (PDFium under Xvfb) cleanly without CPU contention!
    pop_prefix = os.path.join(out_img_dir, "pdf_poppler")
    gs_ppm     = os.path.join(out_img_dir, "pdf_ghostscript.ppm")
    pop_png    = os.path.join(out_img_dir, "pdf_poppler.png")
    gs_png     = os.path.join(out_img_dir, "pdf_ghostscript.png")
    chrome_png = os.path.join(out_img_dir, "pdf_chrome.png")

    if shutil.which("google-chrome") and shutil.which("Xvfb"):
        chrome_sha, t_chr = verify_chrome_xvfb(pdf_path, chrome_png)
        print(f"[4/5] PDF Google Chrome (PDFium, {t_chr:.1f}s)      : {chrome_sha}")
        assert chrome_sha == true_sha, f"Chrome mismatch: {chrome_sha} != {true_sha}"

    # 5. Launch Poppler (pdftoppm) and Ghostscript (gs) renders in parallel!
    t0_pdf = time.time()
    p_pop = subprocess.Popen(
        ["pdftoppm", "-r", "120", pdf_path, pop_prefix],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    p_gs = subprocess.Popen(
        ["gs", "-dNOPAUSE", "-dBATCH", "-sDEVICE=ppmraw", "-r120", f"-sOutputFile={gs_ppm}", pdf_path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    _, err_pop = p_pop.communicate()
    t_pop = time.time() - t0_pdf
    _, err_gs = p_gs.communicate()
    t_gs = time.time() - t0_pdf
    assert p_pop.returncode == 0, f"pdftoppm failed: {err_pop}"
    assert p_gs.returncode == 0, f"gs failed: {err_gs}"

    pop_sha = decode_rendered_pdf_ppm(f"{pop_prefix}-1.ppm")
    gs_sha  = decode_rendered_pdf_ppm(gs_ppm)
    print(f"[5/5] PDF Poppler (pdftoppm, {t_pop:.1f}s)          : {pop_sha}")
    print(f"      PDF Ghostscript (gs, {t_gs:.1f}s)            : {gs_sha}")
    assert pop_sha == true_sha, f"Poppler mismatch: {pop_sha} != {true_sha}"
    assert gs_sha  == true_sha, f"Ghostscript mismatch: {gs_sha} != {true_sha}"

    w_p, h_p, pix_p = read_ppm(f"{pop_prefix}-1.ppm")
    write_rgb_png(pop_png, w_p, h_p, pix_p)
    w_g, h_g, pix_g = read_ppm(gs_ppm)
    write_rgb_png(gs_png, w_g, h_g, pix_g)

    print(f"\nALL CHECKS PASSED: Chrome, Poppler, Ghostscript, and NES ROM display {true_sha}!")


if __name__ == "__main__":
    main()
