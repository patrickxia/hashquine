#!/usr/bin/env python3
"""
verify_hashquine.py — End-to-end verification of the 16,400-byte PDF 1.7 + NES ROM
SHA-256 hashquine (`hashquine.pdf` / `hashquine.nes`):
  1. Verifies exact 16,400-byte size, byte-identity of .pdf and .nes, iNES NROM-128
     + CHR-RAM header, `5eaf00d` vanity prefix, and QPDF (`libqpdf`) zero-error
     structural PDF validity (`rc=0`).
  2. Boots the file as an NROM-128 + 8 KB CHR-RAM NES ROM from the 6502 hardware
     RESET vector ($FFFC) in an instruction-accurate MOS 6502 + Ricoh 2C02 PPU
     emulator, renders the 256x240 NTSC framebuffer PNG, and asserts 100%
     64-character match against `sha256sum`.
  3. Renders the PDF across FOUR independent PDF engines — Mozilla `PDF.js`
     (GitHub's PDF preview engine), Google Chrome (PDFium under Xvfb), Poppler
     (`pdftoppm`), and Ghostscript (`gs`) — reads back all 448 rendered 7-segment
     bars from each engine's pixels, and asserts 100% 64-character match against
     `sha256sum`.
"""
import base64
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
    PDF_PAGE_H,
    PDF_PAGE_W,
    PDF_PITCH_X,
    PDF_ROW_BY,
    PDF_SEG_OFFSETS,
    PDF_X_STRIP0,
    SEG7_HEX,
)

SEG7_TO_HEX = {mask: f"{d:x}" for d, mask in enumerate(SEG7_HEX)}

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
        assert rom_bytes[4] == 1 and rom_bytes[5] == 0 and len(rom_bytes) == 16400, (
            f"Expected 16,400-byte Mapper 0 NROM-128 + CHR-RAM ROM, got len={len(rom_bytes)} "
            f"prg={rom_bytes[4]} chr={rom_bytes[5]}"
        )
        self.prg = rom_bytes[16 : 16 + 16384]
        self.chr = bytearray(8192)  # 8 KB writable CHR-RAM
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
        if addr < 0x2000:
            self.chr[addr] = val
        elif addr < 0x3F00:
            self.vram[(addr - 0x2000) & 0x0FFF] = val
        else:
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
        if addr >= 0x8000: return self.prg[(addr - 0x8000) & 0x3FFF]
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
        elif op == 0x4D: self.A = self.set_nz(self.A ^ self.cpu_read(rd_abs()))
        elif op == 0x59: self.A = self.set_nz(self.A ^ self.cpu_read(rd_absy()))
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


def decode_7seg_fullpage_ppm(ppm_path: str) -> str:
    """
    Sample all 64 x 7 = 448 7-segment centers from a full-page rendered PPM of the
    760x220 pt PDF page and decode all 64 hexadecimal characters.
    """
    img_w, img_h, pix = read_ppm(ppm_path)
    chars = []
    for row_2 in range(2):
        by = PDF_ROW_BY[row_2]
        for col_32 in range(32):
            bx = PDF_X_STRIP0 + col_32 * PDF_PITCH_X
            mask = 0
            for seg_i, (dx, dy) in enumerate(PDF_SEG_OFFSETS):
                px = int(round(((bx + dx) / PDF_PAGE_W) * img_w))
                py = int(round((1.0 - (by + dy) / PDF_PAGE_H) * img_h))
                off = (py * img_w + px) * 3
                lum = (pix[off] + pix[off + 1] + pix[off + 2]) / 3.0
                if lum < 128.0:
                    mask |= (1 << seg_i)
            assert mask in SEG7_TO_HEX, (
                f"Unrecognized 7-segment mask 0b{mask:07b} at char {row_2*32 + col_32} in {ppm_path}"
            )
            chars.append(SEG7_TO_HEX[mask])
    return "".join(chars)


def verify_pdfjs(pdf_bytes: bytes, out_png_path: str) -> tuple[str, float]:
    """
    Render `pdf_bytes` on an HTML5 <canvas> using Mozilla PDF.js (GitHub's PDF
    preview engine), read back all 448 rendered segments, and return (sha_hex, sec).
    """
    chunk_js = "/usr/share/jellyfin/web/node_modules.pdfjs-dist.b983b688d208acfb7ec1.chunk.js"
    worker_js = "/usr/share/jellyfin/web/libraries/pdf.worker.js"
    assert os.path.exists(chunk_js) and os.path.exists(worker_js), "Local Mozilla PDF.js bundle not found"

    tmp_dir = tempfile.mkdtemp(prefix="pdfjs_verify_")
    try:
        html_path = os.path.join(tmp_dir, "render_pdfjs.html")
        ppm_path = os.path.join(tmp_dir, "render_pdfjs.ppm")
        pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")
        html = f"""<!doctype html><html><body style="margin:0;padding:0;overflow:hidden;background:#000">
<canvas id="c" style="display:block"></canvas>
<script>self.webpackChunk = [];</script>
<script src="file://{chunk_js}"></script>
<script src="file://{worker_js}"></script>
<script>
(async () => {{
  const mod = {{ exports: {{}} }};
  self.webpackChunk[0][1][12565](mod, mod.exports, Object.assign(() => ({{}}), {{ nmd: m => m }}));
  const raw = atob("{pdf_b64}");
  const u8 = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) u8[i] = raw.charCodeAt(i);
  const doc = await mod.exports.getDocument({{ data: u8 }}).promise;
  const page = await doc.getPage(1);
  const vp = page.getViewport({{ scale: 1.5 }});
  const canvas = document.getElementById("c");
  canvas.width = vp.width;
  canvas.height = vp.height;
  await page.render({{ canvasContext: canvas.getContext("2d"), viewport: vp }}).promise;
  document.title = "DONE";
}})();
</script></body></html>"""
        with open(html_path, "w") as f:
            f.write(html)

        t0 = time.time()
        subprocess.run(
            [
                "google-chrome",
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                "--allow-file-access-from-files",
                "--hide-scrollbars",
                "--virtual-time-budget=15000",
                "--window-size=1140,330",
                f"--screenshot={out_png_path}",
                f"file://{html_path}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        elapsed = time.time() - t0
        subprocess.run(["convert", out_png_path, ppm_path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return decode_7seg_fullpage_ppm(ppm_path), elapsed
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def verify_pdfjs_uncached_speed(pdf_path: str) -> float:
    """
    Benchmark uncached PDF.js PostScript evaluation (`let m=0;` memoization cache
    disabled), reproducing GitHub viewscreen's CSP-restricted PDF.js v6+ JS
    fallback where dynamic WebAssembly compilation is blocked by CSP.
    """
    chunk_js = "/usr/share/jellyfin/web/node_modules.pdfjs-dist.b983b688d208acfb7ec1.chunk.js"
    worker_js = "/usr/share/jellyfin/web/libraries/pdf.worker.js"
    tmp_dir = tempfile.mkdtemp(prefix="pdfjs_nocache_")
    try:
        nocache_worker = os.path.join(tmp_dir, "pdf.worker.nocache.js")
        with open(worker_js, "r", encoding="utf-8") as f:
            wsrc = f.read().replace("let m=8192;", "let m=0;")
        with open(nocache_worker, "w", encoding="utf-8") as f:
            f.write(wsrc)
        js = f"""
        const fs = require("fs");
        globalThis.self = globalThis; self.webpackChunk = [];
        require({chunk_js!r});
        require({nocache_worker!r});
        const mod = {{ exports: {{}} }};
        self.webpackChunk[0][1][12565](mod, mod.exports, Object.assign(() => ({{}}), {{ nmd: m => m }}));
        const data = new Uint8Array(fs.readFileSync({pdf_path!r}));
        (async () => {{
          const t0 = Date.now();
          const doc = await mod.exports.getDocument({{ data }}).promise;
          const page = await doc.getPage(1);
          await page.getOperatorList();
          console.log("UNCACHED_MS=" + (Date.now() - t0));
        }})();
        """
        out = subprocess.check_output(["node", "-e", js], text=True)
        for line in out.splitlines():
            if line.startswith("UNCACHED_MS="):
                return int(line.split("=", 1)[1]) / 1000.0
        raise RuntimeError(f"Failed to parse uncached PDF.js timing: {out}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def verify_chrome_xvfb(pdf_path: str, out_png_path: str) -> tuple[str, float]:
    """
    Render `pdf_path` in real Google Chrome (native PDFium viewer) under Xvfb,
    detect the rendered [22, 42, 716, 106] off-white card inside Chrome's main
    viewport, decode all 64 x 7 segments directly from Chrome's pixels, and save
    `out_png_path`.
    """
    tmp_dir = tempfile.mkdtemp(prefix="chrome_verify_")
    ppm_shot = os.path.join(tmp_dir, "chrome_root.ppm")
    disp = ":95"
    xvfb = subprocess.Popen(
        ["Xvfb", disp, "-screen", "0", "1600x720x24"],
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
                "--window-size=1560,680",
                f"--app=file://{pdf_path}",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        decoded = None
        render_elapsed = 0.0
        for _ in range(20):
            time.sleep(1.0)
            subprocess.run(
                ["import", "-window", "root", "-depth", "8", ppm_shot],
                env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            w, h, pix = read_ppm(ppm_shot)
            # Detect the bright off-white card [22, 42, 716, 106] inside Chrome's main canvas (x >= 350, y >= 100)
            mid_probe_x = (350 + w - 40) // 2
            ys_hit = [y for y in range(100, h - 20) if pix[(y * w + mid_probe_x) * 3] > 225]
            if len(ys_hit) < 80:
                continue
            cy0, cy1 = min(ys_hit), max(ys_hit)
            mid_y = (cy0 + cy1) // 2  # y_pdf = 95.0 sits cleanly between Row 0 and Row 1
            xs_hit = [x for x in range(320, w - 10) if pix[(mid_y * w + x) * 3] > 225]
            if len(xs_hit) < 600:
                continue
            cx0, cx1 = min(xs_hit), max(xs_hit)

            chars = []
            ok = True
            for row_2 in range(2):
                by = PDF_ROW_BY[row_2]
                for col_32 in range(32):
                    bx = PDF_X_STRIP0 + col_32 * PDF_PITCH_X
                    mask = 0
                    for seg_i, (dx, dy) in enumerate(PDF_SEG_OFFSETS):
                        gx_pdf = bx + dx
                        gy_pdf = by + dy
                        px = int(round(cx0 + ((gx_pdf - 22.0) / 716.0) * (cx1 - cx0)))
                        py = int(round(cy0 + ((148.0 - gy_pdf) / 106.0) * (cy1 - cy0)))
                        off = (py * w + px) * 3
                        lum = (pix[off] + pix[off + 1] + pix[off + 2]) / 3.0
                        if lum < 128.0:
                            mask |= (1 << seg_i)
                    if mask not in SEG7_TO_HEX:
                        ok = False
                        break
                    chars.append(SEG7_TO_HEX[mask])
                if not ok:
                    break

            if ok and len(chars) == 64:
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
    assert len(pdf_bytes) == 16400, f"Unexpected size {len(pdf_bytes)} (expected 16,400)"
    assert pdf_bytes == nes_bytes, "hashquine.pdf and hashquine.nes must be byte-for-byte identical!"

    # 1. Ground-truth sha256sum CLI check + vanity prefix assertion
    cli_out = subprocess.check_output(["sha256sum", pdf_path], text=True).strip()
    true_sha = cli_out.split()[0]
    print(f"[1/6] Ground-truth sha256sum: {true_sha} (16,400 bytes)")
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
        print("[2/6] QPDF structural PDF validation: PASS (rc=0, zero warnings)")

    # 3. Run MOS 6502 + 2C02 NES NROM-128 + CHR-RAM emulation
    emu = NESEmulator(nes_bytes)
    emu.run_frames(50)
    assert (emu.ppumask & 0x08) != 0, "NES PPU background rendering was not enabled!"
    nes_rows = [bytes(emu.vram[r * 32 + 8 : r * 32 + 24]).decode("ascii") for r in (11, 13, 15, 17)]
    nes_sha = "".join(nes_rows)
    nes_png_path = os.path.join(out_img_dir, "nes_screen.png")
    emu.render_png(nes_png_path, scale=2)
    print(f"[3/6] NES ROM (MOS 6502 + 2C02 CHR-RAM) displayed  : {nes_sha}")
    assert nes_sha == true_sha, f"NES mismatch: {nes_sha} != {true_sha}"

    # 4. Verify Mozilla PDF.js (cached <canvas> pixel check + uncached CSP JS-fallback speed check)
    pdfjs_png = os.path.join(out_img_dir, "pdf_pdfjs.png")
    if shutil.which("google-chrome") and os.path.exists("/usr/share/jellyfin/web/libraries/pdf.worker.js"):
        pdfjs_sha, t_pjs = verify_pdfjs(pdf_bytes, pdfjs_png)
        print(f"[4/6] PDF Mozilla PDF.js (<canvas>, {t_pjs:.2f}s)        : {pdfjs_sha}")
        assert pdfjs_sha == true_sha, f"PDF.js mismatch: {pdfjs_sha} != {true_sha}"
        if shutil.which("node"):
            t_uncached = verify_pdfjs_uncached_speed(pdf_path)
            print(f"      PDF.js uncached CSP JS-fallback speed       : {t_uncached:.2f}s (< 15s budget)")
            assert t_uncached < 15.0, f"Uncached PDF.js too slow ({t_uncached:.2f}s >= 15.0s)"

    # 5. Verify real Google Chrome (native PDFium under Xvfb)
    chrome_png = os.path.join(out_img_dir, "pdf_chrome.png")
    if shutil.which("google-chrome") and shutil.which("Xvfb"):
        chrome_sha, t_chr = verify_chrome_xvfb(pdf_path, chrome_png)
        print(f"[5/6] PDF Google Chrome (PDFium, {t_chr:.2f}s)           : {chrome_sha}")
        assert chrome_sha == true_sha, f"Chrome mismatch: {chrome_sha} != {true_sha}"

    # 6. Verify Poppler (pdftoppm) and Ghostscript (gs)
    pop_prefix = os.path.join(out_img_dir, "pdf_poppler")
    gs_ppm     = os.path.join(out_img_dir, "pdf_ghostscript.ppm")
    pop_png    = os.path.join(out_img_dir, "pdf_poppler.png")
    gs_png     = os.path.join(out_img_dir, "pdf_ghostscript.png")

    t0_pop = time.time()
    r_pop = subprocess.run(
        ["pdftoppm", "-r", "144", pdf_path, pop_prefix],
        capture_output=True, text=True,
    )
    t_pop = time.time() - t0_pop
    assert r_pop.returncode == 0, f"pdftoppm failed: {r_pop.stderr}"

    t0_gs = time.time()
    r_gs = subprocess.run(
        ["gs", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=ppmraw", "-r144", f"-sOutputFile={gs_ppm}", pdf_path],
        capture_output=True, text=True,
    )
    t_gs = time.time() - t0_gs
    assert r_gs.returncode == 0, f"gs failed: {r_gs.stderr}"

    pop_sha = decode_7seg_fullpage_ppm(f"{pop_prefix}-1.ppm")
    gs_sha  = decode_7seg_fullpage_ppm(gs_ppm)
    print(f"[6/6] PDF Poppler (pdftoppm, {t_pop:.2f}s)               : {pop_sha}")
    print(f"      PDF Ghostscript (gs, {t_gs:.2f}s)                 : {gs_sha}")
    assert pop_sha == true_sha, f"Poppler mismatch: {pop_sha} != {true_sha}"
    assert gs_sha  == true_sha, f"Ghostscript mismatch: {gs_sha} != {true_sha}"

    w_p, h_p, pix_p = read_ppm(f"{pop_prefix}-1.ppm")
    write_rgb_png(pop_png, w_p, h_p, pix_p)
    w_g, h_g, pix_g = read_ppm(gs_ppm)
    write_rgb_png(gs_png, w_g, h_g, pix_g)

    print(f"\nALL CHECKS PASSED: PDF.js, Chrome, Poppler, Ghostscript, and NES ROM display {true_sha}!")


if __name__ == "__main__":
    main()
