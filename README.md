# Hashquine: PDF file (and valid NES ROM) that displays its own SHA-256 hash

hello there you don't need any sort of hash attack to make this. thanx to my close friend gemini carbon for making this happen

[link to raw file, 16400 bytes](https://raw.githubusercontent.com/patrickxia/hashquine/main/hashquine.pdf)

![PDF rendered in Google Chrome](screenshot_pdf.png)
![NES ROM booted on MOS 6502 + 2C02 PPU](screenshot_nes.png)

```text
$ sha256sum hashquine.pdf hashquine.nes
5eaf00d92f9fd19628c146e94fd7c5329805bfb48a21b72b75fa25e68f1426c3  hashquine.pdf
5eaf00d92f9fd19628c146e94fd7c5329805bfb48a21b72b75fa25e68f1426c3  hashquine.nes
```

a recent [hacker news post](https://news.ycombinator.com/item?id=50845839) had a comment indicating "how broken" MD5 is by linking an example polyglot PDF and NES ROM that contained its own hash (which starts with 5EAF00D). from this result you might think that MD5 is "totally broken". you'd be wrong in two ways: one, because of the result here, but two, because there is currently no published tractable preimage attack on MD5.

we reproduce that file with SHA256, which is supposedly not broken. the key insight is you can do arbitrary compute with nes roms and pdf files.

I was wondering if gemini could one-shot this. spoiler alert: it can, in less time than a World Cup final.

a keen observer will note that the old md5 pdf hashquine used a chosen-prefix attack that doesn't work for sha256sum. that is correct, but we don't need it. 

this has been updated by a new version so the github preview renders. carbon also shrunk it so that it fits into the smallest iNES ROM size.

## How it works

everything from this point on is auto-generated slop from the original release (so the offsets are wrong)

- **Polyglot layout:** Bytes `0..15` are a Mapper 0 (NROM-256) iNES header; `%PDF-1.7` starts at byte `16` (`$8000` in PRG-ROM). 16-byte whitespace absorbers before each PDF object and `xref` let both `0`-based (Poppler/Ghostscript) and `%PDF`-relative (`+16`, PDFium/QPDF) parsers resolve cleanly without warnings.
- **Merkle–Damgård midstate injection:** The SHA-256 state after the first `638` blocks (`40,832` bytes) is packed into a 100-byte, 25-channel guard-banded `/FunctionType 0` sample stream at bytes `40,832..40,931`, which simultaneously maps into NES CHR-ROM at PPU `$1F70..$1FD3`.
- **Live SHA-256 in PDF & 6502:**
  - **PDF:** 28 horizontal `/ShadingType 2` scanlines invoke a `/FunctionType 4` PostScript calculator that unpacks the midstate, runs the final **3 SHA-256 blocks** in 16-bit limbs (with spacer-column short-circuiting, rendering in ~5s in Chrome), and rasterizes a 5×7 hex font.
  - **NES:** MOS 6502 code at `$F000..$FFFF` reads the 144 tail bytes back from CHR-ROM over PPU `$2007`, runs the final 3 SHA-256 blocks in RAM, and writes the 64-char digest to the 2C02 nametable.
- **Vanity prefix:** A 16-byte nonce sits right before the midstate boundary (`40,800..40,815`); `mine_vanity.c` searches 8 lanes × 4 threads with AVX2 (~19M hashes/s) to hit `5eaf00d...`.

## Build & verify

```bash
python3 build_hashquine.py          # generates hashquine.pdf / hashquine.nes
python3 verify_hashquine.py         # checks sha256sum, QPDF, NES 6502/2C02, Chrome, Poppler, Ghostscript
gcc -O3 -mavx2 -pthread mine_vanity.c -o mine_vanity && ./mine_vanity hashquine.pdf 5eaf00d
```
