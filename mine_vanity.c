/*
 * mine_vanity.c — Multi-threaded 8-lane AVX2 SIMD SHA-256 vanity nonce miner
 * for the 40,976-byte PDF + NES NROM-256 hashquine (`build_hashquine.py`).
 *
 * Because the 16-byte ASCII nonce `/V(################)` sits at word-aligned
 * offsets 40,800..40,815 (W[8..11] of Block 637, immediately before the 256-bit
 * Merkle-Damgard midstate injection boundary at byte 40,832), each candidate
 * requires only 4 SHA-256 block compressions (Block 637 + Blocks 638..640, with
 * Block 640 pre-scheduled).
 *
 * Build & run:
 *   gcc -O3 -mavx2 -march=native -pthread mine_vanity.c -o mine_vanity
 *   ./mine_vanity hashquine.pdf
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <time.h>
#include <pthread.h>
#include <immintrin.h>

static const uint32_t K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t bswap32(uint32_t x) { return __builtin_bswap32(x); }
static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_compress_scalar(uint32_t h[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        uint32_t v; memcpy(&v, blk + 4*i, 4); w[i] = bswap32(v);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15],7) ^ rotr32(w[i-15],18) ^ (w[i-15]>>3);
        uint32_t s1 = rotr32(w[i-2],17) ^ rotr32(w[i-2],19) ^ (w[i-2]>>10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
        uint32_t ch = (e&f)^((~e)&g);
        uint32_t t1 = hh + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
        uint32_t maj = (a&b)^(a&c)^(b&c);
        hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+S0+maj;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
}

#define VROTR(x, n) _mm256_or_si256(_mm256_srli_epi32((x), (n)), _mm256_slli_epi32((x), 32 - (n)))
#define VSHR(x, n)  _mm256_srli_epi32((x), (n))
#define VADD(a, b)  _mm256_add_epi32((a), (b))
#define VXOR(a, b)  _mm256_xor_si256((a), (b))
#define VAND(a, b)  _mm256_and_si256((a), (b))
#define VANDN(a, b) _mm256_andnot_si256((a), (b))
#define VOR(a, b)   _mm256_or_si256((a), (b))
#define VSET1(x)    _mm256_set1_epi32((int)(x))

#define VS0(x) VXOR(VXOR(VROTR(x, 2), VROTR(x, 13)), VROTR(x, 22))
#define VS1(x) VXOR(VXOR(VROTR(x, 6), VROTR(x, 11)), VROTR(x, 25))
#define Vs0(x) VXOR(VXOR(VROTR(x, 7), VROTR(x, 18)), VSHR(x, 3))
#define Vs1(x) VXOR(VXOR(VROTR(x, 17), VROTR(x, 19)), VSHR(x, 10))
#define VCH(e, f, g)  VXOR(VAND(e, f), VANDN(e, g))
#define VMAJ(a, b, c) VOR(VAND(a, b), VAND(c, VXOR(a, b)))

static inline void avx2_compress_dynamic(__m256i h[8], __m256i w[16]) {
    __m256i a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
    for (int t = 0; t < 64; t++) {
        __m256i wt;
        if (t < 16) {
            wt = w[t];
        } else {
            __m256i s0 = Vs0(w[(t-15)&15]);
            __m256i s1 = Vs1(w[(t-2)&15]);
            wt = VADD(VADD(w[t&15], s0), VADD(w[(t-7)&15], s1));
            w[t&15] = wt;
        }
        __m256i t1 = VADD(VADD(VADD(hh, VS1(e)), VCH(e,f,g)), VADD(VSET1(K[t]), wt));
        __m256i t2 = VADD(VS0(a), VMAJ(a,b,c));
        hh=g; g=f; f=e; e=VADD(d,t1); d=c; c=b; b=a; a=VADD(t1,t2);
    }
    h[0]=VADD(h[0],a); h[1]=VADD(h[1],b); h[2]=VADD(h[2],c); h[3]=VADD(h[3],d);
    h[4]=VADD(h[4],e); h[5]=VADD(h[5],f); h[6]=VADD(h[6],g); h[7]=VADD(h[7],hh);
}

static inline void avx2_compress_const_h0(__m256i h[8], const uint32_t kw[64]) {
    __m256i a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
    for (int t = 0; t < 63; t++) {
        __m256i t1 = VADD(VADD(VADD(hh, VS1(e)), VCH(e,f,g)), VSET1(kw[t]));
        __m256i t2 = VADD(VS0(a), VMAJ(a,b,c));
        hh=g; g=f; f=e; e=VADD(d,t1); d=c; c=b; b=a; a=VADD(t1,t2);
    }
    __m256i t1 = VADD(VADD(VADD(hh, VS1(e)), VCH(e,f,g)), VSET1(kw[63]));
    __m256i t2 = VADD(VS0(a), VMAJ(a,b,c));
    h[0] = VADD(h[0], VADD(t1, t2));
}

static uint32_t G_H637[8];
static uint32_t G_B637_W[16];
static uint32_t G_B639_TAIL[7];
static uint32_t G_KW640[64];

static void precompute_kw(uint32_t kw[64], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) { uint32_t v; memcpy(&v, blk + 4*i, 4); w[i] = bswap32(v); }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    for (int i = 0; i < 64; i++) kw[i] = K[i] + w[i];
}

static inline void nonce_to_4words(uint64_t val, uint32_t out[4]) {
    for (int w = 0; w < 4; w++) {
        uint32_t b0 = 'A' + ((val >> (w*16 +  0)) & 0xF);
        uint32_t b1 = 'A' + ((val >> (w*16 +  4)) & 0xF);
        uint32_t b2 = 'A' + ((val >> (w*16 +  8)) & 0xF);
        uint32_t b3 = 'A' + ((val >> (w*16 + 12)) & 0xF);
        out[w] = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
    }
}

static volatile int G_FOUND = 0;
static uint64_t G_WIN_NONCE = 0;
static uint64_t G_COUNTS[16];

typedef struct { int tid; int nthreads; uint32_t target_hi28; } WorkerArg;

static void *worker_fn(void *argp) {
    WorkerArg *wa = (WorkerArg*)argp;
    uint64_t base = (uint64_t)wa->tid << 56;
    uint64_t done = 0;
    __m256i mask28 = VSET1(0xFFFFFFF0u);
    __m256i targ28 = VSET1(wa->target_hi28);

    while (!G_FOUND) {
        __m256i h[8], w[16];
        for (int i = 0; i < 8; i++) h[i] = VSET1(G_H637[i]);
        for (int i = 0; i < 8; i++) w[i] = VSET1(G_B637_W[i]);
        for (int i = 12; i < 16; i++) w[i] = VSET1(G_B637_W[i]);

        uint32_t nw0[8], nw1[8], nw2[8], nw3[8];
        for (int lane = 0; lane < 8; lane++) {
            uint32_t nw[4];
            nonce_to_4words(base + (uint64_t)lane, nw);
            nw0[lane] = nw[0]; nw1[lane] = nw[1]; nw2[lane] = nw[2]; nw3[lane] = nw[3];
        }
        w[8]  = _mm256_loadu_si256((const __m256i*)nw0);
        w[9]  = _mm256_loadu_si256((const __m256i*)nw1);
        w[10] = _mm256_loadu_si256((const __m256i*)nw2);
        w[11] = _mm256_loadu_si256((const __m256i*)nw3);

        avx2_compress_dynamic(h, w);

        __m256i s[24];
        for (int i = 0; i < 8; i++) {
            s[3*i + 0] = VAND(VSHR(h[i], 16), VSET1(0xFFE0u));
            s[3*i + 1] = VAND(VSHR(h[i], 5),  VSET1(0xFFE0u));
            s[3*i + 2] = VAND(_mm256_slli_epi32(h[i], 6), VSET1(0xFFC0u));
        }

        #define PACK16(hi, lo) VOR(_mm256_slli_epi32((hi), 16), (lo))
        w[0]  = s[0];
        w[1]  = PACK16(s[1],  s[2]);  w[2]  = PACK16(s[3],  s[4]);
        w[3]  = PACK16(s[5],  s[6]);  w[4]  = PACK16(s[7],  s[8]);
        w[5]  = PACK16(s[9],  s[10]); w[6]  = PACK16(s[11], s[12]);
        w[7]  = PACK16(s[13], s[14]); w[8]  = PACK16(s[15], s[16]);
        w[9]  = PACK16(s[17], s[18]); w[10] = PACK16(s[19], s[20]);
        w[11] = PACK16(s[21], s[22]);
        w[12] = VOR(_mm256_slli_epi32(s[23], 16), VSET1(0xFFFFu));
        w[13] = PACK16(s[0],  s[1]);  w[14] = PACK16(s[2],  s[3]);
        w[15] = PACK16(s[4],  s[5]);
        avx2_compress_dynamic(h, w);

        for (int k = 0; k < 9; k++) w[k] = PACK16(s[6 + 2*k], s[7 + 2*k]);
        for (int k = 0; k < 7; k++) w[9 + k] = VSET1(G_B639_TAIL[k]);
        avx2_compress_dynamic(h, w);

        avx2_compress_const_h0(h, G_KW640);

        __m256i cmp = _mm256_cmpeq_epi32(VAND(h[0], mask28), targ28);
        int hit = _mm256_movemask_epi8(cmp);
        if (__builtin_expect(hit != 0, 0)) {
            uint32_t h0_lanes[8];
            _mm256_storeu_si256((__m256i*)h0_lanes, h[0]);
            for (int lane = 0; lane < 8; lane++) {
                if ((h0_lanes[lane] & 0xFFFFFFF0u) == wa->target_hi28) {
                    if (!__sync_lock_test_and_set(&G_FOUND, 1)) {
                        G_WIN_NONCE = base + (uint64_t)lane;
                    }
                    break;
                }
            }
        }
        base += 8;
        done += 8;
        if ((done & 0xFFFFF) == 0) G_COUNTS[wa->tid] = done;
    }
    G_COUNTS[wa->tid] = done;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <polyglot_40976_path> [hex7_prefix]\n", argv[0]); return 1; }
    uint32_t target_hi28 = 0x5EAF00D0u;
    if (argc >= 3) target_hi28 = (uint32_t)strtoul(argv[2], NULL, 16) << 4;

    FILE *f = fopen(argv[1], "rb");
    assert(f);
    uint8_t *buf = (uint8_t*)malloc(41024);
    size_t n = fread(buf, 1, 40976, f);
    fclose(f);
    assert(n == 40976);

    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    for (int off = 0; off < 40768; off += 64) sha256_compress_scalar(h, buf + off);
    memcpy(G_H637, h, sizeof(h));

    for (int i = 0; i < 16; i++) { uint32_t v; memcpy(&v, buf + 40768 + 4*i, 4); G_B637_W[i] = bswap32(v); }
    for (int i = 0; i < 7; i++)  { uint32_t v; memcpy(&v, buf + 40932 + 4*i, 4); G_B639_TAIL[i] = bswap32(v); }

    memset(buf + 40976, 0, 48);
    buf[40976] = 0x80;
    uint64_t bitlen = 40976ULL * 8ULL;
    for (int i = 0; i < 8; i++) buf[41023 - i] = (uint8_t)(bitlen >> (8*i));

    precompute_kw(G_KW640, buf + 40960);

    G_FOUND = 0;
    memset(G_COUNTS, 0, sizeof(G_COUNTS));
    int nthreads = 4;
    pthread_t th[4];
    WorkerArg args[4];
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (int t = 0; t < nthreads; t++) {
        args[t].tid = t; args[t].nthreads = nthreads; args[t].target_hi28 = target_hi28;
        pthread_create(&th[t], NULL, worker_fn, &args[t]);
    }
    for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
    clock_gettime(CLOCK_MONOTONIC, &ts1);

    double elapsed = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
    uint64_t total_trials = 0;
    for (int t = 0; t < nthreads; t++) total_trials += G_COUNTS[t];

    uint32_t win_words[4];
    nonce_to_4words(G_WIN_NONCE, win_words);
    char nonce_ascii[17];
    for (int w = 0; w < 4; w++) {
        nonce_ascii[4*w+0] = (char)(win_words[w] >> 24);
        nonce_ascii[4*w+1] = (char)(win_words[w] >> 16);
        nonce_ascii[4*w+2] = (char)(win_words[w] >>  8);
        nonce_ascii[4*w+3] = (char)(win_words[w]      );
    }
    nonce_ascii[16] = '\0';

    /* End-to-end scalar full-file verification of winning nonce */
    memcpy(buf + 40800, nonce_ascii, 16);
    uint32_t hv[8];
    memcpy(hv, G_H637, sizeof(hv));
    sha256_compress_scalar(hv, buf + 40768);
    uint16_t s24[24];
    for (int i = 0; i < 8; i++) {
        s24[3*i + 0] = (uint16_t)(((hv[i] >> 21) & 0x7FFu) << 5);
        s24[3*i + 1] = (uint16_t)(((hv[i] >> 10) & 0x7FFu) << 5);
        s24[3*i + 2] = (uint16_t)(( hv[i]        & 0x3FFu) << 6);
    }
    buf[40832] = 0; buf[40833] = 0;
    for (int j = 0; j < 24; j++) {
        buf[40834 + 2*j]     = (uint8_t)(s24[j] >> 8);
        buf[40834 + 2*j + 1] = (uint8_t)(s24[j] & 0xFF);
    }
    buf[40882] = 0xFF; buf[40883] = 0xFF;
    for (int j = 0; j < 24; j++) {
        buf[40884 + 2*j]     = (uint8_t)(s24[j] >> 8);
        buf[40884 + 2*j + 1] = (uint8_t)(s24[j] & 0xFF);
    }
    for (int off = 40832; off < 41024; off += 64) sha256_compress_scalar(hv, buf + off);
    assert((hv[0] & 0xFFFFFFF0u) == target_hi28);

    fprintf(stderr, "FOUND %07x vanity nonce in %.2fs (%llu trials, %.2f M/s): %s\n",
            target_hi28 >> 4, elapsed, (unsigned long long)total_trials, (total_trials / elapsed) / 1e6, nonce_ascii);
    fprintf(stderr, "Verified full-file sha256: %08x%08x%08x%08x%08x%08x%08x%08x\n",
            hv[0], hv[1], hv[2], hv[3], hv[4], hv[5], hv[6], hv[7]);
    printf("%s\n", nonce_ascii);
    free(buf);
    return 0;
}
