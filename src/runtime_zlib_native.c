/* Native ARM64/NEON replacements for zlib pure-leaf hot functions:
 *
 *   0x261e1d0 (0x3a9 B,  937 B): adler32       (0 calls, NEON-accelerated 16-byte inner loop)
 *   0x26219d0 (0xad8 B, 2776 B): inflate_fast  (0 calls, exact C + memset/memcpy/memmove RLE)
 *   0x2069820 (0x5ae B, 1454 B): inflate_table (0 calls, pure integer leaf; CODES/LENS/DISTS)
 *   0x261e670 (0x2e0 B,  736 B): crc32         (0 calls, IEEE 0xedb88320; ARMv8 CRC32 or slice-4)
 *   0x2067ac0 (0x1c72 B, 7282 B): inflate      (29-mode zlib 1.2.3 stream decoder; calls zalloc via bbcpu)
 *
 * All five functions have zero fs-relative TLS loads and zero lock instructions, so raw eboot.elf
 * and post-patch_fs_loads FNV-1a 64-bit hashes are identical.
 * FP contraction is disabled (STDC FP_CONTRACT OFF) for consistency with all native modules.
 *
 * Opt-out env var: BB_NATIVE_ZLIB=0 leaves all five functions to the game's code (default enabled).
 *
 * Adapted (altered version) from zlib by Jean-loup Gailly and Mark Adler (zlib license):
 * inflate_core/inflate_fast_core mirror zlib's inflate.c/inffast.c control flow and adler32 mirrors
 * zlib's mod-65521 rolling checksum, tailored to match the guest binary's exact ABI, struct layout,
 * and edge cases. */
#include "runtime.h"
#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
#include "platform.h"
#endif
#include "cpu/bbcpu.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define BB_ZLIB_NEON 1
#else
#define BB_ZLIB_NEON 0
#endif

#if defined(__ARM_FEATURE_CRC32) && __ARM_FEATURE_CRC32
#include <arm_acle.h>
#define BB_ZLIB_HW_CRC32 1
#else
#define BB_ZLIB_HW_CRC32 0
#endif

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU
enum {
    ZLIB_ADLER32_OFFSET = 0x261e1d0u,
    ZLIB_ADLER32_SIZE = 0x3a9u, /* 937 bytes */

    ZLIB_INFLATE_FAST_OFFSET = 0x26219d0u,
    ZLIB_INFLATE_FAST_SIZE = 0xad8u, /* 2776 bytes */

    ZLIB_INFLATE_TABLE_OFFSET = 0x2069820u,
    ZLIB_INFLATE_TABLE_SIZE = 0x5aeu, /* 1454 bytes */

    ZLIB_CRC32_OFFSET = 0x261e670u,
    ZLIB_CRC32_SIZE = 0x2e0u, /* 736 bytes */

    ZLIB_INFLATE_OFFSET = 0x2067ac0u,
    ZLIB_INFLATE_SIZE = 0x1c72u, /* 7282 bytes */

    ZLIB_LENFIX_OFFSET = 0x47373f0u,
    ZLIB_DISTFIX_OFFSET = 0x4737bf0u,
    ZLIB_LBASE_OFFSET = 0x4737a6eu, /* pre-adjusted by -257 */
    ZLIB_LEXT_OFFSET = 0x4737aaeu,  /* pre-adjusted by -257 */
    ZLIB_DBASE_OFFSET = 0x4737cf0u,
    ZLIB_DEXT_OFFSET = 0x4737d30u,
    ZLIB_ENOUGH_LENS_LIMIT = 0x5afu,

    ZLIB_BASE = 65521u,
    ZLIB_NMAX = 5552u, /* largest multiple-of-16 chunk without u32 overflow for s1,s2 < BASE */

    ZLIB_MSG_DIST_BACK_OFFSET = 0x4866be5u, /* "invalid distance too far back" */
    ZLIB_MSG_DIST_CODE_OFFSET = 0x4866c03u, /* "invalid distance code" */
    ZLIB_MSG_LIT_CODE_OFFSET = 0x4866c19u,  /* "invalid literal/length code" */

    ZLIB_INF_MSG_HDR_CHECK = 0x493b4fcu,   /* "incorrect header check" */
    ZLIB_INF_MSG_METHOD = 0x493b513u,      /* "unknown compression method" */
    ZLIB_INF_MSG_WBITS = 0x493b52eu,       /* "invalid window size" */
    ZLIB_INF_MSG_FLAGS = 0x493b542u,       /* "unknown header flags set" */
    ZLIB_INF_MSG_HCRC = 0x493b55bu,        /* "header crc mismatch" */
    ZLIB_INF_MSG_BLK_TYPE = 0x493b56fu,    /* "invalid block type" */
    ZLIB_INF_MSG_STORED_LEN = 0x493b582u,  /* "invalid stored block lengths" */
    ZLIB_INF_MSG_TOO_MANY = 0x493b59fu,    /* "too many length or distance symbols" */
    ZLIB_INF_MSG_CODE_LENS = 0x493b5c3u,   /* "invalid code lengths set" */
    ZLIB_INF_MSG_REPEAT = 0x493b5dcu,      /* "invalid bit length repeat" */
    ZLIB_INF_MSG_LIT_LENS = 0x493b5f6u,    /* "invalid literal/lengths set" */
    ZLIB_INF_MSG_DIST_SET = 0x493b612u,    /* "invalid distances set" */
    ZLIB_INF_MSG_LIT_CODE = 0x493b628u,    /* "invalid literal/length code" */
    ZLIB_INF_MSG_DIST_CODE = 0x493b644u,   /* "invalid distance code" */
    ZLIB_INF_MSG_DIST_BACK = 0x493b65au,   /* "invalid distance too far back" */
    ZLIB_INF_MSG_DATA_CHECK = 0x493b678u,  /* "incorrect data check" */
    ZLIB_INF_MSG_LEN_CHECK = 0x493b68du,   /* "incorrect length check" */

    ZLIB_OK = 0,
    ZLIB_STREAM_END = 1,
    ZLIB_NEED_DICT = 2,
    ZLIB_STREAM_ERROR = -2,
    ZLIB_DATA_ERROR = -3,
    ZLIB_MEM_ERROR = -4,
    ZLIB_BUF_ERROR = -5,
    ZLIB_FINISH = 4,
    ZLIB_BLOCK = 5,

    ZLIB_MODE_HEAD = 0,
    ZLIB_MODE_FLAGS = 1,
    ZLIB_MODE_TIME = 2,
    ZLIB_MODE_OS = 3,
    ZLIB_MODE_EXLEN = 4,
    ZLIB_MODE_EXTRA = 5,
    ZLIB_MODE_NAME = 6,
    ZLIB_MODE_COMMENT = 7,
    ZLIB_MODE_HCRC = 8,
    ZLIB_MODE_DICTID = 9,
    ZLIB_MODE_DICT = 10,
    ZLIB_MODE_TYPE = 11,
    ZLIB_MODE_TYPEDO = 12,
    ZLIB_MODE_STORED = 13,
    ZLIB_MODE_COPY = 14,
    ZLIB_MODE_TABLE = 15,
    ZLIB_MODE_LENLENS = 16,
    ZLIB_MODE_CODELENS = 17,
    ZLIB_MODE_LEN = 18,
    ZLIB_MODE_LENEXT = 19,
    ZLIB_MODE_DIST = 20,
    ZLIB_MODE_DISTEXT = 21,
    ZLIB_MODE_MATCH = 22,
    ZLIB_MODE_LIT = 23,
    ZLIB_MODE_CHECK = 24,
    ZLIB_MODE_LENGTH = 25,
    ZLIB_MODE_DONE = 26,
    ZLIB_MODE_BAD = 27,
    ZLIB_MODE_MEM = 28,
};

static const uint64_t ZLIB_ADLER32_FNV1A = 0x009a5297ab00d6deull;
static const uint64_t ZLIB_INFLATE_FAST_FNV1A = 0x0ea843c2e118ff44ull;
static const uint64_t ZLIB_INFLATE_TABLE_FNV1A = 0xf89c411667fe6c45ull;
static const uint64_t ZLIB_CRC32_FNV1A = 0xf8c958d8a4051403ull;
static const uint64_t ZLIB_INFLATE_FNV1A = 0x6d788e66a0a80761ull;

static uint64_t g_zlib_image_base = 0;
static _Atomic uint64_t g_adler32_calls = 0;
static _Atomic uint64_t g_inflate_fast_calls = 0;
static _Atomic uint64_t g_inflate_table_calls = 0;
static _Atomic uint64_t g_crc32_calls = 0;
static _Atomic uint64_t g_inflate_calls = 0;
static int g_zlib_enabled = 0;

static uint64_t zlib_fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

static inline uint64_t zlib_pop_ret_rc(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static inline uint16_t zlib_load_u16(const uint8_t *p) {
    uint16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int32_t zlib_load_i32(const uint8_t *p) {
    int32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t zlib_load_u32(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t zlib_load_u64(const uint8_t *p) {
    uint64_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void zlib_store_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void zlib_store_i32(uint8_t *p, int32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void zlib_store_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }

static inline const char *zlib_inf_msg(uint32_t offset, const char *fallback) {
    return g_zlib_image_base ? (const char *)(uintptr_t)(g_zlib_image_base + offset) : fallback;
}

static inline uint64_t zlib_call_guest_abi(BbCpu *cpu, uintptr_t fn, int count,
                                           const uint64_t *args) {
    if (cpu) return bbcpu_call_abi_cpu(cpu, fn, count, args);
    return bbcpu_call_abi(fn, count, args);
}

static inline const char *zlib_msg_dist_back(void) {
    return g_zlib_image_base
               ? (const char *)(uintptr_t)(g_zlib_image_base + ZLIB_MSG_DIST_BACK_OFFSET)
               : "invalid distance too far back";
}

static inline const char *zlib_msg_dist_code(void) {
    return g_zlib_image_base
               ? (const char *)(uintptr_t)(g_zlib_image_base + ZLIB_MSG_DIST_CODE_OFFSET)
               : "invalid distance code";
}

static inline const char *zlib_msg_lit_code(void) {
    return g_zlib_image_base
               ? (const char *)(uintptr_t)(g_zlib_image_base + ZLIB_MSG_LIT_CODE_OFFSET)
               : "invalid literal/length code";
}

/* Exact match to guest adler32 at 0x261e1d0 (note: len is 32-bit unsigned in eboot). */
static uint64_t adler32_core(uint64_t adler, const uint8_t *buf, uint32_t len) {
    uint64_t s1 = adler & 0xffffu;
    uint64_t s2 = (adler >> 16) & 0xffffu;

    /* Guest checks len == 1 before buf == NULL (matches upstream zlib). */
    if (len == 1u) {
        s1 += buf[0];
        if (s1 >= ZLIB_BASE) s1 -= ZLIB_BASE;
        s2 += s1;
        if (s2 >= ZLIB_BASE) s2 -= ZLIB_BASE;
        return (s2 << 16) | s1;
    }

    if (buf == NULL) return 1u;

    if (len < 16u) {
        while (len--) {
            s1 += *buf++;
            s2 += s1;
        }
        if (s1 >= ZLIB_BASE) s1 -= ZLIB_BASE;
        s2 %= ZLIB_BASE;
        return (s2 << 16) | s1;
    }

#if BB_ZLIB_NEON
    static const uint8_t k_weights[16] = {
        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1
    };
    const uint8x16_t vw = vld1q_u8(k_weights);
    const uint8x8_t vw_lo = vget_low_u8(vw);
    const uint8x8_t vw_hi = vget_high_u8(vw);

    while (len >= ZLIB_NMAX) {
        len -= ZLIB_NMAX;
        const uint32_t nblocks = ZLIB_NMAX / 16u; /* 347 */
        uint32x4_t vs1 = vdupq_n_u32(0);
        uint32x4_t vs1_prev = vdupq_n_u32(0);
        uint32x4_t vs2 = vdupq_n_u32(0);

        for (uint32_t i = 0; i < nblocks; ++i) {
            const uint8x16_t d = vld1q_u8(buf);
            buf += 16;
            vs1_prev = vaddq_u32(vs1_prev, vs1);
            vs1 = vpadalq_u16(vs1, vpaddlq_u8(d));
            vs2 = vpadalq_u16(vs2, vmull_u8(vget_low_u8(d), vw_lo));
            vs2 = vpadalq_u16(vs2, vmull_u8(vget_high_u8(d), vw_hi));
        }

        const uint64_t block_s1 = (uint64_t)vaddvq_u32(vs1);
        const uint64_t block_prev = (uint64_t)vaddvq_u32(vs1_prev);
        const uint64_t block_s2 = (uint64_t)vaddvq_u32(vs2);
        s2 += (uint64_t)ZLIB_NMAX * s1 + 16u * block_prev + block_s2;
        s1 += block_s1;
        s1 %= ZLIB_BASE;
        s2 %= ZLIB_BASE;
    }

    if (len != 0u) {
        const uint32_t nblocks = len / 16u;
        if (nblocks != 0u) {
            uint32x4_t vs1 = vdupq_n_u32(0);
            uint32x4_t vs1_prev = vdupq_n_u32(0);
            uint32x4_t vs2 = vdupq_n_u32(0);

            for (uint32_t i = 0; i < nblocks; ++i) {
                const uint8x16_t d = vld1q_u8(buf);
                buf += 16;
                vs1_prev = vaddq_u32(vs1_prev, vs1);
                vs1 = vpadalq_u16(vs1, vpaddlq_u8(d));
                vs2 = vpadalq_u16(vs2, vmull_u8(vget_low_u8(d), vw_lo));
                vs2 = vpadalq_u16(vs2, vmull_u8(vget_high_u8(d), vw_hi));
            }

            const uint64_t block_s1 = (uint64_t)vaddvq_u32(vs1);
            const uint64_t block_prev = (uint64_t)vaddvq_u32(vs1_prev);
            const uint64_t block_s2 = (uint64_t)vaddvq_u32(vs2);
            s2 += (uint64_t)(nblocks * 16u) * s1 + 16u * block_prev + block_s2;
            s1 += block_s1;
            len -= nblocks * 16u;
        }
        while (len--) {
            s1 += *buf++;
            s2 += s1;
        }
        s1 %= ZLIB_BASE;
        s2 %= ZLIB_BASE;
    }
#else
    while (len >= ZLIB_NMAX) {
        len -= ZLIB_NMAX;
        uint32_t n = ZLIB_NMAX / 16u;
        do {
            for (int k = 0; k < 16; ++k) {
                s1 += buf[k];
                s2 += s1;
            }
            buf += 16;
        } while (--n);
        s1 %= ZLIB_BASE;
        s2 %= ZLIB_BASE;
    }

    if (len != 0u) {
        while (len >= 16u) {
            len -= 16u;
            for (int k = 0; k < 16; ++k) {
                s1 += buf[k];
                s2 += s1;
            }
            buf += 16;
        }
        while (len--) {
            s1 += *buf++;
            s2 += s1;
        }
        s1 %= ZLIB_BASE;
        s2 %= ZLIB_BASE;
    }
#endif

    return (s2 << 16) | s1;
}

/* Safe overlapping copy for match copies where dst = out + 1 and src = dst - dist. */
static inline uint8_t *zlib_copy_match_overlap(uint8_t *out, uint32_t dist, uint32_t len) {
    uint8_t *dst = out + 1;
    if (dist == 1u) {
        memset(dst, out[0], len);
        return out + len;
    }
    const uint8_t *src = dst - dist;
    if (dist >= len) {
        memcpy(dst, src, len);
        return out + len;
    }
    for (uint32_t i = 0; i < len; ++i) {
        dst[i] = src[i];
    }
    return out + len;
}

/* Exact C equivalent of zlib's inflate_fast at 0x26219d0.
 *
 * Verified z_stream offsets:
 *   0x00 next_in (uint8_t *), 0x08 avail_in (uint32_t)
 *   0x18 next_out (uint8_t *), 0x20 avail_out (uint32_t)
 *   0x30 msg (const char *), 0x38 state (uint8_t *)
 * Verified inflate_state offsets:
 *   0x00 mode (int32_t), 0x34 wsize (uint32_t), 0x38 whave (uint32_t), 0x3c wnext (uint32_t)
 *   0x40 window (uint8_t *), 0x48 hold (uint64_t), 0x50 bits (uint32_t)
 *   0x60 lencode (code *), 0x68 distcode (code *), 0x70 lenbits (uint32_t), 0x74 distbits (uint32_t)
 */
static void inflate_fast_impl(uint8_t *strm, uint32_t start, int notify_mem) {
    uint8_t *state = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x38);
    uint8_t *in = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x00) - 1;
    const uint32_t avail_in = zlib_load_u32(strm + 0x08);
    uint8_t *last = in + (uint32_t)(avail_in - 5u);

    uint8_t *out = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x18) - 1;
    const uint32_t avail_out = zlib_load_u32(strm + 0x20);
    uint8_t *beg = out - (uint32_t)(start - avail_out);
    uint8_t *end = out + (uint32_t)(avail_out - 257u);
#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
    uint8_t *const out_start = out + 1;
    if (notify_mem && avail_out != 0u) {
        runtime_memory_prepare_cpu_write((uintptr_t)out_start, (uint64_t)avail_out);
    }
#else
    (void)notify_mem;
#endif

    const uint32_t wsize = zlib_load_u32(state + 0x34);
    const uint32_t whave = zlib_load_u32(state + 0x38);
    const uint32_t wnext = zlib_load_u32(state + 0x3c);
    uint8_t *window = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x40);
    uint64_t hold = zlib_load_u64(state + 0x48);
    uint32_t bits = zlib_load_u32(state + 0x50);
    const uint8_t *lcode = (const uint8_t *)(uintptr_t)zlib_load_u64(state + 0x60);
    const uint8_t *dcode = (const uint8_t *)(uintptr_t)zlib_load_u64(state + 0x68);
    const uint32_t lmask = (1u << (state[0x70] & 31u)) - 1u;
    const uint32_t dmask = (1u << (state[0x74] & 31u)) - 1u;

    do {
        if (bits < 15u) {
            hold += (uint64_t)(*++in) << bits;
            bits += 8u;
            hold += (uint64_t)(*++in) << bits;
            bits += 8u;
        }
        const uint8_t *entry = lcode + ((size_t)(hold & lmask) << 2);
        uint32_t op = entry[0];
        uint32_t hbits = entry[1];
        uint32_t val = (uint32_t)entry[2] | ((uint32_t)entry[3] << 8);
    dolen:
        hold >>= (hbits & 63u);
        bits -= hbits;
        if (op == 0u) {
            *++out = (uint8_t)val;
        } else if (op & 16u) {
            uint32_t len = val;
            op &= 15u;
            if (op) {
                if (bits < op) {
                    hold += (uint64_t)(*++in) << bits;
                    bits += 8u;
                }
                len += (uint32_t)hold & ((1u << op) - 1u);
                hold >>= op;
                bits -= op;
            }
            if (bits < 15u) {
                hold += (uint64_t)(*++in) << bits;
                bits += 8u;
                hold += (uint64_t)(*++in) << bits;
                bits += 8u;
            }
            entry = dcode + ((size_t)(hold & dmask) << 2);
            op = entry[0];
            hbits = entry[1];
            val = (uint32_t)entry[2] | ((uint32_t)entry[3] << 8);
        dodist:
            hold >>= (hbits & 63u);
            bits -= hbits;
            if (op & 16u) {
                uint32_t dist = val;
                op &= 15u;
                if (bits < op) {
                    hold += (uint64_t)(*++in) << bits;
                    bits += 8u;
                    if (bits < op) {
                        hold += (uint64_t)(*++in) << bits;
                        bits += 8u;
                    }
                }
                dist += (uint32_t)hold & ((1u << op) - 1u);
                hold >>= op;
                bits -= op;

                op = (uint32_t)(out - beg);
                if (dist > op) {
                    op = dist - op;
                    if (op > whave) {
                        zlib_store_u64(strm + 0x30, (uint64_t)(uintptr_t)zlib_msg_dist_back());
                        zlib_store_i32(state + 0x00, ZLIB_MODE_BAD);
                        break;
                    }
                    uint8_t *from = window - 1;
                    if (wnext == 0u) {
                        from += wsize - op;
                        if (op < len) {
                            len -= op;
                            memmove(out + 1, from + 1, op);
                            out += op;
                            out = zlib_copy_match_overlap(out, dist, len);
                        } else {
                            memmove(out + 1, from + 1, len);
                            out += len;
                        }
                    } else if (wnext < op) {
                        from += wsize + wnext - op;
                        op -= wnext;
                        if (op < len) {
                            len -= op;
                            memmove(out + 1, from + 1, op);
                            out += op;
                            from = window - 1;
                            if (wnext < len) {
                                len -= wnext;
                                memmove(out + 1, from + 1, wnext);
                                out += wnext;
                                out = zlib_copy_match_overlap(out, dist, len);
                            } else {
                                memmove(out + 1, from + 1, len);
                                out += len;
                            }
                        } else {
                            memmove(out + 1, from + 1, len);
                            out += len;
                        }
                    } else {
                        from += wnext - op;
                        if (op < len) {
                            len -= op;
                            memmove(out + 1, from + 1, op);
                            out += op;
                            out = zlib_copy_match_overlap(out, dist, len);
                        } else {
                            memmove(out + 1, from + 1, len);
                            out += len;
                        }
                    }
                } else {
                    out = zlib_copy_match_overlap(out, dist, len);
                }
            } else if ((op & 64u) == 0u) {
                const uint32_t sub = val + ((uint32_t)hold & ((1u << op) - 1u));
                entry = dcode + ((size_t)sub << 2);
                op = entry[0];
                hbits = entry[1];
                val = (uint32_t)entry[2] | ((uint32_t)entry[3] << 8);
                goto dodist;
            } else {
                zlib_store_u64(strm + 0x30, (uint64_t)(uintptr_t)zlib_msg_dist_code());
                zlib_store_i32(state + 0x00, ZLIB_MODE_BAD);
                break;
            }
        } else if ((op & 64u) == 0u) {
            const uint32_t sub = val + ((uint32_t)hold & ((1u << op) - 1u));
            entry = lcode + ((size_t)sub << 2);
            op = entry[0];
            hbits = entry[1];
            val = (uint32_t)entry[2] | ((uint32_t)entry[3] << 8);
            goto dolen;
        } else if (op & 32u) {
            zlib_store_i32(state + 0x00, ZLIB_MODE_TYPE);
            break;
        } else {
            zlib_store_u64(strm + 0x30, (uint64_t)(uintptr_t)zlib_msg_lit_code());
            zlib_store_i32(state + 0x00, ZLIB_MODE_BAD);
            break;
        }
    } while (in < last && out < end);

    const uint32_t drop = bits >> 3;
    in -= drop;
    bits -= drop << 3;
    hold &= (1ull << (bits & 63u)) - 1ull;

#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
    if (notify_mem && out + 1 > out_start) {
        runtime_memory_note_cpu_write((uintptr_t)out_start,
                                      (uint64_t)((uintptr_t)(out + 1) - (uintptr_t)out_start));
    }
#endif

    zlib_store_u64(strm + 0x00, (uint64_t)(uintptr_t)(in + 1));
    zlib_store_u64(strm + 0x18, (uint64_t)(uintptr_t)(out + 1));
    zlib_store_u32(strm + 0x08, (uint32_t)((uintptr_t)last - (uintptr_t)in + 5u));
    zlib_store_u32(strm + 0x20, (uint32_t)((uintptr_t)end - (uintptr_t)out + 257u));
    zlib_store_u64(state + 0x48, hold);
    zlib_store_u32(state + 0x50, bits);
}

static void inflate_fast_core(uint8_t *strm, uint32_t start) {
    inflate_fast_impl(strm, start, 1);
}

/* Exact C equivalent of zlib's inflate_table at 0x2069820.
 *
 * Code entry layout (4 bytes): { uint8_t op; uint8_t bits; uint16_t val; }.
 * Uses the guest's pre-adjusted LENS tables (base=B+0x4737a6e, extra=B+0x4737aae) and DISTS
 * tables (base=B+0x4737cf0, extra=B+0x4737d30), ENOUGH_LENS limit 0x5af, and *bits <= 10 check
 * for LENS. */
static int32_t inflate_table_core(int32_t type, const uint16_t *lens, uint32_t codes,
                                  uint8_t **table, uint32_t *bits, uint16_t *work) {
    uint16_t count[16];
    uint16_t offs[16];
    memset(count, 0, sizeof(count));

    for (uint32_t sym = 0; sym < codes; ++sym) {
        count[lens[sym]]++;
    }

    uint32_t root = *bits;
    uint32_t max = 15u;
    while (max >= 1u) {
        if (count[max] != 0u) break;
        --max;
    }
    if (max == 0u) {
        uint8_t *next = *table;
        next[0] = 0x40u;
        next[1] = 0x01u;
        next[2] = 0x00u;
        next[3] = 0x00u;
        next += 4;
        next[0] = 0x40u;
        next[1] = 0x01u;
        next[2] = 0x00u;
        next[3] = 0x00u;
        next += 4;
        *table = next;
        *bits = 1u;
        return 0;
    }

    if (root > max) root = max;
    uint32_t min = 1u;
    while (min < 16u) {
        if (count[min] != 0u) break;
        ++min;
    }
    if (root < min) root = min;

    int32_t left = 1;
    for (uint32_t len = 1u; len <= 15u; ++len) {
        left <<= 1;
        left -= (int32_t)count[len];
        if (left < 0) return -1;
    }
    if (left > 0 && (type == 0 || max != 1u)) return -1;

    offs[1] = 0u;
    for (uint32_t len = 1u; len < 15u; ++len) {
        offs[len + 1u] = (uint16_t)(offs[len] + count[len]);
    }

    for (uint32_t sym = 0; sym < codes; ++sym) {
        const uint16_t l = lens[sym];
        if (l != 0u) {
            work[offs[l]++] = (uint16_t)sym;
        }
    }

    const uint16_t *base = NULL;
    const uint16_t *extra = NULL;
    int32_t end = 0;
    int check_enough = 0;
    if (type == 0) {
        base = work;
        extra = work;
        end = 19;
    } else if (type == 1) {
        if (root > 10u) return 1;
        base = (const uint16_t *)(uintptr_t)(g_zlib_image_base + ZLIB_LBASE_OFFSET);
        extra = (const uint16_t *)(uintptr_t)(g_zlib_image_base + ZLIB_LEXT_OFFSET);
        end = 256;
        check_enough = 1;
    } else {
        base = (const uint16_t *)(uintptr_t)(g_zlib_image_base + ZLIB_DBASE_OFFSET);
        extra = (const uint16_t *)(uintptr_t)(g_zlib_image_base + ZLIB_DEXT_OFFSET);
        end = -1;
    }

    uint32_t huff = 0u;
    uint32_t sym = 0u;
    uint32_t len = min;
    uint8_t *next = *table;
    uint32_t curr = root;
    uint32_t drop = 0u;
    uint32_t low = 0xffffffffu;
    uint32_t used = 1u << root;
    const uint32_t mask = used - 1u;

    for (;;) {
        const uint8_t hbits = (uint8_t)(len - drop);
        const uint16_t ws = work[sym];
        uint8_t op;
        uint16_t val;
        if ((int32_t)ws < end) {
            op = 0u;
            val = ws;
        } else if ((int32_t)ws > end) {
            op = ((const uint8_t *)extra)[(size_t)ws * 2u];
            val = base[ws];
        } else {
            op = 0x60u;
            val = 0u;
        }

        const uint32_t incr = 1u << (len - drop);
        uint32_t fill = 1u << curr;
        const uint32_t idx_base = (huff >> drop) - incr;
        do {
            const uint32_t slot = idx_base + fill;
            uint8_t *entry = next + (size_t)slot * 4u;
            entry[0] = op;
            entry[1] = hbits;
            memcpy(entry + 2, &val, sizeof(val));
            fill -= incr;
        } while (fill != 0u);

        uint32_t incr2 = 1u << (len - 1u);
        while (huff & incr2) {
            incr2 >>= 1;
        }
        if (incr2 != 0u) {
            huff &= incr2 - 1u;
            huff += incr2;
        } else {
            huff = 0u;
        }

        ++sym;
        if (--count[len] == 0u) {
            if (len == max) break;
            len = lens[work[sym]];
        }

        if (len > root && (huff & mask) != low) {
            if (drop == 0u) drop = root;
            next += (size_t)(1u << curr) * 4u;
            curr = len - drop;
            int32_t cleft = 1 << curr;
            while (curr + drop < max) {
                cleft -= (int32_t)count[curr + drop];
                if (cleft <= 0) break;
                ++curr;
                cleft <<= 1;
            }
            used += 1u << curr;
            if (check_enough && used > ZLIB_ENOUGH_LENS_LIMIT) return 1;

            low = huff & mask;
            uint8_t *root_entry = *table + (size_t)low * 4u;
            root_entry[0] = (uint8_t)curr;
            root_entry[1] = (uint8_t)root;
            const uint16_t rel = (uint16_t)(((uint32_t)(uintptr_t)next -
                                             (uint32_t)(uintptr_t)(*table)) >> 2);
            memcpy(root_entry + 2, &rel, sizeof(rel));
        }
    }

    while (huff != 0u) {
        if (drop != 0u && (huff & mask) != low) {
            drop = 0u;
            len = root;
            next = *table;
            curr = root;
        }
        uint8_t *entry = next + (size_t)(huff >> drop) * 4u;
        entry[0] = 0x40u;
        entry[1] = (uint8_t)(len - drop);
        entry[2] = 0x00u;
        entry[3] = 0x00u;

        uint32_t incr2 = 1u << (len - 1u);
        while (huff & incr2) {
            incr2 >>= 1;
        }
        if (incr2 != 0u) {
            huff &= incr2 - 1u;
            huff += incr2;
        } else {
            huff = 0u;
        }
    }

    *table += (size_t)used * 4u;
    *bits = root;
    return 0;
}

#if !BB_ZLIB_HW_CRC32
#include <pthread.h>
static uint32_t g_crc32_tbl[4][256];
static pthread_once_t g_crc32_tbl_once = PTHREAD_ONCE_INIT;

static void crc32_build_tables(void) {
    for (uint32_t n = 0; n < 256u; ++n) {
        uint32_t c = n;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32_tbl[0][n] = c;
    }
    for (uint32_t n = 0; n < 256u; ++n) {
        const uint32_t c0 = g_crc32_tbl[0][n];
        const uint32_t c1 = (c0 >> 8) ^ g_crc32_tbl[0][c0 & 0xffu];
        const uint32_t c2 = (c1 >> 8) ^ g_crc32_tbl[0][c1 & 0xffu];
        const uint32_t c3 = (c2 >> 8) ^ g_crc32_tbl[0][c2 & 0xffu];
        g_crc32_tbl[1][n] = c1;
        g_crc32_tbl[2][n] = c2;
        g_crc32_tbl[3][n] = c3;
    }
}

static void crc32_init_tables(void) {
    pthread_once(&g_crc32_tbl_once, crc32_build_tables);
}
#endif

/* Exact match to guest zlib::crc32 at 0x261e670 (IEEE 0xedb88320 polynomial).
 * Note: returns 0 when buf == NULL, and takes 32-bit unsigned length in edx. */
static uint32_t crc32_core(uint32_t crc, const uint8_t *buf, uint32_t len) {
    if (buf == NULL) return 0u;
    uint32_t c = ~crc;
    if (len == 0u) return ~c;
#if BB_ZLIB_HW_CRC32
    while (len > 0u && (((uintptr_t)buf) & 7u) != 0u) {
        c = __crc32b(c, *buf++);
        --len;
    }
    while (len >= 32u) {
        uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        memcpy(&w0, buf + 0, 8);
        memcpy(&w1, buf + 8, 8);
        memcpy(&w2, buf + 16, 8);
        memcpy(&w3, buf + 24, 8);
        c = __crc32d(c, w0);
        c = __crc32d(c, w1);
        c = __crc32d(c, w2);
        c = __crc32d(c, w3);
        buf += 32;
        len -= 32u;
    }
    while (len >= 8u) {
        uint64_t w = 0;
        memcpy(&w, buf, 8);
        c = __crc32d(c, w);
        buf += 8;
        len -= 8u;
    }
    if (len >= 4u) {
        uint32_t w = 0;
        memcpy(&w, buf, 4);
        c = __crc32w(c, w);
        buf += 4;
        len -= 4u;
    }
    if (len >= 2u) {
        uint16_t w = 0;
        memcpy(&w, buf, 2);
        c = __crc32h(c, w);
        buf += 2;
        len -= 2u;
    }
    if (len != 0u) {
        c = __crc32b(c, *buf);
    }
#else
    crc32_init_tables();
    while (len > 0u && (((uintptr_t)buf) & 3u) != 0u) {
        c = (c >> 8) ^ g_crc32_tbl[0][(c ^ *buf++) & 0xffu];
        --len;
    }
    while (len >= 4u) {
        uint32_t w = 0;
        memcpy(&w, buf, 4);
        c ^= w;
        c = g_crc32_tbl[3][c & 0xffu] ^
            g_crc32_tbl[2][(c >> 8) & 0xffu] ^
            g_crc32_tbl[1][(c >> 16) & 0xffu] ^
            g_crc32_tbl[0][(c >> 24) & 0xffu];
        buf += 4;
        len -= 4u;
    }
    while (len-- > 0u) {
        c = (c >> 8) ^ g_crc32_tbl[0][(c ^ *buf++) & 0xffu];
    }
#endif
    return ~c;
}

static ABI uint64_t native_adler32(uint64_t adler, const uint8_t *buf, uint32_t len) {
    atomic_fetch_add_explicit(&g_adler32_calls, 1u, memory_order_relaxed);
    return adler32_core(adler, buf, len);
}

static void native_adler32_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_adler32_calls, 1u, memory_order_relaxed);
    regs->r[0] = adler32_core(regs->r[7], (const uint8_t *)(uintptr_t)regs->r[6],
                              (uint32_t)regs->r[2]);
    regs->rip = zlib_pop_ret_rc(regs);
}

static ABI void native_inflate_fast(void *strm, uint32_t start) {
    atomic_fetch_add_explicit(&g_inflate_fast_calls, 1u, memory_order_relaxed);
    inflate_fast_core((uint8_t *)strm, start);
}

static void native_inflate_fast_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_inflate_fast_calls, 1u, memory_order_relaxed);
    inflate_fast_core((uint8_t *)(uintptr_t)regs->r[7], (uint32_t)regs->r[6]);
    regs->rip = zlib_pop_ret_rc(regs);
}

static ABI int32_t native_inflate_table(int32_t type, const uint16_t *lens, uint32_t codes,
                                        uint8_t **table, uint32_t *bits, uint16_t *work) {
    atomic_fetch_add_explicit(&g_inflate_table_calls, 1u, memory_order_relaxed);
    return inflate_table_core(type, lens, codes, table, bits, work);
}

static void native_inflate_table_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_inflate_table_calls, 1u, memory_order_relaxed);
    const int32_t ret = inflate_table_core(
        (int32_t)regs->r[7], (const uint16_t *)(uintptr_t)regs->r[6], (uint32_t)regs->r[2],
        (uint8_t **)(uintptr_t)regs->r[1], (uint32_t *)(uintptr_t)regs->r[8],
        (uint16_t *)(uintptr_t)regs->r[9]);
    regs->r[0] = (uint64_t)(uint32_t)ret;
    regs->rip = zlib_pop_ret_rc(regs);
}

/* Exact C equivalent of zlib 1.2.3 inflate at 0x2067ac0 (0x1c72 B).
 *
 * Verified z_stream offsets:
 *   0x00 next_in, 0x08 avail_in, 0x10 total_in, 0x18 next_out, 0x20 avail_out, 0x28 total_out,
 *   0x30 msg, 0x38 state, 0x40 zalloc, 0x50 opaque, 0x58 data_type, 0x60 adler.
 * Verified inflate_state offsets:
 *   0x00 mode, 0x04 last, 0x08 wrap, 0x0c havedict, 0x10 flags, 0x14 dmax, 0x18 check,
 *   0x20 total, 0x28 head, 0x30 wbits, 0x34 wsize, 0x38 whave, 0x3c wnext, 0x40 window,
 *   0x48 hold, 0x50 bits, 0x54 length, 0x58 offset, 0x5c extra, 0x60 lencode, 0x68 distcode,
 *   0x70 lenbits, 0x74 distbits, 0x78 ncode, 0x7c nlen, 0x80 ndist, 0x84 have, 0x88 next,
 *   0x90 lens[320], 0x310 work[288], 0x550 codes[1444].
 * Verified gz_header offsets:
 *   0x00 text, 0x08 time, 0x10 xflags, 0x14 os, 0x18 extra, 0x20 extra_len, 0x24 extra_max,
 *   0x28 name, 0x30 name_max, 0x38 comment, 0x40 comm_max, 0x44 hcrc, 0x48 done. */
static inline uint64_t zlib_swap32(uint64_t q) {
    const uint32_t v = (uint32_t)q;
    return (uint64_t)(((v >> 24) & 0xffu) | ((v >> 8) & 0xff00u) |
                      ((v << 8) & 0xff0000u) | ((v << 24) & 0xff000000u));
}

static inline uint64_t zlib_inf_update_check(int32_t flags, uint64_t check,
                                             const uint8_t *buf, uint32_t len) {
    return flags ? (uint64_t)crc32_core((uint32_t)check, buf, len)
                 : adler32_core(check, buf, len);
}

static int zlib_updatewindow(BbCpu *cpu, uint8_t *strm, uint32_t out) {
    uint8_t *state = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x38);
    uint8_t *window = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x40);
    if (window == NULL) {
        const uint32_t wbits = zlib_load_u32(state + 0x30);
        const uint64_t zalloc_fn = zlib_load_u64(strm + 0x40);
        if (zalloc_fn == 0u) return 1;
        const uint64_t args[3] = {
            zlib_load_u64(strm + 0x50),
            (uint64_t)(1u << (wbits & 31u)),
            1u,
        };
        window = (uint8_t *)(uintptr_t)zlib_call_guest_abi(cpu, (uintptr_t)zalloc_fn, 3, args);
        zlib_store_u64(state + 0x40, (uint64_t)(uintptr_t)window);
        if (window == NULL) return 1;
    }
    uint32_t wsize = zlib_load_u32(state + 0x34);
    if (wsize == 0u) {
        const uint32_t wbits = zlib_load_u32(state + 0x30);
        wsize = 1u << (wbits & 31u);
        zlib_store_u32(state + 0x34, wsize);
        zlib_store_u32(state + 0x3c, 0u);
        zlib_store_u32(state + 0x38, 0u);
    }
    const uint32_t avail_out = zlib_load_u32(strm + 0x20);
    uint8_t *next_out = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x18);
    uint32_t copy = out - avail_out;
#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
    if (copy != 0u) {
        runtime_memory_prepare_cpu_write((uintptr_t)window, (uint64_t)wsize);
    }
#endif
    if (copy >= wsize) {
        memcpy(window, next_out - wsize, wsize);
        zlib_store_u32(state + 0x3c, 0u);
        zlib_store_u32(state + 0x38, wsize);
    } else {
        uint32_t wnext = zlib_load_u32(state + 0x3c);
        uint32_t dist = wsize - wnext;
        if (dist > copy) dist = copy;
        if (dist != 0u) memcpy(window + wnext, next_out - copy, dist);
        copy -= dist;
        if (copy != 0u) {
            memcpy(window, next_out - copy, copy);
            zlib_store_u32(state + 0x3c, copy);
            zlib_store_u32(state + 0x38, wsize);
        } else {
            wnext += dist;
            if (wnext == wsize) wnext = 0u;
            zlib_store_u32(state + 0x3c, wnext);
            uint32_t whave = zlib_load_u32(state + 0x38);
            if (whave < wsize) {
                whave += dist;
                zlib_store_u32(state + 0x38, whave);
            }
        }
    }
#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
    if (out != avail_out) {
        runtime_memory_note_cpu_write((uintptr_t)window, (uint64_t)wsize);
    }
#endif
    return 0;
}

static int32_t inflate_core(BbCpu *cpu, uint8_t *strm, int32_t flush) {
    static const uint16_t k_order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };
    if (strm == NULL) return ZLIB_STREAM_ERROR;
    uint8_t *state = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x38);
    if (state == NULL) return ZLIB_STREAM_ERROR;
    uint8_t *put = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x18);
    if (put == NULL) return ZLIB_STREAM_ERROR;
    uint8_t *next = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x00);
    if (next == NULL && zlib_load_u32(strm + 0x08) != 0u) return ZLIB_STREAM_ERROR;

    int32_t mode = zlib_load_i32(state + 0x00);
    if (mode == ZLIB_MODE_TYPE) {
        mode = ZLIB_MODE_TYPEDO;
        zlib_store_i32(state + 0x00, mode);
    }

    uint32_t have = zlib_load_u32(strm + 0x08);
    uint32_t left = zlib_load_u32(strm + 0x20);
    const uint32_t in_orig = have;
    const uint32_t out_orig = left;
    uint32_t out_check = left;
    uint64_t hold = zlib_load_u64(state + 0x48);
    uint32_t bits = zlib_load_u32(state + 0x50);
    int32_t ret = ZLIB_OK;

#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
    uint8_t *const out_start = put;
    if (left != 0u) {
        runtime_memory_prepare_cpu_write((uintptr_t)out_start, (uint64_t)left);
    }
#endif

#define INF_PULLBYTE()                                      \
    do {                                                    \
        if (have == 0u) goto inf_leave;                     \
        --have;                                             \
        hold += (uint64_t)(*next++) << (bits & 63u);        \
        bits += 8u;                                         \
    } while (0)

#define INF_NEEDBITS(n)                                     \
    do {                                                    \
        while (bits < (uint32_t)(n)) {                      \
            INF_PULLBYTE();                                 \
        }                                                   \
    } while (0)

#define INF_DROPBITS(n)                                     \
    do {                                                    \
        hold >>= ((uint32_t)(n) & 63u);                     \
        bits -= (uint32_t)(n);                              \
    } while (0)

#define INF_INITBITS()                                      \
    do {                                                    \
        hold = 0u;                                          \
        bits = 0u;                                          \
    } while (0)

#define INF_BYTEBITS()                                      \
    do {                                                    \
        const uint32_t _b = bits & 7u;                      \
        hold >>= _b;                                        \
        bits -= _b;                                         \
    } while (0)

#define INF_CRC2(chk, val)                                  \
    do {                                                    \
        uint8_t _hb[2] = {(uint8_t)(val), (uint8_t)((val) >> 8)}; \
        (chk) = (uint64_t)crc32_core((uint32_t)(chk), _hb, 2u); \
    } while (0)

#define INF_CRC4(chk, val)                                  \
    do {                                                    \
        uint8_t _hb[4] = {(uint8_t)(val), (uint8_t)((val) >> 8), \
                          (uint8_t)((val) >> 16), (uint8_t)((val) >> 24)}; \
        (chk) = (uint64_t)crc32_core((uint32_t)(chk), _hb, 4u); \
    } while (0)

#define INF_SET_MODE(m)                                     \
    do {                                                    \
        mode = (m);                                         \
        zlib_store_i32(state + 0x00, mode);                 \
    } while (0)

#define INF_BAD(off, fallback)                              \
    do {                                                    \
        zlib_store_u64(strm + 0x30,                         \
                       (uint64_t)(uintptr_t)zlib_inf_msg((off), (fallback))); \
        INF_SET_MODE(ZLIB_MODE_BAD);                        \
    } while (0)

#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
    uint32_t rt_iter = 0u;
    bb_rt_heartbeat_current();
#endif
    for (;;) {
#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
        if ((++rt_iter & 0xffu) == 0u) bb_rt_heartbeat_current();
#endif
        switch (mode) {
        case ZLIB_MODE_HEAD: {
            const int32_t wrap = zlib_load_i32(state + 0x08);
            if (wrap == 0) {
                INF_SET_MODE(ZLIB_MODE_TYPEDO);
                break;
            }
            INF_NEEDBITS(16);
            if ((wrap & 2) && hold == 0x8b1fu) {
                uint64_t chk = (uint64_t)crc32_core(0u, NULL, 0u);
                INF_CRC2(chk, hold);
                zlib_store_u64(state + 0x18, chk);
                INF_INITBITS();
                INF_SET_MODE(ZLIB_MODE_FLAGS);
                break;
            }
            zlib_store_i32(state + 0x10, 0);
            uint8_t *head = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x28);
            if (head != NULL) zlib_store_i32(head + 0x48, -1);
            if (!(wrap & 1) ||
                ((((uint32_t)(hold & 0xffu) << 8) + ((uint32_t)(hold >> 8) & 0xffu)) % 31u) != 0u) {
                INF_BAD(ZLIB_INF_MSG_HDR_CHECK, "incorrect header check");
                break;
            }
            if ((hold & 0x0fu) != 8u) {
                INF_BAD(ZLIB_INF_MSG_METHOD, "unknown compression method");
                break;
            }
            INF_DROPBITS(4);
            const uint32_t len = ((uint32_t)hold & 0x0fu) + 8u;
            if (len > zlib_load_u32(state + 0x30)) {
                INF_BAD(ZLIB_INF_MSG_WBITS, "invalid window size");
                break;
            }
            zlib_store_u32(state + 0x14, 1u << (len & 31u));
            const uint64_t chk = adler32_core(0u, NULL, 0u);
            zlib_store_u64(state + 0x18, chk);
            zlib_store_u64(strm + 0x60, chk);
            INF_SET_MODE((hold & 0x200u) ? ZLIB_MODE_DICTID : ZLIB_MODE_TYPE);
            INF_INITBITS();
            break;
        }
        case ZLIB_MODE_FLAGS: {
            INF_NEEDBITS(16);
            const int32_t flags = (int32_t)(uint32_t)hold;
            zlib_store_i32(state + 0x10, flags);
            if ((flags & 0xff) != 8) {
                INF_BAD(ZLIB_INF_MSG_METHOD, "unknown compression method");
                break;
            }
            if (flags & 0xe000) {
                INF_BAD(ZLIB_INF_MSG_FLAGS, "unknown header flags set");
                break;
            }
            uint8_t *head = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x28);
            if (head != NULL) zlib_store_i32(head + 0x00, (flags >> 8) & 1);
            if (flags & 0x0200) {
                uint64_t chk = zlib_load_u64(state + 0x18);
                INF_CRC2(chk, hold);
                zlib_store_u64(state + 0x18, chk);
            }
            INF_INITBITS();
            INF_SET_MODE(ZLIB_MODE_TIME);
        } /* fallthrough */
        case ZLIB_MODE_TIME: {
            INF_NEEDBITS(32);
            uint8_t *head = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x28);
            if (head != NULL) zlib_store_u64(head + 0x08, hold);
            if (zlib_load_i32(state + 0x10) & 0x0200) {
                uint64_t chk = zlib_load_u64(state + 0x18);
                INF_CRC4(chk, hold);
                zlib_store_u64(state + 0x18, chk);
            }
            INF_INITBITS();
            INF_SET_MODE(ZLIB_MODE_OS);
        } /* fallthrough */
        case ZLIB_MODE_OS: {
            INF_NEEDBITS(16);
            uint8_t *head = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x28);
            if (head != NULL) {
                zlib_store_i32(head + 0x10, (int32_t)(hold & 0xffu));
                zlib_store_i32(head + 0x14, (int32_t)((hold >> 8) & 0xffu));
            }
            if (zlib_load_i32(state + 0x10) & 0x0200) {
                uint64_t chk = zlib_load_u64(state + 0x18);
                INF_CRC2(chk, hold);
                zlib_store_u64(state + 0x18, chk);
            }
            INF_INITBITS();
            INF_SET_MODE(ZLIB_MODE_EXLEN);
        } /* fallthrough */
        case ZLIB_MODE_EXLEN: {
            const int32_t flags = zlib_load_i32(state + 0x10);
            uint8_t *head = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x28);
            if (flags & 0x0400) {
                INF_NEEDBITS(16);
                const uint32_t exlen = (uint32_t)(hold & 0xffffu);
                zlib_store_u32(state + 0x54, exlen);
                if (head != NULL) zlib_store_u32(head + 0x20, exlen);
                if (flags & 0x0200) {
                    uint64_t chk = zlib_load_u64(state + 0x18);
                    INF_CRC2(chk, hold);
                    zlib_store_u64(state + 0x18, chk);
                }
                INF_INITBITS();
            } else if (head != NULL) {
                zlib_store_u64(head + 0x18, 0u);
            }
            INF_SET_MODE(ZLIB_MODE_EXTRA);
        } /* fallthrough */
        case ZLIB_MODE_EXTRA: {
            const int32_t flags = zlib_load_i32(state + 0x10);
            if (flags & 0x0400) {
                uint32_t len = zlib_load_u32(state + 0x54);
                uint32_t copy = len > have ? have : len;
                if (copy != 0u) {
                    uint8_t *head = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x28);
                    if (head != NULL) {
                        uint8_t *extra = (uint8_t *)(uintptr_t)zlib_load_u64(head + 0x18);
                        if (extra != NULL) {
                            const uint32_t extra_len = zlib_load_u32(head + 0x20);
                            const uint32_t extra_max = zlib_load_u32(head + 0x24);
                            const uint32_t off = extra_len - len;
                            const uint32_t n = (off + copy > extra_max) ? (extra_max - off) : copy;
                            memcpy(extra + off, next, n);
                        }
                    }
                    if (flags & 0x0200) {
                        const uint64_t chk = (uint64_t)crc32_core(
                            (uint32_t)zlib_load_u64(state + 0x18), next, copy);
                        zlib_store_u64(state + 0x18, chk);
                    }
                    have -= copy;
                    next += copy;
                    len -= copy;
                    zlib_store_u32(state + 0x54, len);
                }
                if (len != 0u) goto inf_leave;
            }
            zlib_store_u32(state + 0x54, 0u);
            INF_SET_MODE(ZLIB_MODE_NAME);
        } /* fallthrough */
        case ZLIB_MODE_NAME: {
            const int32_t flags = zlib_load_i32(state + 0x10);
            uint8_t *head = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x28);
            if (flags & 0x0800) {
                if (have == 0u) goto inf_leave;
                uint32_t copy = 0u;
                uint32_t len = zlib_load_u32(state + 0x54);
                uint8_t ch = 0u;
                do {
                    ch = next[copy++];
                    if (head != NULL) {
                        uint8_t *name = (uint8_t *)(uintptr_t)zlib_load_u64(head + 0x28);
                        if (name != NULL && len < zlib_load_u32(head + 0x30)) {
                            name[len++] = ch;
                        }
                    }
                } while (ch != 0u && copy < have);
                zlib_store_u32(state + 0x54, len);
                if (flags & 0x0200) {
                    const uint64_t chk = (uint64_t)crc32_core(
                        (uint32_t)zlib_load_u64(state + 0x18), next, copy);
                    zlib_store_u64(state + 0x18, chk);
                }
                have -= copy;
                next += copy;
                if (ch != 0u) goto inf_leave;
            } else if (head != NULL) {
                zlib_store_u64(head + 0x28, 0u);
            }
            zlib_store_u32(state + 0x54, 0u);
            INF_SET_MODE(ZLIB_MODE_COMMENT);
        } /* fallthrough */
        case ZLIB_MODE_COMMENT: {
            const int32_t flags = zlib_load_i32(state + 0x10);
            uint8_t *head = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x28);
            if (flags & 0x1000) {
                if (have == 0u) goto inf_leave;
                uint32_t copy = 0u;
                uint32_t len = zlib_load_u32(state + 0x54);
                uint8_t ch = 0u;
                do {
                    ch = next[copy++];
                    if (head != NULL) {
                        uint8_t *comm = (uint8_t *)(uintptr_t)zlib_load_u64(head + 0x38);
                        if (comm != NULL && len < zlib_load_u32(head + 0x40)) {
                            comm[len++] = ch;
                        }
                    }
                } while (ch != 0u && copy < have);
                zlib_store_u32(state + 0x54, len);
                if (flags & 0x0200) {
                    const uint64_t chk = (uint64_t)crc32_core(
                        (uint32_t)zlib_load_u64(state + 0x18), next, copy);
                    zlib_store_u64(state + 0x18, chk);
                }
                have -= copy;
                next += copy;
                if (ch != 0u) goto inf_leave;
            } else if (head != NULL) {
                zlib_store_u64(head + 0x38, 0u);
            }
            INF_SET_MODE(ZLIB_MODE_HCRC);
        } /* fallthrough */
        case ZLIB_MODE_HCRC: {
            const int32_t flags = zlib_load_i32(state + 0x10);
            if (flags & 0x0200) {
                INF_NEEDBITS(16);
                if ((uint32_t)(hold & 0xffffu) != (uint32_t)(zlib_load_u64(state + 0x18) & 0xffffu)) {
                    INF_BAD(ZLIB_INF_MSG_HCRC, "header crc mismatch");
                    break;
                }
                INF_INITBITS();
            }
            uint8_t *head = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x28);
            if (head != NULL) {
                zlib_store_i32(head + 0x44, (flags >> 9) & 1);
                zlib_store_i32(head + 0x48, 1);
            }
            const uint64_t chk = (uint64_t)crc32_core(0u, NULL, 0u);
            zlib_store_u64(state + 0x18, chk);
            zlib_store_u64(strm + 0x60, chk);
            INF_SET_MODE(ZLIB_MODE_TYPE);
            break;
        }
        case ZLIB_MODE_DICTID: {
            INF_NEEDBITS(32);
            const uint64_t dict = zlib_swap32(hold);
            zlib_store_u64(state + 0x18, dict);
            zlib_store_u64(strm + 0x60, dict);
            INF_INITBITS();
            INF_SET_MODE(ZLIB_MODE_DICT);
        } /* fallthrough */
        case ZLIB_MODE_DICT: {
            if (zlib_load_i32(state + 0x0c) == 0) {
                zlib_store_u64(strm + 0x18, (uint64_t)(uintptr_t)put);
                zlib_store_u32(strm + 0x20, left);
                zlib_store_u64(strm + 0x00, (uint64_t)(uintptr_t)next);
                zlib_store_u32(strm + 0x08, have);
                zlib_store_u64(state + 0x48, hold);
                zlib_store_u32(state + 0x50, bits);
#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
                if (put > out_start) {
                    runtime_memory_note_cpu_write((uintptr_t)out_start,
                                                  (uint64_t)((uintptr_t)put - (uintptr_t)out_start));
                }
#endif
                return ZLIB_NEED_DICT;
            }
            const uint64_t chk = adler32_core(0u, NULL, 0u);
            zlib_store_u64(state + 0x18, chk);
            zlib_store_u64(strm + 0x60, chk);
            INF_SET_MODE(ZLIB_MODE_TYPE);
        } /* fallthrough */
        case ZLIB_MODE_TYPE: {
            if (flush == ZLIB_BLOCK) goto inf_leave;
        } /* fallthrough */
        case ZLIB_MODE_TYPEDO: {
            if (zlib_load_i32(state + 0x04) != 0) {
                INF_BYTEBITS();
                INF_SET_MODE(ZLIB_MODE_CHECK);
                break;
            }
            INF_NEEDBITS(3);
            zlib_store_i32(state + 0x04, (int32_t)(hold & 1u));
            INF_DROPBITS(1);
            switch ((uint32_t)hold & 3u) {
            case 0u:
                INF_SET_MODE(ZLIB_MODE_STORED);
                break;
            case 1u:
                zlib_store_u64(state + 0x60,
                               (uint64_t)(uintptr_t)(g_zlib_image_base + ZLIB_LENFIX_OFFSET));
                zlib_store_u32(state + 0x70, 9u);
                zlib_store_u64(state + 0x68,
                               (uint64_t)(uintptr_t)(g_zlib_image_base + ZLIB_DISTFIX_OFFSET));
                zlib_store_u32(state + 0x74, 5u);
                INF_SET_MODE(ZLIB_MODE_LEN);
                break;
            case 2u:
                INF_SET_MODE(ZLIB_MODE_TABLE);
                break;
            default:
                INF_BAD(ZLIB_INF_MSG_BLK_TYPE, "invalid block type");
                break;
            }
            INF_DROPBITS(2);
            break;
        }
        case ZLIB_MODE_STORED: {
            INF_BYTEBITS();
            INF_NEEDBITS(32);
            if ((hold & 0xffffu) != (((hold >> 16) ^ 0xffffu) & 0xffffu)) {
                INF_BAD(ZLIB_INF_MSG_STORED_LEN, "invalid stored block lengths");
                break;
            }
            zlib_store_u32(state + 0x54, (uint32_t)(hold & 0xffffu));
            INF_INITBITS();
            INF_SET_MODE(ZLIB_MODE_COPY);
        } /* fallthrough */
        case ZLIB_MODE_COPY: {
            uint32_t copy = zlib_load_u32(state + 0x54);
            if (copy != 0u) {
                if (copy > have) copy = have;
                if (copy > left) copy = left;
                if (copy == 0u) goto inf_leave;
                memcpy(put, next, copy);
                have -= copy;
                next += copy;
                left -= copy;
                put += copy;
                zlib_store_u32(state + 0x54, zlib_load_u32(state + 0x54) - copy);
                break;
            }
            INF_SET_MODE(ZLIB_MODE_TYPE);
            break;
        }
        case ZLIB_MODE_TABLE: {
            INF_NEEDBITS(14);
            const uint32_t nlen = ((uint32_t)hold & 0x1fu) + 257u;
            INF_DROPBITS(5);
            const uint32_t ndist = ((uint32_t)hold & 0x1fu) + 1u;
            INF_DROPBITS(5);
            const uint32_t ncode = ((uint32_t)hold & 0x0fu) + 4u;
            INF_DROPBITS(4);
            zlib_store_u32(state + 0x7c, nlen);
            zlib_store_u32(state + 0x80, ndist);
            zlib_store_u32(state + 0x78, ncode);
            if (nlen > 286u || ndist > 30u) {
                INF_BAD(ZLIB_INF_MSG_TOO_MANY, "too many length or distance symbols");
                break;
            }
            zlib_store_u32(state + 0x84, 0u);
            INF_SET_MODE(ZLIB_MODE_LENLENS);
        } /* fallthrough */
        case ZLIB_MODE_LENLENS: {
            const uint32_t ncode = zlib_load_u32(state + 0x78);
            uint32_t idx = zlib_load_u32(state + 0x84);
            uint16_t *lens = (uint16_t *)(state + 0x90);
            while (idx < ncode) {
                INF_NEEDBITS(3);
                lens[k_order[idx++]] = (uint16_t)(hold & 7u);
                zlib_store_u32(state + 0x84, idx);
                INF_DROPBITS(3);
            }
            while (idx < 19u) {
                lens[k_order[idx++]] = 0u;
                zlib_store_u32(state + 0x84, idx);
            }
            uint8_t *codes = state + 0x550;
            uint8_t *tbl_next = codes;
            uint32_t lenbits = 7u;
            zlib_store_u64(state + 0x88, (uint64_t)(uintptr_t)codes);
            zlib_store_u64(state + 0x60, (uint64_t)(uintptr_t)codes);
            zlib_store_u32(state + 0x70, lenbits);
            ret = inflate_table_core(0 /* CODES */, lens, 19u, &tbl_next, &lenbits,
                                     (uint16_t *)(state + 0x310));
            zlib_store_u64(state + 0x88, (uint64_t)(uintptr_t)tbl_next);
            zlib_store_u32(state + 0x70, lenbits);
            if (ret != 0) {
                INF_BAD(ZLIB_INF_MSG_CODE_LENS, "invalid code lengths set");
                break;
            }
            zlib_store_u32(state + 0x84, 0u);
            INF_SET_MODE(ZLIB_MODE_CODELENS);
        } /* fallthrough */
        case ZLIB_MODE_CODELENS: {
            const uint32_t nlen = zlib_load_u32(state + 0x7c);
            const uint32_t ndist = zlib_load_u32(state + 0x80);
            const uint32_t total = nlen + ndist;
            uint16_t *lens = (uint16_t *)(state + 0x90);
            const uint8_t *lcode = (const uint8_t *)(uintptr_t)zlib_load_u64(state + 0x60);
            const uint32_t lmask = (1u << (state[0x70] & 31u)) - 1u;
            uint32_t idx = zlib_load_u32(state + 0x84);
            while (idx < total) {
                uint8_t op_b = 0u, hbits = 0u;
                uint16_t val = 0u;
                for (;;) {
                    const uint8_t *e = lcode + ((size_t)(hold & lmask) << 2);
                    op_b = e[0];
                    hbits = e[1];
                    val = zlib_load_u16(e + 2);
                    if (hbits <= bits) break;
                    INF_PULLBYTE();
                }
                (void)op_b;
                if (val < 16u) {
                    INF_NEEDBITS(hbits);
                    INF_DROPBITS(hbits);
                    lens[idx++] = val;
                    zlib_store_u32(state + 0x84, idx);
                } else {
                    uint32_t len = 0u, copy = 0u;
                    if (val == 16u) {
                        INF_NEEDBITS(hbits + 2u);
                        INF_DROPBITS(hbits);
                        if (idx == 0u) {
                            INF_BAD(ZLIB_INF_MSG_REPEAT, "invalid bit length repeat");
                            break;
                        }
                        len = lens[idx - 1u];
                        copy = 3u + ((uint32_t)hold & 3u);
                        INF_DROPBITS(2);
                    } else if (val == 17u) {
                        INF_NEEDBITS(hbits + 3u);
                        INF_DROPBITS(hbits);
                        len = 0u;
                        copy = 3u + ((uint32_t)hold & 7u);
                        INF_DROPBITS(3);
                    } else {
                        INF_NEEDBITS(hbits + 7u);
                        INF_DROPBITS(hbits);
                        len = 0u;
                        copy = 11u + ((uint32_t)hold & 127u);
                        INF_DROPBITS(7);
                    }
                    if (idx + copy > total) {
                        INF_BAD(ZLIB_INF_MSG_REPEAT, "invalid bit length repeat");
                        break;
                    }
                    while (copy-- != 0u) {
                        lens[idx++] = (uint16_t)len;
                    }
                    zlib_store_u32(state + 0x84, idx);
                }
            }
            if (mode == ZLIB_MODE_BAD) break;
            uint8_t *codes = state + 0x550;
            uint8_t *tbl_next = codes;
            uint32_t lenbits = 9u;
            zlib_store_u64(state + 0x88, (uint64_t)(uintptr_t)codes);
            zlib_store_u64(state + 0x60, (uint64_t)(uintptr_t)codes);
            zlib_store_u32(state + 0x70, lenbits);
            ret = inflate_table_core(1 /* LENS */, lens, nlen, &tbl_next, &lenbits,
                                     (uint16_t *)(state + 0x310));
            zlib_store_u64(state + 0x88, (uint64_t)(uintptr_t)tbl_next);
            zlib_store_u32(state + 0x70, lenbits);
            if (ret != 0) {
                INF_BAD(ZLIB_INF_MSG_LIT_LENS, "invalid literal/lengths set");
                break;
            }
            uint32_t distbits = 6u;
            zlib_store_u64(state + 0x68, (uint64_t)(uintptr_t)tbl_next);
            zlib_store_u32(state + 0x74, distbits);
            ret = inflate_table_core(2 /* DISTS */, lens + nlen, ndist, &tbl_next, &distbits,
                                     (uint16_t *)(state + 0x310));
            zlib_store_u64(state + 0x88, (uint64_t)(uintptr_t)tbl_next);
            zlib_store_u32(state + 0x74, distbits);
            if (ret != 0) {
                INF_BAD(ZLIB_INF_MSG_DIST_SET, "invalid distances set");
                break;
            }
            INF_SET_MODE(ZLIB_MODE_LEN);
        } /* fallthrough */
        case ZLIB_MODE_LEN: {
            if (have >= 6u && left >= 258u) {
                zlib_store_u64(strm + 0x18, (uint64_t)(uintptr_t)put);
                zlib_store_u32(strm + 0x20, left);
                zlib_store_u64(strm + 0x00, (uint64_t)(uintptr_t)next);
                zlib_store_u32(strm + 0x08, have);
                zlib_store_u64(state + 0x48, hold);
                zlib_store_u32(state + 0x50, bits);
                inflate_fast_impl(strm, out_check, 0);
                put = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x18);
                left = zlib_load_u32(strm + 0x20);
                next = (uint8_t *)(uintptr_t)zlib_load_u64(strm + 0x00);
                have = zlib_load_u32(strm + 0x08);
                hold = zlib_load_u64(state + 0x48);
                bits = zlib_load_u32(state + 0x50);
                mode = zlib_load_i32(state + 0x00);
                break;
            }
            const uint8_t *lcode = (const uint8_t *)(uintptr_t)zlib_load_u64(state + 0x60);
            const uint32_t lmask = (1u << (state[0x70] & 31u)) - 1u;
            uint8_t op = 0u, hbits = 0u;
            uint16_t val = 0u;
            for (;;) {
                const uint8_t *e = lcode + ((size_t)(hold & lmask) << 2);
                op = e[0];
                hbits = e[1];
                val = zlib_load_u16(e + 2);
                if (hbits <= bits) break;
                INF_PULLBYTE();
            }
            if (op != 0u && (op & 0xf0u) == 0u) {
                const uint32_t last_bits = hbits;
                const uint32_t last_op = op;
                const uint32_t last_val = val;
                for (;;) {
                    const uint32_t sub =
                        last_val + (((uint32_t)hold & ((1u << (last_bits + last_op)) - 1u)) >> last_bits);
                    const uint8_t *e = lcode + ((size_t)sub << 2);
                    op = e[0];
                    hbits = e[1];
                    val = zlib_load_u16(e + 2);
                    if (last_bits + hbits <= bits) break;
                    INF_PULLBYTE();
                }
                INF_DROPBITS(last_bits);
            }
            INF_DROPBITS(hbits);
            zlib_store_u32(state + 0x54, val);
            if (op == 0u) {
                INF_SET_MODE(ZLIB_MODE_LIT);
                break;
            }
            if (op & 32u) {
                INF_SET_MODE(ZLIB_MODE_TYPE);
                break;
            }
            if (op & 64u) {
                INF_BAD(ZLIB_INF_MSG_LIT_CODE, "invalid literal/length code");
                break;
            }
            zlib_store_u32(state + 0x5c, op & 15u);
            INF_SET_MODE(ZLIB_MODE_LENEXT);
        } /* fallthrough */
        case ZLIB_MODE_LENEXT: {
            const uint32_t extra = zlib_load_u32(state + 0x5c);
            if (extra != 0u) {
                INF_NEEDBITS(extra);
                const uint32_t len = zlib_load_u32(state + 0x54) +
                                     ((uint32_t)hold & ((1u << extra) - 1u));
                zlib_store_u32(state + 0x54, len);
                INF_DROPBITS(extra);
            }
            INF_SET_MODE(ZLIB_MODE_DIST);
        } /* fallthrough */
        case ZLIB_MODE_DIST: {
            const uint8_t *dcode = (const uint8_t *)(uintptr_t)zlib_load_u64(state + 0x68);
            const uint32_t dmask = (1u << (state[0x74] & 31u)) - 1u;
            uint8_t op = 0u, hbits = 0u;
            uint16_t val = 0u;
            for (;;) {
                const uint8_t *e = dcode + ((size_t)(hold & dmask) << 2);
                op = e[0];
                hbits = e[1];
                val = zlib_load_u16(e + 2);
                if (hbits <= bits) break;
                INF_PULLBYTE();
            }
            if ((op & 0xf0u) == 0u) {
                const uint32_t last_bits = hbits;
                const uint32_t last_op = op;
                const uint32_t last_val = val;
                for (;;) {
                    const uint32_t sub =
                        last_val + (((uint32_t)hold & ((1u << (last_bits + last_op)) - 1u)) >> last_bits);
                    const uint8_t *e = dcode + ((size_t)sub << 2);
                    op = e[0];
                    hbits = e[1];
                    val = zlib_load_u16(e + 2);
                    if (last_bits + hbits <= bits) break;
                    INF_PULLBYTE();
                }
                INF_DROPBITS(last_bits);
            }
            INF_DROPBITS(hbits);
            if (op & 64u) {
                INF_BAD(ZLIB_INF_MSG_DIST_CODE, "invalid distance code");
                break;
            }
            zlib_store_u32(state + 0x58, val);
            zlib_store_u32(state + 0x5c, op & 15u);
            INF_SET_MODE(ZLIB_MODE_DISTEXT);
        } /* fallthrough */
        case ZLIB_MODE_DISTEXT: {
            const uint32_t extra = zlib_load_u32(state + 0x5c);
            uint32_t offset = zlib_load_u32(state + 0x58);
            if (extra != 0u) {
                INF_NEEDBITS(extra);
                offset += (uint32_t)hold & ((1u << extra) - 1u);
                zlib_store_u32(state + 0x58, offset);
                INF_DROPBITS(extra);
            }
            if (offset > zlib_load_u32(state + 0x38) + (out_check - left)) {
                INF_BAD(ZLIB_INF_MSG_DIST_BACK, "invalid distance too far back");
                break;
            }
            INF_SET_MODE(ZLIB_MODE_MATCH);
        } /* fallthrough */
        case ZLIB_MODE_MATCH: {
            if (left == 0u) goto inf_leave;
            uint32_t copy = out_check - left;
            const uint32_t offset = zlib_load_u32(state + 0x58);
            uint32_t len = zlib_load_u32(state + 0x54);
            const uint8_t *from = NULL;
            if (offset > copy) {
                copy = offset - copy;
                const uint32_t wnext = zlib_load_u32(state + 0x3c);
                uint8_t *window = (uint8_t *)(uintptr_t)zlib_load_u64(state + 0x40);
                if (copy > wnext) {
                    copy -= wnext;
                    from = window + (zlib_load_u32(state + 0x34) - copy);
                } else {
                    from = window + (wnext - copy);
                }
                if (copy > len) copy = len;
            } else {
                from = put - offset;
                copy = len;
            }
            if (copy > left) copy = left;
            left -= copy;
            len -= copy;
            zlib_store_u32(state + 0x54, len);
            for (uint32_t i = 0u; i < copy; ++i) {
                put[i] = from[i];
            }
            put += copy;
            if (len == 0u) INF_SET_MODE(ZLIB_MODE_LEN);
            break;
        }
        case ZLIB_MODE_LIT: {
            if (left == 0u) goto inf_leave;
            *put++ = (uint8_t)zlib_load_u32(state + 0x54);
            --left;
            INF_SET_MODE(ZLIB_MODE_LEN);
            break;
        }
        case ZLIB_MODE_CHECK: {
            if (zlib_load_i32(state + 0x08) != 0) {
                INF_NEEDBITS(32);
                const uint32_t produced = out_check - left;
                zlib_store_u64(strm + 0x28, zlib_load_u64(strm + 0x28) + produced);
                zlib_store_u64(state + 0x20, zlib_load_u64(state + 0x20) + produced);
                const int32_t flags = zlib_load_i32(state + 0x10);
                if (produced != 0u) {
                    const uint64_t chk = zlib_inf_update_check(
                        flags, zlib_load_u64(state + 0x18), put - produced, produced);
                    zlib_store_u64(state + 0x18, chk);
                    zlib_store_u64(strm + 0x60, chk);
                }
                out_check = left;
                const uint64_t expected = flags ? hold : zlib_swap32(hold);
                if (expected != zlib_load_u64(state + 0x18)) {
                    INF_BAD(ZLIB_INF_MSG_DATA_CHECK, "incorrect data check");
                    break;
                }
                INF_INITBITS();
            }
            INF_SET_MODE(ZLIB_MODE_LENGTH);
        } /* fallthrough */
        case ZLIB_MODE_LENGTH: {
            if (zlib_load_i32(state + 0x08) != 0 && zlib_load_i32(state + 0x10) != 0) {
                INF_NEEDBITS(32);
                if (hold != (uint64_t)zlib_load_u32(state + 0x20)) {
                    INF_BAD(ZLIB_INF_MSG_LEN_CHECK, "incorrect length check");
                    break;
                }
                INF_INITBITS();
            }
            INF_SET_MODE(ZLIB_MODE_DONE);
        } /* fallthrough */
        case ZLIB_MODE_DONE:
            ret = ZLIB_STREAM_END;
            goto inf_leave;
        case ZLIB_MODE_BAD:
            ret = ZLIB_DATA_ERROR;
            goto inf_leave;
        case ZLIB_MODE_MEM:
            return ZLIB_MEM_ERROR;
        default:
            return ZLIB_STREAM_ERROR;
        }
    }

inf_leave:
    zlib_store_u64(strm + 0x18, (uint64_t)(uintptr_t)put);
    zlib_store_u32(strm + 0x20, left);
    zlib_store_u64(strm + 0x00, (uint64_t)(uintptr_t)next);
    zlib_store_u32(strm + 0x08, have);
    zlib_store_u64(state + 0x48, hold);
    zlib_store_u32(state + 0x50, bits);

    if (zlib_load_u32(state + 0x34) != 0u ||
        (mode <= ZLIB_MODE_LIT && left != out_check)) {
        if (zlib_updatewindow(cpu, strm, out_check) != 0) {
            INF_SET_MODE(ZLIB_MODE_MEM);
#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
            if (put > out_start) {
                runtime_memory_note_cpu_write((uintptr_t)out_start,
                                              (uint64_t)((uintptr_t)put - (uintptr_t)out_start));
            }
#endif
            return ZLIB_MEM_ERROR;
        }
    }

    const uint32_t in_consumed = in_orig - have;
    const uint32_t out_produced = out_check - left;
    zlib_store_u64(strm + 0x10, zlib_load_u64(strm + 0x10) + in_consumed);
    zlib_store_u64(strm + 0x28, zlib_load_u64(strm + 0x28) + out_produced);
    zlib_store_u64(state + 0x20, zlib_load_u64(state + 0x20) + out_produced);
    if (zlib_load_i32(state + 0x08) != 0 && out_produced != 0u) {
        const uint64_t chk = zlib_inf_update_check(
            zlib_load_i32(state + 0x10), zlib_load_u64(state + 0x18),
            put - out_produced, out_produced);
        zlib_store_u64(state + 0x18, chk);
        zlib_store_u64(strm + 0x60, chk);
    }

#ifndef BB_ZLIB_NATIVE_TEST_EXPORTS
    if (put > out_start) {
        runtime_memory_note_cpu_write((uintptr_t)out_start,
                                      (uint64_t)((uintptr_t)put - (uintptr_t)out_start));
    }
#endif

    const int32_t data_type = (int32_t)bits +
                              (zlib_load_i32(state + 0x04) != 0 ? 64 : 0) +
                              (mode == ZLIB_MODE_TYPE ? 128 : 0);
    zlib_store_i32(strm + 0x58, data_type);
    if (((in_orig == have && out_orig == left) || flush == ZLIB_FINISH) && ret == ZLIB_OK) {
        ret = ZLIB_BUF_ERROR;
    }
    return ret;

#undef INF_PULLBYTE
#undef INF_NEEDBITS
#undef INF_DROPBITS
#undef INF_INITBITS
#undef INF_BYTEBITS
#undef INF_CRC2
#undef INF_CRC4
#undef INF_SET_MODE
#undef INF_BAD
}

static ABI uint32_t native_crc32(uint32_t crc, const uint8_t *buf, uint32_t len) {
    atomic_fetch_add_explicit(&g_crc32_calls, 1u, memory_order_relaxed);
    return crc32_core(crc, buf, len);
}

static void native_crc32_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_crc32_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)crc32_core((uint32_t)regs->r[7],
                                      (const uint8_t *)(uintptr_t)regs->r[6],
                                      (uint32_t)regs->r[2]);
    regs->rip = zlib_pop_ret_rc(regs);
}

static ABI int32_t native_inflate(void *strm, int32_t flush) {
    atomic_fetch_add_explicit(&g_inflate_calls, 1u, memory_order_relaxed);
    return inflate_core(NULL, (uint8_t *)strm, flush);
}

static void native_inflate_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_inflate_calls, 1u, memory_order_relaxed);
    const int32_t ret = inflate_core(cpu, (uint8_t *)(uintptr_t)regs->r[7], (int32_t)regs->r[6]);
    regs->r[0] = (uint64_t)(uint32_t)ret;
    regs->rip = zlib_pop_ret_rc(regs);
}

static int zlib_install_one(uint64_t image_base, uint32_t offset, uint32_t size,
                            uint64_t expected_hash, const void *native_fn, BbNativeRc rc_fn) {
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + offset);
    if (zlib_fnv1a_64(code, size) != expected_hash) return 0;
    bbcpu_set_native(image_base + offset, native_fn);
    bbcpu_set_native_rc(image_base + offset, rc_fn);
    bbcpu_recomp_exclude(image_base + offset, size);
    return 1;
}

static int zlib_native_enabled(void) {
    if (!bbcpu_enabled()) return 0;
    const char *env = getenv("BB_NATIVE_ZLIB");
    return !(env && *env == '0');
}

void runtime_zlib_native_load(uint64_t image_base) {
    if (!zlib_native_enabled()) return;
    g_zlib_image_base = image_base;

    const int a = zlib_install_one(image_base, ZLIB_ADLER32_OFFSET, ZLIB_ADLER32_SIZE,
                                   ZLIB_ADLER32_FNV1A, (const void *)native_adler32,
                                   native_adler32_rc);
    const int f = zlib_install_one(image_base, ZLIB_INFLATE_FAST_OFFSET, ZLIB_INFLATE_FAST_SIZE,
                                   ZLIB_INFLATE_FAST_FNV1A, (const void *)native_inflate_fast,
                                   native_inflate_fast_rc);
    const int t = zlib_install_one(image_base, ZLIB_INFLATE_TABLE_OFFSET, ZLIB_INFLATE_TABLE_SIZE,
                                   ZLIB_INFLATE_TABLE_FNV1A, (const void *)native_inflate_table,
                                   native_inflate_table_rc);
    const int c = zlib_install_one(image_base, ZLIB_CRC32_OFFSET, ZLIB_CRC32_SIZE,
                                   ZLIB_CRC32_FNV1A, (const void *)native_crc32,
                                   native_crc32_rc);
    const int inf = zlib_install_one(image_base, ZLIB_INFLATE_OFFSET, ZLIB_INFLATE_SIZE,
                                     ZLIB_INFLATE_FNV1A, (const void *)native_inflate,
                                     native_inflate_rc);
    if (!a) printf("Zlib native: unexpected adler32 (0x261e1d0), left to the game\n");
    if (!f) printf("Zlib native: unexpected inflate_fast (0x26219d0), left to the game\n");
    if (!t) printf("Zlib native: unexpected inflate_table (0x2069820), left to the game\n");
    if (!c) printf("Zlib native: unexpected crc32 (0x261e670), left to the game\n");
    if (!inf) printf("Zlib native: unexpected inflate (0x2067ac0), left to the game\n");
    if (a || f || t || c || inf) {
        g_zlib_enabled = 1;
        printf("Zlib native: %d of 5 kernels enabled (adler32=%d, inflate_fast=%d, "
               "inflate_table=%d, crc32=%d, inflate=%d)\n",
               a + f + t + c + inf, a, f, t, c, inf);
    }
}

void runtime_zlib_native_report(void) {
    if (!g_zlib_enabled) return;
    const uint64_t a = atomic_load_explicit(&g_adler32_calls, memory_order_relaxed);
    const uint64_t f = atomic_load_explicit(&g_inflate_fast_calls, memory_order_relaxed);
    const uint64_t t = atomic_load_explicit(&g_inflate_table_calls, memory_order_relaxed);
    const uint64_t c = atomic_load_explicit(&g_crc32_calls, memory_order_relaxed);
    const uint64_t inf = atomic_load_explicit(&g_inflate_calls, memory_order_relaxed);
    printf("Zlib native: adler32=%llu, inflate_fast=%llu, inflate_table=%llu, crc32=%llu, "
           "inflate=%llu\n",
           (unsigned long long)a, (unsigned long long)f, (unsigned long long)t,
           (unsigned long long)c, (unsigned long long)inf);
}

#ifdef BB_ZLIB_NATIVE_TEST_EXPORTS
void runtime_zlib_native_set_test_base(uint64_t image_base) {
    g_zlib_image_base = image_base;
}

void runtime_zlib_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                        uint64_t *out_offsets, size_t *out_sizes,
                                        int max_count, int *out_count) {
    struct Entry {
        uint64_t offset;
        size_t size;
        const void *native_fn;
        BbNativeRc rc_fn;
    };
    const struct Entry entries[5] = {
        {ZLIB_ADLER32_OFFSET, ZLIB_ADLER32_SIZE,
         (const void *)native_adler32, native_adler32_rc},
        {ZLIB_INFLATE_FAST_OFFSET, ZLIB_INFLATE_FAST_SIZE,
         (const void *)native_inflate_fast, native_inflate_fast_rc},
        {ZLIB_INFLATE_TABLE_OFFSET, ZLIB_INFLATE_TABLE_SIZE,
         (const void *)native_inflate_table, native_inflate_table_rc},
        {ZLIB_CRC32_OFFSET, ZLIB_CRC32_SIZE,
         (const void *)native_crc32, native_crc32_rc},
        {ZLIB_INFLATE_OFFSET, ZLIB_INFLATE_SIZE,
         (const void *)native_inflate, native_inflate_rc},
    };
    const int n = max_count < 5 ? max_count : 5;
    for (int i = 0; i < n; ++i) {
        out_offsets[i] = entries[i].offset;
        out_sizes[i] = entries[i].size;
        out_native[i] = entries[i].native_fn;
        out_rc[i] = entries[i].rc_fn;
    }
    if (out_count) *out_count = n;
}
#endif
#else
void runtime_zlib_native_load(uint64_t image_base) { (void)image_base; }
void runtime_zlib_native_report(void) {}
#endif
