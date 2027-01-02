/* Native ARM64/NEON replacements for zlib pure-leaf hot functions:
 *
 *   0x261e1d0 (0x3a9 B,  937 B): adler32       (0 calls, NEON-accelerated 16-byte inner loop)
 *   0x26219d0 (0xad8 B, 2776 B): inflate_fast  (0 calls, exact C + memset/memcpy/memmove RLE)
 *   0x2069820 (0x5ae B, 1454 B): inflate_table (0 calls, pure integer leaf; CODES/LENS/DISTS)
 *   0x261e670 (0x2e0 B,  736 B): crc32         (0 calls, IEEE 0xedb88320; ARMv8 CRC32 or slice-4)
 *
 * All four functions are pure leaves with zero external calls, zero fs-relative TLS loads, and zero
 * lock instructions, so raw eboot.elf and post-patch_fs_loads FNV-1a 64-bit hashes are identical.
 * FP contraction is disabled (STDC FP_CONTRACT OFF) for consistency with all native modules.
 *
 * Opt-out env var: BB_NATIVE_ZLIB=0 leaves all four functions to the game's code (default enabled).
 *
 * Adapted (altered version) from zlib by Jean-loup Gailly and Mark Adler (zlib license):
 * inflate_fast_core mirrors zlib's inffast.c control flow and adler32 mirrors zlib's mod-65521
 * rolling checksum, tailored to match the guest binary's exact ABI, struct layout, and edge cases. */
#include "runtime.h"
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

    ZLIB_MODE_TYPE = 11, /* 0x0b */
    ZLIB_MODE_BAD = 27,  /* 0x1b */
};

static const uint64_t ZLIB_ADLER32_FNV1A = 0x009a5297ab00d6deull;
static const uint64_t ZLIB_INFLATE_FAST_FNV1A = 0x0ea843c2e118ff44ull;
static const uint64_t ZLIB_INFLATE_TABLE_FNV1A = 0xf89c411667fe6c45ull;
static const uint64_t ZLIB_CRC32_FNV1A = 0xf8c958d8a4051403ull;

static uint64_t g_zlib_image_base = 0;
static _Atomic uint64_t g_adler32_calls = 0;
static _Atomic uint64_t g_inflate_fast_calls = 0;
static _Atomic uint64_t g_inflate_table_calls = 0;
static _Atomic uint64_t g_crc32_calls = 0;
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
static void inflate_fast_core(uint8_t *strm, uint32_t start) {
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
    if (avail_out != 0u) {
        runtime_memory_prepare_cpu_write((uintptr_t)out_start, (uint64_t)avail_out);
    }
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
    if (out + 1 > out_start) {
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
    if (!a) printf("Zlib native: unexpected adler32 (0x261e1d0), left to the game\n");
    if (!f) printf("Zlib native: unexpected inflate_fast (0x26219d0), left to the game\n");
    if (!t) printf("Zlib native: unexpected inflate_table (0x2069820), left to the game\n");
    if (!c) printf("Zlib native: unexpected crc32 (0x261e670), left to the game\n");
    if (a || f || t || c) {
        g_zlib_enabled = 1;
        printf("Zlib native: %d of 4 kernels enabled (adler32=%d, inflate_fast=%d, "
               "inflate_table=%d, crc32=%d)\n",
               a + f + t + c, a, f, t, c);
    }
}

void runtime_zlib_native_report(void) {
    if (!g_zlib_enabled) return;
    const uint64_t a = atomic_load_explicit(&g_adler32_calls, memory_order_relaxed);
    const uint64_t f = atomic_load_explicit(&g_inflate_fast_calls, memory_order_relaxed);
    const uint64_t t = atomic_load_explicit(&g_inflate_table_calls, memory_order_relaxed);
    const uint64_t c = atomic_load_explicit(&g_crc32_calls, memory_order_relaxed);
    printf("Zlib native: adler32=%llu, inflate_fast=%llu, inflate_table=%llu, crc32=%llu\n",
           (unsigned long long)a, (unsigned long long)f, (unsigned long long)t,
           (unsigned long long)c);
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
    const struct Entry entries[4] = {
        {ZLIB_ADLER32_OFFSET, ZLIB_ADLER32_SIZE,
         (const void *)native_adler32, native_adler32_rc},
        {ZLIB_INFLATE_FAST_OFFSET, ZLIB_INFLATE_FAST_SIZE,
         (const void *)native_inflate_fast, native_inflate_fast_rc},
        {ZLIB_INFLATE_TABLE_OFFSET, ZLIB_INFLATE_TABLE_SIZE,
         (const void *)native_inflate_table, native_inflate_table_rc},
        {ZLIB_CRC32_OFFSET, ZLIB_CRC32_SIZE,
         (const void *)native_crc32, native_crc32_rc},
    };
    const int n = max_count < 4 ? max_count : 4;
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
