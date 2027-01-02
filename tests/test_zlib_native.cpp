/* Standalone unit tests for the zlib ARM64/NEON kernels in runtime_zlib_native.c:
 *   - 0x261e1d0 (937 B):  adler32 (NEON 16-byte inner loop, exact mod-65521)
 *   - 0x26219d0 (2776 B): inflate_fast (exact C equivalent + memset/memcpy/memmove RLE)
 *   - 0x2069820 (1454 B): inflate_table (CODES/LENS/DISTS, exact ENOUGH_LENS 0x5af & *bits<=10)
 *
 * Links against runtime_zlib_native.c with mocked bbcpu hooks, checking live eboot.elf FNV-1a
 * hashes (when BB_EBOOT_ELF is set or present in the repo), BB_NATIVE_ZLIB=0 opt-out, corrupted
 * hash rejection, and exhaustive differential tests on both ABI and _rc entrypoints. */
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <unordered_map>
#include <vector>
#include <zlib.h>

struct BbGuestRegs {
    uint64_t r[16];
    uint64_t rip;
    uint64_t flags;
};

struct BbCpu {
    BbGuestRegs regs;
    uint8_t pad[0x298 - sizeof(BbGuestRegs)];
    uint64_t fs_base;
    uint8_t tail[0x20];
};

using BbNativeRc = void (*)(BbCpu *);

struct RegisteredHook {
    const void *native_fn = nullptr;
    BbNativeRc rc_fn = nullptr;
    size_t excl_size = 0;
};

static std::unordered_map<uint64_t, RegisteredHook> g_hooks;
static int g_mock_native_calls = 0;
static bool g_mock_zalloc_fail = false;
static int g_mock_zalloc_calls = 0;
static std::vector<void *> g_mock_allocs;

static constexpr uint64_t MOCK_ZALLOC_ADDR = 0xfeedface00001234ull;

extern "C" {
void runtime_zlib_native_load(uint64_t image_base);
void runtime_zlib_native_report(void);
void runtime_zlib_native_set_test_base(uint64_t image_base);
void runtime_zlib_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                        uint64_t *out_offsets, size_t *out_sizes,
                                        int max_count, int *out_count);

int bbcpu_enabled(void) { return 1; }
void bbcpu_set_native(uint64_t address, const void *fn) { g_hooks[address].native_fn = fn; }
void bbcpu_set_native_rc(uint64_t address, BbNativeRc fn) { g_hooks[address].rc_fn = fn; }
void bbcpu_recomp_exclude(uint64_t address, size_t size) { g_hooks[address].excl_size = size; }
void bbcpu_note_native_call(void) { ++g_mock_native_calls; }
void bbcpu_note_native_call_cpu(BbCpu *cpu) { (void)cpu; ++g_mock_native_calls; }
BbGuestRegs *bbcpu_rc_regs(BbCpu *cpu) { return &cpu->regs; }
uint64_t bbcpu_call_abi(uintptr_t fn, int count, const uint64_t *args) {
    assert(fn == MOCK_ZALLOC_ADDR && count == 3);
    ++g_mock_zalloc_calls;
    if (g_mock_zalloc_fail) return 0;
    void *p = std::calloc(static_cast<size_t>(args[1]), static_cast<size_t>(args[2]));
    if (p) g_mock_allocs.push_back(p);
    return reinterpret_cast<uint64_t>(p);
}
uint64_t bbcpu_call_abi_cpu(BbCpu *cpu, uintptr_t fn, int count, const uint64_t *args) {
    (void)cpu;
    return bbcpu_call_abi(fn, count, args);
}
}

namespace {

constexpr uint64_t OFF_ADLER32 = 0x261e1d0u;
constexpr size_t SZ_ADLER32 = 937u;
constexpr uint64_t OFF_INFLATE_FAST = 0x26219d0u;
constexpr size_t SZ_INFLATE_FAST = 2776u;
constexpr uint64_t OFF_INFLATE_TABLE = 0x2069820u;
constexpr size_t SZ_INFLATE_TABLE = 1454u;
constexpr uint64_t OFF_CRC32 = 0x261e670u;
constexpr size_t SZ_CRC32 = 736u;
constexpr uint64_t OFF_INFLATE = 0x2067ac0u;
constexpr size_t SZ_INFLATE = 7282u;
constexpr uint64_t OFF_LENFIX = 0x47373f0u;
constexpr uint64_t OFF_LBASE = 0x4737a6eu;
constexpr uint64_t OFF_LEXT = 0x4737aaeu;
constexpr uint64_t OFF_DBASE = 0x4737cf0u;
constexpr uint64_t OFF_DEXT = 0x4737d30u;
constexpr uint32_t ZLIB_BASE = 65521u;

using AdlerFn = uint64_t (*)(uint64_t, const uint8_t *, uint32_t);
using InflateFastFn = void (*)(void *, uint32_t);
using InflateTableFn = int32_t (*)(int32_t, const uint16_t *, uint32_t, uint8_t **, uint32_t *, uint16_t *);
using Crc32Fn = uint32_t (*)(uint32_t, const uint8_t *, uint32_t);
using InflateFn = int32_t (*)(void *, int32_t);

uint64_t ref_adler32(uint64_t adler, const uint8_t *buf, uint32_t len) {
    uint64_t s1 = adler & 0xffffu;
    uint64_t s2 = (adler >> 16) & 0xffffu;
    if (len == 1u) {
        s1 += buf[0];
        if (s1 >= ZLIB_BASE) s1 -= ZLIB_BASE;
        s2 += s1;
        if (s2 >= ZLIB_BASE) s2 -= ZLIB_BASE;
        return (s2 << 16) | s1;
    }
    if (buf == nullptr) return 1u;
    for (uint32_t i = 0; i < len; ++i) {
        s1 = (s1 + buf[i]) % ZLIB_BASE;
        s2 = (s2 + s1) % ZLIB_BASE;
    }
    return (s2 << 16) | s1;
}

struct ZCode {
    uint8_t op;
    uint8_t bits;
    uint16_t val;
};

struct ZStream {
    uint8_t *next_in;       // 0x00
    uint32_t avail_in;      // 0x08
    uint32_t pad0c;
    uint64_t total_in;      // 0x10
    uint8_t *next_out;      // 0x18
    uint32_t avail_out;     // 0x20
    uint32_t pad24;
    uint64_t total_out;     // 0x28
    const char *msg;        // 0x30
    uint8_t *state;         // 0x38
};
static_assert(offsetof(ZStream, next_in) == 0x00);
static_assert(offsetof(ZStream, avail_in) == 0x08);
static_assert(offsetof(ZStream, next_out) == 0x18);
static_assert(offsetof(ZStream, avail_out) == 0x20);
static_assert(offsetof(ZStream, msg) == 0x30);
static_assert(offsetof(ZStream, state) == 0x38);

struct ZState {
    int32_t mode;           // 0x00
    uint8_t pad04[0x30];
    uint32_t wsize;         // 0x34
    uint32_t whave;         // 0x38
    uint32_t wnext;         // 0x3c
    uint8_t *window;        // 0x40
    uint64_t hold;          // 0x48
    uint32_t bits;          // 0x50
    uint8_t pad54[0x0c];
    const ZCode *lencode;   // 0x60
    const ZCode *distcode;  // 0x68
    uint32_t lenbits;       // 0x70
    uint32_t distbits;      // 0x74
};
static_assert(offsetof(ZState, mode) == 0x00);
static_assert(offsetof(ZState, wsize) == 0x34);
static_assert(offsetof(ZState, whave) == 0x38);
static_assert(offsetof(ZState, wnext) == 0x3c);
static_assert(offsetof(ZState, window) == 0x40);
static_assert(offsetof(ZState, hold) == 0x48);
static_assert(offsetof(ZState, bits) == 0x50);
static_assert(offsetof(ZState, lencode) == 0x60);
static_assert(offsetof(ZState, distcode) == 0x68);
static_assert(offsetof(ZState, lenbits) == 0x70);
static_assert(offsetof(ZState, distbits) == 0x74);

void ref_inflate_fast(ZStream *strm, uint32_t start) {
    ZState *state = reinterpret_cast<ZState *>(strm->state);
    uint8_t *in = strm->next_in - 1;
    uint8_t *last = in + (strm->avail_in - 5u);
    uint8_t *out = strm->next_out - 1;
    uint8_t *beg = out - (start - strm->avail_out);
    uint8_t *end = out + (strm->avail_out - 257u);
    const uint32_t wsize = state->wsize;
    const uint32_t whave = state->whave;
    const uint32_t wnext = state->wnext;
    uint8_t *window = state->window;
    uint64_t hold = state->hold;
    uint32_t bits = state->bits;
    const ZCode *lcode = state->lencode;
    const ZCode *dcode = state->distcode;
    const uint32_t lmask = (1u << state->lenbits) - 1u;
    const uint32_t dmask = (1u << state->distbits) - 1u;

    do {
        if (bits < 15u) {
            hold += static_cast<uint64_t>(*++in) << bits;
            bits += 8u;
            hold += static_cast<uint64_t>(*++in) << bits;
            bits += 8u;
        }
        ZCode here = lcode[hold & lmask];
    dolen:
        uint32_t op = here.bits;
        hold >>= op;
        bits -= op;
        op = here.op;
        if (op == 0u) {
            *++out = static_cast<uint8_t>(here.val);
        } else if (op & 16u) {
            uint32_t len = here.val;
            op &= 15u;
            if (op) {
                if (bits < op) {
                    hold += static_cast<uint64_t>(*++in) << bits;
                    bits += 8u;
                }
                len += static_cast<uint32_t>(hold) & ((1u << op) - 1u);
                hold >>= op;
                bits -= op;
            }
            if (bits < 15u) {
                hold += static_cast<uint64_t>(*++in) << bits;
                bits += 8u;
                hold += static_cast<uint64_t>(*++in) << bits;
                bits += 8u;
            }
            here = dcode[hold & dmask];
        dodist:
            op = here.bits;
            hold >>= op;
            bits -= op;
            op = here.op;
            if (op & 16u) {
                uint32_t dist = here.val;
                op &= 15u;
                if (bits < op) {
                    hold += static_cast<uint64_t>(*++in) << bits;
                    bits += 8u;
                    if (bits < op) {
                        hold += static_cast<uint64_t>(*++in) << bits;
                        bits += 8u;
                    }
                }
                dist += static_cast<uint32_t>(hold) & ((1u << op) - 1u);
                hold >>= op;
                bits -= op;
                op = static_cast<uint32_t>(out - beg);
                if (dist > op) {
                    op = dist - op;
                    if (op > whave) {
                        strm->msg = "invalid distance too far back";
                        state->mode = 27;
                        break;
                    }
                    uint8_t *from = window - 1;
                    if (wnext == 0u) {
                        from += wsize - op;
                        if (op < len) {
                            len -= op;
                            do { *++out = *++from; } while (--op);
                            from = out - dist;
                        }
                    } else if (wnext < op) {
                        from += wsize + wnext - op;
                        op -= wnext;
                        if (op < len) {
                            len -= op;
                            do { *++out = *++from; } while (--op);
                            from = window - 1;
                            if (wnext < len) {
                                op = wnext;
                                len -= op;
                                do { *++out = *++from; } while (--op);
                                from = out - dist;
                            }
                        }
                    } else {
                        from += wnext - op;
                        if (op < len) {
                            len -= op;
                            do { *++out = *++from; } while (--op);
                            from = out - dist;
                        }
                    }
                    while (len--) *++out = *++from;
                } else {
                    uint8_t *from = out - dist;
                    while (len--) *++out = *++from;
                }
            } else if ((op & 64u) == 0u) {
                here = dcode[here.val + (static_cast<uint32_t>(hold) & ((1u << op) - 1u))];
                goto dodist;
            } else {
                strm->msg = "invalid distance code";
                state->mode = 27;
                break;
            }
        } else if ((op & 64u) == 0u) {
            here = lcode[here.val + (static_cast<uint32_t>(hold) & ((1u << op) - 1u))];
            goto dolen;
        } else if (op & 32u) {
            state->mode = 11;
            break;
        } else {
            strm->msg = "invalid literal/length code";
            state->mode = 27;
            break;
        }
    } while (in < last && out < end);

    uint32_t len = bits >> 3;
    in -= len;
    bits -= len << 3;
    hold &= (1ull << bits) - 1ull;

    strm->next_in = in + 1;
    strm->next_out = out + 1;
    strm->avail_in = static_cast<uint32_t>(last - in + 5);
    strm->avail_out = static_cast<uint32_t>(end - out + 257);
    state->hold = hold;
    state->bits = bits;
}

class BitWriter {
public:
    void put(uint32_t val, uint32_t nbits) {
        val &= (nbits >= 32u) ? 0xffffffffu : ((1u << nbits) - 1u);
        hold_ |= static_cast<uint64_t>(val) << bits_;
        bits_ += nbits;
        while (bits_ >= 8u) {
            bytes_.push_back(static_cast<uint8_t>(hold_ & 0xffu));
            hold_ >>= 8;
            bits_ -= 8u;
        }
    }
    void flush_pad(size_t extra = 16) {
        if (bits_) {
            bytes_.push_back(static_cast<uint8_t>(hold_ & 0xffu));
            hold_ = 0;
            bits_ = 0;
        }
        bytes_.resize(bytes_.size() + extra, 0);
    }
    std::vector<uint8_t> bytes_;
    uint64_t hold_ = 0;
    uint32_t bits_ = 0;
};

struct TestTables {
    std::vector<ZCode> lcode;
    std::vector<ZCode> dcode;
    uint32_t lenbits = 4;   // 16 root entries
    uint32_t distbits = 4;  // 16 root entries
    /* Encoding (4-bit root codes):
     *   lcode:
     *     0..7   -> literal 0x41 + i (4 bits)
     *     8      -> length base 3, 0 extra bits (4 bits)
     *     9      -> length base 4, 2 extra bits (len 4..7) (4 bits)
     *     10     -> length base 11, 5 extra bits (len 11..42) (4 bits)
     *     11     -> length base 130, 5 extra bits (len 130..161) (4 bits)
     *     12     -> 2nd-level subtable (2 extra bits -> lit 'W','X','Y','Z')
     *     13     -> EOB (op=32+64=96)
     *     14     -> invalid litlen (op=64)
     *     15     -> length base 258, 0 extra bits (4 bits)
     *   dcode:
     *     0..7   -> dist = i + 1 (1..8), 0 extra bits
     *     8      -> dist base 1, 2 extra bits (dist 1..4)
     *     9      -> dist base 9, 4 extra bits (dist 9..24)
     *     10     -> dist base 100, 10 extra bits (dist 100..1123)
     *     11     -> 2nd-level subtable (2 extra bits -> dist 1,2,3,500)
     *     12     -> invalid dist (op=64)
     *     13..15 -> dist base 16, 13 extra bits (huge dist for too-far-back)
     */
    TestTables() {
        lcode.resize(20, {64, 4, 0});
        for (uint16_t i = 0; i < 8; ++i) lcode[i] = {0, 4, static_cast<uint16_t>('A' + i)};
        lcode[8] = {16, 4, 3};
        lcode[9] = {16 | 2, 4, 4};
        lcode[10] = {16 | 5, 4, 11};
        lcode[11] = {16 | 5, 4, 130};
        lcode[12] = {2, 4, 16}; // subtable at index 16..19
        lcode[13] = {32 | 64, 4, 0}; // EOB
        lcode[14] = {64, 4, 0};      // invalid
        lcode[15] = {16, 4, 258};
        lcode[16] = {0, 2, 'W'};
        lcode[17] = {0, 2, 'X'};
        lcode[18] = {0, 2, 'Y'};
        lcode[19] = {0, 2, 'Z'};

        dcode.resize(20, {64, 4, 0});
        for (uint16_t i = 0; i < 8; ++i) dcode[i] = {16, 4, static_cast<uint16_t>(i + 1)};
        dcode[8] = {16 | 2, 4, 1};
        dcode[9] = {16 | 4, 4, 9};
        dcode[10] = {16 | 10, 4, 100};
        dcode[11] = {2, 4, 16}; // subtable at index 16..19
        dcode[12] = {64, 4, 0}; // invalid
        for (int i = 13; i < 16; ++i) dcode[i] = {16 | 13, 4, 16};
        dcode[16] = {16, 2, 1};
        dcode[17] = {16, 2, 2};
        dcode[18] = {16, 2, 3};
        dcode[19] = {16, 2, 500};
    }
};

uint64_t call_adler32_rc(BbNativeRc fn, uint64_t adler, const uint8_t *buf, uint64_t len) {
    uint64_t stack[4] = {0xdeadbeef12345678ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = adler;
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(buf);
    cpu.regs.r[2] = len;
    fn(&cpu);
    assert(cpu.regs.rip == 0xdeadbeef12345678ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    return cpu.regs.r[0];
}

void call_inflate_fast_rc(BbNativeRc fn, void *strm, uint32_t start) {
    uint64_t stack[4] = {0xcafebabe87654321ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(strm);
    cpu.regs.r[6] = start;
    fn(&cpu);
    assert(cpu.regs.rip == 0xcafebabe87654321ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
}

int g_inflate_cases = 0;

void check_inflate_case(InflateFastFn abi_fn, BbNativeRc rc_fn, const TestTables &tbl,
                        const std::vector<uint8_t> &input, uint32_t avail_in,
                        size_t out_cap, size_t out_prefix, uint32_t start,
                        const std::vector<uint8_t> &window, uint32_t wsize,
                        uint32_t whave, uint32_t wnext, uint64_t init_hold,
                        uint32_t init_bits, int expected_mode, const char *expected_msg) {
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<uint8_t> in_a = input, in_b = input;
        std::vector<uint8_t> out_a(out_cap, 0xaa), out_b(out_cap, 0xaa);
        for (size_t i = 0; i < out_prefix; ++i) {
            out_a[i] = static_cast<uint8_t>(0x30 + (i & 0x3f));
            out_b[i] = out_a[i];
        }
        std::vector<uint8_t> win_a = window, win_b = window;

        ZState st_a{}, st_b{};
        st_a.mode = st_b.mode = 20; // LEN
        st_a.wsize = st_b.wsize = wsize;
        st_a.whave = st_b.whave = whave;
        st_a.wnext = st_b.wnext = wnext;
        st_a.window = win_a.empty() ? nullptr : win_a.data();
        st_b.window = win_b.empty() ? nullptr : win_b.data();
        st_a.hold = st_b.hold = init_hold;
        st_a.bits = st_b.bits = init_bits;
        st_a.lencode = st_b.lencode = tbl.lcode.data();
        st_a.distcode = st_b.distcode = tbl.dcode.data();
        st_a.lenbits = st_b.lenbits = tbl.lenbits;
        st_a.distbits = st_b.distbits = tbl.distbits;

        ZStream s_a{}, s_b{};
        s_a.next_in = in_a.data();
        s_b.next_in = in_b.data();
        s_a.avail_in = s_b.avail_in = avail_in;
        s_a.next_out = out_a.data() + out_prefix;
        s_b.next_out = out_b.data() + out_prefix;
        s_a.avail_out = s_b.avail_out = static_cast<uint32_t>(out_cap - out_prefix);
        s_a.state = reinterpret_cast<uint8_t *>(&st_a);
        s_b.state = reinterpret_cast<uint8_t *>(&st_b);

        ref_inflate_fast(&s_a, start);
        if (mode == 0) abi_fn(&s_b, start);
        else call_inflate_fast_rc(rc_fn, &s_b, start);

        assert((s_a.next_in - in_a.data()) == (s_b.next_in - in_b.data()));
        assert(s_a.avail_in == s_b.avail_in);
        assert((s_a.next_out - out_a.data()) == (s_b.next_out - out_b.data()));
        assert(s_a.avail_out == s_b.avail_out);
        assert(st_a.mode == st_b.mode);
        assert(st_a.hold == st_b.hold);
        assert(st_a.bits == st_b.bits);
        assert(out_a == out_b);
        if (expected_mode >= 0 && st_b.mode != expected_mode) {
            std::fprintf(stderr, "FAIL inflate case #%d mode=%d want=%d msg=%s\n",
                         g_inflate_cases, st_b.mode, expected_mode, s_b.msg ? s_b.msg : "(null)");
            std::abort();
        }
        if (expected_msg != nullptr) {
            assert(s_b.msg != nullptr);
            assert(std::strcmp(s_b.msg, expected_msg) == 0);
        } else if (expected_mode >= 0) {
            assert(s_b.msg == nullptr);
        } else {
            assert((s_a.msg == nullptr) == (s_b.msg == nullptr));
            if (s_a.msg) assert(std::strcmp(s_a.msg, s_b.msg) == 0);
        }
    }
    ++g_inflate_cases;
}

void test_live_eboot_hashes() {
    std::vector<const char *> paths;
    if (const char *env = std::getenv("BB_EBOOT_ELF")) paths.push_back(env);
    paths.push_back("bloodborne-ios/runtime/recomp/out/eboot.elf");
    paths.push_back("../bloodborne-ios/runtime/recomp/out/eboot.elf");

    const char *found = nullptr;
    for (const char *p : paths) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) { found = p; break; }
    }
    if (!found) {
        // Still exercise opt-out and corrupted-hash rejection on a synthetic zeroed image.
        const size_t img_size = OFF_INFLATE_FAST + SZ_INFLATE_FAST + 64;
        std::vector<uint8_t> image(img_size, 0);
        const uint64_t base = reinterpret_cast<uint64_t>(image.data());
        g_hooks.clear();
        setenv("BB_NATIVE_ZLIB", "0", 1);
        runtime_zlib_native_load(base);
        assert(g_hooks.empty());
        unsetenv("BB_NATIVE_ZLIB");
        runtime_zlib_native_load(base);
        assert(g_hooks.empty()); // zeroed bytes fail FNV-1a verification
        runtime_zlib_native_set_test_base(0);
        std::puts("PASS synthetic opt-out/hash-reject (SKIP live eboot.elf check)");
        return;
    }

    std::ifstream f(found, std::ios::binary);
    std::vector<uint8_t> eh(64);
    f.read(reinterpret_cast<char *>(eh.data()), 64);
    uint64_t phoff = 0;
    uint16_t phentsize = 0, phnum = 0;
    std::memcpy(&phoff, &eh[32], 8);
    std::memcpy(&phentsize, &eh[54], 2);
    std::memcpy(&phnum, &eh[56], 2);

    uint64_t seg_vaddr = 0, seg_off = 0, seg_filesz = 0;
    for (uint16_t i = 0; i < phnum; ++i) {
        std::vector<uint8_t> ph(phentsize);
        f.seekg(static_cast<std::streamoff>(phoff + i * phentsize));
        f.read(reinterpret_cast<char *>(ph.data()), phentsize);
        uint32_t p_type = 0;
        std::memcpy(&p_type, &ph[0], 4);
        if (p_type == 1) {
            std::memcpy(&seg_off, &ph[8], 8);
            std::memcpy(&seg_vaddr, &ph[16], 8);
            std::memcpy(&seg_filesz, &ph[32], 8);
            break;
        }
    }
    assert(seg_filesz > OFF_INFLATE_FAST + SZ_INFLATE_FAST);

    // Sparse buffer mapped at offset 0 covering all three functions.
    const size_t img_size = OFF_INFLATE_FAST + SZ_INFLATE_FAST + 64;
    std::vector<uint8_t> image(img_size, 0);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_ADLER32 - seg_vaddr)));
    f.read(reinterpret_cast<char *>(image.data() + OFF_ADLER32), SZ_ADLER32);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_INFLATE_FAST - seg_vaddr)));
    f.read(reinterpret_cast<char *>(image.data() + OFF_INFLATE_FAST), SZ_INFLATE_FAST);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_INFLATE_TABLE - seg_vaddr)));
    f.read(reinterpret_cast<char *>(image.data() + OFF_INFLATE_TABLE), SZ_INFLATE_TABLE);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_CRC32 - seg_vaddr)));
    f.read(reinterpret_cast<char *>(image.data() + OFF_CRC32), SZ_CRC32);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_INFLATE - seg_vaddr)));
    f.read(reinterpret_cast<char *>(image.data() + OFF_INFLATE), SZ_INFLATE);

    const uint64_t base = reinterpret_cast<uint64_t>(image.data());

    // Opt-out check: BB_NATIVE_ZLIB=0 installs nothing.
    g_hooks.clear();
    setenv("BB_NATIVE_ZLIB", "0", 1);
    runtime_zlib_native_load(base);
    assert(g_hooks.empty());

    // Default enabled check: unsetenv installs all five.
    unsetenv("BB_NATIVE_ZLIB");
    runtime_zlib_native_load(base);
    assert(g_hooks.size() == 5);
    assert(g_hooks[base + OFF_ADLER32].native_fn != nullptr);
    assert(g_hooks[base + OFF_ADLER32].rc_fn != nullptr);
    assert(g_hooks[base + OFF_ADLER32].excl_size == SZ_ADLER32);
    assert(g_hooks[base + OFF_INFLATE_FAST].native_fn != nullptr);
    assert(g_hooks[base + OFF_INFLATE_FAST].rc_fn != nullptr);
    assert(g_hooks[base + OFF_INFLATE_FAST].excl_size == SZ_INFLATE_FAST);
    assert(g_hooks[base + OFF_INFLATE_TABLE].native_fn != nullptr);
    assert(g_hooks[base + OFF_INFLATE_TABLE].rc_fn != nullptr);
    assert(g_hooks[base + OFF_INFLATE_TABLE].excl_size == SZ_INFLATE_TABLE);
    assert(g_hooks[base + OFF_CRC32].native_fn != nullptr);
    assert(g_hooks[base + OFF_CRC32].rc_fn != nullptr);
    assert(g_hooks[base + OFF_CRC32].excl_size == SZ_CRC32);
    assert(g_hooks[base + OFF_INFLATE].native_fn != nullptr);
    assert(g_hooks[base + OFF_INFLATE].rc_fn != nullptr);
    assert(g_hooks[base + OFF_INFLATE].excl_size == SZ_INFLATE);

    // Hash mismatch check: flipping 1 byte skips that function only.
    g_hooks.clear();
    image[OFF_ADLER32 + 5] ^= 0xffu;
    runtime_zlib_native_load(base);
    assert(g_hooks.size() == 4);
    assert(g_hooks.count(base + OFF_ADLER32) == 0);
    assert(g_hooks.count(base + OFF_INFLATE_FAST) == 1);
    assert(g_hooks.count(base + OFF_INFLATE_TABLE) == 1);
    assert(g_hooks.count(base + OFF_CRC32) == 1);
    assert(g_hooks.count(base + OFF_INFLATE) == 1);
    image[OFF_ADLER32 + 5] ^= 0xffu;

    g_hooks.clear();
    image[OFF_INFLATE_TABLE + 5] ^= 0xffu;
    runtime_zlib_native_load(base);
    assert(g_hooks.size() == 4);
    assert(g_hooks.count(base + OFF_INFLATE_TABLE) == 0);
    image[OFF_INFLATE_TABLE + 5] ^= 0xffu;

    g_hooks.clear();
    image[OFF_CRC32 + 5] ^= 0xffu;
    runtime_zlib_native_load(base);
    assert(g_hooks.size() == 4);
    assert(g_hooks.count(base + OFF_CRC32) == 0);
    image[OFF_CRC32 + 5] ^= 0xffu;

    g_hooks.clear();
    image[OFF_INFLATE + 5] ^= 0xffu;
    runtime_zlib_native_load(base);
    assert(g_hooks.size() == 4);
    assert(g_hooks.count(base + OFF_INFLATE) == 0);
    image[OFF_INFLATE + 5] ^= 0xffu;

    runtime_zlib_native_set_test_base(0);
    std::printf("PASS live eboot.elf FNV-1a check (%s, 5/5 kernels)\n", found);
}

void test_adler32(AdlerFn abi_fn, BbNativeRc rc_fn) {
    assert(abi_fn(0, nullptr, 0) == 1u);
    assert(abi_fn(1, nullptr, 100) == 1u);
    assert(abi_fn(0x12345678u, nullptr, 5552) == 1u);
    assert(call_adler32_rc(rc_fn, 0x99887766u, nullptr, 0) == 1u);

    std::mt19937 rng(0x261e1d0u);
    const size_t max_len = 20000;
    std::vector<uint8_t> buf(max_len);
    for (size_t i = 0; i < max_len; ++i) buf[i] = static_cast<uint8_t>(rng());

    std::vector<uint8_t> ones(max_len, 0xffu);
    const uint32_t lens[] = {
        0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 127, 255, 512,
        5551, 5552, 5553, 5567, 5568, 5569, 11103, 11104, 11105, 16656, 20000
    };
    const uint64_t seeds[] = {0u, 1u, 0x0001fff0u, 0xfff0fff0u, 0xffffffffu, 0x123456789abcdef0ull};
    int checks = 0;
    for (uint64_t seed : seeds) {
        for (uint32_t len : lens) {
            if (len == 0) continue;
            const uint64_t want = ref_adler32(seed, buf.data(), len);
            const uint64_t got_abi = abi_fn(seed, buf.data(), len);
            const uint64_t got_rc = call_adler32_rc(rc_fn, seed, buf.data(),
                                                    (0xdeadbeefull << 32) | len);
            assert(got_abi == want);
            assert(got_rc == want);

            const uint64_t want_ff = ref_adler32(seed, ones.data(), len);
            assert(abi_fn(seed, ones.data(), len) == want_ff);
            assert(call_adler32_rc(rc_fn, seed, ones.data(), len) == want_ff);
            checks += 2;
        }
    }

    // Rolling chunked updates must match single-shot.
    uint64_t rolling = 1u;
    size_t pos = 0;
    const uint32_t chunk_sizes[] = {1, 3, 15, 16, 17, 5552, 37, 5551, 200, 1000};
    for (uint32_t cs : chunk_sizes) {
        rolling = abi_fn(rolling, buf.data() + pos, cs);
        pos += cs;
    }
    assert(rolling == ref_adler32(1u, buf.data(), static_cast<uint32_t>(pos)));

    std::printf("PASS adler32 (%d differential + rolling + edge cases)\n", checks);
}

void test_inflate_fast(InflateFastFn abi_fn, BbNativeRc rc_fn) {
    TestTables tbl;
    std::vector<uint8_t> empty_win;

    // 1. Literals + EOB (exact writeback with leftover hold/bits).
    {
        BitWriter bw;
        for (uint32_t i = 0; i < 8; ++i) bw.put(i, 4);
        bw.put(12, 4); bw.put(0, 2); // subtable 'W'
        bw.put(12, 4); bw.put(3, 2); // subtable 'Z'
        bw.put(13, 4);               // EOB
        bw.flush_pad();
        check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, static_cast<uint32_t>(bw.bytes_.size()),
                           512, 0, 512, empty_win, 0, 0, 0, 0, 0, 11, nullptr);
    }

    // 2. RLE overlap copies: dist=1, 2, 3, 4, 5 across short & long lengths (mod 3 coverage).
    for (uint32_t dist = 1; dist <= 5; ++dist) {
        const uint32_t lens[] = {3, 4, 5, 6, 7, 11, 12, 13, 42, 130, 131, 132, 258};
        for (uint32_t len : lens) {
            BitWriter bw;
            for (uint32_t i = 0; i < dist; ++i) bw.put(i & 7u, 4);
            if (len == 3) { bw.put(8, 4); }
            else if (len <= 7) { bw.put(9, 4); bw.put(len - 4, 2); }
            else if (len <= 42) { bw.put(10, 4); bw.put(len - 11, 5); }
            else if (len <= 161) { bw.put(11, 4); bw.put(len - 130, 5); }
            else { bw.put(15, 4); }
            bw.put(dist - 1, 4);
            bw.put(13, 4); // EOB
            bw.flush_pad();
            check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, static_cast<uint32_t>(bw.bytes_.size()),
                               1024, 0, 1024, empty_win, 0, 0, 0, 0, 0, 11, nullptr);
        }
    }

    // 3. Exact non-overlap boundary: dist == len, len + 1, len - 1 (via dist 100+).
    for (uint32_t len : {11u, 15u, 42u}) {
        BitWriter bw;
        for (uint32_t i = 0; i < 160; ++i) bw.put(i & 7u, 4);
        bw.put(10, 4); bw.put(len - 11, 5);
        bw.put(10, 4); bw.put(0, 10); // dist 100
        bw.put(11, 4); bw.put(0, 5);  // len 130
        bw.put(10, 4); bw.put(30, 10); // dist 130
        bw.put(13, 4);
        bw.flush_pad();
        check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, static_cast<uint32_t>(bw.bytes_.size()),
                           1024, 0, 1024, empty_win, 0, 0, 0, 0, 0, 11, nullptr);
    }

    // 4. Window copy cases: wnext == 0, wnext < op, wnext >= op (both op >= len and op < len).
    std::vector<uint8_t> win(256);
    for (size_t i = 0; i < win.size(); ++i) win[i] = static_cast<uint8_t>((i * 37 + 13) & 0xff);
    struct WinCfg { uint32_t wsize, whave, wnext, dist, len, prefix; };
    const WinCfg wcfgs[] = {
        {256, 256, 0,   8,   4,   2},  // wnext==0, op=6 >= len=4
        {256, 256, 0,   4,   20,  2},  // wnext==0, op=2 < len=20 (wraps into out + RLE)
        {256, 256, 0,   120, 140, 2},  // wnext==0, large copy > 64B
        {256, 256, 0,   100, 30,  2},  // wnext==0, op=98 >= len=30
        {256, 256, 5,   20,  12,  2},  // wnext<op, op-wnext=13 >= len=12
        {256, 256, 5,   20,  18,  2},  // wnext<op, op-wnext=13 < len=18, wnext=5 >= 5
        {256, 256, 5,   20,  42,  2},  // wnext<op, spans high + low + output!
        {256, 256, 10,  110, 160, 4},  // wnext<op, large >64B across all 3 segments
        {256, 256, 120, 10,  6,   2},  // wnext>=op, op=8 >= len=6
        {256, 256, 120, 10,  24,  2},  // wnext>=op, op=8 < len=24
        {256, 256, 120, 100, 150, 2},  // wnext>=op, large >64B
    };
    for (const auto &c : wcfgs) {
        BitWriter bw;
        if (c.len <= 7) { bw.put(9, 4); bw.put(c.len - 4, 2); }
        else if (c.len <= 42) { bw.put(10, 4); bw.put(c.len - 11, 5); }
        else { bw.put(11, 4); bw.put(c.len - 130, 5); }
        if (c.dist <= 8) bw.put(c.dist - 1, 4);
        else if (c.dist <= 24) { bw.put(9, 4); bw.put(c.dist - 9, 4); }
        else { bw.put(10, 4); bw.put(c.dist - 100, 10); }
        bw.put(13, 4);
        bw.flush_pad();
        check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, static_cast<uint32_t>(bw.bytes_.size()),
                           1024, c.prefix, 1024, win, c.wsize, c.whave, c.wnext, 0, 0, 11, nullptr);
    }

    // 5. Error paths: invalid distance too far back, invalid dist code, invalid litlen code.
    {
        BitWriter bw;
        bw.put(8, 4); bw.put(13, 4); bw.put(100, 13); // dist 116 > whave 4
        bw.flush_pad();
        check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, static_cast<uint32_t>(bw.bytes_.size()),
                           512, 0, 512, win, 256, 4, 0, 0, 0, 27, "invalid distance too far back");
    }
    {
        BitWriter bw;
        bw.put(8, 4); bw.put(12, 4); // invalid dist code
        bw.flush_pad();
        check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, static_cast<uint32_t>(bw.bytes_.size()),
                           512, 0, 512, empty_win, 0, 0, 0, 0, 0, 27, "invalid distance code");
    }
    {
        BitWriter bw;
        bw.put(14, 4); // invalid litlen code
        bw.flush_pad();
        check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, static_cast<uint32_t>(bw.bytes_.size()),
                           512, 0, 512, empty_win, 0, 0, 0, 0, 0, 27, "invalid literal/length code");
    }

    // 6. Subtable distance + buffer exhaustion boundaries (in >= last, out >= end).
    {
        BitWriter bw;
        bw.put(0, 4); bw.put(1, 4); bw.put(2, 4);
        bw.put(10, 4); bw.put(5, 5); // len 16
        bw.put(11, 4); bw.put(2, 2); // subtable dist 3
        bw.put(13, 4);
        bw.flush_pad();
        check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, 8, 512, 0, 512,
                           empty_win, 0, 0, 0, 0x05u, 4u, -1, nullptr);
        check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, static_cast<uint32_t>(bw.bytes_.size()),
                           262, 0, 262, empty_win, 0, 0, 0, 0, 0, -1, nullptr);
    }

    // 7. Fuzz 300 random valid streams with window wrapping & pre-loaded hold/bits.
    std::mt19937 rng(0x26219d0u);
    for (int trial = 0; trial < 300; ++trial) {
        BitWriter bw;
        const uint32_t init_bits = rng() % 12u;
        const uint64_t init_hold = rng() & ((1ull << init_bits) - 1ull);
        const uint32_t wnext = (rng() % 3 == 0) ? 0u : (rng() % 128u);
        const uint32_t whave = 128u + (rng() % 129u);
        size_t emitted = 0;
        const int ops = 1 + static_cast<int>(rng() % 40);
        for (int k = 0; k < ops; ++k) {
            const uint32_t kind = rng() % 10;
            if (kind < 5) {
                bw.put(rng() % 8u, 4);
                emitted += 1;
            } else if (kind == 5) {
                bw.put(12, 4); bw.put(rng() % 4u, 2);
                emitted += 1;
            } else {
                const uint32_t max_dist = static_cast<uint32_t>(emitted + whave);
                if (max_dist == 0) continue;
                const uint32_t dist = 1u + (rng() % std::min<uint32_t>(max_dist, 24u));
                const uint32_t len_kind = rng() % 3;
                if (len_kind == 0) { bw.put(8, 4); emitted += 3; }
                else if (len_kind == 1) { const uint32_t e = rng() % 4u; bw.put(9, 4); bw.put(e, 2); emitted += 4 + e; }
                else { const uint32_t e = rng() % 32u; bw.put(10, 4); bw.put(e, 5); emitted += 11 + e; }
                if (dist <= 8) bw.put(dist - 1, 4);
                else { bw.put(9, 4); bw.put(dist - 9, 4); }
            }
        }
        bw.put(13, 4);
        bw.flush_pad(24);
        const size_t out_cap = std::max<size_t>(emitted + 300, 512);
        const uint32_t avail_in = static_cast<uint32_t>(bw.bytes_.size() - (rng() % 10));
        check_inflate_case(abi_fn, rc_fn, tbl, bw.bytes_, avail_in,
                           out_cap, 0, static_cast<uint32_t>(out_cap),
                           win, 256, whave, wnext, init_hold, init_bits, -1, nullptr);
    }

    std::printf("PASS inflate_fast (%d differential + fuzz cases)\n", g_inflate_cases);
}

void test_inflate_table(InflateTableFn abi_fn, BbNativeRc rc_fn) {
    // Load real LENS/DISTS constant tables from eboot.elf if present.
    std::vector<const char *> paths;
    if (const char *env = std::getenv("BB_EBOOT_ELF")) paths.push_back(env);
    paths.push_back("bloodborne-ios/runtime/recomp/out/eboot.elf");
    paths.push_back("../runtime/recomp/out/eboot.elf");
    paths.push_back("runtime/recomp/out/eboot.elf");
    const char *found = nullptr;
    for (const char *p : paths) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) { found = p; break; }
    }
    assert(found != nullptr);
    std::ifstream f(found, std::ios::binary);
    uint8_t eh[64]{};
    f.read(reinterpret_cast<char *>(eh), 64);
    uint64_t phoff = 0, seg_off = 0, seg_vaddr = 0;
    uint16_t phentsize = 0, phnum = 0;
    std::memcpy(&phoff, &eh[32], 8);
    std::memcpy(&phentsize, &eh[54], 2);
    std::memcpy(&phnum, &eh[56], 2);
    for (uint16_t i = 0; i < phnum; ++i) {
        std::vector<uint8_t> ph(phentsize);
        f.seekg(static_cast<std::streamoff>(phoff + i * phentsize));
        f.read(reinterpret_cast<char *>(ph.data()), phentsize);
        uint32_t pt = 0;
        std::memcpy(&pt, &ph[0], 4);
        if (pt == 1) {
            std::memcpy(&seg_off, &ph[8], 8);
            std::memcpy(&seg_vaddr, &ph[16], 8);
            break;
        }
    }
    std::vector<uint8_t> fake_img(OFF_DEXT + 64, 0);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_LBASE - seg_vaddr)));
    f.read(reinterpret_cast<char *>(fake_img.data() + OFF_LBASE), 2 * 288);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_LEXT - seg_vaddr)));
    f.read(reinterpret_cast<char *>(fake_img.data() + OFF_LEXT), 2 * 288);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_DBASE - seg_vaddr)));
    f.read(reinterpret_cast<char *>(fake_img.data() + OFF_DBASE), 64);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_DEXT - seg_vaddr)));
    f.read(reinterpret_cast<char *>(fake_img.data() + OFF_DEXT), 64);
    runtime_zlib_native_set_test_base(reinterpret_cast<uint64_t>(fake_img.data()));

    auto call_rc = [&](int32_t type, const uint16_t *lens, uint32_t codes,
                       uint8_t **tbl, uint32_t *bits, uint16_t *work) -> int32_t {
        uint64_t stk[2] = {0xabcd01234567ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = static_cast<uint64_t>(static_cast<uint32_t>(type));
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(lens);
        cpu.regs.r[2] = codes;
        cpu.regs.r[1] = reinterpret_cast<uint64_t>(tbl);
        cpu.regs.r[8] = reinterpret_cast<uint64_t>(bits);
        cpu.regs.r[9] = reinterpret_cast<uint64_t>(work);
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0xabcd01234567ull);
        return static_cast<int32_t>(cpu.regs.r[0]);
    };

    // 1. All-zero lengths (CODES/LENS/DISTS) -> two {0x40, 1, 0} entries, bits=1, ret=0
    for (int32_t type : {0, 1, 2}) {
        uint16_t lens[19]{}, w1[19]{}, w2[19]{};
        std::vector<uint8_t> t1(64, 0xee), t2(64, 0xee);
        uint8_t *p1 = t1.data(), *p2 = t2.data();
        uint32_t b1 = 7, b2 = 7;
        assert(abi_fn(type, lens, 19, &p1, &b1, w1) == 0);
        assert(call_rc(type, lens, 19, &p2, &b2, w2) == 0);
        assert(b1 == 1 && b2 == 1);
        assert(p1 - t1.data() == 8 && p2 - t2.data() == 8);
        assert(t1 == t2 && t1[0] == 0x40 && t1[1] == 1 && t1[4] == 0x40 && t1[5] == 1);
    }

    // 2. Fixed deflate literal/length table (288 codes: 0..143=8, 144..255=9, 256..279=7, 280..287=8)
    {
        uint16_t lens[288]{}, w1[288]{}, w2[288]{};
        for (int i = 0; i <= 143; ++i) lens[i] = 8;
        for (int i = 144; i <= 255; ++i) lens[i] = 9;
        for (int i = 256; i <= 279; ++i) lens[i] = 7;
        for (int i = 280; i <= 287; ++i) lens[i] = 8;
        std::vector<uint8_t> t1(4096, 0), t2(4096, 0);
        uint8_t *p1 = t1.data(), *p2 = t2.data();
        uint32_t b1 = 9, b2 = 9;
        assert(abi_fn(1, lens, 288, &p1, &b1, w1) == 0);
        assert(call_rc(1, lens, 288, &p2, &b2, w2) == 0);
        assert(b1 == 9 && b2 == 9);
        assert((p1 - t1.data()) == 512 * 4);
        assert(t1 == t2);
        // Spot check sym 256 (EOB, 7-bit code 0 -> slot 0): op=0x60, bits=7, val=0
        assert(t1[0] == 0x60 && t1[1] == 7 && t1[2] == 0 && t1[3] == 0);
        // LENS with *bits = 11 (> 10) must fail if max > 10!
        uint16_t lens11[12]{};
        for (int i = 0; i < 10; ++i) lens11[i] = static_cast<uint16_t>(i + 1);
        lens11[10] = 11; lens11[11] = 11;
        uint32_t b11 = 11;
        p1 = t1.data();
        assert(abi_fn(1, lens11, 12, &p1, &b11, w1) == 1);
    }

    // 3. Fixed deflate distance table (30 codes, all len 5)
    {
        uint16_t lens[32]{}, w1[32]{}, w2[32]{};
        for (int i = 0; i < 32; ++i) lens[i] = 5;
        std::vector<uint8_t> t1(1024, 0), t2(1024, 0);
        uint8_t *p1 = t1.data(), *p2 = t2.data();
        uint32_t b1 = 5, b2 = 5;
        assert(abi_fn(2, lens, 32, &p1, &b1, w1) == 0);
        assert(call_rc(2, lens, 32, &p2, &b2, w2) == 0);
        assert(b1 == 5 && b2 == 5 && (p1 - t1.data()) == 32 * 4 && t1 == t2);
        // Entry 0 (dist sym 0): op=16, bits=5, val=1
        assert(t1[0] == 16 && t1[1] == 5 && t1[2] == 1 && t1[3] == 0);
        // Entry for sym 30 (reverse 5-bit 30 = 15): op=64, bits=5, val=0
        assert(t1[15 * 4] == 64 && t1[15 * 4 + 1] == 5);
    }

    // 4. CODES table with subtable (bits=2, max=4) + incomplete/oversubscribed checks
    {
        uint16_t lens[19] = {2, 2, 3, 3, 4, 4, 4, 4}; // 2/4 + 2/8 + 4/16 = 1.0
        uint16_t w1[19]{}, w2[19]{};
        std::vector<uint8_t> t1(1024, 0), t2(1024, 0);
        uint8_t *p1 = t1.data(), *p2 = t2.data();
        uint32_t b1 = 2, b2 = 2;
        assert(abi_fn(0, lens, 8, &p1, &b1, w1) == 0);
        assert(call_rc(0, lens, 8, &p2, &b2, w2) == 0);
        assert(b1 == 2 && b2 == 2 && p1 - t1.data() == p2 - t2.data() && t1 == t2);
        // Oversubscribed CODES returns -1
        uint16_t over[4] = {1, 1, 1, 0};
        p1 = t1.data(); b1 = 2;
        assert(abi_fn(0, over, 3, &p1, &b1, w1) == -1);
        // Incomplete CODES returns -1
        uint16_t inc[4] = {1, 0, 0, 0};
        p1 = t1.data(); b1 = 2;
        assert(abi_fn(0, inc, 1, &p1, &b1, w1) == -1);
        // Incomplete single len=1 LENS succeeds (special zlib case!)
        p1 = t1.data(); b1 = 1;
        assert(abi_fn(1, inc, 1, &p1, &b1, w1) == 0);
        assert(t1[0] == 0 && t1[1] == 1 && t1[4] == 0x40 && t1[5] == 1);
    }

    // 5. ENOUGH_LENS (> 0x5af) failure check with valid deep Huffman tree & small root
    {
        uint16_t lens[286]{}, w1[286]{};
        // Build a complete tree that causes > 1455 entries at root=1? Use 15-bit tail heavy tree.
        for (int i = 0; i < 14; ++i) lens[i] = static_cast<uint16_t>(i + 1);
        lens[14] = 15; lens[15] = 15;
        std::vector<uint8_t> t1(16384, 0);
        uint8_t *p1 = t1.data();
        uint32_t b1 = 1;
        // Root 1 + subtable of 14 bits = 2 + 16384 > 0x5af -> MUST return 1!
        assert(abi_fn(1, lens, 16, &p1, &b1, w1) == 1);
        // Same tree as DISTS (check_enough=0) succeeds
        std::vector<uint8_t> t_big(20000 * 4, 0);
        uint8_t *pb = t_big.data();
        uint32_t bb = 1;
        assert(abi_fn(2, lens, 16, &pb, &bb, w1) == 0);
    }

    runtime_zlib_native_set_test_base(0);
    std::puts("PASS inflate_table (0x2069820: zero/CODES/LENS/DISTS/subtable/*bits<=10/ENOUGH_LENS)");
}

uint32_t ref_crc32(uint32_t crc, const uint8_t *buf, uint32_t len) {
    if (buf == nullptr) return 0u;
    uint32_t c = ~crc;
    for (uint32_t i = 0; i < len; ++i) {
        c ^= buf[i];
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        }
    }
    return ~c;
}

void test_crc32(Crc32Fn abi_fn, BbNativeRc rc_fn) {
    auto call_rc = [&](uint32_t crc, const uint8_t *buf, uint32_t len) -> uint32_t {
        uint64_t stk[2] = {0x261e67000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = static_cast<uint64_t>(crc);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(buf);
        cpu.regs.r[2] = static_cast<uint64_t>(len);
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0x261e67000011ull);
        return static_cast<uint32_t>(cpu.regs.r[0]);
    };

    // NULL buf must return 0 (even when initial crc != 0).
    assert(abi_fn(0u, nullptr, 0u) == 0u);
    assert(abi_fn(0x12345678u, nullptr, 100u) == 0u);
    assert(call_rc(0xdeadbeefu, nullptr, 7u) == 0u);

    // IEEE 802.3 standard check value: crc32("123456789") == 0xcbf43926
    const uint8_t check_vec[] = "123456789";
    assert(abi_fn(0u, check_vec, 9u) == 0xcbf43926u);
    assert(call_rc(0u, check_vec, 9u) == 0xcbf43926u);
    // Empty buffer with non-zero seed returns seed.
    assert(abi_fn(0xabcdef01u, check_vec, 0u) == 0xabcdef01u);
    assert(call_rc(0xabcdef01u, check_vec, 0u) == 0xabcdef01u);

    // Unaligned heads/tails across lengths 0..130 and offsets 0..15.
    std::mt19937 rng(0xc0320001u);
    std::vector<uint8_t> buf(8192);
    for (auto &b : buf) b = static_cast<uint8_t>(rng() & 0xffu);
    for (uint32_t off = 0; off < 16u; ++off) {
        for (uint32_t len = 0; len <= 130u; ++len) {
            const uint32_t seed = rng();
            const uint32_t ref = ref_crc32(seed, buf.data() + off, len);
            assert(abi_fn(seed, buf.data() + off, len) == ref);
            assert(call_rc(seed, buf.data() + off, len) == ref);
        }
    }
    // Large buffer + chained incremental check.
    const uint32_t full = ref_crc32(0u, buf.data(), static_cast<uint32_t>(buf.size()));
    assert(abi_fn(0u, buf.data(), static_cast<uint32_t>(buf.size())) == full);
    assert(call_rc(0u, buf.data(), static_cast<uint32_t>(buf.size())) == full);
    uint32_t chain = 0u;
    size_t pos = 0;
    while (pos < buf.size()) {
        size_t chunk = (rng() % 257u) + 1u;
        if (pos + chunk > buf.size()) chunk = buf.size() - pos;
        chain = abi_fn(chain, buf.data() + pos, static_cast<uint32_t>(chunk));
        pos += chunk;
    }
    assert(chain == full);
    std::puts("PASS crc32 (0x261e670: IEEE 0xedb88320, NULL->0, unaligned 0..15 x 0..130, chained)");
}

// Guest zlib 1.2.3 structs matching 0x2067ac0 offsets.
struct GuestZStream {
    uint8_t *next_in;   // 0x00
    uint32_t avail_in;  // 0x08
    uint32_t pad0c;
    uint64_t total_in;  // 0x10
    uint8_t *next_out;  // 0x18
    uint32_t avail_out; // 0x20
    uint32_t pad24;
    uint64_t total_out; // 0x28
    const char *msg;    // 0x30
    uint8_t *state;     // 0x38
    uint64_t zalloc;    // 0x40
    uint64_t zfree;     // 0x48
    uint64_t opaque;    // 0x50
    int32_t data_type;  // 0x58
    int32_t pad5c;
    uint64_t adler;     // 0x60
};
static_assert(offsetof(GuestZStream, zalloc) == 0x40);
static_assert(offsetof(GuestZStream, opaque) == 0x50);
static_assert(offsetof(GuestZStream, data_type) == 0x58);
static_assert(offsetof(GuestZStream, adler) == 0x60);

struct GuestGzHeader {
    int32_t text;        // 0x00
    int32_t pad04;
    uint64_t time;       // 0x08
    int32_t xflags;      // 0x10
    int32_t os;          // 0x14
    uint8_t *extra;      // 0x18
    uint32_t extra_len;  // 0x20
    uint32_t extra_max;  // 0x24
    uint8_t *name;       // 0x28
    uint32_t name_max;   // 0x30
    uint32_t pad34;
    uint8_t *comment;    // 0x38
    uint32_t comm_max;   // 0x40
    int32_t hcrc;        // 0x44
    int32_t done;        // 0x48
};
static_assert(offsetof(GuestGzHeader, extra) == 0x18);
static_assert(offsetof(GuestGzHeader, name) == 0x28);
static_assert(offsetof(GuestGzHeader, comment) == 0x38);
static_assert(offsetof(GuestGzHeader, done) == 0x48);

struct GuestInflateState {
    int32_t mode;          // 0x00
    int32_t last;          // 0x04
    int32_t wrap;          // 0x08
    int32_t havedict;      // 0x0c
    int32_t flags;         // 0x10
    uint32_t dmax;         // 0x14
    uint64_t check;        // 0x18
    uint64_t total;        // 0x20
    GuestGzHeader *head;   // 0x28
    uint32_t wbits;        // 0x30
    uint32_t wsize;        // 0x34
    uint32_t whave;        // 0x38
    uint32_t wnext;        // 0x3c
    uint8_t *window;       // 0x40
    uint64_t hold;         // 0x48
    uint32_t bits;         // 0x50
    uint32_t length;       // 0x54
    uint32_t offset;       // 0x58
    uint32_t extra;        // 0x5c
    uint8_t *lencode;      // 0x60
    uint8_t *distcode;     // 0x68
    uint32_t lenbits;      // 0x70
    uint32_t distbits;     // 0x74
    uint32_t ncode;        // 0x78
    uint32_t nlen;         // 0x7c
    uint32_t ndist;        // 0x80
    uint32_t have;         // 0x84
    uint8_t *next;         // 0x88
    uint16_t lens[320];    // 0x90
    uint16_t work[288];    // 0x310
    uint8_t codes[1444 * 4]; // 0x550
};
static_assert(offsetof(GuestInflateState, head) == 0x28);
static_assert(offsetof(GuestInflateState, wbits) == 0x30);
static_assert(offsetof(GuestInflateState, lencode) == 0x60);
static_assert(offsetof(GuestInflateState, lens) == 0x90);
static_assert(offsetof(GuestInflateState, work) == 0x310);
static_assert(offsetof(GuestInflateState, codes) == 0x550);

static std::vector<uint8_t> zlib_deflate_bytes(const std::vector<uint8_t> &plain, int level,
                                               int windowBits, int strategy,
                                               gz_header *gz = nullptr,
                                               const std::vector<uint8_t> *dict = nullptr) {
    z_stream zs{};
    int rc = deflateInit2(&zs, level, Z_DEFLATED, windowBits, 8, strategy);
    assert(rc == Z_OK);
    if (gz) assert(deflateSetHeader(&zs, gz) == Z_OK);
    if (dict) assert(deflateSetDictionary(&zs, dict->data(), static_cast<uInt>(dict->size())) == Z_OK);
    std::vector<uint8_t> out(plain.size() * 2 + 256);
    zs.next_in = const_cast<Bytef *>(plain.data());
    zs.avail_in = static_cast<uInt>(plain.size());
    zs.next_out = out.data();
    zs.avail_out = static_cast<uInt>(out.size());
    rc = deflate(&zs, Z_FINISH);
    assert(rc == Z_STREAM_END);
    out.resize(zs.total_out);
    deflateEnd(&zs);
    return out;
}

static void clear_mock_allocs() {
    for (void *p : g_mock_allocs) std::free(p);
    g_mock_allocs.clear();
}

void test_inflate(InflateFn abi_fn, BbNativeRc rc_fn) {
    // Load real lenfix/distfix/lbase/lext/dbase/dext tables from eboot.elf.
    std::vector<const char *> paths;
    if (const char *env = std::getenv("BB_EBOOT_ELF")) paths.push_back(env);
    paths.push_back("bloodborne-ios/runtime/recomp/out/eboot.elf");
    paths.push_back("../bloodborne-ios/runtime/recomp/out/eboot.elf");
    paths.push_back("runtime/recomp/out/eboot.elf");
    const char *found = nullptr;
    for (const char *p : paths) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) { found = p; break; }
    }
    assert(found != nullptr);
    std::ifstream f(found, std::ios::binary);
    uint8_t eh[64]{};
    f.read(reinterpret_cast<char *>(eh), 64);
    uint64_t phoff = 0, seg_off = 0, seg_vaddr = 0;
    uint16_t phentsize = 0, phnum = 0;
    std::memcpy(&phoff, &eh[32], 8);
    std::memcpy(&phentsize, &eh[54], 2);
    std::memcpy(&phnum, &eh[56], 2);
    for (uint16_t i = 0; i < phnum; ++i) {
        std::vector<uint8_t> ph(phentsize);
        f.seekg(static_cast<std::streamoff>(phoff + i * phentsize));
        f.read(reinterpret_cast<char *>(ph.data()), phentsize);
        uint32_t pt = 0;
        std::memcpy(&pt, &ph[0], 4);
        if (pt == 1) {
            std::memcpy(&seg_off, &ph[8], 8);
            std::memcpy(&seg_vaddr, &ph[16], 8);
            break;
        }
    }
    // Load the rodata block covering lenfix/distfix/lbase/lext/dbase/dext.
    std::vector<uint8_t> fake_img(OFF_DEXT + 64, 0);
    f.seekg(static_cast<std::streamoff>(seg_off + (OFF_LENFIX - seg_vaddr)));
    f.read(reinterpret_cast<char *>(fake_img.data() + OFF_LENFIX), (OFF_DEXT + 64) - OFF_LENFIX);
    runtime_zlib_native_set_test_base(reinterpret_cast<uint64_t>(fake_img.data()));

    auto call_rc = [&](GuestZStream *strm, int32_t flush) -> int32_t {
        uint64_t stk[2] = {0x2067ac000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(strm);
        cpu.regs.r[6] = static_cast<uint64_t>(static_cast<uint32_t>(flush));
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0x2067ac000011ull);
        return static_cast<int32_t>(cpu.regs.r[0]);
    };

    auto run_stream = [&](const std::vector<uint8_t> &comp, int wrap, uint32_t wbits,
                          size_t in_chunk, size_t out_chunk, bool use_rc, int flush_mode,
                          GuestGzHeader *head, const std::vector<uint8_t> *dict,
                          const std::vector<uint8_t> &expected) {
        GuestInflateState st{};
        st.mode = 0; // HEAD
        st.wrap = wrap;
        st.wbits = wbits;
        st.dmax = 32768u;
        st.head = head;
        GuestZStream zs{};
        zs.state = reinterpret_cast<uint8_t *>(&st);
        zs.zalloc = MOCK_ZALLOC_ADDR;
        std::vector<uint8_t> out(expected.size() + 128, 0xcc);
        size_t ipos = 0, opos = 0;
        int rc = Z_OK;
        for (int iter = 0; iter < 500000; ++iter) {
            const size_t ich = std::min(in_chunk, comp.size() - ipos);
            const size_t och = std::min(out_chunk, out.size() - opos);
            zs.next_in = const_cast<uint8_t *>(comp.data() + ipos);
            zs.avail_in = static_cast<uint32_t>(ich);
            zs.next_out = out.data() + opos;
            zs.avail_out = static_cast<uint32_t>(och);
            rc = use_rc ? call_rc(&zs, flush_mode) : abi_fn(&zs, flush_mode);
            ipos = static_cast<size_t>(zs.next_in - comp.data());
            opos = static_cast<size_t>(zs.next_out - out.data());
            if (rc == Z_NEED_DICT && dict) {
                assert(st.window == nullptr);
                st.window = static_cast<uint8_t *>(std::calloc(1u << wbits, 1));
                g_mock_allocs.push_back(st.window);
                st.wsize = 1u << wbits;
                st.wnext = 0;
                st.whave = static_cast<uint32_t>(dict->size());
                std::memcpy(st.window, dict->data(), dict->size());
                st.wnext = static_cast<uint32_t>(dict->size() % st.wsize);
                st.havedict = 1;
                st.mode = 10; // DICT
                continue;
            }
            if (rc == Z_STREAM_END) break;
            if (rc == Z_BUF_ERROR && ipos < comp.size()) continue;
            assert(rc == Z_OK);
        }
        assert(rc == Z_STREAM_END);
        assert(ipos == comp.size());
        // Stock zlib 1.2.3 returns Z_NEED_DICT before inf_leave updates total_in (6 header+dictid bytes).
        assert(zs.total_in == (dict ? comp.size() - 6u : comp.size()));
        assert(zs.total_out == expected.size());
        assert(std::memcmp(out.data(), expected.data(), expected.size()) == 0);
        clear_mock_allocs();
    };

    // Build rich payload mixing compressible runs, repeated windows, and random bytes.
    std::mt19937 rng(0x2067ac0u);
    std::vector<uint8_t> plain(40000);
    for (size_t i = 0; i < plain.size(); ++i) {
        if (i % 512 < 200) plain[i] = static_cast<uint8_t>('A' + (i % 26));
        else if (i % 512 < 350) plain[i] = plain[i - 200];
        else plain[i] = static_cast<uint8_t>(rng() & 0xffu);
    }

    // 1. Stored, fixed Huffman, dynamic Huffman (zlib wrap=1) — single-shot & streaming.
    for (auto cfg : {std::pair<int, int>{Z_NO_COMPRESSION, Z_DEFAULT_STRATEGY},
                     {Z_DEFAULT_COMPRESSION, Z_FIXED},
                     {Z_DEFAULT_COMPRESSION, Z_DEFAULT_STRATEGY},
                     {Z_BEST_COMPRESSION, Z_DEFAULT_STRATEGY}}) {
        auto comp = zlib_deflate_bytes(plain, cfg.first, 15, cfg.second);
        run_stream(comp, 1, 15, comp.size(), plain.size() + 64, false, Z_NO_FLUSH, nullptr, nullptr, plain);
        run_stream(comp, 1, 15, comp.size(), plain.size() + 64, true, Z_FINISH, nullptr, nullptr, plain);
        run_stream(comp, 1, 15, 7, 13, true, Z_NO_FLUSH, nullptr, nullptr, plain);
        run_stream(comp, 1, 15, 1, 1, false, Z_NO_FLUSH, nullptr, nullptr, plain);
    }

    // 2. Raw deflate (wrap=0) — single-shot & tiny chunks forcing window wrap.
    {
        std::vector<uint8_t> small(plain.begin(), plain.begin() + 9000);
        auto comp = zlib_deflate_bytes(small, Z_DEFAULT_COMPRESSION, -12, Z_DEFAULT_STRATEGY);
        run_stream(comp, 0, 12, comp.size(), small.size() + 64, true, Z_FINISH, nullptr, nullptr, small);
        run_stream(comp, 0, 12, 3, 5, false, Z_NO_FLUSH, nullptr, nullptr, small);
    }

    // 3. Gzip (wrap=2) with full gz_header (EXTRA, NAME, COMMENT, HCRC) + 1-byte header streaming.
    {
        uint8_t ex_in[] = {0xde, 0xad, 0xbe, 0xef, 0x42};
        char name_in[] = "bloodborne_test.bin";
        char comm_in[] = "zlib inflate differential check";
        gz_header gzh{};
        gzh.text = 1;
        gzh.time = 0x12345678u;
        gzh.os = 3;
        gzh.extra = ex_in; gzh.extra_len = sizeof(ex_in);
        gzh.name = reinterpret_cast<Bytef *>(name_in);
        gzh.comment = reinterpret_cast<Bytef *>(comm_in);
        gzh.hcrc = 1;
        auto comp = zlib_deflate_bytes(plain, Z_DEFAULT_COMPRESSION, 15 + 16, Z_DEFAULT_STRATEGY, &gzh);

        uint8_t ex_out[16]{}, name_out[64]{}, comm_out[64]{};
        GuestGzHeader gh{};
        gh.extra = ex_out; gh.extra_max = sizeof(ex_out);
        gh.name = name_out; gh.name_max = sizeof(name_out);
        gh.comment = comm_out; gh.comm_max = sizeof(comm_out);
        run_stream(comp, 2, 15, 1, 29, true, Z_NO_FLUSH, &gh, nullptr, plain);
        assert(gh.done == 1 && gh.text == 1 && gh.hcrc == 1 && gh.os == 3);
        assert(gh.time == 0x12345678u && gh.extra_len == sizeof(ex_in));
        assert(std::memcmp(ex_out, ex_in, sizeof(ex_in)) == 0);
        assert(std::strcmp(reinterpret_cast<char *>(name_out), name_in) == 0);
        assert(std::strcmp(reinterpret_cast<char *>(comm_out), comm_in) == 0);
    }

    // 4. Preset dictionary (Z_NEED_DICT) + dictionary resume.
    {
        std::vector<uint8_t> dict(plain.begin(), plain.begin() + 1024);
        std::vector<uint8_t> body(plain.begin() + 512, plain.begin() + 4096);
        auto comp = zlib_deflate_bytes(body, Z_DEFAULT_COMPRESSION, 15, Z_DEFAULT_STRATEGY, nullptr, &dict);
        run_stream(comp, 1, 15, comp.size(), body.size() + 64, true, Z_NO_FLUSH, nullptr, &dict, body);
    }

    // 5. Z_BLOCK stops at block boundary (data_type & 128).
    {
        auto comp = zlib_deflate_bytes(plain, Z_DEFAULT_COMPRESSION, 15, Z_DEFAULT_STRATEGY);
        GuestInflateState st{}; st.wrap = 1; st.wbits = 15; st.dmax = 32768u;
        GuestZStream zs{}; zs.state = reinterpret_cast<uint8_t *>(&st); zs.zalloc = MOCK_ZALLOC_ADDR;
        std::vector<uint8_t> out(plain.size() + 64);
        zs.next_in = comp.data(); zs.avail_in = static_cast<uint32_t>(comp.size());
        zs.next_out = out.data(); zs.avail_out = static_cast<uint32_t>(out.size());
        int rc = abi_fn(&zs, Z_BLOCK);
        assert(rc == Z_OK && (zs.data_type & 128) != 0);
        clear_mock_allocs();
    }

    // 6. Error paths: NULL args, bad header, bad checksum, bad length, OOM window alloc, Z_BUF_ERROR.
    {
        assert(abi_fn(nullptr, Z_NO_FLUSH) == Z_STREAM_ERROR);
        GuestInflateState st{}; st.wrap = 1; st.wbits = 15; st.dmax = 32768u;
        uint8_t out[64]{};
        uint8_t bad_hdr[4] = {0x78, 0x00, 0x00, 0x00};
        GuestZStream zs{}; zs.state = reinterpret_cast<uint8_t *>(&st);
        zs.next_in = bad_hdr; zs.avail_in = 4; zs.next_out = out; zs.avail_out = sizeof(out);
        assert(abi_fn(&zs, Z_NO_FLUSH) == Z_DATA_ERROR && zs.msg != nullptr);

        // Bad method
        st = {}; st.wrap = 1; st.wbits = 15;
        uint8_t bad_method[4] = {0x79, 0x9b, 0x00, 0x00};
        zs = {}; zs.state = reinterpret_cast<uint8_t *>(&st);
        zs.next_in = bad_method; zs.avail_in = 4; zs.next_out = out; zs.avail_out = sizeof(out);
        assert(abi_fn(&zs, Z_NO_FLUSH) == Z_DATA_ERROR && zs.msg != nullptr);

        // Bad adler32 trailer
        std::vector<uint8_t> tiny = {'h', 'e', 'l', 'l', 'o'};
        auto comp = zlib_deflate_bytes(tiny, Z_DEFAULT_COMPRESSION, 15, Z_DEFAULT_STRATEGY);
        comp.back() ^= 0xffu;
        st = {}; st.wrap = 1; st.wbits = 15;
        zs = {}; zs.state = reinterpret_cast<uint8_t *>(&st); zs.zalloc = MOCK_ZALLOC_ADDR;
        zs.next_in = comp.data(); zs.avail_in = static_cast<uint32_t>(comp.size());
        zs.next_out = out; zs.avail_out = sizeof(out);
        assert(abi_fn(&zs, Z_FINISH) == Z_DATA_ERROR && zs.msg != nullptr);
        clear_mock_allocs();

        // Bad gzip length trailer
        auto gcomp = zlib_deflate_bytes(tiny, Z_DEFAULT_COMPRESSION, 15 + 16, Z_DEFAULT_STRATEGY);
        gcomp.back() ^= 0x01u;
        st = {}; st.wrap = 2; st.wbits = 15;
        zs = {}; zs.state = reinterpret_cast<uint8_t *>(&st); zs.zalloc = MOCK_ZALLOC_ADDR;
        zs.next_in = gcomp.data(); zs.avail_in = static_cast<uint32_t>(gcomp.size());
        zs.next_out = out; zs.avail_out = sizeof(out);
        assert(abi_fn(&zs, Z_FINISH) == Z_DATA_ERROR && zs.msg != nullptr);
        clear_mock_allocs();

        // OOM from zalloc -> Z_MEM_ERROR
        auto comp2 = zlib_deflate_bytes(plain, Z_DEFAULT_COMPRESSION, 15, Z_DEFAULT_STRATEGY);
        std::vector<uint8_t> out2(1024);
        st = {}; st.wrap = 1; st.wbits = 15;
        zs = {}; zs.state = reinterpret_cast<uint8_t *>(&st); zs.zalloc = MOCK_ZALLOC_ADDR;
        zs.next_in = comp2.data(); zs.avail_in = static_cast<uint32_t>(comp2.size());
        zs.next_out = out2.data(); zs.avail_out = static_cast<uint32_t>(out2.size());
        g_mock_zalloc_fail = true;
        assert(call_rc(&zs, Z_NO_FLUSH) == Z_MEM_ERROR && st.mode == 28);
        g_mock_zalloc_fail = false;

        // Z_BUF_ERROR when no input/output progress
        st = {}; st.wrap = 1; st.wbits = 15;
        zs = {}; zs.state = reinterpret_cast<uint8_t *>(&st);
        zs.next_in = comp2.data(); zs.avail_in = 0; zs.next_out = out2.data(); zs.avail_out = 16;
        assert(abi_fn(&zs, Z_NO_FLUSH) == Z_BUF_ERROR);
    }

    runtime_zlib_native_set_test_base(0);
    std::printf("PASS inflate (0x2067ac0: stored/fixed/dyn/raw/gzip/dict/Z_BLOCK/streaming/errors, zalloc=%d)\n",
                g_mock_zalloc_calls);
}

} // namespace

int main() {
    test_live_eboot_hashes();

    const void *native_fns[5]{};
    BbNativeRc rc_fns[5]{};
    uint64_t offsets[5]{};
    size_t sizes[5]{};
    int count = 0;
    runtime_zlib_native_get_test_hooks(native_fns, rc_fns, offsets, sizes, 5, &count);
    assert(count == 5);
    assert(offsets[0] == OFF_ADLER32 && sizes[0] == SZ_ADLER32);
    assert(offsets[1] == OFF_INFLATE_FAST && sizes[1] == SZ_INFLATE_FAST);
    assert(offsets[2] == OFF_INFLATE_TABLE && sizes[2] == SZ_INFLATE_TABLE);
    assert(offsets[3] == OFF_CRC32 && sizes[3] == SZ_CRC32);
    assert(offsets[4] == OFF_INFLATE && sizes[4] == SZ_INFLATE);

    test_adler32(reinterpret_cast<AdlerFn>(const_cast<void *>(native_fns[0])), rc_fns[0]);
    test_inflate_fast(reinterpret_cast<InflateFastFn>(const_cast<void *>(native_fns[1])), rc_fns[1]);
    test_inflate_table(reinterpret_cast<InflateTableFn>(const_cast<void *>(native_fns[2])), rc_fns[2]);
    test_crc32(reinterpret_cast<Crc32Fn>(const_cast<void *>(native_fns[3])), rc_fns[3]);
    test_inflate(reinterpret_cast<InflateFn>(const_cast<void *>(native_fns[4])), rc_fns[4]);
    runtime_zlib_native_report();
    return 0;
}
