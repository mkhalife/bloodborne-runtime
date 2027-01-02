/* Standalone unit tests for the FMOD ARM64/NEON kernels in runtime_fmod_native.c:
 *   - 0xdc54a0 (183 B):  mono -> stereo gain-accumulate (xmm0, xmm1)
 *   - 0xdc5560 (168 B):  stereo -> stereo diagonal gain-accumulate (xmm0, xmm1)
 *   - 0xdc5610 (316 B):  mono -> 6ch gain-accumulate
 *   - 0xdc5750 (282 B):  6ch -> 6ch diagonal gain-accumulate
 *   - 0xdc5870 (284 B):  mono -> 8ch gain-accumulate
 *   - 0xdc5990 (346 B):  stereo -> 8ch mix-matrix gain-accumulate (7th arg on stack)
 *   - 0xdc5af0 (56 B):   8ch -> 8ch diagonal gain-accumulate
 *   - 0xd84120 (734 B):  MixMatrix linear gain ramp
 *   - 0xd82910 (6146 B): MixMatrix processor
 *   - 0xd921e0 (2819 B): 2-pole cascaded one-pole lowpass filter
 *   - 0xd88290 (3298 B): Echo int16 ring-buffer DSP
 *   - 0xdc7480 (667 B):  Resampler_Linear_Int16_Mono
 *   - 0xdc7720 (593 B):  Resampler_Linear_Int16_Stereo
 *
 * Links against runtime_fmod_native.c compiled as strict C11 with mocked bbcpu registration
 * hooks, testing both ABI and _rc entrypoints plus real eboot.elf FNV-1a hashes when available.
 *
 * Build & run (macOS arm64):
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -arch arm64 -DBB_HAVE_BBCPU \
 *      -DBB_FMOD_NATIVE_TEST_EXPORTS \
 *      -Ibloodborne-ios/runtime/src -Ibloodborne-ios/runtime/bbcpu/src \
 *      -c bloodborne-ios/runtime/src/runtime_fmod_native.c -o /tmp/runtime_fmod_native.o
 *   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -arch arm64 \
 *      -DBB_FMOD_NATIVE_TEST_EXPORTS \
 *      bloodborne-ios/runtime/tests/test_fmod_native.cpp /tmp/runtime_fmod_native.o \
 *      -lm -o /tmp/test_fmod_native && /tmp/test_fmod_native
 */
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

#pragma STDC FP_CONTRACT OFF

struct BbGuestRegs {
    uint64_t r[16];
    uint64_t rip;
    uint64_t flags;
};

struct BbCpu {
    BbGuestRegs regs;
    uint8_t pad_v0[0x90 - sizeof(BbGuestRegs)];
    uint8_t v0[0x20];
    uint8_t v1[0x20];
    uint8_t pad_fs[0x298 - 0xd0];
    uint64_t fs_base;
    uint8_t tail[0x20];
};
static_assert(offsetof(BbCpu, v0) == 0x90, "BbCpu::v0 offset mismatch");
static_assert(offsetof(BbCpu, v1) == 0xb0, "BbCpu::v1 offset mismatch");
static_assert(offsetof(BbCpu, fs_base) == 0x298, "BbCpu::fs_base offset mismatch");

using BbNativeRc = void (*)(BbCpu *);

struct RegisteredHook {
    const void *native_fn = nullptr;
    BbNativeRc rc_fn = nullptr;
    size_t excl_size = 0;
};

static std::unordered_map<uint64_t, RegisteredHook> g_hooks;
static int g_mock_native_calls = 0;

extern "C" {
void runtime_fmod_native_load(uint64_t image_base);
#ifdef BB_FMOD_NATIVE_TEST_EXPORTS
void runtime_fmod_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                        uint64_t *out_offsets, size_t *out_sizes,
                                        int max_count, int *out_count);
void runtime_fmod_native_set_floor_gain(const float *ptr);
void runtime_fmod_native_set_denorm_ptr(uint32_t *ptr);
#endif

int bbcpu_enabled(void) { return 1; }
void bbcpu_set_native(uint64_t address, const void *fn) { g_hooks[address].native_fn = fn; }
void bbcpu_set_native_rc(uint64_t address, BbNativeRc fn) { g_hooks[address].rc_fn = fn; }
void bbcpu_recomp_exclude(uint64_t address, size_t size) { g_hooks[address].excl_size = size; }
void bbcpu_note_native_call(void) { ++g_mock_native_calls; }
void bbcpu_note_native_call_cpu(BbCpu *cpu) { (void)cpu; ++g_mock_native_calls; }
BbGuestRegs *bbcpu_rc_regs(BbCpu *cpu) { return &cpu->regs; }
}

namespace {

enum : uint64_t {
    OFF_DC54A0 = 0xdc54a0u,
    OFF_DC5560 = 0xdc5560u,
    OFF_DC5610 = 0xdc5610u,
    OFF_DC5750 = 0xdc5750u,
    OFF_DC5870 = 0xdc5870u,
    OFF_DC5990 = 0xdc5990u,
    OFF_DC5AF0 = 0xdc5af0u,
    OFF_MIX_RAMP = 0xd84120u,
    OFF_MIX_MATRIX = 0xd82910u,
    OFF_LOWPASS = 0xd921e0u,
    OFF_ECHO = 0xd88290u,
    OFF_SFX_REVERB = 0xe106d0u,
    OFF_DOWNMIX = 0xe11460u,
    OFF_DENORM_BIAS = 0x511d1a4u,
    OFF_RESAMPLE_MONO = 0xdc7480u,
    OFF_RESAMPLE_STEREO = 0xdc7720u,
    OFF_RESAMPLE_NOINTERP = 0x0d9b6e0u,
    OFF_LIMITER = 0x0d81a40u,
    OFF_RESAMPLE_LINEAR = 0x0dc6700u,
    OFF_FREESLOT = 0x0d22a30u,
    OFF_FLANGE = 0x0d8ad50u,

    SIZE_DC54A0 = 0x0b7u,
    SIZE_DC5560 = 0x0a8u,
    SIZE_DC5610 = 0x13cu,
    SIZE_DC5750 = 0x11au,
    SIZE_DC5870 = 0x11cu,
    SIZE_DC5990 = 0x15au,
    SIZE_DC5AF0 = 0x038u,
    SIZE_MIX_RAMP = 0x2deu,
    SIZE_MIX_MATRIX = 0x1802u,
    SIZE_LOWPASS = 0xb03u,
    SIZE_ECHO = 0xce2u,
    SIZE_SFX_REVERB = 0xd87u,
    SIZE_DOWNMIX = 0x221u,
    SIZE_RESAMPLE_MONO = 0x29bu,
    SIZE_RESAMPLE_STEREO = 0x251u,
    SIZE_RESAMPLE_NOINTERP = 0x98cu,
    SIZE_LIMITER = 0x640u,
    SIZE_RESAMPLE_LINEAR = 0xd7cu,
    SIZE_FREESLOT = 0x041u,
    SIZE_FLANGE = 0x4ecu,
};

constexpr float kMixEps = 1.9999999494757503e-5f;
constexpr float kLpfMaxCutoff = 22000.0f;
constexpr float kLpfInvPi = 0.31830987334251404f;
constexpr float kLpfInv2Pi = 0.15915493667125702f;
constexpr float kLpfNeg3Pi = -0.9549295902252197f;
constexpr float kLpfBiasHz = 66000.0f;
constexpr float kLpfTwoThirds = 0.6666666865348816f;
constexpr float kEchoInv32767 = 3.0518509447574615e-5f;
constexpr float kEchoScale32767 = 32767.0f;

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float bits_f32(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

int64_t f32_ulp_diff(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isnan(a) || std::isnan(b)) return INT64_MAX;
    const uint32_t ua = f32_bits(a);
    const uint32_t ub = f32_bits(b);
    if (ua == ub) return 0;
    auto to_ordered = [](uint32_t u) -> int64_t {
        return (u & 0x80000000u) ? (int64_t)(0x80000000u - u)
                                 : (int64_t)u + 0x80000000LL;
    };
    const int64_t d = to_ordered(ua) - to_ordered(ub);
    return d < 0 ? -d : d;
}

void assert_buf_exact(const std::vector<float> &got, const std::vector<float> &exp,
                      const char *label) {
    assert(got.size() == exp.size());
    for (size_t i = 0; i < got.size(); ++i) {
        const bool both_nan = std::isnan(got[i]) && std::isnan(exp[i]);
        const uint32_t gb = f32_bits(got[i]);
        const uint32_t eb = f32_bits(exp[i]);
        if (!both_nan && gb != eb) {
            std::fprintf(stderr, "FAIL %s [%zu]: got=%.9g (0x%08x) exp=%.9g (0x%08x) ulp=%lld\n",
                         label, i, got[i], gb, exp[i], eb,
                         static_cast<long long>(f32_ulp_diff(got[i], exp[i])));
            std::abort();
        }
    }
}

void assert_i16_exact(const std::vector<int16_t> &got, const std::vector<int16_t> &exp,
                      const char *label) {
    assert(got.size() == exp.size());
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != exp[i]) {
            std::fprintf(stderr, "FAIL %s [%zu]: got=%d exp=%d\n", label, i, got[i], exp[i]);
            std::abort();
        }
    }
}

void write_u16(uint8_t *p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); }
void write_i16(uint8_t *p, int16_t v) { std::memcpy(p, &v, sizeof(v)); }
void write_u32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, sizeof(v)); }
void write_i32(uint8_t *p, int32_t v) { std::memcpy(p, &v, sizeof(v)); }
void write_u64(uint8_t *p, uint64_t v) { std::memcpy(p, &v, sizeof(v)); }
void write_f32(uint8_t *p, float v) { std::memcpy(p, &v, sizeof(v)); }

uint16_t read_u16(const uint8_t *p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
float read_f32(const uint8_t *p) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void set_cpu_xmm0(BbCpu &cpu, float v) { std::memcpy(cpu.v0, &v, sizeof(v)); }
void set_cpu_xmm1(BbCpu &cpu, float v) { std::memcpy(cpu.v1, &v, sizeof(v)); }

struct HookTable {
    std::unordered_map<uint64_t, const void *> native;
    std::unordered_map<uint64_t, BbNativeRc> rc;
};

HookTable load_test_hooks() {
    HookTable t;
#ifdef BB_FMOD_NATIVE_TEST_EXPORTS
    const void *nfn[21] = {};
    BbNativeRc rfn[21] = {};
    uint64_t offs[21] = {};
    size_t szs[21] = {};
    int count = 0;
    runtime_fmod_native_get_test_hooks(nfn, rfn, offs, szs, 21, &count);
    assert(count == 20);
    for (int i = 0; i < count; ++i) {
        t.native[offs[i]] = nfn[i];
        t.rc[offs[i]] = rfn[i];
    }
#endif
    return t;
}

std::string find_eboot_elf() {
    std::vector<std::string> candidates;
    if (const char *env = std::getenv("BB_EBOOT_ELF")) {
        if (*env) candidates.emplace_back(env);
    }
    candidates.emplace_back("bloodborne-ios/runtime/recomp/out/eboot.elf");
    candidates.emplace_back("../runtime/recomp/out/eboot.elf");
    candidates.emplace_back("runtime/recomp/out/eboot.elf");
    candidates.emplace_back("../recomp/out/eboot.elf");
    for (const auto &path : candidates) {
        std::ifstream f(path, std::ios::binary);
        if (f.good()) return path;
    }
    return {};
}

std::vector<uint8_t> load_elf_image(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    assert(f.good());
    uint8_t ehdr[64] = {};
    f.read(reinterpret_cast<char *>(ehdr), sizeof(ehdr));
    assert(ehdr[0] == 0x7f && ehdr[1] == 'E' && ehdr[2] == 'L' && ehdr[3] == 'F');
    uint64_t e_phoff = 0;
    uint16_t e_phentsize = 0, e_phnum = 0;
    std::memcpy(&e_phoff, ehdr + 32, sizeof(e_phoff));
    std::memcpy(&e_phentsize, ehdr + 54, sizeof(e_phentsize));
    std::memcpy(&e_phnum, ehdr + 56, sizeof(e_phnum));
    assert(e_phentsize >= 56);

    uint64_t max_end = 0;
    struct Seg {
        uint64_t off, vaddr, filesz;
    };
    std::vector<Seg> segs;
    for (uint16_t i = 0; i < e_phnum; ++i) {
        uint8_t ph[56] = {};
        f.seekg(static_cast<std::streamoff>(e_phoff + i * e_phentsize));
        f.read(reinterpret_cast<char *>(ph), sizeof(ph));
        uint32_t p_type = 0;
        uint64_t p_off = 0, p_vaddr = 0, p_filesz = 0;
        std::memcpy(&p_type, ph + 0, 4);
        std::memcpy(&p_off, ph + 8, 8);
        std::memcpy(&p_vaddr, ph + 16, 8);
        std::memcpy(&p_filesz, ph + 32, 8);
        if (p_type == 1) {
            segs.push_back({p_off, p_vaddr, p_filesz});
            max_end = std::max(max_end, p_vaddr + p_filesz);
        }
    }
    std::vector<uint8_t> image(static_cast<size_t>(max_end), 0);
    for (const auto &seg : segs) {
        f.seekg(static_cast<std::streamoff>(seg.off));
        f.read(reinterpret_cast<char *>(image.data() + seg.vaddr),
               static_cast<std::streamsize>(seg.filesz));
    }
    return image;
}

void call_rc(BbNativeRc fn, BbCpu &cpu, uint64_t ret_addr = 0xdeadbeef00001234ull,
             const uint64_t *stack_args = nullptr, size_t n_stack = 0) {
    uint64_t fake_stack[16] = {};
    fake_stack[0] = ret_addr;
    for (size_t i = 0; i < n_stack; ++i) fake_stack[1 + i] = stack_args[i];
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(fake_stack);
    cpu.regs.rip = 0;
    fn(static_cast<BbCpu *>(&cpu));
    assert(cpu.regs.rip == ret_addr);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(fake_stack + 1));
}

void rand_floats(std::mt19937 &rng, std::vector<float> &v, float lo = -2.0f, float hi = 2.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto &x : v) x = dist(rng);
}

/* ============================================================================
 * Reference implementations matching exact x86-64 SSE/AVX instruction order
 * ============================================================================ */

void ref_dc54a0(const float *in, float *out, uint32_t count, float g0, float g1) {
    for (uint32_t i = 0; i < count; ++i) {
        out[2 * i + 0] = (g0 * in[i]) + out[2 * i + 0];
        out[2 * i + 1] = (g1 * in[i]) + out[2 * i + 1];
    }
}

void ref_dc5560(const float *in, float *out, uint32_t count, float g0, float g1) {
    for (uint32_t i = 0; i < count; ++i) {
        out[2 * i + 0] = (g0 * in[2 * i + 0]) + out[2 * i + 0];
        out[2 * i + 1] = (g1 * in[2 * i + 1]) + out[2 * i + 1];
    }
}

void ref_dc5610(const float *in, float *out, uint32_t count, const float *g0, const float *g1) {
    for (uint32_t i = 0; i < count; ++i) {
        for (int c = 0; c < 4; ++c) out[6 * i + c] = (g0[c] * in[i]) + out[6 * i + c];
        out[6 * i + 4] = (g1[0] * in[i]) + out[6 * i + 4];
        out[6 * i + 5] = (g1[1] * in[i]) + out[6 * i + 5];
    }
}

void ref_dc5750(const float *in, float *out, uint32_t count, const float *g0, const float *g1) {
    for (uint32_t i = 0; i < count; ++i) {
        for (int c = 0; c < 4; ++c) out[6 * i + c] = (g0[c] * in[6 * i + c]) + out[6 * i + c];
        out[6 * i + 4] = (g1[0] * in[6 * i + 4]) + out[6 * i + 4];
        out[6 * i + 5] = (g1[1] * in[6 * i + 5]) + out[6 * i + 5];
    }
}

void ref_dc5870(const float *in, float *out, uint32_t count, const float *g0, const float *g1) {
    for (uint32_t i = 0; i < count; ++i) {
        for (int c = 0; c < 4; ++c) out[8 * i + c] = (g0[c] * in[i]) + out[8 * i + c];
        for (int c = 0; c < 4; ++c) out[8 * i + 4 + c] = (g1[c] * in[i]) + out[8 * i + 4 + c];
    }
}

void ref_dc5990(const float *in, float *out, uint32_t count,
                const float *g00, const float *g01, const float *g10, const float *g11) {
    const float a0[8] = {g00[0], g00[1], g00[2], g00[3], g10[0], g10[1], g10[2], g10[3]};
    const float a1[8] = {g01[0], g01[1], g01[2], g01[3], g11[0], g11[1], g11[2], g11[3]};
    for (uint32_t i = 0; i < count; ++i) {
        for (int c = 0; c < 8; ++c) {
            out[8 * i + c] = (a1[c] * in[2 * i + 1]) + ((a0[c] * in[2 * i + 0]) + out[8 * i + c]);
        }
    }
}

void ref_dc5af0(const float *in, float *out, uint32_t count, const float *g0, const float *g1) {
    for (uint32_t i = 0; i < count; ++i) {
        for (int c = 0; c < 4; ++c) out[8 * i + c] = (g0[c] * in[8 * i + c]) + out[8 * i + c];
        for (int c = 0; c < 4; ++c) out[8 * i + 4 + c] = (g1[c] * in[8 * i + 4 + c]) + out[8 * i + 4 + c];
    }
}

int32_t ref_mix_ramp(uint8_t *s, float *out, const float *in,
                     int32_t out_ch, int32_t in_ch, uint32_t ramp_frames) {
    for (uint32_t f = 0; f < ramp_frames; ++f) {
        const float *in_f = in + static_cast<ptrdiff_t>(f) * in_ch;
        for (int32_t oc = 0; oc < out_ch; ++oc) {
            float *cur = reinterpret_cast<float *>(*reinterpret_cast<uint64_t *>(s + 0x90 + oc * 8));
            const float *delta =
                reinterpret_cast<const float *>(*reinterpret_cast<uint64_t *>(s + 0xd0 + oc * 8));
            const float ov = out[oc];
            float acc = 0.0f;
            int32_t k = 0;
            const int32_t vec_end = in_ch & ~15;
            if (vec_end > 0) {
                const uintptr_t clo = reinterpret_cast<uintptr_t>(cur);
                const uintptr_t chi = reinterpret_cast<uintptr_t>(cur + in_ch - 1);
                const uintptr_t dlo = reinterpret_cast<uintptr_t>(delta);
                const uintptr_t dhi = reinterpret_cast<uintptr_t>(delta + in_ch - 1);
                const uintptr_t ilo = reinterpret_cast<uintptr_t>(in_f);
                const uintptr_t ihi = reinterpret_cast<uintptr_t>(in_f + in_ch - 1);
                if (!((dlo <= chi) && (clo <= dhi)) && !((ilo <= chi) && (clo <= ihi))) {
                    float s1[8] = {}, s2[8] = {};
                    for (; k < vec_end; k += 16) {
                        for (int j = 0; j < 8; ++j) {
                            const float c = cur[k + j];
                            s1[j] = s1[j] + (in_f[k + j] * c);
                            cur[k + j] = c + delta[k + j];
                        }
                        for (int j = 0; j < 8; ++j) {
                            const float c = cur[k + 8 + j];
                            s2[j] = s2[j] + (in_f[k + 8 + j] * c);
                            cur[k + 8 + j] = c + delta[k + 8 + j];
                        }
                    }
                    float lo4[4];
                    for (int j = 0; j < 4; ++j) lo4[j] = (s2[j] + s1[j]) + (s2[j + 4] + s1[j + 4]);
                    acc = (lo4[0] + lo4[2]) + (lo4[1] + lo4[3]);
                }
            }
            for (; k < in_ch; ++k) {
                const float c = cur[k];
                acc = acc + (c * in_f[k]);
                cur[k] = c + delta[k];
            }
            out[oc] = ov + acc;
        }
        if (out_ch > 0) out += out_ch;
    }
    const uint16_t rem = static_cast<uint16_t>(read_u16(s + 0x120) - static_cast<uint16_t>(ramp_frames));
    write_u16(s + 0x120, rem);
    if (rem == 0) {
        const int16_t nout = static_cast<int16_t>(read_u16(s + 0x48));
        const int16_t nin = static_cast<int16_t>(read_u16(s + 0x4a));
        const float overall = read_f32(s + 0x124);
        for (int oc = 0; oc < nout; ++oc) {
            const float *tgt =
                reinterpret_cast<const float *>(*reinterpret_cast<uint64_t *>(s + 0x50 + oc * 8));
            float *cur = reinterpret_cast<float *>(*reinterpret_cast<uint64_t *>(s + 0x90 + oc * 8));
            for (int ic = 0; ic < nin; ++ic) cur[ic] = tgt[ic] * overall;
        }
    }
    return 0;
}

int32_t ref_lowpass(uint8_t *s, const float *in, float *out, uint32_t length, int32_t ch,
                    uint32_t *denorm_ptr) {
    if (!in) return 0;
    const float last_c = read_f32(s + 0x1d8);
    const float cut = read_f32(s + 0x1dc);
    float coeff = read_f32(s + 0x260);
    if (!std::isnan(last_c) && !std::isnan(cut) && last_c != cut) {
        write_f32(s + 0x1d8, cut);
        if (cut >= kLpfMaxCutoff) {
            coeff = 1.0f;
            write_f32(s + 0x260, coeff);
            std::memcpy(out, in, static_cast<size_t>(ch) * length * 4);
            return 0;
        }
        const uint8_t *sys =
            reinterpret_cast<const uint8_t *>(*reinterpret_cast<uint64_t *>(s + 0x28));
        int32_t sr = 0;
        std::memcpy(&sr, sys + 0x7c8, 4);
        const float fsr = static_cast<float>(sr);
        const float thr = fsr * kLpfInv2Pi;
        if (thr >= cut) {
            const float w1 = 1.0f / fsr;
            const float w2 = kLpfInvPi / cut;
            coeff = w1 / (w1 + w2);
        } else {
            coeff = ((cut - thr) / ((fsr * kLpfNeg3Pi) + kLpfBiasHz)) + kLpfTwoThirds;
        }
        write_f32(s + 0x260, coeff);
    }
    const uint16_t mask = read_u16(s + 0x48);
    const uint32_t chm = (1u << (static_cast<uint32_t>(ch) & 31u)) - 1u;
    if (std::isnan(coeff) || coeff == 1.0f || (mask & chm) == 0u) {
        std::memcpy(out, in, static_cast<size_t>(ch) * length * 4);
        return 0;
    }
    if (coeff == 0.0f) {
        std::memset(out, 0, static_cast<size_t>(ch) * length * 4);
        for (int c = 0; c < ch; ++c) write_u64(s + 0x1e0 + c * 8, 0);
        return 0;
    }
    const bool all_fast = (ch == 1 && (mask & 1u)) || (ch == 2 && (mask & 3u) == 3u) ||
                          (ch == 6 && (mask & 0x3fu) == 0x3fu) ||
                          (ch == 8 && (mask & 0xffu) == 0xffu);
    if (all_fast) {
        for (uint32_t f = 0; f < length; ++f) {
            const float dc = bits_f32(*denorm_ptr);
            for (int c = 0; c < ch; ++c) {
                float z1 = read_f32(s + 0x1e0 + c * 8);
                float z2 = read_f32(s + 0x1e4 + c * 8);
                const float x = in[f * ch + c] + dc;
                z1 = z1 + (coeff * (x - z1));
                z2 = z2 + (coeff * (z1 - z2));
                out[f * ch + c] = z2;
                write_f32(s + 0x1e0 + c * 8, z1);
                write_f32(s + 0x1e4 + c * 8, z2);
            }
            *denorm_ptr ^= 0x80000000u;
        }
    } else {
        for (int c = 0; c < ch; ++c) {
            if ((mask & (1u << c)) == 0u) {
                for (uint32_t f = 0; f < length; ++f) out[f * ch + c] = in[f * ch + c];
            } else {
                float z1 = read_f32(s + 0x1e0 + c * 8);
                float z2 = read_f32(s + 0x1e4 + c * 8);
                for (uint32_t f = 0; f < length; ++f) {
                    const float dc = bits_f32(*denorm_ptr);
                    const float x = in[f * ch + c] + dc;
                    z1 = z1 + (coeff * (x - z1));
                    z2 = z2 + (coeff * (z1 - z2));
                    out[f * ch + c] = z2;
                    *denorm_ptr ^= 0x80000000u;
                }
                write_f32(s + 0x1e0 + c * 8, z1);
                write_f32(s + 0x1e4 + c * 8, z2);
            }
        }
    }
    return 0;
}

int32_t ref_echo(uint8_t *s, const float *in, float *out, uint32_t length, int32_t ch) {
    if (!in) return 0;
    const uint16_t mask = read_u16(s + 0x48);
    const uint16_t prev = read_u16(s + 0x22c);
    int16_t *dbuf = reinterpret_cast<int16_t *>(*reinterpret_cast<uint64_t *>(s + 0x200));
    const uint32_t maxf = read_u32(s + 0x218);
    if (mask != prev) {
        const uint32_t diff = mask ^ prev;
        for (int c = 0; c < ch; ++c) {
            if (diff & (1u << c)) {
                for (int32_t i = c; i < static_cast<int32_t>(maxf * ch); i += ch) dbuf[i] = 0;
            }
        }
        write_u16(s + 0x22c, mask);
    }
    int32_t max_ch = 0;
    std::memcpy(&max_ch, s + 0x224, 4);
    const uint32_t chm = (1u << (static_cast<uint32_t>(ch) & 31u)) - 1u;
    if (max_ch < ch || !dbuf || (mask & chm) == 0u) {
        std::memcpy(out, in, static_cast<size_t>(ch) * length * 4);
        return 0;
    }
    uint32_t pos = read_u32(s + 0x214);
    const float fb = read_f32(s + 0x1dc);
    const float dry = read_f32(s + 0x1e0);
    const float wet = read_f32(s + 0x1e4);
    for (uint32_t f = 0; f < length; ++f) {
        for (int c = 0; c < ch; ++c) {
            const float x = in[f * ch + c];
            if ((mask & (1u << c)) == 0u) {
                out[f * ch + c] = x;
            } else {
                const float d = static_cast<float>(dbuf[pos * ch + c]) * kEchoInv32767;
                out[f * ch + c] = (x * dry) + (d * wet);
                const float w = x + (d * fb);
                int16_t s16;
                if (w > 1.0f) s16 = 32767;
                else if (!(w >= -1.0f)) s16 = -32768;
                else s16 = static_cast<int16_t>(static_cast<int32_t>(w * kEchoScale32767));
                dbuf[pos * ch + c] = s16;
            }
        }
        ++pos;
        if (pos >= maxf) pos = 0;
    }
    write_u32(s + 0x214, pos);
    return 0;
}

/* ============================================================================
 * Tests
 * ============================================================================ */

void test_dc5_helpers(const HookTable &hooks, std::mt19937 &rng) {
    const uint32_t counts[] = {0, 1, 2, 3, 4, 5, 7, 8, 13, 64};

    auto fn_54a0 = reinterpret_cast<void (*)(const float *, float *, uint32_t, float, float)>(
        const_cast<void *>(hooks.native.at(OFF_DC54A0)));
    auto fn_5560 = reinterpret_cast<void (*)(const float *, float *, uint32_t, float, float)>(
        const_cast<void *>(hooks.native.at(OFF_DC5560)));
    auto fn_5610 =
        reinterpret_cast<void (*)(const float *, float *, uint32_t, const float *, const float *)>(
            const_cast<void *>(hooks.native.at(OFF_DC5610)));
    auto fn_5750 =
        reinterpret_cast<void (*)(const float *, float *, uint32_t, const float *, const float *)>(
            const_cast<void *>(hooks.native.at(OFF_DC5750)));
    auto fn_5870 =
        reinterpret_cast<void (*)(const float *, float *, uint32_t, const float *, const float *)>(
            const_cast<void *>(hooks.native.at(OFF_DC5870)));
    auto fn_5990 = reinterpret_cast<void (*)(const float *, float *, uint32_t, const float *,
                                             const float *, const float *, const float *)>(
        const_cast<void *>(hooks.native.at(OFF_DC5990)));
    auto fn_5af0 =
        reinterpret_cast<void (*)(const float *, float *, uint32_t, const float *, const float *)>(
            const_cast<void *>(hooks.native.at(OFF_DC5AF0)));

    for (uint32_t n : counts) {
        std::vector<float> g0(4), g1(4), g10(4), g11(4);
        rand_floats(rng, g0);
        rand_floats(rng, g1);
        rand_floats(rng, g10);
        rand_floats(rng, g11);

        // 0xdc54a0 (mono -> stereo, xmm0/xmm1)
        {
            std::vector<float> in(n), out_a(n * 2), out_r(n * 2), out_e(n * 2);
            rand_floats(rng, in);
            rand_floats(rng, out_a);
            out_r = out_e = out_a;
            fn_54a0(in.data(), out_a.data(), n, g0[0], g1[0]);
            BbCpu cpu{};
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(in.data());
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(out_r.data());
            cpu.regs.r[2] = n;
            set_cpu_xmm0(cpu, g0[0]);
            set_cpu_xmm1(cpu, g1[0]);
            call_rc(hooks.rc.at(OFF_DC54A0), cpu);
            ref_dc54a0(in.data(), out_e.data(), n, g0[0], g1[0]);
            assert_buf_exact(out_a, out_e, "dc54a0_abi");
            assert_buf_exact(out_r, out_e, "dc54a0_rc");
        }
        // 0xdc5560 (stereo -> stereo diag, xmm0/xmm1)
        {
            std::vector<float> in(n * 2), out_a(n * 2), out_r(n * 2), out_e(n * 2);
            rand_floats(rng, in);
            rand_floats(rng, out_a);
            out_r = out_e = out_a;
            fn_5560(in.data(), out_a.data(), n, g0[0], g1[0]);
            BbCpu cpu{};
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(in.data());
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(out_r.data());
            cpu.regs.r[2] = n;
            set_cpu_xmm0(cpu, g0[0]);
            set_cpu_xmm1(cpu, g1[0]);
            call_rc(hooks.rc.at(OFF_DC5560), cpu);
            ref_dc5560(in.data(), out_e.data(), n, g0[0], g1[0]);
            assert_buf_exact(out_a, out_e, "dc5560_abi");
            assert_buf_exact(out_r, out_e, "dc5560_rc");
        }
        // 0xdc5610 (mono -> 6ch)
        {
            std::vector<float> in(n), out_a(n * 6), out_r(n * 6), out_e(n * 6);
            rand_floats(rng, in);
            rand_floats(rng, out_a);
            out_r = out_e = out_a;
            fn_5610(in.data(), out_a.data(), n, g0.data(), g1.data());
            BbCpu cpu{};
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(in.data());
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(out_r.data());
            cpu.regs.r[2] = n;
            cpu.regs.r[1] = reinterpret_cast<uint64_t>(g0.data());
            cpu.regs.r[8] = reinterpret_cast<uint64_t>(g1.data());
            call_rc(hooks.rc.at(OFF_DC5610), cpu);
            ref_dc5610(in.data(), out_e.data(), n, g0.data(), g1.data());
            assert_buf_exact(out_a, out_e, "dc5610_abi");
            assert_buf_exact(out_r, out_e, "dc5610_rc");
        }
        // 0xdc5750 (6ch -> 6ch diag)
        {
            std::vector<float> in(n * 6), out_a(n * 6), out_r(n * 6), out_e(n * 6);
            rand_floats(rng, in);
            rand_floats(rng, out_a);
            out_r = out_e = out_a;
            fn_5750(in.data(), out_a.data(), n, g0.data(), g1.data());
            BbCpu cpu{};
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(in.data());
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(out_r.data());
            cpu.regs.r[2] = n;
            cpu.regs.r[1] = reinterpret_cast<uint64_t>(g0.data());
            cpu.regs.r[8] = reinterpret_cast<uint64_t>(g1.data());
            call_rc(hooks.rc.at(OFF_DC5750), cpu);
            ref_dc5750(in.data(), out_e.data(), n, g0.data(), g1.data());
            assert_buf_exact(out_a, out_e, "dc5750_abi");
            assert_buf_exact(out_r, out_e, "dc5750_rc");
        }
        // 0xdc5870 (mono -> 8ch)
        {
            std::vector<float> in(n), out_a(n * 8), out_r(n * 8), out_e(n * 8);
            rand_floats(rng, in);
            rand_floats(rng, out_a);
            out_r = out_e = out_a;
            fn_5870(in.data(), out_a.data(), n, g0.data(), g1.data());
            BbCpu cpu{};
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(in.data());
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(out_r.data());
            cpu.regs.r[2] = n;
            cpu.regs.r[1] = reinterpret_cast<uint64_t>(g0.data());
            cpu.regs.r[8] = reinterpret_cast<uint64_t>(g1.data());
            call_rc(hooks.rc.at(OFF_DC5870), cpu);
            ref_dc5870(in.data(), out_e.data(), n, g0.data(), g1.data());
            assert_buf_exact(out_a, out_e, "dc5870_abi");
            assert_buf_exact(out_r, out_e, "dc5870_rc");
        }
        // 0xdc5990 (stereo -> 8ch matrix, 7th arg on stack)
        {
            std::vector<float> in(n * 2), out_a(n * 8), out_r(n * 8), out_e(n * 8);
            rand_floats(rng, in);
            rand_floats(rng, out_a);
            out_r = out_e = out_a;
            fn_5990(in.data(), out_a.data(), n, g0.data(), g1.data(), g10.data(), g11.data());
            BbCpu cpu{};
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(in.data());
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(out_r.data());
            cpu.regs.r[2] = n;
            cpu.regs.r[1] = reinterpret_cast<uint64_t>(g0.data());
            cpu.regs.r[8] = reinterpret_cast<uint64_t>(g1.data());
            cpu.regs.r[9] = reinterpret_cast<uint64_t>(g10.data());
            const uint64_t sarg = reinterpret_cast<uint64_t>(g11.data());
            call_rc(hooks.rc.at(OFF_DC5990), cpu, 0xdeadbeef00001234ull, &sarg, 1);
            ref_dc5990(in.data(), out_e.data(), n, g0.data(), g1.data(), g10.data(), g11.data());
            assert_buf_exact(out_a, out_e, "dc5990_abi");
            assert_buf_exact(out_r, out_e, "dc5990_rc");
        }
        // 0xdc5af0 (8ch -> 8ch diag)
        {
            std::vector<float> in(n * 8), out_a(n * 8), out_r(n * 8), out_e(n * 8);
            rand_floats(rng, in);
            rand_floats(rng, out_a);
            out_r = out_e = out_a;
            fn_5af0(in.data(), out_a.data(), n, g0.data(), g1.data());
            BbCpu cpu{};
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(in.data());
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(out_r.data());
            cpu.regs.r[2] = n;
            cpu.regs.r[1] = reinterpret_cast<uint64_t>(g0.data());
            cpu.regs.r[8] = reinterpret_cast<uint64_t>(g1.data());
            call_rc(hooks.rc.at(OFF_DC5AF0), cpu);
            ref_dc5af0(in.data(), out_e.data(), n, g0.data(), g1.data());
            assert_buf_exact(out_a, out_e, "dc5af0_abi");
            assert_buf_exact(out_r, out_e, "dc5af0_rc");
        }
    }
    std::printf("PASS: 7 dc5* gain-accumulate helpers (ABI + _rc, 0 ULP)\n");
}

struct MockMixState {
    alignas(16) uint8_t s[0x140];
    std::vector<std::vector<float>> tgt;
    std::vector<std::vector<float>> cur;
    std::vector<std::vector<float>> delta;

    MockMixState(int nout, int nin, uint16_t rem, float overall, std::mt19937 &rng)
        : tgt(8), cur(8), delta(8) {
        std::memset(s, 0, sizeof(s));
        write_i16(s + 0x48, static_cast<int16_t>(nout));
        write_i16(s + 0x4a, static_cast<int16_t>(nin));
        write_u16(s + 0x120, rem);
        write_f32(s + 0x124, overall);
        for (int r = 0; r < nout; ++r) {
            tgt[r].resize(nin);
            cur[r].resize(nin);
            delta[r].resize(nin);
            rand_floats(rng, tgt[r], -1.0f, 1.0f);
            rand_floats(rng, cur[r], -1.0f, 1.0f);
            rand_floats(rng, delta[r], -0.05f, 0.05f);
            write_u64(s + 0x50 + r * 8, reinterpret_cast<uint64_t>(tgt[r].data()));
            write_u64(s + 0x90 + r * 8, reinterpret_cast<uint64_t>(cur[r].data()));
            write_u64(s + 0xd0 + r * 8, reinterpret_cast<uint64_t>(delta[r].data()));
        }
    }

    MockMixState clone() const {
        MockMixState c = *this;
        const int nout = static_cast<int16_t>(read_u16(s + 0x48));
        for (int r = 0; r < nout; ++r) {
            write_u64(c.s + 0x50 + r * 8, reinterpret_cast<uint64_t>(c.tgt[r].data()));
            write_u64(c.s + 0x90 + r * 8, reinterpret_cast<uint64_t>(c.cur[r].data()));
            write_u64(c.s + 0xd0 + r * 8, reinterpret_cast<uint64_t>(c.delta[r].data()));
        }
        return c;
    }

    void rebind() {
        const int nout = static_cast<int16_t>(read_u16(s + 0x48));
        for (int r = 0; r < nout; ++r) {
            write_u64(s + 0x50 + r * 8, reinterpret_cast<uint64_t>(tgt[r].data()));
            write_u64(s + 0x90 + r * 8, reinterpret_cast<uint64_t>(cur[r].data()));
            write_u64(s + 0xd0 + r * 8, reinterpret_cast<uint64_t>(delta[r].data()));
        }
    }
};

void test_mix_ramp(const HookTable &hooks, std::mt19937 &rng) {
    auto fn = reinterpret_cast<int32_t (*)(void *, float *, const float *, int32_t, int32_t, uint32_t)>(
        const_cast<void *>(hooks.native.at(OFF_MIX_RAMP)));
    const int dims[][3] = {
        {1, 1, 5}, {2, 2, 1}, {6, 6, 4}, {8, 8, 8}, {4, 16, 7}, {4, 20, 3}, {2, 35, 6}, {0, 8, 4},
    };
    for (const auto &d : dims) {
        const int out_ch = d[0], in_ch = d[1];
        const uint32_t frames = static_cast<uint32_t>(d[2]);
        for (int snap = 0; snap <= 1; ++snap) {
            const uint16_t rem = snap ? static_cast<uint16_t>(frames) : static_cast<uint16_t>(frames + 5);
            MockMixState st_a(out_ch, in_ch, rem, 0.75f, rng);
            MockMixState st_r = st_a.clone();
            MockMixState st_e = st_a.clone();
            st_a.rebind();
            st_r.rebind();
            st_e.rebind();

            std::vector<float> in(frames * in_ch), out_a(frames * out_ch);
            rand_floats(rng, in);
            rand_floats(rng, out_a);
            auto out_r = out_a;
            auto out_e = out_a;

            assert(fn(st_a.s, out_a.data(), in.data(), out_ch, in_ch, frames) == 0);
            BbCpu cpu{};
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(st_r.s);
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(out_r.data());
            cpu.regs.r[2] = reinterpret_cast<uint64_t>(in.data());
            cpu.regs.r[1] = static_cast<uint64_t>(out_ch);
            cpu.regs.r[8] = static_cast<uint64_t>(in_ch);
            cpu.regs.r[9] = frames;
            cpu.regs.r[0] = 0x9999;
            call_rc(hooks.rc.at(OFF_MIX_RAMP), cpu);
            assert(cpu.regs.r[0] == 0);

            ref_mix_ramp(st_e.s, out_e.data(), in.data(), out_ch, in_ch, frames);
            assert_buf_exact(out_a, out_e, "mix_ramp_abi");
            assert_buf_exact(out_r, out_e, "mix_ramp_rc");
            assert(read_u16(st_a.s + 0x120) == read_u16(st_e.s + 0x120));
            assert(read_u16(st_r.s + 0x120) == read_u16(st_e.s + 0x120));
            for (int r = 0; r < out_ch; ++r) {
                assert_buf_exact(st_a.cur[r], st_e.cur[r], "mix_ramp_cur_abi");
                assert_buf_exact(st_r.cur[r], st_e.cur[r], "mix_ramp_cur_rc");
            }
        }
    }
    // Overlap test: cur == delta with in_ch == 20.
    {
        MockMixState st_a(2, 20, 4, 0.5f, rng);
        st_a.rebind();
        for (int r = 0; r < 2; ++r) {
            write_u64(st_a.s + 0xd0 + r * 8, reinterpret_cast<uint64_t>(st_a.cur[r].data()));
        }
        MockMixState st_e = st_a.clone();
        st_e.rebind();
        for (int r = 0; r < 2; ++r) {
            write_u64(st_e.s + 0xd0 + r * 8, reinterpret_cast<uint64_t>(st_e.cur[r].data()));
        }
        std::vector<float> in(4 * 20), out_a(4 * 2);
        rand_floats(rng, in);
        rand_floats(rng, out_a);
        auto out_e = out_a;
        fn(st_a.s, out_a.data(), in.data(), 2, 20, 4);
        ref_mix_ramp(st_e.s, out_e.data(), in.data(), 2, 20, 4);
        assert_buf_exact(out_a, out_e, "mix_ramp_overlap");
    }
    std::printf("PASS: MixRamp 0xd84120 (scalar + 16-wide vec + snap + overlap, 0 ULP)\n");
}

void test_mix_matrix(const HookTable &hooks, std::mt19937 &rng) {
    auto fn = reinterpret_cast<int32_t (*)(void *, float *, const float *, int32_t, int32_t, uint32_t)>(
        const_cast<void *>(hooks.native.at(OFF_MIX_MATRIX)));

    auto run_case = [&](const char *name, int out_ch, int in_ch, uint32_t len, uint16_t rem,
                        float overall, bool identity, bool front_only, size_t out_align_off = 0) {
        MockMixState st_a(out_ch, in_ch, rem, overall, rng);
        if (identity) {
            for (int r = 0; r < out_ch; ++r) {
                for (int c = 0; c < in_ch; ++c) {
                    const float v = (r == c) ? 1.0f : 0.0f;
                    st_a.tgt[r][c] = v;
                    st_a.cur[r][c] = v;
                }
            }
        } else if (front_only) {
            for (int r = 0; r < out_ch; ++r) {
                for (int c = 0; c < in_ch; ++c) {
                    st_a.cur[r][c] = (r == c && r < 2) ? 0.8f + 0.1f * r : 0.0f;
                }
            }
        }
        MockMixState st_r = st_a.clone();
        MockMixState st_e = st_a.clone();
        st_a.rebind();
        st_r.rebind();
        st_e.rebind();

        std::vector<float> in(len * in_ch + 8);
        std::vector<float> out_backing_a(len * out_ch + 8);
        rand_floats(rng, in);
        rand_floats(rng, out_backing_a);
        auto out_backing_r = out_backing_a;
        auto out_backing_e = out_backing_a;

        float *out_a = out_backing_a.data() + out_align_off;
        float *out_r = out_backing_r.data() + out_align_off;
        float *out_e = out_backing_e.data() + out_align_off;

        assert(fn(st_a.s, out_a, in.data(), out_ch, in_ch, len) == 0);
        BbCpu cpu{};
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(st_r.s);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(out_r);
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(in.data());
        cpu.regs.r[1] = static_cast<uint64_t>(out_ch);
        cpu.regs.r[8] = static_cast<uint64_t>(in_ch);
        cpu.regs.r[9] = len;
        cpu.regs.r[0] = 0x5555;
        call_rc(hooks.rc.at(OFF_MIX_MATRIX), cpu);
        assert(cpu.regs.r[0] == 0);

        // Reference via ramp + direct matrix ops
        uint32_t rem_len = len;
        float *ep = out_e;
        const float *ip = in.data();
        if (rem != 0) {
            const uint32_t n = std::min<uint32_t>(rem, rem_len);
            ref_mix_ramp(st_e.s, ep, ip, out_ch, in_ch, n);
            rem_len -= n;
            ep += n * out_ch;
            ip += n * in_ch;
        }
        if (rem_len > 0 && overall >= kMixEps) {
            if (out_ch == 8 && in_ch == 2 && !front_only) {
                float g00[4], g01[4], g10[4], g11[4];
                for (int i = 0; i < 4; ++i) {
                    g00[i] = st_e.cur[i][0];
                    g01[i] = st_e.cur[i][1];
                    g10[i] = st_e.cur[i + 4][0];
                    g11[i] = st_e.cur[i + 4][1];
                }
                ref_dc5990(ip, ep, rem_len, g00, g01, g10, g11);
            } else if (out_ch == 6 && in_ch == 2 && !front_only) {
                for (uint32_t f = 0; f < rem_len; ++f) {
                    for (int r = 0; r < 6; ++r) {
                        ep[f * 6 + r] = ((st_e.cur[r][0] * ip[f * 2 + 0]) + ep[f * 6 + r]) +
                                        (st_e.cur[r][1] * ip[f * 2 + 1]);
                    }
                }
            } else if (out_ch == 2 && in_ch == 2 && !front_only) {
                for (uint32_t f = 0; f < rem_len; ++f) {
                    for (int r = 0; r < 2; ++r) {
                        ep[f * 2 + r] = ((st_e.cur[r][0] * ip[f * 2 + 0]) + ep[f * 2 + r]) +
                                        (st_e.cur[r][1] * ip[f * 2 + 1]);
                    }
                }
            } else {
                for (uint32_t f = 0; f < rem_len; ++f) {
                    for (int r = 0; r < out_ch; ++r) {
                        float acc = 0.0f;
                        for (int c = 0; c < in_ch; ++c) {
                            acc = acc + (ip[f * in_ch + c] * st_e.cur[r][c]);
                        }
                        ep[f * out_ch + r] = ep[f * out_ch + r] + acc;
                    }
                }
            }
        }
        assert_buf_exact(out_backing_a, out_backing_e, name);
        assert_buf_exact(out_backing_r, out_backing_e, name);
    };

    run_case("mm_8x8_id", 8, 8, 17, 0, 1.0f, true, false);
    run_case("mm_8x8_gen", 8, 8, 17, 0, 0.9f, false, false);
    run_case("mm_8x2_front", 8, 2, 13, 0, 0.9f, false, true);
    run_case("mm_8x2_full", 8, 2, 13, 0, 0.9f, false, false);
    run_case("mm_8x1", 8, 1, 15, 0, 0.9f, false, false);
    run_case("mm_6x1_align", 6, 1, 11, 0, 0.9f, false, false, 0);
    run_case("mm_6x1_peel", 6, 1, 11, 0, 0.9f, false, false, 1);
    run_case("mm_6x2_front", 6, 2, 9, 0, 0.9f, false, true);
    run_case("mm_6x2_full", 6, 2, 9, 0, 0.9f, false, false);
    run_case("mm_6x6_id_peel", 6, 6, 11, 0, 1.0f, true, false, 1);
    run_case("mm_6x6_gen", 6, 6, 11, 0, 0.9f, false, false);
    run_case("mm_2x2_diag_peel", 2, 2, 15, 0, 0.9f, false, true, 1);
    run_case("mm_2x2_cross", 2, 2, 15, 0, 0.9f, false, false);
    run_case("mm_2x1_peel", 2, 1, 15, 0, 0.9f, false, false, 1);
    run_case("mm_4x3_gen", 4, 3, 10, 0, 0.9f, false, false);
    run_case("mm_ramp_split", 8, 2, 12, 5, 0.8f, false, false);
    run_case("mm_eps_skip", 8, 8, 8, 0, 1e-6f, false, false);
    run_case("mm_nan_skip", 8, 8, 8, 0, std::numeric_limits<float>::quiet_NaN(), false, false);
    // NULL input early-out
    {
        MockMixState st(8, 8, 0, 1.0f, rng);
        st.rebind();
        assert(fn(st.s, nullptr, nullptr, 8, 8, 16) == 0);
    }
    std::printf("PASS: MixMatrix 0xd82910 (all channel paths + peel + ramp + eps, 0 ULP)\n");
}

void test_lowpass(const HookTable &hooks, std::mt19937 &rng) {
    auto fn = reinterpret_cast<int32_t (*)(void *, const float *, float *, uint32_t, int32_t)>(
        const_cast<void *>(hooks.native.at(OFF_LOWPASS)));

    const int configs[][3] = {
        {1, 0x1, 17}, {2, 0x3, 19}, {6, 0x3f, 13}, {8, 0xff, 15}, {4, 0x5, 11}, {8, 0x0, 7},
    };
    const float cutoffs[] = {800.0f, 12000.0f, 24000.0f};
    uint8_t sys[0x800] = {};
    write_i32(sys + 0x7c8, 48000);

    for (const auto &cfg : configs) {
        const int ch = cfg[0], mask = cfg[1];
        const uint32_t len = static_cast<uint32_t>(cfg[2]);
        for (float cut : cutoffs) {
            alignas(16) uint8_t s_a[0x280] = {};
            write_u64(s_a + 0x28, reinterpret_cast<uint64_t>(sys));
            write_u16(s_a + 0x48, static_cast<uint16_t>(mask));
            write_f32(s_a + 0x1d8, -1.0f);
            write_f32(s_a + 0x1dc, cut);
            write_f32(s_a + 0x260, 0.25f);
            for (int c = 0; c < ch; ++c) {
                write_f32(s_a + 0x1e0 + c * 8, 0.01f * (c + 1));
                write_f32(s_a + 0x1e4 + c * 8, -0.02f * (c + 1));
            }
            alignas(16) uint8_t s_r[0x280], s_e[0x280];
            std::memcpy(s_r, s_a, sizeof(s_a));
            std::memcpy(s_e, s_a, sizeof(s_a));

            uint32_t d_a = 0x1e3ce508u, d_r = 0x1e3ce508u, d_e = 0x1e3ce508u;
            std::vector<float> in(len * ch), out_a(len * ch, 0.0f);
            rand_floats(rng, in, -1.0f, 1.0f);
            auto out_r = out_a, out_e = out_a;

#ifdef BB_FMOD_NATIVE_TEST_EXPORTS
            runtime_fmod_native_set_denorm_ptr(&d_a);
#endif
            assert(fn(s_a, in.data(), out_a.data(), len, ch) == 0);

#ifdef BB_FMOD_NATIVE_TEST_EXPORTS
            runtime_fmod_native_set_denorm_ptr(&d_r);
#endif
            BbCpu cpu{};
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(s_r);
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(in.data());
            cpu.regs.r[2] = reinterpret_cast<uint64_t>(out_r.data());
            cpu.regs.r[1] = len;
            cpu.regs.r[8] = static_cast<uint64_t>(ch);
            cpu.regs.r[0] = 0x1234;
            call_rc(hooks.rc.at(OFF_LOWPASS), cpu);
            assert(cpu.regs.r[0] == 0);

            ref_lowpass(s_e, in.data(), out_e.data(), len, ch, &d_e);
            assert_buf_exact(out_a, out_e, "lowpass_abi");
            assert_buf_exact(out_r, out_e, "lowpass_rc");
            assert(d_a == d_e && d_r == d_e);
            assert(f32_bits(read_f32(s_a + 0x260)) == f32_bits(read_f32(s_e + 0x260)));
            assert(f32_bits(read_f32(s_r + 0x260)) == f32_bits(read_f32(s_e + 0x260)));
        }
    }
    // coeff == 0.0f zero-out + state clear
    {
        alignas(16) uint8_t s_a[0x280] = {};
        write_u64(s_a + 0x28, reinterpret_cast<uint64_t>(sys));
        write_u16(s_a + 0x48, 0xff);
        write_f32(s_a + 0x1d8, 100.0f);
        write_f32(s_a + 0x1dc, 100.0f);
        write_f32(s_a + 0x260, 0.0f);
        write_f32(s_a + 0x1e0, 1.23f);
        std::vector<float> in(32, 1.0f), out(32, 9.0f);
        assert(fn(s_a, in.data(), out.data(), 4, 8) == 0);
        for (float v : out) assert(v == 0.0f);
        assert(read_u32(s_a + 0x1e0) == 0u);
    }
#ifdef BB_FMOD_NATIVE_TEST_EXPORTS
    runtime_fmod_native_set_denorm_ptr(nullptr);
#endif
    std::printf("PASS: Lowpass 0xd921e0 (1/2/6/8/generic + bypass + denorm flip, 0 ULP)\n");
}

void test_echo(const HookTable &hooks, std::mt19937 &rng) {
    auto fn = reinterpret_cast<int32_t (*)(void *, const float *, float *, uint32_t, int32_t)>(
        const_cast<void *>(hooks.native.at(OFF_ECHO)));

    const int configs[][4] = {
        {1, 0x1, 13, 8},
        {2, 0x3, 15, 6},
        {6, 0x3f, 11, 5},
        {8, 0xff, 17, 7},
        {4, 0xa, 9, 5},
        {4, 0x0, 7, 5},
    };
    for (const auto &cfg : configs) {
        const int ch = cfg[0], mask = cfg[1];
        const uint32_t len = static_cast<uint32_t>(cfg[2]);
        const uint32_t maxf = static_cast<uint32_t>(cfg[3]);

        std::vector<int16_t> db_a(maxf * ch);
        std::uniform_int_distribution<int> idist(-32768, 32767);
        for (auto &x : db_a) x = static_cast<int16_t>(idist(rng));
        auto db_r = db_a, db_e = db_a;

        alignas(16) uint8_t s_a[0x240] = {};
        write_u16(s_a + 0x48, static_cast<uint16_t>(mask));
        write_u16(s_a + 0x22c, static_cast<uint16_t>(mask ^ 0x1)); // trigger selective clear
        write_f32(s_a + 0x1dc, 0.65f);
        write_f32(s_a + 0x1e0, 0.8f);
        write_f32(s_a + 0x1e4, 0.45f);
        write_u32(s_a + 0x214, maxf - 2); // force ring wrap
        write_u32(s_a + 0x218, maxf);
        write_i32(s_a + 0x224, 8);
        alignas(16) uint8_t s_r[0x240], s_e[0x240];
        std::memcpy(s_r, s_a, sizeof(s_a));
        std::memcpy(s_e, s_a, sizeof(s_a));
        write_u64(s_a + 0x200, reinterpret_cast<uint64_t>(db_a.data()));
        write_u64(s_r + 0x200, reinterpret_cast<uint64_t>(db_r.data()));
        write_u64(s_e + 0x200, reinterpret_cast<uint64_t>(db_e.data()));

        std::vector<float> in(len * ch);
        rand_floats(rng, in, -1.5f, 1.5f);
        if (len * ch >= 4) {
            in[0] = std::numeric_limits<float>::quiet_NaN();
            in[1] = std::numeric_limits<float>::infinity();
            in[2] = -std::numeric_limits<float>::infinity();
            in[3] = -0.0f;
        }
        std::vector<float> out_a(len * ch), out_r(len * ch), out_e(len * ch);

        assert(fn(s_a, in.data(), out_a.data(), len, ch) == 0);
        BbCpu cpu{};
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(s_r);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(in.data());
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(out_r.data());
        cpu.regs.r[1] = len;
        cpu.regs.r[8] = static_cast<uint64_t>(ch);
        cpu.regs.r[0] = 0x7777;
        call_rc(hooks.rc.at(OFF_ECHO), cpu);
        assert(cpu.regs.r[0] == 0);

        ref_echo(s_e, in.data(), out_e.data(), len, ch);
        assert_buf_exact(out_a, out_e, "echo_abi");
        assert_buf_exact(out_r, out_e, "echo_rc");
        assert_i16_exact(db_a, db_e, "echo_db_abi");
        assert_i16_exact(db_r, db_e, "echo_db_rc");
        assert(read_u32(s_a + 0x214) == read_u32(s_e + 0x214));
        assert(read_u32(s_r + 0x214) == read_u32(s_e + 0x214));
        assert(read_u16(s_a + 0x22c) == read_u16(s_e + 0x22c));
    }
    // In-place processing check (in == out, 8ch)
    {
        std::vector<int16_t> db_a(32, 1000), db_e = db_a;
        alignas(16) uint8_t s_a[0x240] = {};
        write_u16(s_a + 0x48, 0xff);
        write_u16(s_a + 0x22c, 0xff);
        write_f32(s_a + 0x1dc, 0.5f);
        write_f32(s_a + 0x1e0, 0.7f);
        write_f32(s_a + 0x1e4, 0.3f);
        write_u32(s_a + 0x214, 0);
        write_u32(s_a + 0x218, 4);
        write_i32(s_a + 0x224, 8);
        alignas(16) uint8_t s_e[0x240];
        std::memcpy(s_e, s_a, sizeof(s_a));
        write_u64(s_a + 0x200, reinterpret_cast<uint64_t>(db_a.data()));
        write_u64(s_e + 0x200, reinterpret_cast<uint64_t>(db_e.data()));
        std::vector<float> buf_a(32);
        rand_floats(rng, buf_a, -1.2f, 1.2f);
        auto buf_e = buf_a;
        assert(fn(s_a, buf_a.data(), buf_a.data(), 4, 8) == 0);
        ref_echo(s_e, buf_e.data(), buf_e.data(), 4, 8);
        assert_buf_exact(buf_a, buf_e, "echo_inplace");
        assert_i16_exact(db_a, db_e, "echo_inplace_db");
    }
    std::printf("PASS: Echo 0xd88290 (1/2/6/8/generic + wrap + clamp/NaN + inplace, 0 ULP)\n");
}

void test_eboot_hashes() {
    const std::string elf = find_eboot_elf();
    if (elf.empty()) {
        std::printf("SKIP: eboot.elf not found; skipping FNV-1a installation check\n");
        return;
    }
    std::vector<uint8_t> image = load_elf_image(elf);
    const uint64_t base = reinterpret_cast<uint64_t>(image.data());

    // Verify unset BB_NATIVE_FMOD leaves hooks untouched.
    unsetenv("BB_NATIVE_FMOD");
    g_hooks.clear();
    runtime_fmod_native_load(base);
    assert(g_hooks.empty());

    // Verify BB_NATIVE_FMOD=1 installs all verified hooks.
    setenv("BB_NATIVE_FMOD", "1", 1);
    g_hooks.clear();
    runtime_fmod_native_load(base);

    const std::pair<uint64_t, size_t> with_rc[] = {
        {OFF_DC54A0, SIZE_DC54A0}, {OFF_DC5560, SIZE_DC5560},
        {OFF_DC5610, SIZE_DC5610}, {OFF_DC5750, SIZE_DC5750},
        {OFF_DC5870, SIZE_DC5870}, {OFF_DC5990, SIZE_DC5990},
        {OFF_DC5AF0, SIZE_DC5AF0}, {OFF_MIX_RAMP, SIZE_MIX_RAMP},
        {OFF_MIX_MATRIX, SIZE_MIX_MATRIX}, {OFF_LOWPASS, SIZE_LOWPASS},
        {OFF_ECHO, SIZE_ECHO}, {OFF_RESAMPLE_MONO, SIZE_RESAMPLE_MONO},
        {OFF_RESAMPLE_STEREO, SIZE_RESAMPLE_STEREO},
        {OFF_RESAMPLE_NOINTERP, SIZE_RESAMPLE_NOINTERP},
        {OFF_LIMITER, SIZE_LIMITER},
        {OFF_RESAMPLE_LINEAR, SIZE_RESAMPLE_LINEAR},
        {OFF_FREESLOT, SIZE_FREESLOT},
        {OFF_FLANGE, SIZE_FLANGE},
        {0xe11940, 0x319}, {0xe2b5c0, 0x2e4},
    };
    for (const auto &p : with_rc) {
        const auto it = g_hooks.find(base + p.first);
        assert(it != g_hooks.end());
        assert(it->second.native_fn != nullptr);
        assert(it->second.rc_fn != nullptr);
        assert(it->second.excl_size == p.second);
    }
    {
        const auto it = g_hooks.find(base + OFF_SFX_REVERB);
        assert(it != g_hooks.end());
        assert(it->second.native_fn != nullptr);
        assert(it->second.rc_fn == nullptr);
        assert(it->second.excl_size == SIZE_SFX_REVERB);
    }
    // Verify mutated code byte rejects installation.
    image[0xe11c58] ^= 1;
    image[0xe2b8a3] ^= 1;
    image[OFF_DC5AF0] ^= 0xffu;
    image[OFF_FLANGE + 4] ^= 0xffu;
    g_hooks.clear();
    runtime_fmod_native_load(base);
    assert(!g_hooks.count(base + 0xe11940) && !g_hooks.count(base + 0xe2b5c0));
    assert(g_hooks.find(base + OFF_DC5AF0) == g_hooks.end());
    assert(g_hooks.find(base + OFF_FLANGE) == g_hooks.end());
    assert(g_hooks.find(base + OFF_MIX_MATRIX) != g_hooks.end());

#ifdef BB_FMOD_NATIVE_TEST_EXPORTS
    runtime_fmod_native_set_denorm_ptr(nullptr);
#endif
    std::printf("PASS: eboot.elf FNV-1a verification (21/21 installed, mismatch rejected)\n");
}

void test_resamplers_s16(const HookTable &hooks, std::mt19937 &rng) {
    using ResampFn = void (*)(float *, int32_t, const int16_t *, uint64_t *, const uint64_t *);
    auto mono_abi = reinterpret_cast<ResampFn>(const_cast<void *>(hooks.native.at(OFF_RESAMPLE_MONO)));
    auto mono_rc = hooks.rc.at(OFF_RESAMPLE_MONO);
    auto st_abi = reinterpret_cast<ResampFn>(const_cast<void *>(hooks.native.at(OFF_RESAMPLE_STEREO)));
    auto st_rc = hooks.rc.at(OFF_RESAMPLE_STEREO);

    constexpr float kFrac = 4.656612873077392578125e-10f; // 2^-31
    constexpr float kS16 = 3.0517578125e-5f;              // 2^-15

    auto call_rc = [](BbNativeRc fn, float *out, int32_t len, const int16_t *in,
                      uint64_t *phase_ptr, const uint64_t *speed_ptr) {
        uint64_t stk[2] = {0x9876543210ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(out);
        cpu.regs.r[6] = static_cast<uint64_t>(static_cast<uint32_t>(len));
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(in);
        cpu.regs.r[1] = reinterpret_cast<uint64_t>(phase_ptr);
        cpu.regs.r[8] = reinterpret_cast<uint64_t>(speed_ptr);
        fn(&cpu);
        assert(cpu.regs.rip == 0x9876543210ull);
    };

    std::vector<int16_t> src(1024);
    for (auto &s : src) s = static_cast<int16_t>(rng() & 0xffffu);
    src[0] = -32768; src[1] = 32767; src[2] = 0; src[3] = -1;

    // Include negative index test (guarded by offset pointer into middle of buffer)
    const int16_t *mid = src.data() + 256;
    src[256 + 10] = -32768; src[256 + 11] = 32767; src[256 + 12] = 0; src[256 + 13] = -1;

    const int32_t lengths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64};
    const uint64_t speeds[] = {
        0ull,
        1ull << 31,                  // 0.5x
        1ull << 32,                  // 1.0x
        (1ull << 32) + 0x55555555u,  // 1.333x
        (2ull << 32) + 0xffffffffu,  // ~3.0x
        static_cast<uint64_t>(-static_cast<int64_t>(1ull << 31)), // -0.5x reverse!
    };
    for (int32_t len : lengths) {
        for (uint64_t spd : speeds) {
            const uint64_t init_phase = (static_cast<int64_t>(spd) < 0)
                ? (120ull << 32) | 0xdeadbeefu
                : (10ull << 32) | (rng() & 0xffffffffu);
            // Mono
            {
                std::vector<float> ref(len, 0.0f), abi(len, 0.0f), rc(len, 0.0f);
                uint64_t pr = init_phase, pa = init_phase, pc = init_phase;
                for (int32_t i = 0; i < len; ++i) {
                    float f = static_cast<float>(static_cast<uint32_t>(pr) >> 1) * kFrac;
                    int64_t idx = static_cast<int64_t>(static_cast<int32_t>(pr >> 32));
                    float s0 = static_cast<float>(mid[idx]) * kS16;
                    float s1 = static_cast<float>(mid[idx + 1]) * kS16;
                    ref[i] = (s0 * (1.0f - f)) + (f * s1);
                    pr += spd;
                }
                mono_abi(abi.data(), len, mid, &pa, &spd);
                call_rc(mono_rc, rc.data(), len, mid, &pc, &spd);
                assert(pa == pr && pc == pr);
                assert_buf_exact(abi, ref, "resample_mono_abi");
                assert_buf_exact(rc, ref, "resample_mono_rc");
            }
            // Stereo
            {
                std::vector<float> ref(len * 2, 0.0f), abi(len * 2, 0.0f), rc(len * 2, 0.0f);
                uint64_t pr = init_phase, pa = init_phase, pc = init_phase;
                for (int32_t i = 0; i < len; ++i) {
                    float f = static_cast<float>(static_cast<uint32_t>(pr) >> 1) * kFrac;
                    int64_t idx = static_cast<int64_t>(
                        static_cast<int32_t>(static_cast<uint32_t>(pr >> 32) << 1));
                    float s0l = static_cast<float>(mid[idx + 0]) * kS16;
                    float s0r = static_cast<float>(mid[idx + 1]) * kS16;
                    float s1l = static_cast<float>(mid[idx + 2]) * kS16;
                    float s1r = static_cast<float>(mid[idx + 3]) * kS16;
                    ref[i * 2 + 0] = (s0l * (1.0f - f)) + (f * s1l);
                    ref[i * 2 + 1] = ((1.0f - f) * s0r) + (f * s1r);
                    pr += spd;
                }
                st_abi(abi.data(), len, mid, &pa, &spd);
                call_rc(st_rc, rc.data(), len, mid, &pc, &spd);
                assert(pa == pr && pc == pr);
                assert_buf_exact(abi, ref, "resample_stereo_abi");
                assert_buf_exact(rc, ref, "resample_stereo_rc");
            }
        }
    }
    // Explicit negative sign-extended index test (-2)
    {
        uint64_t neg_phase = (static_cast<uint64_t>(static_cast<uint32_t>(-2)) << 32) | 0x40000000u;
        uint64_t spd = 1ull << 32;
        std::vector<float> ref(4), abi(4), rc(4);
        uint64_t pr = neg_phase, pa = neg_phase, pc = neg_phase;
        for (int i = 0; i < 4; ++i) {
            float f = static_cast<float>(static_cast<uint32_t>(pr) >> 1) * kFrac;
            int64_t idx = static_cast<int64_t>(static_cast<int32_t>(pr >> 32));
            ref[i] = (static_cast<float>(mid[idx]) * kS16) * (1.0f - f) +
                     f * (static_cast<float>(mid[idx + 1]) * kS16);
            pr += spd;
        }
        mono_abi(abi.data(), 4, mid, &pa, &spd);
        call_rc(mono_rc, rc.data(), 4, mid, &pc, &spd);
        assert(pa == pr && pc == pr);
        assert_buf_exact(abi, ref, "resample_mono_neg_abi");
        assert_buf_exact(rc, ref, "resample_mono_neg_rc");
    }
    std::printf("PASS: Resampler_Linear_Int16_Mono/Stereo (0xdc7480 / 0xdc7720, 0-ULP exact)\n");
}

void test_overlap_pcm(const HookTable &hooks) {
    using Fn = uint32_t (*)(int16_t *, const float *, const float *, const float *,
                            const float *, int32_t, int32_t, int32_t, uint64_t, uint64_t);
    auto pcm = reinterpret_cast<Fn>(const_cast<void *>(hooks.native.at(0xe11940)));
    const float x[] = {NAN, -INFINITY, INFINITY, -1, 1, -0.f, 0, .5f, -.5f,
                       std::nextafter(1.f, 0.f), std::nextafter(-1.f, 0.f)};
    constexpr int n = sizeof(x)/sizeof(*x);
    const int16_t expected[n] = {32767,-32767,32767,-32767,32767,0,0,16383,-16383,32766,-32766};
    int16_t out[2*n];
    std::fill_n(out, 2*n, 73);
    assert(pcm(out + 2*n-2, nullptr, nullptr, x+n, nullptr, -2, n, 0, 0, 0) == 0);
    for (int i = 0; i < n; ++i) assert(out[2*i] == expected[i] && out[2*i+1] == 73);
    pcm(out, nullptr, nullptr, nullptr, x+n, 1, -1, 0, 0, n);
    for (int i = 0; i < n; ++i) assert(out[n-i-1] == -expected[i]);
    assert(pcm(nullptr, nullptr, nullptr, nullptr, nullptr, 1, -1, -2, -3, -4) == 0xfffffffcu);

    // Compare packed and interleaved output for every vector remainder.
    float p[64], q[64], l[64], r[64];
    for (int i = 0; i < 64; ++i) {
        p[i] = x[i%n];
        q[i] = x[(i+4)%n];
        l[i] = float(i-32)/31;
        r[i] = float(i-8)/37;
    }
    p[31] = std::numeric_limits<float>::signaling_NaN();
    for (int k = 1; k <= 16; ++k) {
        int16_t packed[64], interleaved[128];
        pcm(packed, l+32, r, p+32, q+32, 1, k,k,k,k);
        pcm(interleaved, l+32, r, p+32, q+32, 2, k,k,k,k);
        assert(packed[0] == 32767);
        for (int i = 0; i < 4*k; ++i) assert(packed[i] == interleaved[2*i]);
    }

    const float prev[] = {.25f,.5f,.75f}, next[] = {-.5f,.25f,.5f};
    const float left[] = {NAN,1,1,1}, right[] = {1,NAN,1,1};
    uint64_t stack[] = {0x123456, 1, 2, 0x123400000002ull, 1};
    BbCpu cpu{};
    auto &a = cpu.regs.r;
    a[4] = (uintptr_t)stack;
    a[7] = (uintptr_t)out;
    a[6] = (uintptr_t)(left + 4);
    a[2] = (uintptr_t)right;
    a[1] = (uintptr_t)(prev + 3);
    a[8] = (uintptr_t)(next + 1);
    a[9] = 1;
    a[3] = 77;
    a[12] = 88;
    hooks.rc.at(0xe11940)(&cpu);
    const int16_t mixed[] = {24575,24575,-32767,-8191,-32767,16383};
    assert(!std::memcmp(out, mixed, sizeof(mixed)));
    assert(cpu.regs.rip == stack[0] && a[4] == (uintptr_t)(stack+1) && !a[0]);
    assert(a[3] == 77 && a[12] == 88);
}

#ifdef BB_FMOD_NATIVE_TEST_EXPORTS
void test_floor_curve(const HookTable &hooks) {
    using Fn = uint32_t (*)(const uint8_t *, const uint8_t *, const int32_t *, float *);
    auto curve = reinterpret_cast<Fn>(const_cast<void *>(hooks.native.at(0xe2b5c0)));
    float gain[256], samples[26];
    for (int i = 0; i < 256; ++i) gain[i] = float(i);
    runtime_fmod_native_set_floor_gain(gain);
    uint8_t state[64]{}, config[64]{}, floor_data[64]{};
    uint64_t sizes[] = {9,51};
    uint16_t pos[] = {0,7,3,5};
    int8_t order[] = {0,2,3,1};
    int32_t values[] = {2,1,7,0x8002};
    write_u64(state, (uintptr_t)config);
    write_u64(config + 48, (uintptr_t)sizes);
    write_u64(state + 48, 1);
    write_u64(floor_data + 16, (uintptr_t)pos);
    write_u64(floor_data + 24, (uintptr_t)order);
    write_u32(floor_data + 52, 4);
    write_u32(floor_data + 56, 1);
    std::fill_n(samples, 26, 2.f);
    assert(curve(state, floor_data, values, samples) == 1);
    const float head[] = {4,6,10,14,12,8,6};
    assert(!std::memcmp(samples, head, sizeof(head)));
    for (int i = 7; i < 25; ++i) assert(samples[i] == 2);
    write_u64(state + 48, 0);
    values[1] = 11;
    assert(curve(state, floor_data, values, samples) == 1);
    assert(samples[3] == 98 && samples[4] == 12);
    uint64_t stack[] = {0x9876,0};
    BbCpu cpu{};
    cpu.regs.r[4] = (uintptr_t)stack;
    cpu.regs.r[7] = (uintptr_t)state;
    cpu.regs.r[1] = (uintptr_t)samples;
    hooks.rc.at(0xe2b5c0)(&cpu);
    assert(!cpu.regs.r[0] && cpu.regs.rip == stack[0] && cpu.regs.r[4] == (uintptr_t)(stack+1));
    for (int i = 0; i < 4; ++i) assert(samples[i] == 0 && !std::signbit(samples[i]));
    assert(samples[4] == 12);
    runtime_fmod_native_set_floor_gain(nullptr);
}
#endif

void test_freeslot(const HookTable &hooks) {
    using Fn = uint32_t (*)(void *, uint32_t *);
    auto abi = reinterpret_cast<Fn>(const_cast<void *>(hooks.native.at(OFF_FREESLOT)));
    auto rc = hooks.rc.at(OFF_FREESLOT);
    auto call_rc = [&](void *obj, uint32_t *ctr) -> uint32_t {
        uint64_t stk[2] = {0x0d22a3000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(obj);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(ctr);
        rc(&cpu);
        assert(cpu.regs.rip == 0x0d22a3000011ull);
        return static_cast<uint32_t>(cpu.regs.r[0]);
    };

    std::vector<uint8_t> obj(0x88 + 8 * 4, 0);
    uint32_t max_slots = 4;
    std::memcpy(obj.data() + 0x80, &max_slots, 4);
    uint64_t busy = 0x12345ull;
    std::memcpy(obj.data() + 0x88, &busy, 8);
    uint32_t ctr = 100;

    // Slot 0 occupied -> ABI picks slot 1 and marks 0xface0ff
    assert(abi(obj.data(), &ctr) == 1u);
    uint64_t s1 = 0; std::memcpy(&s1, obj.data() + 0x88 + 8, 8);
    assert(s1 == 0xface0ffull && ctr == 100u);

    // _rc picks slot 2
    assert(call_rc(obj.data(), &ctr) == 2u);
    uint64_t s2 = 0; std::memcpy(&s2, obj.data() + 0x88 + 16, 8);
    assert(s2 == 0xface0ffull && ctr == 100u);

    // Fill slot 3 -> next call overflows to counter
    assert(abi(obj.data(), &ctr) == 3u);
    assert(abi(obj.data(), &ctr) == 100u && ctr == 101u);
    assert(call_rc(obj.data(), &ctr) == 101u && ctr == 102u);

    // max_slots == 0 immediately increments counter
    max_slots = 0;
    std::memcpy(obj.data() + 0x80, &max_slots, 4);
    assert(abi(obj.data(), &ctr) == 102u && ctr == 103u);
    std::printf("PASS: free-slot scan (0xd22a30: 0xface0ff sentinel, full & zero fallback)\n");
}

float ref_read_pcm(const uint8_t *in, int32_t fmt, uint32_t idx, float s32_scale) {
    switch (fmt) {
        case 1: return static_cast<float>(static_cast<int8_t>(in[idx])) * 0.0078125f;
        case 2: {
            int16_t v = 0; std::memcpy(&v, in + static_cast<size_t>(idx) * 2u, 2);
            return static_cast<float>(v) * 3.0517578125e-5f;
        }
        case 3: {
            const uint8_t *p = in + static_cast<size_t>(idx) * 3u;
            uint32_t u = (uint32_t(p[0]) << 8) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 24);
            return static_cast<float>(static_cast<int32_t>(u) >> 8) * 1.1920928955078125e-7f;
        }
        case 4: {
            int32_t v = 0; std::memcpy(&v, in + static_cast<size_t>(idx) * 4u, 4);
            return static_cast<float>(v) * s32_scale;
        }
        case 5: {
            float v = 0; std::memcpy(&v, in + static_cast<size_t>(idx) * 4u, 4);
            return v;
        }
        default: return 0.0f;
    }
}

void test_resamplers_full(const HookTable &hooks, std::mt19937 &rng) {
    using Fn = void (*)(float *, uint32_t, const uint8_t *, int32_t, uint64_t *, const uint64_t *, int32_t);
    auto ni_abi = reinterpret_cast<Fn>(const_cast<void *>(hooks.native.at(OFF_RESAMPLE_NOINTERP)));
    auto ni_rc = hooks.rc.at(OFF_RESAMPLE_NOINTERP);
    auto ln_abi = reinterpret_cast<Fn>(const_cast<void *>(hooks.native.at(OFF_RESAMPLE_LINEAR)));
    auto ln_rc = hooks.rc.at(OFF_RESAMPLE_LINEAR);

    auto call_rc7 = [](BbNativeRc fn, float *out, uint32_t len, const uint8_t *in, int32_t fmt,
                       uint64_t *pos, const uint64_t *inc, int32_t ch) {
        uint64_t stk[2] = {0x0dc670000011ull, static_cast<uint64_t>(static_cast<uint32_t>(ch))};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(out);
        cpu.regs.r[6] = len;
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(in);
        cpu.regs.r[1] = static_cast<uint64_t>(static_cast<uint32_t>(fmt));
        cpu.regs.r[8] = reinterpret_cast<uint64_t>(pos);
        cpu.regs.r[9] = reinterpret_cast<uint64_t>(inc);
        fn(&cpu);
        assert(cpu.regs.rip == 0x0dc670000011ull);
    };

    std::vector<uint8_t> pcm(4096 * 4);
    for (auto &b : pcm) b = static_cast<uint8_t>(rng() & 0xffu);
    // Keep f32 samples finite in case format == 5
    for (size_t i = 0; i + 4 <= pcm.size(); i += 4) {
        float f = (static_cast<float>(rng() & 0xffffu) / 32768.0f) - 1.0f;
        std::memcpy(pcm.data() + i, &f, 4);
    }

    const uint32_t lengths[] = {0, 1, 2, 3, 4, 5, 7, 15, 16};
    constexpr float kFrac32 = 2.3283064365386962890625e-10f;
    constexpr float kFrac31 = 4.656612873077392578125e-10f;
    constexpr float kPosS32 = 4.656612873077392578125e-10f;
    constexpr float kNegS32 = -4.656612873077392578125e-10f;

    for (int32_t fmt = 1; fmt <= 5; ++fmt) {
        for (int32_t ch = 1; ch <= 5; ++ch) {
            for (uint32_t len : lengths) {
                uint64_t init_pos = (2ull << 32) | (rng() & 0xffffffffu);
                uint64_t inc = (1ull << 31) + (rng() & 0x3fffffffu);
                // NoInterp
                {
                    std::vector<float> ref(len * ch, 0.0f), abi(len * ch, 0.0f), rc(len * ch, 0.0f);
                    uint64_t pr = init_pos, pa = init_pos, pc = init_pos;
                    for (uint32_t i = 0; i < len; ++i) {
                        uint32_t base = static_cast<uint32_t>(pr >> 32) * static_cast<uint32_t>(ch);
                        for (int32_t c = 0; c < ch; ++c) {
                            ref[i * ch + c] = ref_read_pcm(pcm.data(), fmt, base + c, kPosS32);
                        }
                        pr += inc;
                    }
                    ni_abi(abi.data(), len, pcm.data(), fmt, &pa, &inc, ch);
                    call_rc7(ni_rc, rc.data(), len, pcm.data(), fmt, &pc, &inc, ch);
                    assert(pa == pr && pc == pr);
                    assert_buf_exact(abi, ref, "nointerp_abi");
                    assert_buf_exact(rc, ref, "nointerp_rc");
                }
                // Linear
                {
                    std::vector<float> ref(len * ch, 0.0f), abi(len * ch, 0.0f), rc(len * ch, 0.0f);
                    uint64_t pr = init_pos, pa = init_pos, pc = init_pos;
                    for (uint32_t i = 0; i < len; ++i) {
                        if (fmt == 2 && (ch == 1 || ch == 2)) {
                            float f = static_cast<float>(static_cast<uint32_t>(pr) >> 1) * kFrac31;
                            float inv = 1.0f - f;
                            uint32_t base0 = static_cast<uint32_t>(pr >> 32) * static_cast<uint32_t>(ch);
                            for (int32_t c = 0; c < ch; ++c) {
                                float s0 = ref_read_pcm(pcm.data(), fmt, base0 + c, kPosS32);
                                float s1 = ref_read_pcm(pcm.data(), fmt, base0 + ch + c, kPosS32);
                                if (ch == 1 || c == 0) ref[i * ch + c] = (s0 * inv) + (f * s1);
                                else ref[i * ch + c] = (inv * s0) + (f * s1);
                            }
                        } else {
                            float f = static_cast<float>(static_cast<uint32_t>(pr)) * kFrac32;
                            float inv = 1.0f - f;
                            uint32_t fr = static_cast<uint32_t>(pr >> 32);
                            uint32_t b0 = fr * static_cast<uint32_t>(ch);
                            uint32_t b1 = (fr + 1u) * static_cast<uint32_t>(ch);
                            for (int32_t c = 0; c < ch; ++c) {
                                float s0 = ref_read_pcm(pcm.data(), fmt, b0 + c, kNegS32);
                                float s1 = ref_read_pcm(pcm.data(), fmt, b1 + c, kNegS32);
                                ref[i * ch + c] = (inv * s0) + (f * s1);
                            }
                        }
                        pr += inc;
                    }
                    ln_abi(abi.data(), len, pcm.data(), fmt, &pa, &inc, ch);
                    call_rc7(ln_rc, rc.data(), len, pcm.data(), fmt, &pc, &inc, ch);
                    assert(pa == pr && pc == pr);
                    assert_buf_exact(abi, ref, "linear_abi");
                    assert_buf_exact(rc, ref, "linear_rc");
                }
            }
        }
    }
    // Invalid format returns untouched
    uint64_t pos_keep = 0x1234ull, inc_keep = 0x100000000ull;
    float untouched = 7.5f;
    ni_abi(&untouched, 1, pcm.data(), 0, &pos_keep, &inc_keep, 1);
    ln_abi(&untouched, 1, pcm.data(), 6, &pos_keep, &inc_keep, 1);
    assert(untouched == 7.5f && pos_keep == 0x1234ull);
    std::printf("PASS: Resampler_NoInterp/Linear (0xd9b6e0 / 0xdc6700: fmt 1..5 x ch 1..5, 0-ULP)\n");
}

void test_limiter(const HookTable &hooks, std::mt19937 &rng) {
    using Fn = int32_t (*)(void *, const float *, float *, uint32_t, int32_t);
    auto abi = reinterpret_cast<Fn>(const_cast<void *>(hooks.native.at(OFF_LIMITER)));
    auto rc = hooks.rc.at(OFF_LIMITER);
    auto call_rc = [&](void *self, const float *in, float *out, uint32_t frames, int32_t ch) -> int32_t {
        uint64_t stk[2] = {0x0d81a4000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(self);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(in);
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(out);
        cpu.regs.r[1] = frames;
        cpu.regs.r[8] = static_cast<uint64_t>(static_cast<uint32_t>(ch));
        rc(&cpu);
        assert(cpu.regs.rip == 0x0d81a4000011ull);
        return static_cast<int32_t>(cpu.regs.r[0]);
    };

    auto ref_lim = [](uint8_t *s, const float *in, float *out, uint32_t frames, int32_t ch) -> int32_t {
        if (!in) return 0;
        uint16_t mask = read_u16(s + 0x48);
        uint32_t full = (1u << (static_cast<uint32_t>(ch) & 31u)) - 1u;
        uint32_t act = mask & full;
        if (act == 0u) {
            std::memcpy(out, in, static_cast<size_t>(ch) * frames * 4u);
            return 0;
        }
        float rdel = read_f32(s + 0x1d8);
        float att = read_f32(s + 0x1e0);
        float rel = read_f32(s + 0x1e8);
        float invt = 1.0f / read_f32(s + 0x1f0);
        float gain = read_f32(s + 0x1f8);
        float env = read_f32(s + 0x1fc);
        float peak = read_f32(s + 0x200);
        auto absf = [](float x) -> float { return bits_f32(f32_bits(x) & 0x7fffffffu); };
        auto vmax = [](float a, float b) -> float { return (a > b) ? a : b; };
        for (uint32_t f = 0; f < frames; ++f) {
            const float *fi = in + f * ch;
            float *fo = out + f * ch;
            peak = peak - rdel;
            float max_in = 0.0f;
            if (act != full) {
                for (int32_t c = 0; c < ch; ++c) {
                    if ((mask >> c) & 1u) {
                        float a = absf(fi[c]);
                        if (a > peak) peak = a;
                        if (peak > max_in) max_in = peak;
                    }
                }
            } else if (ch == 1 || ch == 2 || ch == 6) {
                for (int32_t c = 0; c < ch; ++c) peak = vmax(absf(fi[c]), peak);
                max_in = peak;
            } else {
                for (int32_t c = 0; c < ch; ++c) {
                    float a = absf(fi[c]);
                    if (a > peak) peak = a;
                    max_in = vmax(peak, max_in);
                }
            }
            float sc = invt * max_in;
            float k = (1.0f < sc) ? att : rel;
            env = sc + (k * (env - sc));
            if (act != full) {
                for (int32_t c = 0; c < ch; ++c) {
                    float v = fi[c];
                    if ((mask >> c) & 1u) v = (env > 1.0f) ? ((gain * v) / env) : (gain * v);
                    fo[c] = v;
                }
            } else if (ch == 1 || ch == 2 || ch == 6) {
                float g = (env > 1.0f) ? (gain / env) : gain;
                for (int32_t c = 0; c < ch; ++c) fo[c] = g * fi[c];
            } else {
                for (int32_t c = 0; c < ch; ++c) {
                    fo[c] = (env > 1.0f) ? ((gain * fi[c]) / env) : (gain * fi[c]);
                }
            }
        }
        std::memcpy(s + 0x1fc, &env, 4);
        std::memcpy(s + 0x200, &peak, 4);
        return 0;
    };

    const std::pair<int32_t, uint16_t> cases[] = {
        {1, 0x0001}, {2, 0x0003}, {6, 0x003f}, {4, 0x000f}, {8, 0x00ff},
        {4, 0x0000}, {2, 0x0002}, {4, 0x0005}, {6, 0x0015},
    };
    for (const auto &tc : cases) {
        const int32_t ch = tc.first;
        const uint16_t mask = tc.second;
        const uint32_t frames = 32;
        std::vector<float> in(frames * ch);
        for (auto &x : in) x = ((static_cast<float>(rng() & 0xffffu) / 16384.0f) - 2.0f);
        auto make_state = [&]() {
            std::vector<uint8_t> s(0x210, 0);
            std::memcpy(s.data() + 0x48, &mask, 2);
            float rdel = 0.01f, att = 0.25f, rel = 0.85f, thresh = 0.6f, gain = 1.25f;
            float env = 0.5f, peak = 0.4f;
            std::memcpy(s.data() + 0x1d8, &rdel, 4);
            std::memcpy(s.data() + 0x1e0, &att, 4);
            std::memcpy(s.data() + 0x1e8, &rel, 4);
            std::memcpy(s.data() + 0x1f0, &thresh, 4);
            std::memcpy(s.data() + 0x1f8, &gain, 4);
            std::memcpy(s.data() + 0x1fc, &env, 4);
            std::memcpy(s.data() + 0x200, &peak, 4);
            return s;
        };
        auto sr = make_state(), sa = make_state(), sc = make_state();
        std::vector<float> out_r(frames * ch), out_a(frames * ch), out_c(frames * ch);
        assert(ref_lim(sr.data(), in.data(), out_r.data(), frames, ch) == 0);
        assert(abi(sa.data(), in.data(), out_a.data(), frames, ch) == 0);
        assert(call_rc(sc.data(), in.data(), out_c.data(), frames, ch) == 0);
        assert_buf_exact(out_a, out_r, "limiter_abi");
        assert_buf_exact(out_c, out_r, "limiter_rc");
        assert(f32_bits(read_f32(sa.data() + 0x1fc)) == f32_bits(read_f32(sr.data() + 0x1fc)));
        assert(f32_bits(read_f32(sc.data() + 0x1fc)) == f32_bits(read_f32(sr.data() + 0x1fc)));
        assert(f32_bits(read_f32(sa.data() + 0x200)) == f32_bits(read_f32(sr.data() + 0x200)));
        assert(f32_bits(read_f32(sc.data() + 0x200)) == f32_bits(read_f32(sr.data() + 0x200)));
    }
    // NULL input no-op
    std::vector<uint8_t> s0(0x210, 0);
    assert(abi(s0.data(), nullptr, nullptr, 10, 2) == 0);
    std::printf("PASS: Limiter DSP (0xd81a40: 1/2/6/4/8ch, partial/zero mask, NULL, 0-ULP)\n");
}

void test_flange(const HookTable &hooks, std::mt19937 &rng) {
    using Fn = int32_t (*)(void *, const float *, float *, uint32_t, int32_t, int32_t);
    auto abi = reinterpret_cast<Fn>(const_cast<void *>(hooks.native.at(OFF_FLANGE)));
    auto rc = hooks.rc.at(OFF_FLANGE);
    auto call_fl_rc = [&](void *self, const float *in, float *out,
                          uint32_t len, int32_t in_ch, int32_t out_ch) -> int32_t {
        uint64_t stk[2] = {0x0d8ad5000042ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(self);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(in);
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(out);
        cpu.regs.r[1] = len;
        cpu.regs.r[8] = static_cast<uint64_t>(static_cast<uint32_t>(in_ch));
        cpu.regs.r[9] = static_cast<uint64_t>(static_cast<uint32_t>(out_ch));
        rc(&cpu);
        assert(cpu.regs.rip == 0x0d8ad5000042ull);
        return static_cast<int32_t>(cpu.regs.r[0]);
    };
    auto ref_flange = [](uint8_t *s, const float *in, float *out,
                         uint32_t len, int32_t in_ch, int32_t out_ch) -> int32_t {
        if (!in) return 0;
        uint32_t buf_len = read_u32(s + 0x208);
        uint16_t mask = read_u16(s + 0x48);
        uint32_t chm = (1u << (static_cast<uint32_t>(in_ch) & 31u)) - 1u;
        if ((mask & chm) == 0u) {
            std::memcpy(out, in, static_cast<size_t>(in_ch) * len * 4u);
            return 0;
        }
        float ld = read_f32(s + 0x1d8), d = read_f32(s + 0x1dc);
        float lr = read_f32(s + 0x1e0), dr = read_f32(s + 0x1e4);
        float lw = read_f32(s + 0x1e8), w = read_f32(s + 0x1ec);
        float lrt = read_f32(s + 0x1f0), rt = read_f32(s + 0x1f4);
        auto oneq = [](float a, float b) { return !std::isnan(a) && !std::isnan(b) && a != b; };
        bool dneq = oneq(ld, d);
        if (dneq || oneq(lr, dr) || oneq(lw, w) || oneq(lrt, rt)) {
            write_f32(s + 0x1d8, d);
            write_f32(s + 0x1e0, dr);
            write_f32(s + 0x1e8, w);
            write_f32(s + 0x1f0, rt);
            int32_t sr = static_cast<int32_t>(read_u32(s + 0x224));
            if (dneq) {
                float ds = (((d * 40.0f) * static_cast<float>(sr)) * d) * 0.0005000000237487257f;
                write_f32(s + 0x21c, (ds >= 4.0f) ? ds : 4.0f);
            }
            write_f32(s + 0x218, rt / static_cast<float>(sr));
        }
        auto cvtt = [](float v) -> int32_t {
            if (!(v >= -2147483648.0f && v < 2147483648.0f)) return static_cast<int32_t>(0x80000000u);
            return static_cast<int32_t>(v);
        };
        float fbl = static_cast<float>(buf_len);
        while (len > 0) {
            uint32_t pos = read_u32(s + 0x210);
            uint32_t chunk = (pos + len <= buf_len) ? len : (buf_len - pos);
            int16_t *ring = reinterpret_cast<int16_t *>(*reinterpret_cast<uint64_t *>(s + 0x200));
            for (uint32_t i = 0; i < chunk * static_cast<uint32_t>(in_ch); ++i) {
                ring[pos * in_ch + i] = static_cast<int16_t>(cvtt(in[i] * 16384.0f));
            }
            for (uint32_t f = 0; f < chunk; ++f) {
                float td = read_f32(s + 0x21c), cd = read_f32(s + 0x220);
                if (td - 0.015625f > cd) cd += 0.015625f;
                else if (cd > td + 0.015625f) cd -= 0.015625f;
                else cd = td;
                write_f32(s + 0x220, cd);
                int32_t ri = cvtt(32768.0f * read_f32(s + 0x214));
                uint32_t idx = (ri < 0 ? (0u - static_cast<uint32_t>(ri)) : static_cast<uint32_t>(ri)) & 0x7fffu;
                float lfo = 0.0f;
                switch (idx >> 13) {
                case 0: lfo = read_f32(s + 0x228 + idx * 4); break;
                case 1: lfo = bits_f32(f32_bits(read_f32(s + 0x228 + (0x3fffu - idx) * 4)) ^ 0x80000000u); break;
                case 2: lfo = bits_f32(f32_bits(read_f32(s + 0x228 + (idx - 0x4000u) * 4)) ^ 0x80000000u); break;
                case 3: lfo = read_f32(s + 0x228 + (idx ^ 0x7fffu) * 4); break;
                }
                float mod = (((1.0f + lfo) * 0.5f) * cd) - cd;
                float d0 = (static_cast<float>(pos) + mod) + static_cast<float>(f);
                if (!(d0 >= 0.0f)) d0 += fbl;
                else if (d0 >= fbl) d0 -= fbl;
                float d1 = 1.0f + d0;
                if (!(d1 >= 0.0f)) d1 += fbl;
                else if (d1 >= fbl) d1 -= fbl;
                int32_t i0 = cvtt(d0), i1 = cvtt(d1);
                float frac = d0 - static_cast<float>(i0), invf = 1.0f - frac;
                float dg = read_f32(s + 0x1e0), wg = read_f32(s + 0x1e8);
                for (int32_t c = 0; c < in_ch; ++c) {
                    float x = in[f * in_ch + c];
                    if (((mask >> c) & 1u) == 0u) {
                        out[f * in_ch + c] = x;
                    } else {
                        float s0 = (static_cast<float>(ring[i0 * in_ch + c]) * 6.103515625e-5f) * invf;
                        float s1 = (static_cast<float>(ring[i1 * in_ch + c]) * 6.103515625e-5f) * frac;
                        out[f * in_ch + c] = (x * dg) + (wg * (s0 + s1));
                    }
                }
                float np = read_f32(s + 0x214) + read_f32(s + 0x218);
                if (np > 1.0f) np -= 1.0f;
                write_f32(s + 0x214, np);
            }
            pos += chunk;
            if (pos >= buf_len) pos = 0;
            write_u32(s + 0x210, pos);
            in += chunk * in_ch;
            out += chunk * out_ch;
            len -= chunk;
        }
        return 0;
    };

    const size_t state_size = 0x228u + 8192u * 4u;
    auto build_state = [&](int32_t in_ch, uint16_t mask, uint32_t buf_len, uint32_t init_pos,
                           float init_phase, float last_depth, float depth, float cur_depth,
                           std::vector<int16_t> &ring) {
        std::vector<uint8_t> s(state_size, 0);
        ring.assign(static_cast<size_t>(buf_len) * in_ch, 0);
        for (size_t i = 0; i < ring.size(); ++i) ring[i] = static_cast<int16_t>((i * 113) % 16384 - 8192);
        write_u16(s.data() + 0x48, mask);
        write_f32(s.data() + 0x1d8, last_depth);
        write_f32(s.data() + 0x1dc, depth);
        write_f32(s.data() + 0x1e0, 0.5f);
        write_f32(s.data() + 0x1e4, 0.6f);
        write_f32(s.data() + 0x1e8, 0.4f);
        write_f32(s.data() + 0x1ec, 0.7f);
        write_f32(s.data() + 0x1f0, 0.1f);
        write_f32(s.data() + 0x1f4, 240.0f);
        write_u64(s.data() + 0x200, reinterpret_cast<uint64_t>(ring.data()));
        write_u32(s.data() + 0x208, buf_len);
        write_u32(s.data() + 0x210, init_pos);
        write_f32(s.data() + 0x214, init_phase);
        write_f32(s.data() + 0x218, 0.02f);
        write_f32(s.data() + 0x21c, 8.0f);
        write_f32(s.data() + 0x220, cur_depth);
        write_u32(s.data() + 0x224, 48000u);
        for (uint32_t i = 0; i < 8192u; ++i) {
            float v = std::cos((static_cast<float>(i) / 8192.0f) * 1.5707963f);
            write_f32(s.data() + 0x228 + i * 4, v);
        }
        return s;
    };

    const struct { int32_t ch; uint16_t mask; uint32_t buflen, pos, len; float ph, ld, d, cd; } cases[] = {
        {1, 0x0001, 64, 50, 40, 0.05f, 0.05f, 0.05f, 7.99f},   // Q0, wrap-around, snap
        {2, 0x0003, 64, 10, 48, 0.20f, 0.01f, 0.05f, 12.0f},   // Q0->Q1, depth change, slew down
        {2, 0x0002, 64, 30, 64, 0.45f, 0.05f, 0.001f, 2.0f},   // partial mask, Q1->Q2, clamp 4.0f, slew up
        {6, 0x003f, 64, 60, 20, 0.70f, 0.05f, 0.05f, 8.0f},    // 6ch, Q2->Q3, wrap at chunk start
        {2, 0x0000, 64, 0,  16, 0.10f, 0.05f, 0.05f, 8.0f},    // zero mask bypass
    };
    for (const auto &tc : cases) {
        std::vector<float> in(tc.len * tc.ch);
        rand_floats(rng, in, -1.5f, 1.5f);
        std::vector<int16_t> rr, ra, rc_ring;
        auto sr = build_state(tc.ch, tc.mask, tc.buflen, tc.pos, tc.ph, tc.ld, tc.d, tc.cd, rr);
        auto sa = build_state(tc.ch, tc.mask, tc.buflen, tc.pos, tc.ph, tc.ld, tc.d, tc.cd, ra);
        auto sc = build_state(tc.ch, tc.mask, tc.buflen, tc.pos, tc.ph, tc.ld, tc.d, tc.cd, rc_ring);
        std::vector<float> out_r(tc.len * tc.ch), out_a(tc.len * tc.ch), out_c(tc.len * tc.ch);
        assert(ref_flange(sr.data(), in.data(), out_r.data(), tc.len, tc.ch, tc.ch) == 0);
        assert(abi(sa.data(), in.data(), out_a.data(), tc.len, tc.ch, tc.ch) == 0);
        assert(call_fl_rc(sc.data(), in.data(), out_c.data(), tc.len, tc.ch, tc.ch) == 0);
        assert_buf_exact(out_a, out_r, "flange_abi");
        assert_buf_exact(out_c, out_r, "flange_rc");
        assert_i16_exact(ra, rr, "flange_ring_abi");
        assert_i16_exact(rc_ring, rr, "flange_ring_rc");
        assert(read_u32(sa.data() + 0x210) == read_u32(sr.data() + 0x210));
        assert(read_u32(sc.data() + 0x210) == read_u32(sr.data() + 0x210));
        assert(f32_bits(read_f32(sa.data() + 0x214)) == f32_bits(read_f32(sr.data() + 0x214)));
        assert(f32_bits(read_f32(sc.data() + 0x214)) == f32_bits(read_f32(sr.data() + 0x214)));
        assert(f32_bits(read_f32(sa.data() + 0x220)) == f32_bits(read_f32(sr.data() + 0x220)));
        assert(f32_bits(read_f32(sc.data() + 0x220)) == f32_bits(read_f32(sr.data() + 0x220)));
    }
    // NULL input no-op
    std::vector<uint8_t> s0(state_size, 0);
    assert(abi(s0.data(), nullptr, nullptr, 16, 2, 2) == 0);
    std::printf("PASS: DSPFlange (0xd8ad50: Q0-Q3 LUT, wrap, slew, partial/zero mask, NULL, 0-ULP)\n");
}

} // namespace

int main() {
    std::mt19937 rng(0xf00d2026u);
    const HookTable hooks = load_test_hooks();
    test_dc5_helpers(hooks, rng);
    test_mix_ramp(hooks, rng);
    test_mix_matrix(hooks, rng);
    test_lowpass(hooks, rng);
    test_echo(hooks, rng);
    test_resamplers_s16(hooks, rng);
    test_overlap_pcm(hooks);
#ifdef BB_FMOD_NATIVE_TEST_EXPORTS
    test_floor_curve(hooks);
#endif
    test_freeslot(hooks);
    test_resamplers_full(hooks, rng);
    test_limiter(hooks, rng);
    test_flange(hooks, rng);
    test_eboot_hashes();
    std::printf("ALL FMOD NATIVE TESTS PASSED\n");
    return 0;
}
