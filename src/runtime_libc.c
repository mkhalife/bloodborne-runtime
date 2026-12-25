/* Host versions of hot C library functions the game calls in its own libc (linked module).
 * iOS (proof of concept, branch ios-poc): there is no JIT, so libc's code runs in bbcpu's
 * interpreter, and these few functions took about 70% of the calls into it in play (counted with
 * BB_RECOMP_TARGETS=1). They are standard C contracts; the PS4's wchar_t is 16 bits (its own
 * wcslen walks 16-bit units), so the wide ones work on uint16_t. Elsewhere the translator runs
 * libc fast enough and these stay unregistered. */
#include "runtime.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#if (defined(__APPLE__) && TARGET_OS_IPHONE) || defined(BB_TEST_LIBC_WIDE)
#ifdef __aarch64__
#include <arm_neon.h>
/* Only load 16 bytes with NEON when all 16 stay inside the current 4 KiB page. */
static inline int neon_page_safe(const void *p) { return ((uintptr_t)p & 0xfffu) <= 0xff0u; }
#endif
typedef uint16_t wchar16;

static ABI char *libc_strchr(const char *s, int c) { return strchr(s, c); }
static ABI char *libc_strncpy(char *d, const char *s, uint64_t n) { return strncpy(d, s, n); }
static ABI void *libc_memchr(const void *s, int c, uint64_t n) { return memchr(s, c, n); }
/* ASCII-only case-insensitive compare (matches C locale without host locale dependence). */
static ABI int32_t libc_strcasecmp(const char *a, const char *b) {
    for (;; ++a, ++b) {
        unsigned char ca = (unsigned char)*a;
        unsigned char cb = (unsigned char)*b;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
        if (ca != cb || !ca) return (int32_t)ca - (int32_t)cb;
    }
}
static ABI uint64_t libc_wcslen(const wchar16 *s) {
    const wchar16 *p = s;
    while (*p) ++p;
    return (uint64_t)(p - s);
}
static ABI wchar16 *libc_wmemcpy(wchar16 *d, const wchar16 *s, uint64_t n) { return memcpy(d, s, n * 2); }
static ABI wchar16 *libc_wmemmove(wchar16 *d, const wchar16 *s, uint64_t n) { return memmove(d, s, n * 2); }
static ABI wchar16 *libc_wcschr(const wchar16 *s, uint32_t c) {
    for (;; ++s) {
        if (*s == (wchar16)c) return (wchar16 *)s;
        if (!*s) return 0;
    }
}
static ABI wchar16 *libc_wcsrchr(const wchar16 *s, uint32_t c) {
    const wchar16 target = (wchar16)c;
    const wchar16 *found = 0;
    for (;; ++s) {
        if (*s == target) found = s;
        if (!*s) return (wchar16 *)found;
    }
}
static ABI wchar16 *libc_wcscpy(wchar16 *d, const wchar16 *s) {
    wchar16 *out = d;
    while ((*d++ = *s++) != 0) {}
    return out;
}
static ABI wchar16 *libc_wcsncpy(wchar16 *d, const wchar16 *s, uint64_t n) {
    wchar16 *out = d;
    while (n && (*d = *s) != 0) { ++d; ++s; --n; }
    while (n--) *d++ = 0;
    return out;
}
static ABI wchar16 *libc_wmemchr(const wchar16 *s, uint32_t c, uint64_t n) {
    const wchar16 target = (wchar16)c;
#ifdef __aarch64__
    const uint16x8_t vtarget = vdupq_n_u16(target);
    while (n >= 8) {
        if (!neon_page_safe(s)) {
            if (*s == target) return (wchar16 *)s;
            ++s;
            --n;
            continue;
        }
        const uint16x8_t v = vld1q_u16(s);
        if (vmaxvq_u16(vceqq_u16(v, vtarget))) {
            for (int i = 0; i < 8; ++i)
                if (s[i] == target) return (wchar16 *)(s + i);
        }
        s += 8;
        n -= 8;
    }
#endif
    for (; n; --n, ++s)
        if (*s == target) return (wchar16 *)s;
    return 0;
}
static ABI int32_t libc_wmemcmp(const wchar16 *a, const wchar16 *b, uint64_t n) {
#ifdef __aarch64__
    while (n >= 8) {
        if (!neon_page_safe(a) || !neon_page_safe(b)) {
            if (*a != *b) return *a < *b ? -1 : 1;
            ++a;
            ++b;
            --n;
            continue;
        }
        const uint16x8_t va = vld1q_u16(a);
        const uint16x8_t vb = vld1q_u16(b);
        if (vminvq_u16(vceqq_u16(va, vb)) == 0) {
            for (int i = 0; i < 8; ++i)
                if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
        }
        a += 8;
        b += 8;
        n -= 8;
    }
#endif
    for (; n; --n, ++a, ++b)
        if (*a != *b) return *a < *b ? -1 : 1;
    return 0;
}
static ABI int32_t libc_wcscmp(const wchar16 *a, const wchar16 *b) {
    for (; *a == *b; ++a, ++b)
        if (!*a) return 0;
    return *a < *b ? -1 : 1;
}
static ABI int32_t libc_wcsncmp(const wchar16 *a, const wchar16 *b, uint64_t n) {
#ifdef __aarch64__
    const uint16x8_t vzero = vdupq_n_u16(0);
    while (n >= 8) {
        if (!neon_page_safe(a) || !neon_page_safe(b)) {
            if (*a != *b) return *a < *b ? -1 : 1;
            if (!*a) return 0;
            ++a;
            ++b;
            --n;
            continue;
        }
        const uint16x8_t va = vld1q_u16(a);
        const uint16x8_t vb = vld1q_u16(b);
        const uint16x8_t neq = vmvnq_u16(vceqq_u16(va, vb));
        const uint16x8_t isz = vceqq_u16(va, vzero);
        if (vmaxvq_u16(vorrq_u16(neq, isz))) {
            for (int i = 0; i < 8; ++i) {
                if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
                if (!a[i]) return 0;
            }
        }
        a += 8;
        b += 8;
        n -= 8;
    }
#endif
    for (; n; --n, ++a, ++b) {
        if (*a != *b) return *a < *b ? -1 : 1;
        if (!*a) return 0;
    }
    return 0;
}
static ABI wchar16 *libc_wmemset(wchar16 *d, uint32_t c, uint64_t n) {
    const wchar16 val = (wchar16)c;
    wchar16 *p = d;
#ifdef __aarch64__
    const uint16x8_t v = vdupq_n_u16(val);
    while (n >= 8) {
        vst1q_u16(p, v);
        p += 8;
        n -= 8;
    }
#endif
    for (uint64_t i = 0; i < n; ++i) p[i] = val;
    return d;
}
static ABI float libc_expf(float x) { return expf(x); }
static ABI float libc_exp2f(float x) { return exp2f(x); }
static ABI float libc_tanf(float x) { return tanf(x); }
static ABI float libc_tanhf(float x) { return tanhf(x); }
static ABI float libc_acosf(float x) { return acosf(x); }
static ABI float libc_asinf(float x) { return asinf(x); }
static ABI float libc_atanf(float x) { return atanf(x); }
static ABI float libc_atan2f(float y, float x) { return atan2f(y, x); }
static ABI float libc_powf(float x, float y) { return powf(x, y); }
static ABI float libc_fmodf(float x, float y) { return fmodf(x, y); }
static ABI float libc_modff(float x, float *iptr) { return modff(x, iptr); }
/* Dinkumware's _FLog(x, base_flag): verified against libc.prx @ 0x383e0. */
static ABI float libc_flog(float x, int32_t base_flag) {
    if (base_flag > 0) return log10f(x);
    if (base_flag < 0) return log2f(x);
    return logf(x);
}
static ABI double libc_exp(double x) { return exp(x); }
static ABI double libc_exp2(double x) { return exp2(x); }
static ABI double libc_tan(double x) { return tan(x); }
static ABI double libc_acos(double x) { return acos(x); }
static ABI double libc_asin(double x) { return asin(x); }
static ABI double libc_atan(double x) { return atan(x); }
static ABI double libc_atan2(double y, double x) { return atan2(y, x); }
static ABI double libc_pow(double x, double y) { return pow(x, y); }
static ABI double libc_fmod(double x, double y) { return fmod(x, y); }
static ABI double libc_modf(double x, double *iptr) { return modf(x, iptr); }
/* Dinkumware's _FSin(x, qoff): sin(x + qoff * pi/2), so qoff 0 is the sine and 1 the cosine. */
static ABI float libc_fsin(float x, uint32_t qoff) {
    switch (qoff & 3) {
    case 0: return sinf(x);
    case 1: return cosf(x);
    case 2: return -sinf(x);
    default: return -cosf(x);
    }
}

static const RuntimeExport exports[] = {
    {"strchr", libc_strchr}, {"strncpy", libc_strncpy}, {"memchr", libc_memchr},
    {"strcasecmp", libc_strcasecmp},
    {"wcslen", libc_wcslen}, {"wmemcpy", libc_wmemcpy}, {"wmemmove", libc_wmemmove},
    {"wcschr", libc_wcschr}, {"wcsrchr", libc_wcsrchr}, {"wcscpy", libc_wcscpy}, {"wcsncpy", libc_wcsncpy},
    {"wmemchr", libc_wmemchr}, {"wmemcmp", libc_wmemcmp}, {"wcscmp", libc_wcscmp}, {"wcsncmp", libc_wcsncmp},
    {"wmemset", libc_wmemset},
    {"expf", libc_expf}, {"exp2f", libc_exp2f}, {"tanf", libc_tanf}, {"tanhf", libc_tanhf},
    {"acosf", libc_acosf}, {"asinf", libc_asinf}, {"atanf", libc_atanf}, {"atan2f", libc_atan2f},
    {"powf", libc_powf}, {"fmodf", libc_fmodf}, {"modff", libc_modff}, {"_FLog", libc_flog},
    {"exp", libc_exp}, {"exp2", libc_exp2}, {"tan", libc_tan},
    {"acos", libc_acos}, {"asin", libc_asin}, {"atan", libc_atan}, {"atan2", libc_atan2},
    {"pow", libc_pow}, {"fmod", libc_fmod}, {"modf", libc_modf},
    {"_FSin", libc_fsin},
};
uintptr_t runtime_libc_resolve(const char *name) { return RUNTIME_LOOKUP(exports, name); }
#else
uintptr_t runtime_libc_resolve(const char *name) { (void)name; return 0; }
#endif
