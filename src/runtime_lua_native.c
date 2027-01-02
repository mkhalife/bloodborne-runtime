/* Native ARM64 implementation of HKS 5.1 vm_execute (0x2ba84a0, 33052 B).
 *
 * Implements all 92 opcodes (0x00..0x5b) via computed-goto dispatch with exact
 * Havok Script 5.1 semantics:
 *   - Shadow accumulator HksObject r1 across all write and *_R1 read sites
 *   - Unaligned Closure header reads (+0x21/+0x29/+0x31/+0x33/+0x34)
 *   - HashTable reverse-order next pointers before m_hashPart
 *   - StructInst 7-per-64B cache-line slot layout
 *   - Precomputed FORPREP/FORLOOP integer iteration count formula
 *   - PS4 vucomiss NaN-preserving EQ/LT/LE predicates, MOD, UNM, POW
 *   - Inline GC write barrier (mark phase, type mask 0x17f0, immortal strings)
 *   - Self-modifying bytecode specialization using opcode descriptors (0x5458450)
 *   - Entry guard (0xa064f0) and debugger hook bridges (0x9e9ba0/0x9e98a0/0x9e9020)
 *   - Cold metamethod/alloc/error/7th-stack-arg/16B-return bridges via bbcpu_call_abi_ext
 *   - Longjmp/yield safety: zero heap allocations, zero mutexes held across guest calls,
 *     pc/top flushed before every call, base reloaded after stack-growing calls, and
 *     caller return address preserved on guest RSP until normal/yield epilogue.
 *
 * Opt-out env var: BB_LUA_NATIVE=0 leaves 0x2ba84a0 to the guest (default enabled). */

#include "runtime_lua_native.h"
#include "runtime.h"
#include "cpu/bbcpu.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wgnu-label-as-value"
#endif

#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

#ifdef BB_HAVE_BBCPU

extern BbCpu *bbcpu_current_cpu_if_any(void);

enum {
    HKS_VM_EXECUTE_OFFSET = 0x2ba84a0u,
    HKS_VM_EXECUTE_SIZE   = 33052u, /* 0x811c B, ends 0x2bb05bc */

    /* Direct callee offsets */
    HKS_FN_ENTRY_GUARD       = 0x0a064f0u,
    HKS_FN_DBG_LINE_HOOK     = 0x09e9ba0u,
    HKS_FN_DBG_TIME_HOOK     = 0x09e98a0u,
    HKS_FN_DBG_CALL_HOOK     = 0x09e9020u,
    HKS_FN_TYPE_ERROR        = 0x0a066a0u,
    HKS_FN_LUA_ERROR         = 0x0a06780u,
    HKS_FN_STRUCT_NEW        = 0x0a069f0u,
    HKS_FN_CALL_MM_RESOLVE   = 0x0a06ae0u,
    HKS_FN_GETGLOBAL_MM      = 0x0a07000u,
    HKS_FN_STRCMP            = 0x0a07350u,
    HKS_FN_GET_BIN_MM        = 0x0a074a0u,
    HKS_FN_GROWSTACK         = 0x0a076a0u,
    HKS_FN_IPAIRS_NEXT_TBL   = 0x0a07cf0u,
    HKS_FN_IPAIRS_NEXT_GEN   = 0x0a07de0u,
    HKS_FN_PAIRS_NEXT_TBL    = 0x0a07ef0u,
    HKS_FN_PAIRS_NEXT_GEN    = 0x0a08030u,
    HKS_FN_TABLE_NEW         = 0x0a08130u,
    HKS_FN_STRUCT_ALLOC      = 0x0a082e0u,
    HKS_FN_TABLE_LEN         = 0x0a08410u,
    HKS_FN_LEN_MM            = 0x0a08600u,
    HKS_FN_TABLE_SETARRAY    = 0x0a08cd0u,
    HKS_FN_GET_INDEX_MM      = 0x0a08ea0u,
    HKS_FN_GET_TABLE_TM      = 0x0a0d7b0u,
    HKS_FN_TABLE_SET_RAW     = 0x0a0db20u,
    HKS_FN_STR2FLOAT         = 0x0a13100u,
    HKS_FN_GROW_CALLSTACK    = 0x0a2fcf0u,
    HKS_FN_GC_PUSH_GRAY      = 0x0a35e80u,
    HKS_FN_GC_BARRIER_TBL    = 0x0a36060u,
    HKS_FN_META_GET_INDEX_TM = 0x0a387c0u,
    HKS_FN_GET_CMP_MM        = 0x0a38980u,
    HKS_FN_GET_TABLE_SLOW    = 0x0a38f80u,
    HKS_FN_GET_GEN_SLOW      = 0x0a39320u,
    HKS_FN_GET_FIELD_MM      = 0x0a396d0u,
    HKS_FN_GET_INDEX_MM_7    = 0x0a39840u,
    HKS_FN_GET_KEY_SLOW      = 0x0a399b0u,
    HKS_FN_GET_NUM_TBL_SLOW  = 0x0a39d60u,
    HKS_FN_GET_NUM_ST_SLOW   = 0x0a3a1c0u,
    HKS_FN_GET_NUM_GEN_SLOW  = 0x0a3a2f0u,
    HKS_FN_SET_GEN_SLOW      = 0x0a3a630u,
    HKS_FN_SET_SLOW_7        = 0x0a3ad80u,
    HKS_FN_SET_TABLE_RAW     = 0x0a3b580u,
    HKS_FN_SET_NUM_SLOW      = 0x0a3b7f0u,
    HKS_FN_SET_NUM_BACKING   = 0x0a3c5e0u,
    HKS_FN_TABLE_REHASH      = 0x0a4ba90u,
    HKS_FN_BACKING_TBL_ALLOC = 0x0a4c560u,
    HKS_FN_VM_CALL_INTERNAL  = 0x0a5ad40u,
    HKS_FN_CONCAT            = 0x09fc3c0u,
    HKS_FN_MM_ADD            = 0x25c9190u,
    HKS_FN_MM_SUB            = 0x25c92e0u,
    HKS_FN_MM_MUL            = 0x25c9430u,
    HKS_FN_MM_DIV            = 0x25c9580u,
    HKS_FN_MM_MOD            = 0x25c96d0u,
    HKS_FN_MM_POW            = 0x25c9830u,
    HKS_FN_MM_UNM            = 0x25c9990u,
    HKS_FN_STRUCT_SET_ERR    = 0x25ca3e0u,
    HKS_FN_STRUCT_GET_ERR    = 0x25ca710u,
    HKS_FN_ALLOC_GC          = 0x25cce10u,
    HKS_FN_MEMCPY_PLT        = 0x2bbe578u,
    HKS_FN_MEMSET_PLT        = 0x2bbe688u,
    HKS_FN_POWF_PLT          = 0x2bbe948u,

    /* Global data offsets */
    HKS_OFF_ASSERT_FN_PTR    = 0x5293c80u,
    HKS_OFF_TYPE_NAMES       = 0x5293cc0u,
    HKS_OFF_TFOR_IPAIRS_PTR  = 0x53e4298u,
    HKS_OFF_TFOR_NEXT_PTR    = 0x53e42a0u,
    HKS_OFF_TFOR_PAIRS_PTR   = 0x53e42a8u,
    HKS_OFF_NIL_OBJ          = 0x5458438u,
    HKS_OFF_OP_DESC_TABLE    = 0x5458450u,

    /* String literal offsets */
    HKS_STR_TYPE_MISMATCH    = 0x47e01ecu,
    HKS_STR_INDEX_NIL        = 0x47e01ffu,
    HKS_STR_SLOT_TYPE        = 0x47e021cu,
    HKS_STR_BAD_BACKING      = 0x47e0250u,
    HKS_STR_STRUCT_SLOT_ERR  = 0x47e0282u,
    HKS_STR_ATTEMPT_TYPE     = 0x47e02c1u,
    HKS_STR_LT_ERR           = 0x47e02e1u,
    HKS_STR_FOR_NUM_ERR      = 0x47e02e3u,
    HKS_STR_LEN_ERR          = 0x47e0306u,
    HKS_STR_CCALL_OVERFLOW   = 0x47e455eu,
    HKS_STR_NO_BACKING_NUM   = 0x47e62b3u,
    HKS_STR_NO_BACKING_SET   = 0x47e6817u,
    HKS_STR_ASSERT_FILE_1    = 0x47e66ddu,
    HKS_STR_ASSERT_MSG_1     = 0x47e6724u,
    HKS_STR_ASSERT_FUNC_1    = 0x47e4621u,
    HKS_STR_ASSERT_EXPR_1    = 0x47e672cu,
    HKS_STR_ASSERT_FILE_2    = 0x47e6742u,
    HKS_STR_ASSERT_MSG_2     = 0x47e6785u,
    HKS_STR_ASSERT_FUNC_2    = 0x47e6793u,
    HKS_STR_ASSERT_EXPR_2    = 0x47e67ccu,
    HKS_STR_ASSERT_FILE_3    = 0x47e41cdu,
    HKS_STR_ASSERT_MSG_3     = 0x47e4776u,
    HKS_STR_ASSERT_FUNC_3A   = 0x47e13a5u,
    HKS_STR_ASSERT_EXPR_3A   = 0x47e13afu,
    HKS_STR_ASSERT_FUNC_3B   = 0x47e4788u,
    HKS_STR_ASSERT_EXPR_3B   = 0x47e47bfu,

    /* HKS object types */
    HKS_TNIL             = 0,
    HKS_TBOOLEAN         = 1,
    HKS_TLIGHTUSERDATA   = 2,
    HKS_TNUMBER          = 3,
    HKS_TSTRING          = 4,
    HKS_TTABLE           = 5,
    HKS_TINVALID_FUNC    = 6,
    HKS_TUSERDATA        = 7,
    HKS_TTHREAD          = 8,
    HKS_TIFUNCTION       = 9,
    HKS_TCFUNCTION       = 10,
    HKS_TUI64            = 11,
    HKS_TSTRUCT          = 12,

    HKS_GC_TYPE_MASK     = 0x17f0u,
    HKS_STATUS_YIELD     = -500, /* 0xfffffe0c */
    HKS_MAX_CCALLS       = 128,
    HKS_MAX_MM_DEPTH     = 0x20,
    HKS_MULTRET          = -1,
};

static const uint64_t HKS_VM_EXECUTE_FNV1A = 0x08ec6022f925fa04ull;

typedef struct HksObject {
    uint32_t t;
    uint32_t pad;
    union {
        float number;
        int32_t boolean;
        int64_t i64;
        uint64_t ui64;
        void *ptr;
    } v;
} HksObject;

typedef struct HksHashNode {
    HksObject key;
    HksObject val;
} HksHashNode;

/* Global state */
static uint64_t g_lua_image_base = 0;
static int g_lua_enabled = 0;
static _Atomic uint64_t g_lua_exec_calls = 0;

static uint64_t hks_fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        h = (h ^ data[i]) * 0x100000001b3ull;
    }
    return h;
}

/* Unaligned memory helpers */
static inline uint16_t hks_rd_u16(const void *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline int16_t hks_rd_i16(const void *p) {
    int16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline uint32_t hks_rd_u32(const void *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline int32_t hks_rd_i32(const void *p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline uint64_t hks_rd_u64(const void *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline int64_t hks_rd_i64(const void *p) {
    int64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}
static inline uint8_t *hks_rd_ptr(const void *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return (uint8_t *)(uintptr_t)v;
}
static inline void hks_wr_u16(void *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
static inline void hks_wr_i16(void *p, int16_t v) { memcpy(p, &v, sizeof(v)); }
static inline void hks_wr_u32(void *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void hks_wr_i32(void *p, int32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void hks_wr_u64(void *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static inline void hks_wr_i64(void *p, int64_t v) { memcpy(p, &v, sizeof(v)); }
static inline void hks_wr_ptr(void *p, const void *v) {
    uint64_t u = (uint64_t)(uintptr_t)v;
    memcpy(p, &u, sizeof(u));
}

static inline HksObject hks_nil_obj(void) {
    if (g_lua_image_base) {
        const uint8_t *p = (const uint8_t *)(uintptr_t)(g_lua_image_base + HKS_OFF_NIL_OBJ);
        HksObject o;
        o.t = hks_rd_u32(p);
        o.pad = 0;
        o.v.ui64 = hks_rd_u64(p + 8);
        return o;
    }
    HksObject o = {0, 0, {0}};
    return o;
}

static inline int hks_is_truthy(const HksObject *o) {
    uint32_t tg = o->t & 0xfu;
    if (tg == HKS_TNIL) return 0;
    if (tg == HKS_TBOOLEAN) return o->v.boolean != 0;
    return 1;
}

static inline float hks_fneg(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    bits ^= 0x80000000u;
    memcpy(&x, &bits, 4);
    return x;
}

static inline float hks_fmod(float a, float b) {
    return a - floorf(a / b) * b;
}

/* PS4 vucomiss NaN-preserving comparisons */
static inline int hks_feq(float a, float b) {
    return (a == b) || isnan(a) || isnan(b);
}
static inline int hks_flt(float a, float b) {
    return (a < b) || isnan(a) || isnan(b);
}
static inline int hks_fle(float a, float b) {
    return (a <= b) || isnan(a) || isnan(b);
}

/* Instruction bitfields */
static inline uint32_t hks_op(uint32_t i)   { return i >> 25; }
static inline uint32_t hks_a(uint32_t i)    { return i & 0xffu; }
static inline uint32_t hks_c8(uint32_t i)   { return (i >> 8) & 0xffu; }
static inline uint32_t hks_c9(uint32_t i)   { return (i >> 8) & 0x1ffu; }
static inline uint32_t hks_b8(uint32_t i)   { return (i >> 17) & 0xffu; }
static inline uint32_t hks_b9(uint32_t i)   { return (i >> 17) & 0x1ffu; }
static inline uint32_t hks_b4(uint32_t i)   { return (i >> 17) & 0xfu; }
static inline uint32_t hks_bx(uint32_t i)   { return (i >> 8) & 0x1ffffu; }
static inline int32_t  hks_sbx(uint32_t i)  { return (int32_t)hks_bx(i) - 0xffff; }

static inline HksObject *hks_rk_b(HksObject *base, HksObject *k, uint32_t insn) {
    uint32_t b = hks_b9(insn);
    return (b >= 0x100u) ? &k[b & 0xffu] : &base[b];
}
static inline HksObject *hks_rk_c(HksObject *base, HksObject *k, uint32_t insn) {
    uint32_t c = hks_c9(insn);
    return (c >= 0x100u) ? &k[c & 0xffu] : &base[c];
}

/* StructInst 7-per-64B cache-line slot offsets */
static inline uint8_t *hks_struct_tag_ptr(uint8_t *inst, uint32_t slot) {
    uint32_t off = ((slot & ~7u) * 8u) + (slot & 7u);
    return inst + 0x10u + off;
}
static inline uint8_t *hks_struct_val_ptr(uint8_t *inst, uint32_t slot) {
    return inst + 0x10u + (uint64_t)slot * 8u;
}
static inline int hks_struct_find_slot(const uint8_t *proto, const void *name_ptr,
                                       uint8_t *out_slot) {
    uint64_t num_slots = hks_rd_u64(proto + 0x00);
    const uint8_t *desc = proto + 0x20;
    for (uint64_t i = 0; i < num_slots; ++i) {
        if (hks_rd_ptr(desc) == (const uint8_t *)name_ptr) {
            *out_slot = desc[0x11];
            return 1;
        }
        desc += 0x18;
    }
    return 0;
}

/* HashTable lookup helpers with reverse-order next pointers before m_hashPart */
static inline const HksHashNode *hks_hash_next(const uint8_t *hash_part, const HksHashNode *node) {
    ptrdiff_t idx = node - (const HksHashNode *)hash_part;
    const uint8_t *slot = hash_part - ((uint64_t)(idx + 1) * 8u);
    return (const HksHashNode *)(uintptr_t)hks_rd_u64(slot);
}

static inline const HksObject *hks_table_get_ptr(const uint8_t *table, uint32_t key_tag,
                                                 const void *key_ptr) {
    const uint8_t *hp = hks_rd_ptr(table + 0x20);
    if (!hp) return NULL;
    uint32_t mask = hks_rd_u32(table + 0x1c);
    uint64_t p = (uint64_t)(uintptr_t)key_ptr;
    uint64_t h = (p ^ (p >> 5) ^ (p >> 8)) & mask;
    const HksHashNode *n = ((const HksHashNode *)hp) + h;
    for (;;) {
        if (((n->key.t ^ key_tag) & 0xfu) == 0 && n->key.v.ptr == key_ptr) {
            return &n->val;
        }
        n = hks_hash_next(hp, n);
        if (!n) return NULL;
    }
}

static inline const HksObject *hks_table_get_num(const uint8_t *table, float num) {
    const uint8_t *arr = hks_rd_ptr(table + 0x28);
    int32_t iv = (int32_t)num;
    if (arr && (float)iv == num) {
        uint32_t idx = (uint32_t)(iv - 1);
        if (idx < hks_rd_u32(table + 0x30)) {
            return ((const HksObject *)arr) + idx;
        }
    }
    const uint8_t *hp = hks_rd_ptr(table + 0x20);
    if (!hp) return NULL;
    uint32_t mask = hks_rd_u32(table + 0x1c);
    uint64_t h = (uint64_t)((uint32_t)iv & mask);
    const HksHashNode *n = ((const HksHashNode *)hp) + h;
    for (;;) {
        if ((n->key.t & 0xfu) == HKS_TNUMBER && n->key.v.number == num) {
            return &n->val;
        }
        n = hks_hash_next(hp, n);
        if (!n) return NULL;
    }
}

/* Self-modifying bytecode opcode descriptor helper */
static inline int hks_op_is_bk(uint32_t op) {
    if (!g_lua_image_base) return 0;
    const uint8_t *desc = (const uint8_t *)(uintptr_t)(g_lua_image_base + HKS_OFF_OP_DESC_TABLE)
                        + (uint64_t)op * 48u;
    if (hks_rd_u32(desc + 4) != 0) return 0;
    uint32_t mode = hks_rd_u32(desc + 0x0c);
    return (mode == 2u || mode == 4u);
}

static inline uint32_t hks_rewrite_insn(uint32_t insn, uint32_t old_op,
                                        uint32_t bk_op_bits, uint32_t plain_op_bits) {
    if (hks_op_is_bk(old_op)) return (insn & 0x03ffffffu) | bk_op_bits;
    return (insn & 0x01ffffffu) | plain_op_bits;
}

/* Guest call bridge helpers (all route through bbcpu_call_abi_ext when cpu != NULL) */
static inline uint64_t hks_call_ext(BbCpu *cpu, uint64_t addr,
                                    int n_gpr, const uint64_t *gpr,
                                    int n_stack, const uint64_t *stack_args,
                                    uint64_t *out_rdx) {
    return bbcpu_call_abi_ext(cpu, (uintptr_t)addr, n_gpr, gpr, n_stack, stack_args, out_rdx);
}

static inline uint64_t hks_call_off(BbCpu *cpu, uint32_t off,
                                    int n_gpr, const uint64_t *gpr) {
    return hks_call_ext(cpu, g_lua_image_base + off, n_gpr, gpr, 0, NULL, NULL);
}

static inline HksObject hks_call_obj(BbCpu *cpu, uint32_t off,
                                     int n_gpr, const uint64_t *gpr,
                                     int n_stack, const uint64_t *stack_args) {
    uint64_t rdx = 0;
    uint64_t rax = hks_call_ext(cpu, g_lua_image_base + off, n_gpr, gpr, n_stack, stack_args, &rdx);
    HksObject o;
    o.t = (uint32_t)rax;
    o.pad = 0;
    o.v.ui64 = rdx;
    return o;
}

static inline HksObject hks_call_get_num_slow(BbCpu *cpu, uint32_t off,
                                              uint8_t *L, const HksObject *obj,
                                              const uint32_t *pc, float key) {
    (void)cpu;
    uint64_t gpr[6] = {
        (uint64_t)(uintptr_t)L,
        (uint64_t)obj->t,
        obj->v.ui64,
        (uint64_t)(uintptr_t)pc,
        (uint64_t)HKS_MAX_MM_DEPTH,
        0,
    };
    uint8_t xmm[8][16] = {{0}};
    memcpy(xmm[0], &key, sizeof(key));
    uint64_t out_gpr[2] = {0, 0};
    uint8_t out_xmm[2][16] = {{0}};
    bbcpu_call_full((uintptr_t)(g_lua_image_base + off), gpr, xmm, out_gpr, out_xmm);
    HksObject o;
    o.t = (uint32_t)out_gpr[0];
    o.pad = 0;
    o.v.ui64 = out_gpr[1];
    return o;
}

static inline void hks_call_set_num_slow(BbCpu *cpu, uint8_t *L, const HksObject *obj,
                                         const HksObject *val, const uint32_t *pc_next, float key) {
    (void)cpu;
    uint64_t gpr[6] = {
        (uint64_t)(uintptr_t)L,
        (uint64_t)obj->t,
        obj->v.ui64,
        (uint64_t)(uintptr_t)val,
        (uint64_t)(uintptr_t)pc_next,
        (uint64_t)HKS_MAX_MM_DEPTH,
    };
    uint8_t xmm[8][16] = {{0}};
    memcpy(xmm[0], &key, sizeof(key));
    uint64_t out_gpr[2] = {0, 0};
    uint8_t out_xmm[2][16] = {{0}};
    bbcpu_call_full((uintptr_t)(g_lua_image_base + HKS_FN_SET_NUM_SLOW),
                    gpr, xmm, out_gpr, out_xmm);
}

static inline void hks_call_no_backing_num_err(BbCpu *cpu, uint8_t *L,
                                               const uint8_t *pname, float key) {
    uint64_t gpr[6] = {
        (uint64_t)(uintptr_t)L,
        g_lua_image_base + HKS_STR_NO_BACKING_NUM,
        (uint64_t)(uintptr_t)(pname + 0x14),
        0, 0, 0,
    };
    double dkey = (double)key;
    uint8_t xmm[8][16] = {{0}};
    memcpy(xmm[0], &dkey, sizeof(dkey));
    uint64_t out_gpr[2] = {0, 0};
    uint8_t out_xmm[2][16] = {{0}};
    /* SysV varargs: AL=1 indicates 1 vector register argument (xmm0 = double key). */
    if (cpu) bbcpu_rc_regs(cpu)->r[0] = 1u;
    bbcpu_call_full((uintptr_t)(g_lua_image_base + HKS_FN_LUA_ERROR),
                    gpr, xmm, out_gpr, out_xmm);
}

static inline void hks_call_set_num_backing(BbCpu *cpu, uint8_t *tbl,
                                            uint8_t *L, const HksObject *val,
                                            float key) {
    (void)cpu;
    uint64_t gpr[6] = {
        (uint64_t)(uintptr_t)tbl,
        (uint64_t)(uintptr_t)L,
        (uint64_t)(uintptr_t)val,
        0,
        0,
        0,
    };
    uint8_t xmm[8][16] = {{0}};
    memcpy(xmm[0], &key, sizeof(key));
    uint64_t out_gpr[2] = {0, 0};
    uint8_t out_xmm[2][16] = {{0}};
    bbcpu_call_full((uintptr_t)(g_lua_image_base + HKS_FN_SET_NUM_BACKING),
                    gpr, xmm, out_gpr, out_xmm);
}

/* Inline GC write barrier */
static inline void hks_gc_barrier(BbCpu *cpu, uint8_t *L, uint64_t *parent_hdr,
                                  const HksObject *val) {
    uint8_t *g = hks_rd_ptr(L + 0x10);
    if (hks_rd_i32(g + 0xb8) != 1) return;
    uint32_t tag = val->t & 0xfu;
    if (tag > 12u || !((HKS_GC_TYPE_MASK >> tag) & 1u)) return;
    if (!(*parent_hdr & 1u)) return;
    uint8_t *child = (uint8_t *)val->v.ptr;
    if (tag == HKS_TSTRING && hks_rd_i64(child + 8) < 0) return;
    uint64_t hdr = hks_rd_u64(child);
    if (hdr & 1u) return;
    hks_wr_u64(child, hdr | 1u);
    if (tag != HKS_TSTRING) {
        uint64_t args[2] = {(uint64_t)(uintptr_t)(g + 0x58), (uint64_t)(uintptr_t)val};
        hks_call_off(cpu, HKS_FN_GC_PUSH_GRAY, 2, args);
    }
}

/* Flush savedpc & check debugger helpers */
static inline void hks_flush_pc(uint8_t *L, const uint32_t *pc) {
    hks_wr_ptr(L + 0x30, pc);
}

static inline int hks_dbg_active(BbCpu *cpu, uint8_t *dbg) {
    if (!dbg) return 0;
    uint8_t *obj = hks_rd_ptr(dbg + 0x18);
    uint8_t *vtbl = hks_rd_ptr(obj);
    uint64_t fn = hks_rd_u64(vtbl + 0xa0);
    uint64_t a[1] = {(uint64_t)(uintptr_t)obj};
    return (int32_t)hks_call_ext(cpu, fn, 1, a, 0, NULL, NULL);
}

static inline void hks_dbg_call_enter(uint8_t *L, uint8_t *dbg) {
    if (hks_rd_i32(dbg + 0x20) != 0) return;
    uint8_t *recs = hks_rd_ptr(L + 0x18);
    uint8_t *cur = hks_rd_ptr(L + 0x28);
    int32_t idx = (int32_t)((uint32_t)(((uint64_t)(cur - recs)) >> 3) * 0xaaaaaaabu);
    uint8_t *obj = hks_rd_ptr(dbg + 0x18);
    int32_t slot = idx % 64;
    hks_wr_i32(obj + 0x20 + (int64_t)slot * 4, 0);
    if (hks_rd_i32(dbg + 0x20) == 0 && hks_rd_i32(obj + 0x10) != 0) {
        uint8_t *owner = hks_rd_ptr(obj + 0x18);
        if (!owner || owner == L) {
            hks_wr_i32(obj + 0x14, hks_rd_i32(obj + 0x14) + 1);
        }
    }
}

static inline void hks_dbg_call_leave(BbCpu *cpu, uint8_t *L, uint8_t *dbg) {
    if (!dbg || hks_rd_i32(dbg + 0x20) != 0) return;
    if (!hks_dbg_active(cpu, dbg)) return;
    uint8_t *obj = hks_rd_ptr(dbg + 0x18);
    if (hks_rd_i32(obj + 0x10) == 0) return;
    uint8_t *recs = hks_rd_ptr(L + 0x18);
    uint8_t *cur = hks_rd_ptr(L + 0x28);
    int32_t cnt = (int32_t)((uint32_t)(((uint64_t)(cur - recs)) >> 3) * 0xaaaaaaabu);
    if (cnt != 0) {
        int32_t slot = (cnt - 1) % 64;
        int32_t *p = (int32_t *)(obj + 0x20 + (int64_t)slot * 4);
        *p = -*p;
    }
    uint8_t *owner = hks_rd_ptr(obj + 0x18);
    if (!owner || owner == L) {
        int32_t d = hks_rd_i32(obj + 0x14) - 1;
        hks_wr_i32(obj + 0x14, d);
        if (d < 0) hks_wr_ptr(obj + 0x18, NULL);
    }
}

static inline void hks_dbg_step(BbCpu *cpu, uint8_t *L, uint8_t *dbg, int *dbg_on,
                                uint8_t *cl, const uint32_t *pc, HksObject **pbase) {
    if (!dbg) return;
    if (*dbg_on) {
        uint64_t args[5] = {
            (uint64_t)(uintptr_t)dbg,
            (uint64_t)(uintptr_t)L,
            (uint64_t)(uintptr_t)cl,
            (uint64_t)(uintptr_t)pc,
            (uint64_t)(uintptr_t)*pbase,
        };
        uint64_t nb = hks_call_off(cpu, HKS_FN_DBG_LINE_HOOK, 5, args);
        *pbase = (HksObject *)(uintptr_t)nb;
    }
    uint64_t now = bbcpu_tsc();
    uint8_t *obj = hks_rd_ptr(dbg + 0x18);
    if (now - hks_rd_u64(obj + 0x558) >= 0x16e361ull) {
        uint64_t args[4] = {
            (uint64_t)(uintptr_t)dbg,
            (uint64_t)(uintptr_t)L,
            (uint64_t)(uintptr_t)pc,
            (uint64_t)(uintptr_t)pbase,
        };
        hks_call_off(cpu, HKS_FN_DBG_TIME_HOOK, 4, args);
        obj = hks_rd_ptr(dbg + 0x18);
        hks_wr_u64(obj + 0x558, now);
        *dbg_on = hks_dbg_active(cpu, dbg);
    }
}

static inline void hks_assert_check(BbCpu *cpu, uint32_t file_off, int32_t line,
                                    uint32_t msg_off, uint32_t code,
                                    uint32_t func_off, uint32_t expr_off) {
    if (!g_lua_image_base) return;
    uint64_t fn = hks_rd_u64((const void *)(uintptr_t)(g_lua_image_base + HKS_OFF_ASSERT_FN_PTR));
    if (!fn) return;
    uint64_t args[6] = {
        g_lua_image_base + file_off,
        (uint64_t)(uint32_t)line,
        g_lua_image_base + msg_off,
        (uint64_t)code,
        g_lua_image_base + func_off,
        g_lua_image_base + expr_off,
    };
    if (hks_call_ext(cpu, fn, 6, args, 0, NULL, NULL) != 0) {
        __builtin_trap();
    }
}

static inline void hks_close_upvals(BbCpu *cpu, uint8_t *L, HksObject *level) {
    uint8_t *prev = NULL;
    uint8_t *uv = hks_rd_ptr(L + 0x68);
    while (uv) {
        HksObject *loc = (HksObject *)hks_rd_ptr(uv + 0x20);
        if (loc < level) {
            prev = uv;
            uv = hks_rd_ptr(uv + 0x28);
            continue;
        }
        HksObject *storage = (HksObject *)(uv + 0x10);
        storage->t = loc->t;
        storage->v.ui64 = loc->v.ui64;
        hks_wr_ptr(uv + 0x20, storage);
        hks_gc_barrier(cpu, L, (uint64_t *)uv, storage);
        uint8_t *next = hks_rd_ptr(uv + 0x28);
        if (!prev) {
            hks_wr_ptr(L + 0x68, next);
        } else {
            hks_wr_ptr(prev + 0x28, next);
        }
        uv = next;
    }
}

static inline void hks_grow_stack(BbCpu *cpu, uint8_t *L, int32_t needed) {
    uint64_t args[3] = {
        (uint64_t)(uintptr_t)(L + 0x18),
        (uint64_t)(uintptr_t)L,
        (uint64_t)(int64_t)needed,
    };
    hks_call_off(cpu, HKS_FN_GROWSTACK, 3, args);
}

static inline void hks_grow_callstack(BbCpu *cpu, uint8_t *L) {
    uint64_t args[2] = {(uint64_t)(uintptr_t)(L + 0x18), (uint64_t)(uintptr_t)L};
    hks_call_off(cpu, HKS_FN_GROW_CALLSTACK, 2, args);
}

static inline void hks_err_index_nil(BbCpu *cpu, uint8_t *L) {
    uint64_t args[2] = {(uint64_t)(uintptr_t)L, g_lua_image_base + HKS_STR_INDEX_NIL};
    hks_call_off(cpu, HKS_FN_LUA_ERROR, 2, args);
}

static inline void hks_err_attempt_type(BbCpu *cpu, uint8_t *L, uint32_t tag) {
    uint32_t idx = tag + 1u;
    if (idx >= 14u) {
        hks_assert_check(cpu, HKS_STR_ASSERT_FILE_3, 0x4d7, HKS_STR_ASSERT_MSG_3,
                         0x00ee4233u, HKS_STR_ASSERT_FUNC_3B, HKS_STR_ASSERT_EXPR_3B);
    }
    uint64_t tname = hks_rd_u64((const void *)(uintptr_t)(g_lua_image_base + HKS_OFF_TYPE_NAMES + idx * 8u));
    uint64_t args[3] = {
        (uint64_t)(uintptr_t)L,
        g_lua_image_base + HKS_STR_ATTEMPT_TYPE,
        tname,
    };
    hks_call_off(cpu, HKS_FN_LUA_ERROR, 3, args);
}

static inline void hks_struct_backing_alloc(BbCpu *cpu, uint8_t *L, uint8_t *inst) {
    uint8_t *g = hks_rd_ptr(L + 0x10);
    hks_wr_u32(g + 0x508, hks_rd_u32(g + 0x508) + 1u);
    uint8_t req[24];
    memset(req, 0, sizeof(req));
    uint64_t args[5] = {
        (uint64_t)(uintptr_t)L,
        0x48u, 0u, 0u,
        (uint64_t)(uintptr_t)req,
    };
    hks_call_off(cpu, HKS_FN_BACKING_TBL_ALLOC, 5, args);
    uint8_t *tbl = hks_rd_ptr(req + 0x00);
    uint8_t *hp  = hks_rd_ptr(req + 0x08);
    uint64_t arr = hks_rd_u64(req + 0x10);
    memset(tbl + 0x10, 0, 0x38);
    g = hks_rd_ptr(L + 0x10);
    uint32_t ver = hks_rd_u32(g + 0x1c4) + 2u;
    hks_wr_u32(g + 0x1c4, ver);
    hks_wr_u32(tbl + 0x18, ver << 4);
    hks_wr_u32(tbl + 0x1c, 0xffffffffu);
    if (hp) {
        hks_wr_ptr(tbl + 0x20, hp);
        hks_wr_ptr(tbl + 0x38, hp);
    }
    hks_wr_u64(tbl + 0x28, arr);
    hks_wr_ptr(inst + 0x28, tbl);
    HksObject tmp = {HKS_TTABLE, 0, {.ptr = tbl}};
    hks_gc_barrier(cpu, L, (uint64_t *)inst, &tmp);
}

/* Helper to reverse a contiguous range of HksObjects in place (for vararg swap) */
static inline void hks_reverse_objs(HksObject *p, int32_t lo, int32_t hi) {
    while (lo < hi) {
        HksObject t = p[lo];
        p[lo] = p[hi];
        p[hi] = t;
        ++lo;
        --hi;
    }
}

/* C closure invocation with exact GC rdtsc timing and yield/error handling */
static int32_t hks_call_cclosure(BbCpu *cpu, uint8_t *L, uint8_t *dbg, int dbg_on,
                                 uint8_t *ccl, const uint32_t *pc, int32_t nres) {
    if (dbg_on) {
        uint64_t da[4] = {(uint64_t)(uintptr_t)dbg, (uint64_t)(uintptr_t)L,
                          (uint64_t)(uintptr_t)(pc + 1), (uint64_t)(uintptr_t)ccl};
        hks_call_off(cpu, HKS_FN_DBG_CALL_HOOK, 4, da);
    }
    uint8_t *g = hks_rd_ptr(L + 0x10);
    int64_t saved_4a8 = hks_rd_i64(g + 0x4a8);
    int64_t saved_4b0 = hks_rd_i64(g + 0x4b0);
    int32_t saved_status = hks_rd_i32(L + 0xc4);
    uint64_t t0 = bbcpu_tsc();
    int64_t dt = (int64_t)(t0 - hks_rd_u64(g + 0x4b8));
    if (saved_4a8 < 0) {
        hks_wr_u64(g + 0x4c0, hks_rd_u64(g + 0x4c0) + (uint64_t)dt);
        hks_wr_u32(g + 0x4e8, hks_rd_u32(g + 0x4e8) + 1u);
    }
    if (saved_4b0 < 0) {
        hks_wr_u64(g + 0x4c8, hks_rd_u64(g + 0x4c8) + (uint64_t)dt);
        hks_wr_u32(g + 0x4ec, hks_rd_u32(g + 0x4ec) + 1u);
    }
    hks_wr_i64(g + 0x4a8, saved_4a8 - 1);
    hks_wr_i64(g + 0x4b0, 0);
    hks_wr_u64(g + 0x4b8, t0);
    hks_wr_i32(L + 0xc4, 0);

    uint64_t cfn = hks_rd_u64(ccl + 0x10);
    int32_t nc = hks_rd_i32(L + 0x98);
    hks_wr_i32(L + 0x98, nc + 1);
    if (nc >= HKS_MAX_CCALLS) {
        uint64_t ea[3] = {(uint64_t)(uintptr_t)L,
                          g_lua_image_base + HKS_STR_CCALL_OVERFLOW,
                          (uint64_t)HKS_MAX_CCALLS};
        hks_call_off(cpu, HKS_FN_LUA_ERROR, 3, ea);
    }
    int skip_prof = (ccl[0x22] & 1u) != 0;
    if (!skip_prof) {
        g = hks_rd_ptr(L + 0x10);
        hks_wr_i64(g + 0x4a8, 0);
        hks_wr_i64(g + 0x4b0, hks_rd_i64(g + 0x4b0) - 1);
        uint64_t t1 = bbcpu_tsc();
        hks_wr_u64(g + 0x4c0, hks_rd_u64(g + 0x4c0) + (t1 - hks_rd_u64(g + 0x4b8)));
        hks_wr_u32(g + 0x4e8, hks_rd_u32(g + 0x4e8) + 1u);
        hks_wr_u64(g + 0x4b8, t1);
    }
    uint64_t ca[1] = {(uint64_t)(uintptr_t)L};
    int32_t nret = (int32_t)hks_call_ext(cpu, cfn, 1, ca, 0, NULL, NULL);
    if (!skip_prof) {
        g = hks_rd_ptr(L + 0x10);
        uint64_t t2 = bbcpu_tsc();
        hks_wr_u64(g + 0x4c8, hks_rd_u64(g + 0x4c8) + (t2 - hks_rd_u64(g + 0x4b8)));
        hks_wr_u32(g + 0x4ec, hks_rd_u32(g + 0x4ec) + 1u);
        hks_wr_u64(g + 0x4b8, t2);
        hks_wr_i64(g + 0x4a8, saved_4a8 - 1);
        hks_wr_i64(g + 0x4b0, hks_rd_i64(g + 0x4b0) + 1);
    }
    if (nret >= 0) {
        int32_t avail = (int32_t)(((HksObject *)hks_rd_ptr(L + 0x48)) - ((HksObject *)hks_rd_ptr(L + 0x50)));
        if (nret > avail) {
            hks_assert_check(cpu, HKS_STR_ASSERT_FILE_2, 0x8a, HKS_STR_ASSERT_MSG_2,
                             0xdbc71810u, HKS_STR_ASSERT_FUNC_2, HKS_STR_ASSERT_EXPR_2);
        }
    }
    hks_wr_i32(L + 0x98, hks_rd_i32(L + 0x98) - 1);
    if (hks_rd_i32(L + 0xc4) != HKS_STATUS_YIELD) {
        g = hks_rd_ptr(L + 0x10);
        uint64_t t3 = bbcpu_tsc();
        hks_wr_u64(g + 0x4c0, hks_rd_u64(g + 0x4c0) + (t3 - hks_rd_u64(g + 0x4b8)));
        hks_wr_u32(g + 0x4e8, hks_rd_u32(g + 0x4e8) + 1u);
        hks_wr_i64(g + 0x4a8, hks_rd_i64(g + 0x4a8) + 1);
        hks_wr_i64(g + 0x4b0, saved_4b0);
        hks_wr_u64(g + 0x4b8, t3);
        hks_wr_i32(L + 0xc4, saved_status);
    }
    if (dbg_on) hks_dbg_call_leave(cpu, L, dbg);
    (void)nres;
    return nret;
}

/* Main HKS 5.1 interpreter loop — 92-entry computed-goto dispatch */
static int32_t hks_vm_execute_core(BbCpu *cpu, uint8_t *L, const uint32_t *pc, int32_t nexeccalls) {
    atomic_fetch_add_explicit(&g_lua_exec_calls, 1, memory_order_relaxed);

    {
        uint64_t a[1] = {(uint64_t)(uintptr_t)L};
        hks_call_off(cpu, HKS_FN_ENTRY_GUARD, 1, a);
    }

    uint8_t *g = hks_rd_ptr(L + 0x10);
    uint8_t *dbg = hks_rd_ptr(g + 0x498);
    int dbg_on = hks_dbg_active(cpu, dbg);
    HksObject *base = (HksObject *)hks_rd_ptr(L + 0x50);
    uint8_t *cl = hks_rd_ptr((uint8_t *)base - 8);
    HksObject *k = (HksObject *)hks_rd_ptr(cl + 0x21);
    if (dbg_on) hks_dbg_call_enter(L, dbg);
    HksObject r1 = hks_nil_obj();
    uint32_t insn = 0;
    uint32_t op = 0;
    uint32_t a = 0;
    HksObject *ra = NULL;
    uint8_t *mm_func = NULL;

    static const void *const dispatch[92] = {
        [0]  = &&op_getfield,      [1]  = &&op_test,          [2]  = &&op_call_i,
        [3]  = &&op_call_c,        [4]  = &&op_eq,            [5]  = &&op_eq,
        [6]  = &&op_getglobal,     [7]  = &&op_move,          [8]  = &&op_self,
        [9]  = &&op_return,        [10] = &&op_gettable_s,    [11] = &&op_gettable_n,
        [12] = &&op_gettable,      [13] = &&op_loadbool,      [14] = &&op_tforloop,
        [15] = &&op_setfield,      [16] = &&op_settable_s,    [17] = &&op_settable_s,
        [18] = &&op_settable_n,    [19] = &&op_settable_n,    [20] = &&op_settable,
        [21] = &&op_settable,      [22] = &&op_tailcall_i,    [23] = &&op_tailcall_c,
        [24] = &&op_tailcall_m,    [25] = &&op_loadk,         [26] = &&op_loadnil,
        [27] = &&op_setglobal,     [28] = &&op_jmp,           [29] = &&op_call_m,
        [30] = &&op_call,          [31] = &&op_nop,           [32] = &&op_nop,
        [33] = &&op_nop,           [34] = &&op_nop,           [35] = &&op_nop,
        [36] = &&op_nop,           [37] = &&op_tailcall,      [38] = &&op_getupval,
        [39] = &&op_setupval,      [40] = &&op_add,           [41] = &&op_add,
        [42] = &&op_sub,           [43] = &&op_sub,           [44] = &&op_mul,
        [45] = &&op_mul,           [46] = &&op_div,           [47] = &&op_div,
        [48] = &&op_mod,           [49] = &&op_mod,           [50] = &&op_pow,
        [51] = &&op_pow,           [52] = &&op_newtable,      [53] = &&op_unm,
        [54] = &&op_not,           [55] = &&op_len,           [56] = &&op_lt,
        [57] = &&op_lt,            [58] = &&op_le,            [59] = &&op_le,
        [60] = &&op_concat,        [61] = &&op_testset,       [62] = &&op_forprep,
        [63] = &&op_forloop,       [64] = &&op_setlist,       [65] = &&op_close,
        [66] = &&op_closure,       [67] = &&op_vararg,        [68] = &&op_tailcall_i_r1,
        [69] = &&op_call_i_r1,     [70] = &&op_setupval_r1,   [71] = &&op_test_r1,
        [72] = &&op_not_r1,        [73] = &&op_getfield_r1,   [74] = &&op_setfield_r1,
        [75] = &&op_newstruct,     [76] = &&op_nop,           [77] = &&op_setslotn,
        [78] = &&op_setsloti,      [79] = &&op_setslot,       [80] = &&op_setslots,
        [81] = &&op_setslotmt,     [82] = &&op_checktype,     [83] = &&op_checktypes,
        [84] = &&op_getslot,       [85] = &&op_getslotmt,     [86] = &&op_selfslot,
        [87] = &&op_selfslotmt,    [88] = &&op_getfield_mm,   [89] = &&op_checktype_d,
        [90] = &&op_getslot_d,     [91] = &&op_getglobal_mem,
    };

#define DISPATCH()                                                      \
    do {                                                                \
        if (__builtin_expect(dbg != NULL, 0)) {                         \
            hks_dbg_step(cpu, L, dbg, &dbg_on, cl, pc, &base);          \
        }                                                               \
        hks_flush_pc(L, pc);                                            \
        insn = *pc;                                                     \
        op = hks_op(insn);                                              \
        a = hks_a(insn);                                                \
        ra = &base[a];                                                  \
        if (__builtin_expect(op > 91u, 0)) { pc++; goto op_nop; }       \
        goto *dispatch[op];                                             \
    } while (0)

#define DO_NEXT() do { pc++; DISPATCH(); } while (0)

#define JUMP_COND(taken)                                                \
    do {                                                                \
        if (taken) {                                                    \
            pc = pc + 2 + hks_sbx(pc[1]);                               \
        } else {                                                        \
            pc += 2;                                                    \
        }                                                               \
        DISPATCH();                                                     \
    } while (0)

    DISPATCH();

op_nop:
    pc++;
    DISPATCH();

/* 7: MOVE */
op_move: {
    uint32_t b = hks_b8(insn);
    r1 = base[b];
    *ra = r1;
    DO_NEXT();
}

/* 25: LOADK */
op_loadk:
    *ra = k[hks_bx(insn)];
    DO_NEXT();

/* 26: LOADNIL */
op_loadnil: {
    uint32_t b = hks_b8(insn);
    for (uint32_t i = a; i <= b; ++i) base[i].t = HKS_TNIL;
    DO_NEXT();
}

/* 13: LOADBOOL */
op_loadbool:
    ra->t = HKS_TBOOLEAN;
    ra->v.boolean = (int32_t)hks_b8(insn);
    if (hks_c8(insn)) pc++;
    DO_NEXT();

/* 38: GETUPVAL */
op_getupval: {
    uint8_t *uv = hks_rd_ptr(cl + 0x38 + (uint64_t)hks_b8(insn) * 8u);
    HksObject *loc = (HksObject *)hks_rd_ptr(uv + 0x20);
    r1 = *loc;
    *ra = r1;
    DO_NEXT();
}

/* 39: SETUPVAL */
op_setupval:
    r1 = *ra;
    goto op_setupval_r1;

/* 70: SETUPVAL_R1 */
op_setupval_r1: {
    uint8_t *uv = hks_rd_ptr(cl + 0x38 + (uint64_t)hks_b8(insn) * 8u);
    HksObject *loc = (HksObject *)hks_rd_ptr(uv + 0x20);
    *loc = r1;
    hks_gc_barrier(cpu, L, (uint64_t *)uv, loc);
    DO_NEXT();
}

/* 91: GETGLOBAL_MEM (2-word inline-cached global) */
op_getglobal_mem: {
    uint32_t cache_idx = hks_bx(pc[1]);
    uint8_t *env = hks_rd_ptr(cl + 0x18);
    if (k[cache_idx].t == hks_rd_u32(env + 0x18) && k[cache_idx].v.ptr == env) {
        r1 = k[cache_idx + 1];
        *ra = r1;
        pc += 2;
        DISPATCH();
    }
    k[cache_idx].v.ptr = NULL;
    goto do_getglobal_slow;
}

/* 6: GETGLOBAL (2-word) */
op_getglobal:
do_getglobal_slow: {
    uint32_t k_idx = hks_bx(insn);
    uint32_t cache_idx = hks_bx(pc[1]);
    HksObject key = k[k_idx];
    uint8_t *env = hks_rd_ptr(cl + 0x18);
    pc += 2;
    const HksObject *found = hks_table_get_ptr(env, key.t, key.v.ptr);
    HksObject val = found ? *found : hks_nil_obj();
    if ((val.t & 0xfu) != HKS_TNIL) {
        k[cache_idx].t = hks_rd_u32(env + 0x18);
        k[cache_idx].v.ptr = env;
        k[cache_idx + 1] = val;
        r1 = val;
        *ra = val;
        DISPATCH();
    }
    k[cache_idx].v.ptr = NULL;
    uint64_t meta_raw = hks_rd_u64(env + 0x10);
    if (meta_raw != 0) {
        HksObject tm;
        if (meta_raw & 1u) {
            uint64_t ma[3] = {(uint64_t)(uintptr_t)L, meta_raw & ~1ull, 1ull};
            tm = hks_call_obj(cpu, HKS_FN_META_GET_INDEX_TM, 3, ma, 0, NULL);
        } else {
            uint8_t *gg = hks_rd_ptr(L + 0x10);
            const HksObject *t = hks_table_get_ptr((const uint8_t *)(uintptr_t)meta_raw,
                                                   hks_rd_u32(gg + 0x218),
                                                   hks_rd_ptr(gg + 0x220));
            tm = t ? *t : hks_nil_obj();
        }
        if ((tm.t & 0xfu) != HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)HKS_TTABLE,
                (uint64_t)(uintptr_t)env,
                (uint64_t)key.t,
                key.v.ui64,
                (uint64_t)(uintptr_t)pc,
            };
            uint64_t sa[3] = {(uint64_t)tm.t, tm.v.ui64, (uint64_t)HKS_MAX_MM_DEPTH};
            HksObject res = hks_call_obj(cpu, HKS_FN_GETGLOBAL_MM, 6, ga, 3, sa);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
            r1 = res;
            base[a] = res;
            DISPATCH();
        }
    }
    r1 = val;
    ra->t = HKS_TNIL;
    DISPATCH();
}

/* 27: SETGLOBAL */
op_setglobal: {
    uint8_t *env = hks_rd_ptr(cl + 0x18);
    void *key_ptr = k[hks_bx(insn)].v.ptr;
    hks_flush_pc(L, pc);
    if (hks_rd_u64(env + 0x10) != 0) {
        uint64_t sa[6] = {
            (uint64_t)(uintptr_t)L,
            (uint64_t)HKS_TTABLE,
            (uint64_t)(uintptr_t)env,
            (uint64_t)(uintptr_t)key_ptr,
            (uint64_t)(uintptr_t)ra,
            (uint64_t)(uintptr_t)(pc + 1),
        };
        uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
        hks_call_ext(cpu, g_lua_image_base + HKS_FN_SET_SLOW_7, 6, sa, 1, stk, NULL);
    } else {
        uint64_t sa[4] = {
            (uint64_t)(uintptr_t)env,
            (uint64_t)(uintptr_t)L,
            (uint64_t)(uintptr_t)key_ptr,
            (uint64_t)(uintptr_t)ra,
        };
        hks_call_off(cpu, HKS_FN_SET_TABLE_RAW, 4, sa);
    }
    base = (HksObject *)hks_rd_ptr(L + 0x50);
    DO_NEXT();
}

/* 0: GETFIELD (3-word) */
op_getfield:
    r1 = base[hks_b8(insn)];
    goto op_getfield_r1;

/* 73: GETFIELD_R1 (3-word) */
op_getfield_r1: {
    HksObject key = k[hks_c8(insn)];
    uint32_t obj_tag = r1.t & 0xfu;
    if (obj_tag == HKS_TTABLE) {
        const HksObject *v = hks_table_get_ptr((const uint8_t *)r1.v.ptr, key.t, key.v.ptr);
        HksObject res = v ? *v : hks_nil_obj();
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)r1.t, r1.v.ui64,
                (uint64_t)key.t, key.v.ui64,
                (uint64_t)(uintptr_t)pc,
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            res = hks_call_obj(cpu, HKS_FN_GET_FIELD_MM, 6, ga, 1, stk);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
        r1 = res;
        base[a] = res;
        pc += 3;
        DISPATCH();
    }
    if (obj_tag == HKS_TSTRUCT) {
        uint8_t *inst = (uint8_t *)r1.v.ptr;
        uint8_t *proto = hks_rd_ptr(inst + 0x18);
        uint32_t proto_id = hks_rd_u16(proto + 0x14);
        uint8_t slot = 0;
        if (hks_struct_find_slot(proto, key.v.ptr, &slot)) {
            if (op == 0u || op == 73u) {
                uint32_t b = hks_b8(insn);
                uint32_t orig_w = hks_rewrite_insn(insn, op, 0xb0000000u, 0xb0000000u);
                hks_wr_u32((uint32_t *)pc + 2, orig_w);
                hks_wr_u32((uint32_t *)pc + 0, (proto_id << 8) | b | 0xb2000000u);
                hks_wr_u32((uint32_t *)pc + 1, ((uint32_t)slot << 8) | (b << 17) | a | 0xb4000000u);
            }
            uint32_t st = *hks_struct_tag_ptr(inst, slot) & 0xfu;
            uint64_t sv = hks_rd_u64(hks_struct_val_ptr(inst, slot));
            HksObject res = {st, 0, {.ui64 = sv}};
            if (st == HKS_TNIL) {
                hks_flush_pc(L, pc);
                uint64_t ga[6] = {
                    (uint64_t)(uintptr_t)L,
                    (uint64_t)r1.t, r1.v.ui64,
                    (uint64_t)key.t, key.v.ui64,
                    (uint64_t)(uintptr_t)(pc + 1),
                };
                uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
                res = hks_call_obj(cpu, HKS_FN_GET_INDEX_MM_7, 6, ga, 1, stk);
                base = (HksObject *)hks_rd_ptr(L + 0x50);
            }
            r1 = res;
            base[a] = res;
            pc += 3;
            DISPATCH();
        }
        /* Struct slot miss -> specialize to GETFIELD_MM (88) and re-dispatch to check backing table */
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0xb0000000u, 0xb0000000u));
        DISPATCH();
    }
    /* Generic fallback */
    hks_flush_pc(L, pc);
    {
        uint64_t ga[6] = {
            (uint64_t)(uintptr_t)L,
            (uint64_t)r1.t, r1.v.ui64,
            (uint64_t)key.t, key.v.ui64,
            (uint64_t)(uintptr_t)pc,
        };
        uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
        HksObject res = hks_call_obj(cpu, HKS_FN_GET_KEY_SLOW, 6, ga, 1, stk);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        r1 = res;
        base[a] = res;
        pc += 3;
        DISPATCH();
    }
}

/* 88: GETFIELD_MM (3-word) */
op_getfield_mm: {
    HksObject obj = base[hks_b8(insn)];
    HksObject key = k[hks_c8(insn)];
    uint32_t ot = obj.t & 0xfu;
    if (ot == HKS_TSTRUCT) {
        uint8_t *inst = (uint8_t *)obj.v.ptr;
        uint8_t *proto = hks_rd_ptr(inst + 0x18);
        uint8_t slot = 0;
        if (hks_struct_find_slot(proto, key.v.ptr, &slot)) {
            uint32_t st = *hks_struct_tag_ptr(inst, slot) & 0xfu;
            uint64_t sv = hks_rd_u64(hks_struct_val_ptr(inst, slot));
            HksObject res = {st, 0, {.ui64 = sv}};
            if (st == HKS_TNIL) {
                hks_flush_pc(L, pc);
                uint64_t ga[6] = {
                    (uint64_t)(uintptr_t)L,
                    (uint64_t)obj.t, obj.v.ui64,
                    (uint64_t)key.t, key.v.ui64,
                    (uint64_t)(uintptr_t)(pc + 1),
                };
                uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
                res = hks_call_obj(cpu, HKS_FN_GET_INDEX_MM_7, 6, ga, 1, stk);
                base = (HksObject *)hks_rd_ptr(L + 0x50);
            }
            r1 = res;
            base[a] = res;
            pc += 3;
            DISPATCH();
        }
        uint8_t *bt = hks_rd_ptr(inst + 0x28);
        HksObject res = hks_nil_obj();
        if (bt) {
            const HksObject *v = hks_table_get_ptr(bt, key.t, key.v.ptr);
            if (v) res = *v;
        }
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)obj.t, obj.v.ui64,
                (uint64_t)key.t, key.v.ui64,
                (uint64_t)(uintptr_t)(pc + 1),
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            res = hks_call_obj(cpu, HKS_FN_GET_INDEX_MM_7, 6, ga, 1, stk);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
        r1 = res;
        base[a] = res;
        pc += 3;
        DISPATCH();
    }
    if (ot == HKS_TTABLE) {
        const HksObject *v = hks_table_get_ptr((const uint8_t *)obj.v.ptr, key.t, key.v.ptr);
        HksObject res = v ? *v : hks_nil_obj();
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)obj.t, obj.v.ui64,
                (uint64_t)key.t, key.v.ui64,
                (uint64_t)(uintptr_t)pc,
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            res = hks_call_obj(cpu, HKS_FN_GET_FIELD_MM, 6, ga, 1, stk);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
        r1 = res;
        base[a] = res;
        pc += 3;
        DISPATCH();
    }
    hks_flush_pc(L, pc);
    {
        uint64_t ga[6] = {
            (uint64_t)(uintptr_t)L,
            (uint64_t)obj.t, obj.v.ui64,
            (uint64_t)key.t, key.v.ui64,
            (uint64_t)(uintptr_t)pc,
        };
        uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
        HksObject res = hks_call_obj(cpu, HKS_FN_GET_KEY_SLOW, 6, ga, 1, stk);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        r1 = res;
        base[a] = res;
        pc += 3;
        DISPATCH();
    }
}

/* 89: CHECKTYPE_D (pairs with 90: GETSLOT_D) */
op_checktype_d: {
    uint32_t ot = ra->t & 0xfu;
    int ok = 0;
    if (ot == HKS_TNIL) {
        ok = 1;
    } else if (ot == HKS_TSTRUCT) {
        uint8_t *gg = hks_rd_ptr(L + 0x10);
        uint8_t **protos = (uint8_t **)hks_rd_ptr(gg + 0x1d8);
        uint8_t *expected = protos[hks_bx(insn) - 1u];
        uint8_t *inst = (uint8_t *)ra->v.ptr;
        if (hks_rd_ptr(inst + 0x18) == expected) ok = 1;
    }
    if (!ok) {
        hks_wr_u32((uint32_t *)pc + 0, pc[2]);
        hks_wr_u32((uint32_t *)pc + 1, 0x98000000u);
        hks_wr_u32((uint32_t *)pc + 2, 0x98000000u);
        DISPATCH();
    }
    pc++;
    insn = *pc;
    a = hks_a(insn);
    ra = &base[a];
    goto op_getslot_d;
}

/* 90: GETSLOT_D */
op_getslot_d: {
    uint32_t b = hks_b8(insn);
    if ((base[b].t & 0xfu) == HKS_TNIL) {
        hks_flush_pc(L, pc);
        hks_err_index_nil(cpu, L);
    }
    uint8_t *inst = (uint8_t *)base[b].v.ptr;
    uint32_t slot = hks_c8(insn);
    uint32_t st = *hks_struct_tag_ptr(inst, slot) & 0xfu;
    if (st == HKS_TNIL) {
        uint8_t *proto = hks_rd_ptr(inst + 0x18);
        if (hks_rd_i32(proto + 0x08) != 0) {
            uint32_t idx = (slot >> 3) * 7u + (slot & 7u) - 1u;
            uint8_t *name = hks_rd_ptr(proto + 0x20 + (uint64_t)idx * 0x18);
            HksObject key = {HKS_TSTRING, 0, {.ptr = name}};
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)base[b].t, (uint64_t)(uintptr_t)inst,
                (uint64_t)(uintptr_t)&key,
                (uint64_t)(uintptr_t)(pc + 1),
                (uint64_t)HKS_MAX_MM_DEPTH,
            };
            HksObject res = hks_call_obj(cpu, HKS_FN_GET_INDEX_MM, 6, ga, 0, NULL);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
            r1 = res;
            base[a] = res;
            pc += 2;
            DISPATCH();
        }
    }
    HksObject res = {st, 0, {.ui64 = hks_rd_u64(hks_struct_val_ptr(inst, slot))}};
    r1 = res;
    base[a] = res;
    pc += 2;
    DISPATCH();
}

/* 10: GETTABLE_S */
op_gettable_s: {
    HksObject obj = base[hks_b8(insn)];
    HksObject *key = hks_rk_c(base, k, insn);
    if ((key->t & 0xfu) != HKS_TSTRING) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x14000000u, 0x16000000u));
        goto op_gettable;
    }
    uint32_t ot = obj.t & 0xfu;
    HksObject res = hks_nil_obj();
    if (ot == HKS_TSTRUCT) {
        uint8_t *inst = (uint8_t *)obj.v.ptr;
        uint8_t *proto = hks_rd_ptr(inst + 0x18);
        uint8_t slot = 0;
        if (hks_struct_find_slot(proto, key->v.ptr, &slot)) {
            res.t = *hks_struct_tag_ptr(inst, slot) & 0xfu;
            res.v.ui64 = hks_rd_u64(hks_struct_val_ptr(inst, slot));
        } else {
            uint8_t *bt = hks_rd_ptr(inst + 0x28);
            if (bt) {
                const HksObject *v = hks_table_get_ptr(bt, key->t, key->v.ptr);
                if (v) res = *v;
            }
        }
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)obj.t, obj.v.ui64,
                (uint64_t)key->t, key->v.ui64,
                (uint64_t)(uintptr_t)(pc + 1),
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            res = hks_call_obj(cpu, HKS_FN_GET_INDEX_MM_7, 6, ga, 1, stk);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
    } else if (ot == HKS_TTABLE) {
        const HksObject *v = hks_table_get_ptr((const uint8_t *)obj.v.ptr, key->t, key->v.ptr);
        if (v) res = *v;
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)obj.t, obj.v.ui64,
                (uint64_t)key->t, key->v.ui64,
                (uint64_t)(uintptr_t)(pc + 1),
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            res = hks_call_obj(cpu, HKS_FN_GET_FIELD_MM, 6, ga, 1, stk);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
    } else {
        hks_flush_pc(L, pc);
        uint64_t ga[6] = {
            (uint64_t)(uintptr_t)L,
            (uint64_t)obj.t, obj.v.ui64,
            (uint64_t)key->t, key->v.ui64,
            (uint64_t)(uintptr_t)(pc + 1),
        };
        uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
        res = hks_call_obj(cpu, HKS_FN_GET_KEY_SLOW, 6, ga, 1, stk);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
    }
    base[a] = res;
    pc += 3;
    DISPATCH();
}

/* 11: GETTABLE_N */
op_gettable_n: {
    HksObject obj = base[hks_b8(insn)];
    HksObject *key = hks_rk_c(base, k, insn);
    if ((key->t & 0xfu) != HKS_TNUMBER) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x18000000u, 0x18000000u));
        goto op_gettable;
    }
    float num = key->v.number;
    uint32_t ot = obj.t & 0xfu;
    HksObject res = hks_nil_obj();
    if (ot == HKS_TSTRUCT) {
        uint8_t *bt = hks_rd_ptr((uint8_t *)obj.v.ptr + 0x28);
        if (bt) {
            const HksObject *v = hks_table_get_num(bt, num);
            if (v) res = *v;
        }
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            res = hks_call_get_num_slow(cpu, HKS_FN_GET_NUM_ST_SLOW, L, &obj, pc + 1, num);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
    } else if (ot == HKS_TTABLE) {
        const HksObject *v = hks_table_get_num((const uint8_t *)obj.v.ptr, num);
        if (v) res = *v;
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            res = hks_call_get_num_slow(cpu, HKS_FN_GET_NUM_TBL_SLOW, L, &obj, pc + 1, num);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
    } else {
        hks_flush_pc(L, pc);
        res = hks_call_get_num_slow(cpu, HKS_FN_GET_NUM_GEN_SLOW, L, &obj, pc + 1, num);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
    }
    base[a] = res;
    pc += 3;
    DISPATCH();
}

/* 12: GETTABLE */
op_gettable: {
    HksObject obj = base[hks_b8(insn)];
    HksObject *key = hks_rk_c(base, k, insn);
    uint32_t ot = obj.t & 0xfu;
    uint32_t kt = key->t & 0xfu;
    HksObject res = hks_nil_obj();
    if (ot == HKS_TSTRUCT && kt == HKS_TSTRING) {
        uint8_t *inst = (uint8_t *)obj.v.ptr;
        uint8_t *proto = hks_rd_ptr(inst + 0x18);
        uint8_t slot = 0;
        if (hks_struct_find_slot(proto, key->v.ptr, &slot)) {
            res.t = *hks_struct_tag_ptr(inst, slot) & 0xfu;
            res.v.ui64 = hks_rd_u64(hks_struct_val_ptr(inst, slot));
        } else {
            uint8_t *bt = hks_rd_ptr(inst + 0x28);
            if (bt) {
                const HksObject *v = hks_table_get_ptr(bt, key->t, key->v.ptr);
                if (v) res = *v;
            }
        }
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)obj.t, obj.v.ui64,
                (uint64_t)(uintptr_t)key,
                (uint64_t)(uintptr_t)(pc + 1),
                (uint64_t)HKS_MAX_MM_DEPTH,
            };
            res = hks_call_obj(cpu, HKS_FN_GET_INDEX_MM, 6, ga, 0, NULL);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
    } else if (ot == HKS_TTABLE) {
        uint64_t ta[2] = {(uint64_t)(uintptr_t)obj.v.ptr, (uint64_t)(uintptr_t)key};
        res = hks_call_obj(cpu, HKS_FN_GET_TABLE_TM, 2, ta, 0, NULL);
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)obj.t, obj.v.ui64,
                (uint64_t)(uintptr_t)key,
                (uint64_t)(uintptr_t)(pc + 1),
                (uint64_t)HKS_MAX_MM_DEPTH,
            };
            res = hks_call_obj(cpu, HKS_FN_GET_TABLE_SLOW, 6, ga, 0, NULL);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
    } else {
        hks_flush_pc(L, pc);
        uint64_t ga[6] = {
            (uint64_t)(uintptr_t)L,
            (uint64_t)obj.t, obj.v.ui64,
            (uint64_t)(uintptr_t)key,
            (uint64_t)(uintptr_t)(pc + 1),
            (uint64_t)HKS_MAX_MM_DEPTH,
        };
        res = hks_call_obj(cpu, HKS_FN_GET_GEN_SLOW, 6, ga, 0, NULL);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
    }
    base[a] = res;
    pc += 3;
    DISPATCH();
}

/* 15: SETFIELD */
op_setfield:
    r1 = *ra;
    goto op_setfield_r1;

/* 74: SETFIELD_R1 */
op_setfield_r1: {
    HksObject *key = &k[hks_b8(insn)];
    HksObject *val = hks_rk_c(base, k, insn);
    uint32_t ot = r1.t & 0xfu;
    hks_flush_pc(L, pc);
    if (ot == HKS_TSTRUCT) {
        uint8_t *inst = (uint8_t *)r1.v.ptr;
        if (hks_rd_u64(inst + 0x20) == 0) {
            uint64_t sa[4] = {
                (uint64_t)(uintptr_t)inst, (uint64_t)(uintptr_t)L,
                (uint64_t)(uintptr_t)key->v.ptr, (uint64_t)(uintptr_t)val,
            };
            hks_call_off(cpu, HKS_FN_STRUCT_GET_ERR, 4, sa);
        } else {
            uint64_t sa[6] = {
                (uint64_t)(uintptr_t)L, (uint64_t)r1.t, r1.v.ui64,
                (uint64_t)(uintptr_t)key->v.ptr, (uint64_t)(uintptr_t)val,
                (uint64_t)(uintptr_t)(pc + 1),
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            hks_call_ext(cpu, g_lua_image_base + HKS_FN_SET_SLOW_7, 6, sa, 1, stk, NULL);
        }
    } else if (ot == HKS_TTABLE && hks_rd_u64((uint8_t *)r1.v.ptr + 0x10) == 0) {
        uint64_t sa[4] = {
            (uint64_t)(uintptr_t)r1.v.ptr, (uint64_t)(uintptr_t)L,
            (uint64_t)(uintptr_t)key->v.ptr, (uint64_t)(uintptr_t)val,
        };
        hks_call_off(cpu, HKS_FN_SET_TABLE_RAW, 4, sa);
    } else {
        uint64_t sa[6] = {
            (uint64_t)(uintptr_t)L, (uint64_t)r1.t, r1.v.ui64,
            (uint64_t)(uintptr_t)key->v.ptr, (uint64_t)(uintptr_t)val,
            (uint64_t)(uintptr_t)(pc + 1),
        };
        uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
        hks_call_ext(cpu, g_lua_image_base + HKS_FN_SET_SLOW_7, 6, sa, 1, stk, NULL);
    }
    base = (HksObject *)hks_rd_ptr(L + 0x50);
    DO_NEXT();
}

/* 16/17: SETTABLE_S / _BK */
op_settable_s: {
    HksObject *key = hks_rk_b(base, k, insn);
    HksObject *val = hks_rk_c(base, k, insn);
    if ((key->t & 0xfu) != HKS_TSTRING) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x24000000u, 0x24000000u));
        goto op_settable_n;
    }
    uint32_t ot = ra->t & 0xfu;
    hks_flush_pc(L, pc);
    if (ot == HKS_TSTRUCT) {
        uint8_t *inst = (uint8_t *)ra->v.ptr;
        if (hks_rd_u64(inst + 0x20) == 0) {
            uint64_t sa[4] = {
                (uint64_t)(uintptr_t)inst, (uint64_t)(uintptr_t)L,
                (uint64_t)(uintptr_t)key->v.ptr, (uint64_t)(uintptr_t)val,
            };
            hks_call_off(cpu, HKS_FN_STRUCT_GET_ERR, 4, sa);
        } else {
            uint64_t sa[6] = {
                (uint64_t)(uintptr_t)L, (uint64_t)ra->t, ra->v.ui64,
                (uint64_t)(uintptr_t)key->v.ptr, (uint64_t)(uintptr_t)val,
                (uint64_t)(uintptr_t)(pc + 1),
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            hks_call_ext(cpu, g_lua_image_base + HKS_FN_SET_SLOW_7, 6, sa, 1, stk, NULL);
        }
    } else if (ot == HKS_TTABLE && hks_rd_u64((uint8_t *)ra->v.ptr + 0x10) == 0) {
        uint64_t sa[4] = {
            (uint64_t)(uintptr_t)ra->v.ptr, (uint64_t)(uintptr_t)L,
            (uint64_t)(uintptr_t)key->v.ptr, (uint64_t)(uintptr_t)val,
        };
        hks_call_off(cpu, HKS_FN_SET_TABLE_RAW, 4, sa);
    } else {
        uint64_t sa[6] = {
            (uint64_t)(uintptr_t)L, (uint64_t)ra->t, ra->v.ui64,
            (uint64_t)(uintptr_t)key->v.ptr, (uint64_t)(uintptr_t)val,
            (uint64_t)(uintptr_t)(pc + 1),
        };
        uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
        hks_call_ext(cpu, g_lua_image_base + HKS_FN_SET_SLOW_7, 6, sa, 1, stk, NULL);
    }
    base = (HksObject *)hks_rd_ptr(L + 0x50);
    DO_NEXT();
}

/* 18/19: SETTABLE_N / _BK */
op_settable_n: {
    HksObject *key = hks_rk_b(base, k, insn);
    HksObject *val = hks_rk_c(base, k, insn);
    if ((key->t & 0xfu) != HKS_TNUMBER) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x28000000u, 0x28000000u));
        goto op_settable;
    }
    uint32_t ot = ra->t & 0xfu;
    hks_flush_pc(L, pc);
    if (ot == HKS_TSTRUCT) {
        uint8_t *inst = (uint8_t *)ra->v.ptr;
        if (hks_rd_u64(inst + 0x20) == 0) {
            uint8_t *bt = hks_rd_ptr(inst + 0x28);
            if (!bt) {
                uint8_t *proto = hks_rd_ptr(inst + 0x18);
                if (hks_rd_i32(proto + 0x0c) == 0) {
                    uint8_t *pname = hks_rd_ptr(proto + 0x18);
                    hks_call_no_backing_num_err(cpu, L, pname, key->v.number);
                }
                hks_struct_backing_alloc(cpu, L, inst);
                bt = hks_rd_ptr(inst + 0x28);
            }
            hks_call_set_num_backing(cpu, bt, L, val, key->v.number);
        } else {
            hks_call_set_num_slow(cpu, L, ra, val, pc + 1, key->v.number);
        }
    } else if (ot == HKS_TTABLE && hks_rd_u64((uint8_t *)ra->v.ptr + 0x10) == 0) {
        uint8_t *tbl = (uint8_t *)ra->v.ptr;
        float num = key->v.number;
        int32_t iv = (int32_t)num;
        uint8_t *arr = hks_rd_ptr(tbl + 0x28);
        if (arr && (float)iv == num && ((uint32_t)iv - 1u) < hks_rd_u32(tbl + 0x30)) {
            ((HksObject *)arr)[(uint32_t)iv - 1u] = *val;
            hks_gc_barrier(cpu, L, (uint64_t *)tbl, val);
        } else {
            hks_call_set_num_backing(cpu, tbl, L, val, num);
        }
    } else {
        hks_call_set_num_slow(cpu, L, ra, val, pc + 1, key->v.number);
    }
    base = (HksObject *)hks_rd_ptr(L + 0x50);
    DO_NEXT();
}

/* 20/21: SETTABLE / _BK */
op_settable: {
    HksObject *key = hks_rk_b(base, k, insn);
    HksObject *val = hks_rk_c(base, k, insn);
    uint32_t ot = ra->t & 0xfu;
    hks_flush_pc(L, pc);
    if (ot == HKS_TSTRUCT) {
        uint8_t *inst = (uint8_t *)ra->v.ptr;
        if (hks_rd_u64(inst + 0x20) == 0) {
            uint64_t sa[4] = {
                (uint64_t)(uintptr_t)inst, (uint64_t)(uintptr_t)L,
                (uint64_t)(uintptr_t)key, (uint64_t)(uintptr_t)val,
            };
            hks_call_off(cpu, HKS_FN_STRUCT_SET_ERR, 4, sa);
        } else {
            uint64_t sa[6] = {
                (uint64_t)(uintptr_t)L, (uint64_t)ra->t, ra->v.ui64,
                (uint64_t)(uintptr_t)key, (uint64_t)(uintptr_t)val,
                (uint64_t)(uintptr_t)(pc + 1),
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            hks_call_ext(cpu, g_lua_image_base + HKS_FN_SET_GEN_SLOW, 6, sa, 1, stk, NULL);
        }
    } else if (ot == HKS_TTABLE && hks_rd_u64((uint8_t *)ra->v.ptr + 0x10) == 0) {
        uint64_t sa[4] = {
            (uint64_t)(uintptr_t)ra->v.ptr, (uint64_t)(uintptr_t)L,
            (uint64_t)(uintptr_t)key, (uint64_t)(uintptr_t)val,
        };
        hks_call_off(cpu, HKS_FN_TABLE_SET_RAW, 4, sa);
    } else {
        uint64_t sa[6] = {
            (uint64_t)(uintptr_t)L, (uint64_t)ra->t, ra->v.ui64,
            (uint64_t)(uintptr_t)key, (uint64_t)(uintptr_t)val,
            (uint64_t)(uintptr_t)(pc + 1),
        };
        uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
        hks_call_ext(cpu, g_lua_image_base + HKS_FN_SET_GEN_SLOW, 6, sa, 1, stk, NULL);
    }
    base = (HksObject *)hks_rd_ptr(L + 0x50);
    DO_NEXT();
}

/* 8: SELF */
op_self: {
    HksObject obj = base[hks_b8(insn)];
    HksObject *key = hks_rk_c(base, k, insn);
    base[a + 1] = obj;
    uint32_t ot = obj.t & 0xfu;
    HksObject res = hks_nil_obj();
    if (ot == HKS_TSTRUCT) {
        uint8_t *inst = (uint8_t *)obj.v.ptr;
        uint8_t *proto = hks_rd_ptr(inst + 0x18);
        uint8_t slot = 0;
        if (hks_struct_find_slot(proto, key->v.ptr, &slot)) {
            res.t = *hks_struct_tag_ptr(inst, slot) & 0xfu;
            res.v.ui64 = hks_rd_u64(hks_struct_val_ptr(inst, slot));
        } else {
            uint8_t *bt = hks_rd_ptr(inst + 0x28);
            if (bt) {
                const HksObject *v = hks_table_get_ptr(bt, key->t, key->v.ptr);
                if (v) res = *v;
            }
        }
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)obj.t, obj.v.ui64,
                (uint64_t)key->t, key->v.ui64,
                (uint64_t)(uintptr_t)(pc + 1),
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            res = hks_call_obj(cpu, HKS_FN_GET_INDEX_MM_7, 6, ga, 1, stk);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
    } else if (ot == HKS_TTABLE) {
        const HksObject *v = hks_table_get_ptr((const uint8_t *)obj.v.ptr, key->t, key->v.ptr);
        if (v) res = *v;
        if ((res.t & 0xfu) == HKS_TNIL) {
            hks_flush_pc(L, pc);
            uint64_t ga[6] = {
                (uint64_t)(uintptr_t)L,
                (uint64_t)obj.t, obj.v.ui64,
                (uint64_t)key->t, key->v.ui64,
                (uint64_t)(uintptr_t)(pc + 1),
            };
            uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
            res = hks_call_obj(cpu, HKS_FN_GET_FIELD_MM, 6, ga, 1, stk);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
        }
    } else {
        hks_flush_pc(L, pc);
        uint64_t ga[6] = {
            (uint64_t)(uintptr_t)L,
            (uint64_t)obj.t, obj.v.ui64,
            (uint64_t)key->t, key->v.ui64,
            (uint64_t)(uintptr_t)(pc + 1),
        };
        uint64_t stk[1] = {(uint64_t)HKS_MAX_MM_DEPTH};
        res = hks_call_obj(cpu, HKS_FN_GET_KEY_SLOW, 6, ga, 1, stk);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
    }
    r1 = res;
    base[a] = res;
    DO_NEXT();
}

/* 52: NEWTABLE */
op_newtable: {
    uint32_t b = hks_b8(insn);
    uint32_t c = hks_c8(insn);
    uint32_t narray = (b & 0xf8u) ? ((b & 7u) | 8u) << ((b >> 3) - 1u) : b;
    uint32_t nhash  = (c & 0xf8u) ? ((c & 7u) | 8u) << ((c >> 3) - 1u) : c;
    hks_flush_pc(L, pc);
    uint64_t na[3] = {(uint64_t)(uintptr_t)L, (uint64_t)narray, (uint64_t)nhash};
    uint8_t *tbl = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_TABLE_NEW, 3, na);
    r1.t = HKS_TTABLE;
    r1.v.ptr = tbl;
    *ra = r1;
    DO_NEXT();
}

/* 75: NEWSTRUCT (2-word) */
op_newstruct: {
    uint32_t proto_id = hks_bx(pc[1]);
    uint32_t b = hks_b8(insn);
    uint32_t c = hks_c8(insn);
    uint32_t narray = (b & 0xf8u) ? ((b & 7u) | 8u) << ((b >> 3) - 1u) : b;
    uint32_t nhash  = (c & 0xf8u) ? ((c & 7u) | 8u) << ((c >> 3) - 1u) : c;
    uint8_t *gg = hks_rd_ptr(L + 0x10);
    uint8_t **protos = (uint8_t **)hks_rd_ptr(gg + 0x1d8);
    uint8_t *proto = protos[proto_id - 1u];
    pc += 2;
    hks_flush_pc(L, pc);
    uint64_t sa[4] = {(uint64_t)(uintptr_t)L, (uint64_t)(uintptr_t)proto,
                      (uint64_t)narray, (uint64_t)nhash};
    uint8_t *st = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_STRUCT_ALLOC, 4, sa);
    r1.t = HKS_TSTRUCT;
    r1.v.ptr = st;
    *ra = r1;
    DISPATCH();
}

/* 40/41: ADD, 42/43: SUB, 44/45: MUL, 46/47: DIV, 48/49: MOD, 50/51: POW */
#define ARITH_OP(LABEL, EXPR, MM_OFF)                                   \
LABEL: {                                                                \
    HksObject *rb = hks_rk_b(base, k, insn);                            \
    HksObject *rc = hks_rk_c(base, k, insn);                            \
    if ((rb->t & 0xfu) == HKS_TNUMBER && (rc->t & 0xfu) == HKS_TNUMBER) { \
        float x = rb->v.number;                                         \
        float y = rc->v.number;                                         \
        ra->t = HKS_TNUMBER;                                            \
        ra->v.number = (EXPR);                                          \
    } else {                                                            \
        hks_flush_pc(L, pc);                                            \
        uint64_t ma[6] = {                                              \
            (uint64_t)(uintptr_t)L,                                     \
            (uint64_t)rb->t, rb->v.ui64,                                \
            (uint64_t)rc->t, rc->v.ui64,                                \
            (uint64_t)(uintptr_t)pc,                                    \
        };                                                              \
        HksObject res = hks_call_obj(cpu, (MM_OFF), 6, ma, 0, NULL);    \
        base = (HksObject *)hks_rd_ptr(L + 0x50);                       \
        base[a] = res;                                                  \
    }                                                                   \
    DO_NEXT();                                                          \
}

ARITH_OP(op_add, x + y, HKS_FN_MM_ADD)
ARITH_OP(op_sub, x - y, HKS_FN_MM_SUB)
ARITH_OP(op_mul, x * y, HKS_FN_MM_MUL)
ARITH_OP(op_div, x / y, HKS_FN_MM_DIV)
ARITH_OP(op_mod, hks_fmod(x, y), HKS_FN_MM_MOD)
ARITH_OP(op_pow, powf(x, y), HKS_FN_MM_POW)
#undef ARITH_OP

/* 53: UNM */
op_unm: {
    HksObject *rb = &base[hks_b8(insn)];
    if ((rb->t & 0xfu) == HKS_TNUMBER) {
        ra->t = HKS_TNUMBER;
        ra->v.number = hks_fneg(rb->v.number);
    } else {
        hks_flush_pc(L, pc);
        uint64_t ma[6] = {
            (uint64_t)(uintptr_t)L,
            (uint64_t)rb->t, rb->v.ui64,
            (uint64_t)rb->t, rb->v.ui64,
            (uint64_t)(uintptr_t)pc,
        };
        HksObject res = hks_call_obj(cpu, HKS_FN_MM_UNM, 6, ma, 0, NULL);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        base[a] = res;
    }
    DO_NEXT();
}

/* 54: NOT */
op_not:
    r1 = base[hks_b8(insn)];
    goto op_not_r1;

/* 72: NOT_R1 */
op_not_r1:
    ra->t = HKS_TBOOLEAN;
    ra->v.boolean = !hks_is_truthy(&r1);
    DO_NEXT();

/* 55: LEN */
op_len: {
    HksObject *rb = &base[hks_b8(insn)];
    uint32_t bt = rb->t & 0xfu;
    if (bt == HKS_TSTRING) {
        ra->t = HKS_TNUMBER;
        ra->v.number = (float)hks_rd_i32((const uint8_t *)rb->v.ptr + 8);
    } else if (bt == HKS_TTABLE) {
        uint64_t la[1] = {rb->v.ui64};
        uint32_t n = (uint32_t)hks_call_off(cpu, HKS_FN_TABLE_LEN, 1, la);
        ra->t = HKS_TNUMBER;
        ra->v.number = (float)n;
    } else if (bt == HKS_TSTRUCT) {
        uint8_t *btbl = hks_rd_ptr((const uint8_t *)rb->v.ptr + 0x28);
        float n = 0.0f;
        if (btbl) {
            uint64_t la[1] = {(uint64_t)(uintptr_t)btbl};
            n = (float)(uint32_t)hks_call_off(cpu, HKS_FN_TABLE_LEN, 1, la);
        }
        ra->t = HKS_TNUMBER;
        ra->v.number = n;
    } else {
        HksObject *top = (HksObject *)hks_rd_ptr(L + 0x48);
        if (top + 3 > (HksObject *)hks_rd_ptr(L + 0x58)) {
            hks_grow_stack(cpu, L, 3);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
            rb = &base[hks_b8(insn)];
        }
        HksObject nilv = hks_nil_obj();
        hks_flush_pc(L, pc);
        uint64_t ma[6] = {
            (uint64_t)(uintptr_t)L,
            (uint64_t)(uintptr_t)rb,
            (uint64_t)(uintptr_t)&nilv,
            10u,
            g_lua_image_base + HKS_STR_LEN_ERR,
            (uint64_t)(uintptr_t)pc,
        };
        hks_call_off(cpu, HKS_FN_LEN_MM, 6, ma);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        top = (HksObject *)hks_rd_ptr(L + 0x48);
        top--;
        hks_wr_ptr(L + 0x48, top);
        base[a] = *top;
    }
    DO_NEXT();
}

/* 60: CONCAT */
op_concat: {
    uint32_t b = hks_b8(insn);
    uint32_t c = hks_c8(insn);
    int32_t n = (int32_t)(c - b + 1u);
    HksObject *top = (HksObject *)hks_rd_ptr(L + 0x48);
    if (top + n > (HksObject *)hks_rd_ptr(L + 0x58)) {
        hks_grow_stack(cpu, L, n);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        top = (HksObject *)hks_rd_ptr(L + 0x48);
    }
    memcpy(top, &base[b], (size_t)n * sizeof(HksObject));
    top += n;
    hks_wr_ptr(L + 0x48, top);
    hks_flush_pc(L, pc);
    uint64_t ca[2] = {(uint64_t)(uintptr_t)L, (uint64_t)(int64_t)n};
    hks_call_off(cpu, HKS_FN_CONCAT, 2, ca);
    base = (HksObject *)hks_rd_ptr(L + 0x50);
    top = (HksObject *)hks_rd_ptr(L + 0x48);
    top--;
    hks_wr_ptr(L + 0x48, top);
    base[a] = *top;
    DO_NEXT();
}

/* 4/5: EQ / EQ_BK (2-word, NaN compares EQUAL!) */
op_eq: {
    HksObject *rb = hks_rk_b(base, k, insn);
    HksObject *rc = hks_rk_c(base, k, insn);
    uint32_t tb = rb->t & 0xfu;
    uint32_t tc = rc->t & 0xfu;
    int eq = 0;
    if (tb == tc) {
        if (tb == HKS_TNIL) eq = 1;
        else if (tb == HKS_TNUMBER) eq = hks_feq(rb->v.number, rc->v.number);
        else if (tb == HKS_TBOOLEAN) eq = (rb->v.boolean == rc->v.boolean);
        else eq = (rb->v.ui64 == rc->v.ui64);
        if (!eq && (tb == HKS_TTABLE || tb == HKS_TUSERDATA || tb == HKS_TSTRUCT)) {
            uint64_t m1a[4] = {(uint64_t)(uintptr_t)L, (uint64_t)rb->t, rb->v.ui64, 13u};
            HksObject tm1 = hks_call_obj(cpu, HKS_FN_GET_CMP_MM, 4, m1a, 0, NULL);
            HksObject tm = hks_nil_obj();
            if ((tm1.t & 0xfu) != HKS_TNIL) {
                uint64_t m2a[4] = {(uint64_t)(uintptr_t)L, (uint64_t)rc->t, rc->v.ui64, 13u};
                HksObject tm2 = hks_call_obj(cpu, HKS_FN_GET_CMP_MM, 4, m2a, 0, NULL);
                if ((tm2.t & 0xfu) == (tm1.t & 0xfu) && tm2.v.ui64 == tm1.v.ui64) tm = tm1;
            }
            if ((tm.t & 0xfu) != HKS_TNIL) {
                HksObject *top = (HksObject *)hks_rd_ptr(L + 0x48);
                if (top + 3 > (HksObject *)hks_rd_ptr(L + 0x58)) {
                    hks_grow_stack(cpu, L, 3);
                    base = (HksObject *)hks_rd_ptr(L + 0x50);
                    rb = hks_rk_b(base, k, insn);
                    rc = hks_rk_c(base, k, insn);
                    top = (HksObject *)hks_rd_ptr(L + 0x48);
                }
                top[0] = tm; top[1] = *rb; top[2] = *rc;
                hks_wr_ptr(L + 0x48, top + 3);
                hks_flush_pc(L, pc);
                uint64_t va[4] = {(uint64_t)(uintptr_t)L, 2u, 1u, (uint64_t)(uintptr_t)pc};
                hks_call_off(cpu, HKS_FN_VM_CALL_INTERNAL, 4, va);
                base = (HksObject *)hks_rd_ptr(L + 0x50);
                top = (HksObject *)hks_rd_ptr(L + 0x48);
                top--;
                hks_wr_ptr(L + 0x48, top);
                eq = hks_is_truthy(top);
            }
        }
    }
    JUMP_COND(eq == (int)a);
}

/* 56/57: LT / LT_BK (2-word, NaN returns true!) */
op_lt: {
    HksObject *rb = hks_rk_b(base, k, insn);
    HksObject *rc = hks_rk_c(base, k, insn);
    uint32_t tb = rb->t & 0xfu;
    uint32_t tc = rc->t & 0xfu;
    int res;
    if (tb == HKS_TNUMBER && tc == HKS_TNUMBER) {
        res = hks_flt(rb->v.number, rc->v.number);
    } else if (tb == HKS_TSTRING && tc == HKS_TSTRING) {
        uint64_t sa[2] = {rb->v.ui64, rc->v.ui64};
        int32_t cmp = (int32_t)hks_call_off(cpu, HKS_FN_STRCMP, 2, sa);
        res = (cmp < 0);
    } else {
        uint64_t ma[5] = {(uint64_t)(uintptr_t)L, (uint64_t)(uintptr_t)rb,
                          (uint64_t)(uintptr_t)rc, 14u, g_lua_image_base + HKS_STR_LT_ERR};
        HksObject tm = hks_call_obj(cpu, HKS_FN_GET_BIN_MM, 5, ma, 0, NULL);
        HksObject *top = (HksObject *)hks_rd_ptr(L + 0x48);
        if (top + 3 > (HksObject *)hks_rd_ptr(L + 0x58)) {
            hks_grow_stack(cpu, L, 3);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
            rb = hks_rk_b(base, k, insn);
            rc = hks_rk_c(base, k, insn);
            top = (HksObject *)hks_rd_ptr(L + 0x48);
        }
        top[0] = tm; top[1] = *rb; top[2] = *rc;
        hks_wr_ptr(L + 0x48, top + 3);
        hks_flush_pc(L, pc);
        uint64_t va[4] = {(uint64_t)(uintptr_t)L, 2u, 1u, (uint64_t)(uintptr_t)pc};
        hks_call_off(cpu, HKS_FN_VM_CALL_INTERNAL, 4, va);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        top = (HksObject *)hks_rd_ptr(L + 0x48);
        top--;
        hks_wr_ptr(L + 0x48, top);
        res = hks_is_truthy(top);
    }
    JUMP_COND(res == (int)a);
}

/* 58/59: LE / LE_BK (2-word, NaN returns true!) */
op_le: {
    HksObject *rb = hks_rk_b(base, k, insn);
    HksObject *rc = hks_rk_c(base, k, insn);
    uint32_t tb = rb->t & 0xfu;
    uint32_t tc = rc->t & 0xfu;
    int res;
    if (tb == HKS_TNUMBER && tc == HKS_TNUMBER) {
        res = hks_fle(rb->v.number, rc->v.number);
    } else if (tb == HKS_TSTRING && tc == HKS_TSTRING) {
        uint64_t sa[2] = {rb->v.ui64, rc->v.ui64};
        int32_t cmp = (int32_t)hks_call_off(cpu, HKS_FN_STRCMP, 2, sa);
        res = (cmp <= 0);
    } else {
        HksObject tm = hks_nil_obj();
        if (tb == tc) {
            uint64_t m1a[4] = {(uint64_t)(uintptr_t)L, (uint64_t)rb->t, rb->v.ui64, 12u};
            HksObject tm1 = hks_call_obj(cpu, HKS_FN_GET_CMP_MM, 4, m1a, 0, NULL);
            if ((tm1.t & 0xfu) != HKS_TNIL) {
                uint64_t m2a[4] = {(uint64_t)(uintptr_t)L, (uint64_t)rc->t, rc->v.ui64, 12u};
                HksObject tm2 = hks_call_obj(cpu, HKS_FN_GET_CMP_MM, 4, m2a, 0, NULL);
                if ((tm2.t & 0xfu) == (tm1.t & 0xfu) && tm2.v.ui64 == tm1.v.ui64) tm = tm1;
            }
        }
        int invert = 0;
        if ((tm.t & 0xfu) == HKS_TNIL) {
            /* Fall back to not (rc < rb) */
            invert = 1;
            HksObject *tmp = rb; rb = rc; rc = tmp;
            uint64_t ma[5] = {(uint64_t)(uintptr_t)L, (uint64_t)(uintptr_t)rb,
                              (uint64_t)(uintptr_t)rc, 14u, g_lua_image_base + HKS_STR_LT_ERR};
            tm = hks_call_obj(cpu, HKS_FN_GET_BIN_MM, 5, ma, 0, NULL);
        }
        HksObject *top = (HksObject *)hks_rd_ptr(L + 0x48);
        if (top + 3 > (HksObject *)hks_rd_ptr(L + 0x58)) {
            hks_grow_stack(cpu, L, 3);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
            rb = invert ? hks_rk_c(base, k, insn) : hks_rk_b(base, k, insn);
            rc = invert ? hks_rk_b(base, k, insn) : hks_rk_c(base, k, insn);
            top = (HksObject *)hks_rd_ptr(L + 0x48);
        }
        top[0] = tm; top[1] = *rb; top[2] = *rc;
        hks_wr_ptr(L + 0x48, top + 3);
        hks_flush_pc(L, pc);
        uint64_t va[4] = {(uint64_t)(uintptr_t)L, 2u, 1u, (uint64_t)(uintptr_t)(pc + 1)};
        hks_call_off(cpu, HKS_FN_VM_CALL_INTERNAL, 4, va);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        top = (HksObject *)hks_rd_ptr(L + 0x48);
        top--;
        hks_wr_ptr(L + 0x48, top);
        int tr = hks_is_truthy(top);
        res = invert ? !tr : tr;
    }
    JUMP_COND(res == (int)a);
}

/* 1: TEST (2-word) */
op_test:
    r1 = *ra;
    goto op_test_r1;

/* 71: TEST_R1 (2-word) */
op_test_r1:
    JUMP_COND(hks_is_truthy(&r1) == (int)hks_c8(insn));

/* 61: TESTSET (2-word) */
op_testset: {
    HksObject *rb = &base[hks_b8(insn)];
    if (hks_is_truthy(rb) == (int)hks_c8(insn)) {
        *ra = *rb;
        JUMP_COND(1);
    }
    JUMP_COND(0);
}

/* 28: JMP */
op_jmp:
    pc = pc + 1 + hks_sbx(insn);
    DISPATCH();

/* 62: FORPREP (precomputed integer iteration count) */
op_forprep: {
    float init = 0.0f, limit = 0.0f, step = 0.0f;
    uint32_t t0 = ra->t & 0xfu;
    if (t0 == HKS_TNUMBER) {
        init = ra->v.number;
    } else if (t0 == HKS_TSTRING) {
        const uint8_t *s = (const uint8_t *)ra->v.ptr;
        uint64_t len = hks_rd_u64(s + 8) & 0x3fffffffffffffffull;
        uint64_t sa[3] = {(uint64_t)(uintptr_t)(s + 0x14), len, (uint64_t)(uintptr_t)&init};
        if (!(int32_t)hks_call_off(cpu, HKS_FN_STR2FLOAT, 3, sa)) goto forprep_err;
    } else {
        goto forprep_err;
    }
    uint32_t t1 = base[a + 1].t & 0xfu;
    if (t1 == HKS_TNUMBER) {
        limit = base[a + 1].v.number;
    } else if (t1 == HKS_TSTRING) {
        const uint8_t *s = (const uint8_t *)base[a + 1].v.ptr;
        uint64_t len = hks_rd_u64(s + 8) & 0x3fffffffffffffffull;
        uint64_t sa[3] = {(uint64_t)(uintptr_t)(s + 0x14), len, (uint64_t)(uintptr_t)&limit};
        if (!(int32_t)hks_call_off(cpu, HKS_FN_STR2FLOAT, 3, sa)) goto forprep_err;
    } else {
        goto forprep_err;
    }
    uint32_t t2 = base[a + 2].t & 0xfu;
    if (t2 == HKS_TNUMBER) {
        step = base[a + 2].v.number;
    } else if (t2 == HKS_TSTRING) {
        const uint8_t *s = (const uint8_t *)base[a + 2].v.ptr;
        uint64_t len = hks_rd_u64(s + 8) & 0x3fffffffffffffffull;
        uint64_t sa[3] = {(uint64_t)(uintptr_t)(s + 0x14), len, (uint64_t)(uintptr_t)&step};
        if (!(int32_t)hks_call_off(cpu, HKS_FN_STR2FLOAT, 3, sa)) goto forprep_err;
    } else {
        goto forprep_err;
    }
    goto forprep_ok;
forprep_err: {
    hks_flush_pc(L, pc);
    uint64_t ea[2] = {(uint64_t)(uintptr_t)L, g_lua_image_base + HKS_STR_FOR_NUM_ERR};
    hks_call_off(cpu, HKS_FN_LUA_ERROR, 2, ea);
}
forprep_ok: {
    float q = (limit - init) / step;
    if (!(0.0f <= q)) q = -1.0f; /* NaN -> -1.0f */
    float rem = 1073741824.0f - q; /* 2^30 */
    int64_t cnt = (rem >= 0.0f) ? (int64_t)((int32_t)q + 1) : 0;
    base[a + 1].t = HKS_TLIGHTUSERDATA;
    base[a + 1].v.i64 = cnt;
    base[a + 2].t = HKS_TNUMBER;
    base[a + 2].v.number = step;
    base[a].t = HKS_TNUMBER;
    base[a].v.number = init - step;
    base[a + 3].t = HKS_TNUMBER;
    base[a + 3].v.number = init;
    pc = pc + 1 + hks_sbx(insn);
    if (__builtin_expect(dbg != NULL, 0)) {
        hks_dbg_step(cpu, L, dbg, &dbg_on, cl, pc, &base);
    }
    hks_flush_pc(L, pc);
    insn = *pc;
    a = hks_a(insn);
    ra = &base[a];
    goto op_forloop;
}
}

/* 63: FORLOOP */
op_forloop: {
    int32_t cnt = (int32_t)base[a + 1].v.i64;
    if (cnt > 0) {
        float idx = base[a].v.number + base[a + 2].v.number;
        base[a + 1].v.i64 = (int64_t)(cnt - 1);
        base[a].t = HKS_TNUMBER;
        base[a].v.number = idx;
        base[a + 3].t = HKS_TNUMBER;
        base[a + 3].v.number = idx;
        pc = pc + 1 + hks_sbx(insn);
    } else {
        pc++;
    }
    DISPATCH();
}

/* 14: TFORLOOP (2-word, ipairs/next/pairs fast paths) */
op_tforloop: {
    uint32_t c = hks_c8(insn);
    if (c == 2u && (ra->t & 0xfu) == HKS_TCFUNCTION) {
        uint8_t *ccl = (uint8_t *)ra->v.ptr;
        uint64_t cfn = hks_rd_u64(ccl + 0x10);
        uint64_t p_ipairs = g_lua_image_base ? hks_rd_u64((void *)(uintptr_t)(g_lua_image_base + HKS_OFF_TFOR_IPAIRS_PTR)) : 0;
        uint64_t p_next   = g_lua_image_base ? hks_rd_u64((void *)(uintptr_t)(g_lua_image_base + HKS_OFF_TFOR_NEXT_PTR)) : 0;
        uint64_t p_pairs  = g_lua_image_base ? hks_rd_u64((void *)(uintptr_t)(g_lua_image_base + HKS_OFF_TFOR_PAIRS_PTR)) : 0;
        if (p_ipairs && cfn == p_ipairs) {
            int32_t idx = (int32_t)base[a + 2].v.number;
            HksObject v = hks_nil_obj();
            if ((base[a + 1].t & 0xfu) == HKS_TTABLE) {
                const uint8_t *tbl = (const uint8_t *)base[a + 1].v.ptr;
                if ((uint32_t)idx < hks_rd_u32(tbl + 0x30)) {
                    v = ((const HksObject *)hks_rd_ptr(tbl + 0x28))[idx];
                } else {
                    const HksObject *fv = hks_table_get_num(tbl, (float)(idx + 1));
                    if (fv) v = *fv;
                }
            } else {
                const uint8_t *bt = hks_rd_ptr((const uint8_t *)base[a + 1].v.ptr + 0x28);
                if (bt) {
                    const HksObject *fv = hks_table_get_num(bt, (float)(idx + 1));
                    if (fv) v = *fv;
                }
            }
            base[a + 4] = v;
            if ((v.t & 0xfu) == HKS_TNIL) {
                base[a + 3].t = HKS_TNIL;
            } else {
                base[a + 2].v.number = base[a + 2].v.number + 1.0f;
                base[a + 3] = base[a + 2];
            }
            JUMP_COND((base[a + 3].t & 0xfu) != HKS_TNIL);
        }
        if (p_next && cfn == p_next) {
            uint64_t na[2] = {base[a + 1].v.ui64, (uint64_t)(uintptr_t)&base[a + 2]};
            uint32_t fn = ((base[a + 1].t & 0xfu) == HKS_TTABLE) ? HKS_FN_IPAIRS_NEXT_TBL : HKS_FN_IPAIRS_NEXT_GEN;
            HksObject v = hks_call_obj(cpu, fn, 2, na, 0, NULL);
            if ((v.t & 0xfu) == HKS_TNIL) base[a + 2].t = HKS_TNIL;
            base[a + 3] = base[a + 2];
            base[a + 4] = v;
            JUMP_COND((base[a + 3].t & 0xfu) != HKS_TNIL);
        }
        if (p_pairs && cfn == p_pairs) {
            uint64_t pa[4] = {base[a + 1].v.ui64, (uint64_t)(uintptr_t)&base[a + 2],
                              (uint64_t)(uintptr_t)&base[a + 3], (uint64_t)(uintptr_t)&base[a + 4]};
            uint32_t fn = ((base[a + 1].t & 0xfu) == HKS_TTABLE) ? HKS_FN_PAIRS_NEXT_TBL : HKS_FN_PAIRS_NEXT_GEN;
            hks_call_off(cpu, fn, 4, pa);
            if ((base[a + 2].t & 0xfu) == HKS_TNIL) base[a + 3].t = HKS_TNIL;
            JUMP_COND((base[a + 3].t & 0xfu) != HKS_TNIL);
        }
    }
    /* Generic TFORLOOP call */
    HksObject *top = (HksObject *)hks_rd_ptr(L + 0x48);
    if (top + 3 > (HksObject *)hks_rd_ptr(L + 0x58)) {
        hks_grow_stack(cpu, L, 3);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        top = (HksObject *)hks_rd_ptr(L + 0x48);
    }
    top[0] = base[a]; top[1] = base[a + 1]; top[2] = base[a + 2];
    hks_wr_ptr(L + 0x48, top + 3);
    hks_flush_pc(L, pc);
    uint64_t va[4] = {(uint64_t)(uintptr_t)L, 2u, (uint64_t)c, (uint64_t)(uintptr_t)pc};
    hks_call_off(cpu, HKS_FN_VM_CALL_INTERNAL, 4, va);
    base = (HksObject *)hks_rd_ptr(L + 0x50);
    top = (HksObject *)hks_rd_ptr(L + 0x48);
    for (int32_t i = (int32_t)c - 1; i >= 0; --i) {
        top--;
        base[a + 3 + i] = *top;
    }
    hks_wr_ptr(L + 0x48, top);
    base[a + 2] = base[a + 3];
    JUMP_COND((base[a + 3].t & 0xfu) != HKS_TNIL);
}

/* 64: SETLIST */
op_setlist: {
    uint32_t n = hks_b8(insn);
    uint32_t c = hks_c9(insn);
    if (c == 0) { c = hks_bx(pc[1]); pc++; }
    int32_t offset = (int32_t)(c - 1u) * 50;
    uint8_t *tbl = NULL;
    if ((ra->t & 0xfu) == HKS_TTABLE) {
        tbl = (uint8_t *)ra->v.ptr;
    } else {
        uint8_t *inst = (uint8_t *)ra->v.ptr;
        tbl = hks_rd_ptr(inst + 0x28);
        if (!tbl) {
            uint8_t *proto = hks_rd_ptr(inst + 0x18);
            if (hks_rd_i32(proto + 0x0c) == 0) {
                uint8_t *pname = hks_rd_ptr(proto + 0x18);
                uint64_t ea[4] = {
                    (uint64_t)(uintptr_t)L,
                    g_lua_image_base + HKS_STR_NO_BACKING_SET,
                    0u,
                    (uint64_t)(uintptr_t)(pname + 0x14),
                };
                hks_call_off(cpu, HKS_FN_LUA_ERROR, 4, ea);
            }
            hks_struct_backing_alloc(cpu, L, inst);
            tbl = hks_rd_ptr(inst + 0x28);
        }
    }
    int32_t count = (n == 0)
        ? (int32_t)(((HksObject *)hks_rd_ptr(L + 0x48)) - (base + a + 1))
        : (int32_t)n;
    if (count > 0) {
        uint32_t last = (uint32_t)(offset + count);
        if (last > hks_rd_u32(tbl + 0x30)) {
            uint32_t hcap = hks_rd_u32(tbl + 0x1c) + 1u;
            uint64_t ra_args[4] = {(uint64_t)(uintptr_t)tbl, (uint64_t)(uintptr_t)L,
                                   (uint64_t)last, (uint64_t)hcap};
            hks_call_off(cpu, HKS_FN_TABLE_REHASH, 4, ra_args);
            uint8_t *gg = hks_rd_ptr(L + 0x10);
            if (hks_rd_i32(gg + 0xb8) == 1 && (hks_rd_u64(tbl) & 1u)) {
                uint64_t ba[2] = {(uint64_t)(uintptr_t)(gg + 0x58), (uint64_t)(uintptr_t)tbl};
                hks_call_off(cpu, HKS_FN_GC_BARRIER_TBL, 2, ba);
            }
        }
        HksObject *arr = (HksObject *)hks_rd_ptr(tbl + 0x28);
        for (int32_t i = 0; i < count; ++i) {
            arr[offset + i] = base[a + 1 + i];
            hks_gc_barrier(cpu, L, (uint64_t *)tbl, &base[a + 1 + i]);
        }
    }
    HksObject *new_top = base + hks_rd_u16(cl + 0x31);
    HksObject *cur_top = (HksObject *)hks_rd_ptr(L + 0x48);
    for (HksObject *p = cur_top; p < new_top; ++p) p->t = HKS_TNIL;
    hks_wr_ptr(L + 0x48, new_top);
    DO_NEXT();
}

/* 65: CLOSE */
op_close:
    hks_close_upvals(cpu, L, ra);
    DO_NEXT();

/* 66: CLOSURE */
op_closure: {
    uint8_t *method = hks_rd_ptr(cl + 0x10);
    uint8_t **children = (uint8_t **)hks_rd_ptr(method + 0x40);
    uint8_t *child = children[hks_bx(insn)];
    uint16_t nup = hks_rd_u16(child + 0x10);
    uint64_t sz = 0x38u + (uint64_t)nup * 8u;
    hks_flush_pc(L, pc);
    uint64_t aa[3] = {(uint64_t)(uintptr_t)L, sz, 4u};
    uint8_t *ncl = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_ALLOC_GC, 3, aa);
    hks_wr_ptr(ncl + 0x10, child);
    ncl[0x20] = 0;
    hks_wr_ptr(ncl + 0x18, hks_rd_ptr(cl + 0x18));
    hks_wr_u16(ncl + 0x31, hks_rd_u16(child + 0x12));
    ncl[0x33] = child[0x15];
    ncl[0x34] = child[0x14];
    hks_wr_ptr(ncl + 0x21, hks_rd_ptr(child + 0x30));
    hks_wr_ptr(ncl + 0x29, hks_rd_ptr(child + 0x20));
    if (nup > 0) {
        memset(ncl + 0x38, 0, (size_t)nup * 8u);
    }
    ra->t = HKS_TIFUNCTION;
    ra->v.ptr = ncl;
    pc++;
    for (uint16_t i = 0; i < nup; ++i) {
        uint32_t pseudo = *pc++;
        uint32_t pb = hks_bx(pseudo);
        uint8_t *uv = NULL;
        if ((pseudo & 0xffu) == 1u) {
            /* MOVE -> open upvalue for base[pb] */
            HksObject *slot = &base[pb];
            uv = hks_rd_ptr(L + 0x68);
            while (uv && (HksObject *)hks_rd_ptr(uv + 0x20) != slot) {
                uv = hks_rd_ptr(uv + 0x28);
            }
            if (!uv) {
                cl[0x20] = 1;
                uint64_t ua[3] = {(uint64_t)(uintptr_t)L, 0x30u, 0x12u};
                uv = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_ALLOC_GC, 3, ua);
                memset(uv + 0x10, 0, 0x20);
                hks_wr_ptr(uv + 0x20, slot);
                hks_wr_ptr(uv + 0x28, hks_rd_ptr(L + 0x68));
                uint8_t *gg = hks_rd_ptr(L + 0x10);
                if (hks_rd_i32(gg + 0xb8) == 1) uv[0] |= 1u;
                hks_wr_ptr(L + 0x68, uv);
            }
        } else {
            /* GETUPVAL -> inherit from parent closure */
            uv = hks_rd_ptr(cl + 0x38 + (uint64_t)pb * 8u);
        }
        hks_gc_barrier(cpu, L, (uint64_t *)ncl, (const HksObject *)hks_rd_ptr(uv + 0x20));
        hks_wr_ptr(ncl + 0x38 + (uint64_t)i * 8u, uv);
    }
    DISPATCH();
}

/* 67: VARARG */
op_vararg: {
    uint32_t b = hks_b8(insn);
    uint8_t *ci = hks_rd_ptr(L + 0x28);
    int32_t nvar = hks_rd_i16(ci + 0x12);
    int32_t wanted = (b == 0) ? nvar : (int32_t)(b - 1u);
    if (wanted > 0 && base + a + wanted > (HksObject *)hks_rd_ptr(L + 0x58)) {
        int32_t need = (int32_t)((base + a + wanted) - (HksObject *)hks_rd_ptr(L + 0x48));
        if (need > 0) {
            hks_grow_stack(cpu, L, need);
            base = (HksObject *)hks_rd_ptr(L + 0x50);
            ra = &base[a];
        }
    }
    int32_t ncopy = wanted < nvar ? wanted : nvar;
    HksObject *src = base - nvar - 1;
    for (int32_t i = 0; i < ncopy; ++i) ra[i] = src[i];
    for (int32_t i = ncopy; i < wanted; ++i) ra[i].t = HKS_TNIL;
    if (b == 0) hks_wr_ptr(L + 0x48, ra + wanted);
    DO_NEXT();
}

/* 77: SETSLOTN */
op_setslotn: {
    if ((ra->t & 0xfu) == HKS_TNIL) { hks_flush_pc(L, pc); hks_err_index_nil(cpu, L); }
    uint8_t *inst = (uint8_t *)ra->v.ptr;
    *hks_struct_tag_ptr(inst, hks_c8(insn)) = HKS_TNIL;
    DO_NEXT();
}

/* 78: SETSLOTI */
op_setsloti: {
    if ((ra->t & 0xfu) == HKS_TNIL) { hks_flush_pc(L, pc); hks_err_index_nil(cpu, L); }
    uint8_t *inst = (uint8_t *)ra->v.ptr;
    HksObject *val = hks_rk_c(base, k, insn);
    uint32_t slot = hks_b8(insn);
    *hks_struct_tag_ptr(inst, slot) = (uint8_t)(val->t & 0xfu);
    hks_wr_u64(hks_struct_val_ptr(inst, slot), val->v.ui64);
    hks_gc_barrier(cpu, L, (uint64_t *)inst, val);
    DO_NEXT();
}

/* 79: SETSLOT */
op_setslot: {
    if ((ra->t & 0xfu) == HKS_TNIL) { hks_flush_pc(L, pc); hks_err_index_nil(cpu, L); }
    uint8_t *inst = (uint8_t *)ra->v.ptr;
    HksObject *val = hks_rk_c(base, k, insn);
    uint32_t slot = hks_b8(insn);
    uint32_t expected = hks_bx(pc[1]);
    pc += 2;
    uint32_t vt = val->t & 0xfu;
    if (vt != HKS_TNIL && vt != expected) {
        uint8_t *proto = hks_rd_ptr(inst + 0x18);
        uint32_t idx = (slot >> 3) * 7u + (slot & 7u) - 1u;
        uint8_t *sname = hks_rd_ptr(proto + 0x20 + (uint64_t)idx * 0x18);
        uint8_t *pname = hks_rd_ptr(proto + 0x18);
        hks_flush_pc(L, pc);
        uint64_t ea[6] = {
            (uint64_t)(uintptr_t)L,
            (uint64_t)(uintptr_t)(proto + 0x20 + (uint64_t)idx * 0x18),
            (uint64_t)(uintptr_t)val,
            g_lua_image_base + HKS_STR_STRUCT_SLOT_ERR,
            (uint64_t)(uintptr_t)(sname + 0x14),
            (uint64_t)(uintptr_t)(pname + 0x14),
        };
        hks_call_off(cpu, HKS_FN_STRUCT_NEW, 6, ea);
    }
    *hks_struct_tag_ptr(inst, slot) = (uint8_t)vt;
    hks_wr_u64(hks_struct_val_ptr(inst, slot), val->v.ui64);
    hks_gc_barrier(cpu, L, (uint64_t *)inst, val);
    DISPATCH();
}

/* 80: SETSLOTS (2-word) */
op_setslots: {
    if ((ra->t & 0xfu) == HKS_TNIL) { hks_flush_pc(L, pc); hks_err_index_nil(cpu, L); }
    uint8_t *inst = (uint8_t *)ra->v.ptr;
    uint32_t slot = hks_b8(insn);
    HksObject *val = &base[hks_c8(insn)];
    uint32_t exp_proto_id = hks_bx(pc[1]);
    pc += 2;
    uint32_t vt = val->t & 0xfu;
    if (vt != HKS_TNIL) {
        int ok = 0;
        if (vt == HKS_TSTRUCT) {
            uint8_t *vp = hks_rd_ptr((uint8_t *)val->v.ptr + 0x18);
            if (hks_rd_u16(vp + 0x14) == exp_proto_id) ok = 1;
        }
        if (!ok) {
            uint8_t *proto = hks_rd_ptr(inst + 0x18);
            uint8_t *gg = hks_rd_ptr(L + 0x10);
            uint8_t **protos = (uint8_t **)hks_rd_ptr(gg + 0x1d8);
            uint8_t *exp_proto = protos[exp_proto_id - 1u];
            uint32_t idx = (slot >> 3) * 7u + (slot & 7u) - 1u;
            uint8_t *sname = hks_rd_ptr(proto + 0x20 + (uint64_t)idx * 0x18);
            uint8_t *pname = hks_rd_ptr(proto + 0x18);
            hks_flush_pc(L, pc);
            uint64_t ea[6] = {
                (uint64_t)(uintptr_t)L, (uint64_t)HKS_TSTRUCT, (uint64_t)(uintptr_t)exp_proto,
                (uint64_t)(uintptr_t)val, g_lua_image_base + HKS_STR_STRUCT_SLOT_ERR,
                (uint64_t)(uintptr_t)(sname + 0x14),
            };
            uint64_t stk[1] = {(uint64_t)(uintptr_t)(pname + 0x14)};
            hks_call_ext(cpu, g_lua_image_base + HKS_FN_TYPE_ERROR, 6, ea, 1, stk, NULL);
        }
    }
    *hks_struct_tag_ptr(inst, slot) = (uint8_t)vt;
    hks_wr_u64(hks_struct_val_ptr(inst, slot), val->v.ui64);
    hks_gc_barrier(cpu, L, (uint64_t *)inst, val);
    DISPATCH();
}

/* 81: SETSLOTMT */
op_setslotmt: {
    if ((ra->t & 0xfu) == HKS_TNIL) { hks_flush_pc(L, pc); hks_err_index_nil(cpu, L); }
    uint8_t *inst = (uint8_t *)ra->v.ptr;
    uint32_t exp_tag = hks_b4(insn);
    uint32_t nhops = hks_b8(insn) >> 4;
    HksObject *val = hks_rk_c(base, k, insn);
    uint8_t *exp_proto = NULL;
    pc++;
    if (exp_tag == HKS_TSTRUCT) {
        uint8_t *gg = hks_rd_ptr(L + 0x10);
        uint8_t **protos = (uint8_t **)hks_rd_ptr(gg + 0x1d8);
        exp_proto = protos[hks_bx(*pc++) - 1u];
    }
    uint32_t vt = val->t & 0xfu;
    if (exp_tag != 0 && vt != HKS_TNIL) {
        int ok = (vt == exp_tag);
        if (ok && exp_tag == HKS_TSTRUCT) {
            ok = (hks_rd_ptr((uint8_t *)val->v.ptr + 0x18) == exp_proto);
        }
        if (!ok) {
            uint8_t *proto = hks_rd_ptr(inst + 0x18);
            uint8_t *pname = hks_rd_ptr(proto + 0x18);
            hks_flush_pc(L, pc);
            uint64_t ea[6] = {
                (uint64_t)(uintptr_t)L, (uint64_t)exp_tag, (uint64_t)(uintptr_t)exp_proto,
                (uint64_t)(uintptr_t)val, g_lua_image_base + HKS_STR_SLOT_TYPE,
                (uint64_t)(uintptr_t)(pname + 0x14),
            };
            hks_call_off(cpu, HKS_FN_TYPE_ERROR, 6, ea);
        }
    }
    uint32_t cur_slot = hks_a(*pc);
    const uint32_t *hops = pc;
    pc += 1 + nhops;
    uint8_t *cur = inst;
    for (uint32_t i = 0; i < nhops; ++i) {
        if (cur_slot != 0 && (*hks_struct_tag_ptr(cur, cur_slot) & 0xfu) != 0) {
            break;
        }
        uint8_t *nxt = (uint8_t *)((uint64_t)hks_rd_ptr(cur + 0x20) & ~1ull);
        if (!nxt) {
            if (cur_slot != 0) break;
            hks_flush_pc(L, pc);
            uint64_t ea[2] = {(uint64_t)(uintptr_t)L, g_lua_image_base + HKS_STR_BAD_BACKING};
            hks_call_off(cpu, HKS_FN_LUA_ERROR, 2, ea);
        }
        uint32_t ps = hks_bx(hops[i]);
        if ((*hks_struct_tag_ptr(nxt, ps) & 0xfu) == 0) {
            if (cur_slot != 0) break;
            hks_flush_pc(L, pc);
            uint64_t ea[2] = {(uint64_t)(uintptr_t)L, g_lua_image_base + HKS_STR_BAD_BACKING};
            hks_call_off(cpu, HKS_FN_LUA_ERROR, 2, ea);
        }
        cur = hks_rd_ptr(hks_struct_val_ptr(nxt, ps));
        cur_slot = hks_a(hops[i + 1]);
    }
    *hks_struct_tag_ptr(cur, cur_slot) = (uint8_t)vt;
    hks_wr_u64(hks_struct_val_ptr(cur, cur_slot), val->v.ui64);
    hks_gc_barrier(cpu, L, (uint64_t *)cur, val);
    DISPATCH();
}

/* 82: CHECKTYPE */
op_checktype: {
    uint32_t exp_tag = hks_bx(insn);
    uint32_t t = ra->t & 0xfu;
    if (t != HKS_TNIL && t != exp_tag) {
        hks_flush_pc(L, pc);
        uint64_t ea[5] = {
            (uint64_t)(uintptr_t)L, (uint64_t)exp_tag, 0u,
            (uint64_t)(uintptr_t)ra, g_lua_image_base + HKS_STR_TYPE_MISMATCH,
        };
        hks_call_off(cpu, HKS_FN_TYPE_ERROR, 5, ea);
    }
    DO_NEXT();
}

/* 83: CHECKTYPES */
op_checktypes: {
    uint8_t *gg = hks_rd_ptr(L + 0x10);
    uint8_t **protos = (uint8_t **)hks_rd_ptr(gg + 0x1d8);
    uint8_t *exp_proto = protos[hks_bx(insn) - 1u];
    uint32_t t = ra->t & 0xfu;
    if (t != HKS_TNIL && !(t == HKS_TSTRUCT && hks_rd_ptr((uint8_t *)ra->v.ptr + 0x18) == exp_proto)) {
        hks_flush_pc(L, pc);
        uint64_t ea[5] = {
            (uint64_t)(uintptr_t)L, (uint64_t)HKS_TSTRUCT, (uint64_t)(uintptr_t)exp_proto,
            (uint64_t)(uintptr_t)ra, g_lua_image_base + HKS_STR_TYPE_MISMATCH,
        };
        hks_call_off(cpu, HKS_FN_TYPE_ERROR, 5, ea);
    }
    DO_NEXT();
}

/* 84: GETSLOT */
op_getslot: {
    uint32_t b = hks_b8(insn);
    if ((base[b].t & 0xfu) == HKS_TNIL) { hks_flush_pc(L, pc); hks_err_index_nil(cpu, L); }
    uint8_t *inst = (uint8_t *)base[b].v.ptr;
    uint32_t slot = hks_c8(insn);
    ra->t = *hks_struct_tag_ptr(inst, slot) & 0xfu;
    ra->v.ui64 = hks_rd_u64(hks_struct_val_ptr(inst, slot));
    DO_NEXT();
}

/* 85: GETSLOTMT */
op_getslotmt: {
    uint32_t b = hks_b8(insn);
    if ((base[b].t & 0xfu) == HKS_TNIL) { hks_flush_pc(L, pc); hks_err_index_nil(cpu, L); }
    uint8_t *cur = (uint8_t *)base[b].v.ptr;
    uint32_t nhops = hks_c8(insn);
    uint32_t cur_slot = pc[1] & 0xffu;
    for (uint32_t i = 0; i < nhops; ++i) {
        if (cur_slot != 0 && (*hks_struct_tag_ptr(cur, cur_slot) & 0xfu) != 0) break;
        uint8_t *nxt = (uint8_t *)((uint64_t)hks_rd_ptr(cur + 0x20) & ~1ull);
        if (!nxt) { cur = NULL; break; }
        uint32_t ps = hks_bx(pc[1 + i]);
        if ((*hks_struct_tag_ptr(nxt, ps) & 0xfu) == 0) { cur = NULL; break; }
        cur = hks_rd_ptr(hks_struct_val_ptr(nxt, ps));
        cur_slot = pc[2 + i] & 0xffu;
    }
    if (cur) {
        ra->t = *hks_struct_tag_ptr(cur, cur_slot) & 0xfu;
        ra->v.ui64 = hks_rd_u64(hks_struct_val_ptr(cur, cur_slot));
    } else {
        ra->t = HKS_TNIL;
    }
    pc += 1 + nhops;
    DISPATCH();
}

/* 86: SELFSLOT */
op_selfslot: {
    uint32_t b = hks_b8(insn);
    if ((base[b].t & 0xfu) == HKS_TNIL) { hks_flush_pc(L, pc); hks_err_index_nil(cpu, L); }
    base[a + 1] = base[b];
    uint8_t *inst = (uint8_t *)base[b].v.ptr;
    uint32_t slot = hks_c8(insn);
    ra->t = *hks_struct_tag_ptr(inst, slot) & 0xfu;
    ra->v.ui64 = hks_rd_u64(hks_struct_val_ptr(inst, slot));
    DO_NEXT();
}

/* 87: SELFSLOTMT */
op_selfslotmt: {
    uint32_t b = hks_b8(insn);
    if ((base[b].t & 0xfu) == HKS_TNIL) { hks_flush_pc(L, pc); hks_err_index_nil(cpu, L); }
    base[a + 1] = base[b];
    uint8_t *cur = (uint8_t *)base[b].v.ptr;
    uint32_t nhops = hks_c8(insn);
    uint32_t cur_slot = pc[1] & 0xffu;
    for (uint32_t i = 0; i < nhops; ++i) {
        if (cur_slot != 0 && (*hks_struct_tag_ptr(cur, cur_slot) & 0xfu) != 0) break;
        uint8_t *nxt = (uint8_t *)((uint64_t)hks_rd_ptr(cur + 0x20) & ~1ull);
        if (!nxt) { cur = NULL; break; }
        uint32_t ps = hks_bx(pc[1 + i]);
        if ((*hks_struct_tag_ptr(nxt, ps) & 0xfu) == 0) { cur = NULL; break; }
        cur = hks_rd_ptr(hks_struct_val_ptr(nxt, ps));
        cur_slot = pc[2 + i] & 0xffu;
    }
    if (cur) {
        ra->t = *hks_struct_tag_ptr(cur, cur_slot) & 0xfu;
        ra->v.ui64 = hks_rd_u64(hks_struct_val_ptr(cur, cur_slot));
    } else {
        ra->t = HKS_TNIL;
    }
    pc += 1 + nhops;
    DISPATCH();
}

/* 2: CALL_I */
op_call_i:
    r1 = *ra;
    goto op_call_i_r1;

/* 69: CALL_I_R1 */
op_call_i_r1:
    if ((r1.t & 0xfu) != HKS_TIFUNCTION) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x04000000u, 0x06000000u));
        DISPATCH();
    }
    mm_func = NULL;
    goto do_call_ifunc;

/* 3: CALL_C */
op_call_c:
    if ((ra->t & 0xfu) != HKS_TCFUNCTION) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x38000000u, 0x3a000000u));
        DISPATCH();
    }
    mm_func = NULL;
    goto do_call_cfunc;

/* 29: CALL_M */
op_call_m: {
    uint32_t ft = ra->t & 0xfu;
    if (ft == HKS_TCFUNCTION || ft == HKS_TIFUNCTION) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x3c000000u, 0x3c000000u));
        DISPATCH();
    }
    uint32_t b = hks_b8(insn);
    HksObject *args_end = (b == 0) ? (HksObject *)hks_rd_ptr(L + 0x48) : (ra + b);
    hks_flush_pc(L, pc);
    uint64_t ca[3] = {(uint64_t)(uintptr_t)L, (uint64_t)(uintptr_t)ra, (uint64_t)(uintptr_t)args_end};
    mm_func = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_CALL_MM_RESOLVE, 3, ca);
    base = (HksObject *)hks_rd_ptr(L + 0x50);
    ra = &base[a];
    ft = ra->t & 0xfu;
    if (ft == HKS_TCFUNCTION) goto do_call_cfunc;
    if (ft == HKS_TIFUNCTION) { r1 = *ra; goto do_call_ifunc; }
    hks_err_attempt_type(cpu, L, ft);
    DO_NEXT();
}

/* 30: CALL */
op_call: {
    uint32_t ft = ra->t & 0xfu;
    mm_func = NULL;
    if (ft == HKS_TCFUNCTION) goto do_call_cfunc;
    if (ft == HKS_TIFUNCTION) { r1 = *ra; goto do_call_ifunc; }
    {
        uint32_t b = hks_b8(insn);
        HksObject *args_end = (b == 0) ? (HksObject *)hks_rd_ptr(L + 0x48) : (ra + b);
        hks_flush_pc(L, pc);
        uint64_t ca[3] = {(uint64_t)(uintptr_t)L, (uint64_t)(uintptr_t)ra, (uint64_t)(uintptr_t)args_end};
        mm_func = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_CALL_MM_RESOLVE, 3, ca);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        ra = &base[a];
        ft = ra->t & 0xfu;
        if (ft == HKS_TCFUNCTION) goto do_call_cfunc;
        if (ft == HKS_TIFUNCTION) { r1 = *ra; goto do_call_ifunc; }
        hks_err_attempt_type(cpu, L, ft);
    }
    DO_NEXT();
}

/* 22: TAILCALL_I */
op_tailcall_i:
    r1 = *ra;
    goto op_tailcall_i_r1;

/* 68: TAILCALL_I_R1 */
op_tailcall_i_r1:
    if ((r1.t & 0xfu) != HKS_TIFUNCTION) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x2c000000u, 0x2e000000u));
        DISPATCH();
    }
    mm_func = NULL;
    goto do_tailcall_ifunc;

/* 23: TAILCALL_C */
op_tailcall_c:
    if ((ra->t & 0xfu) != HKS_TCFUNCTION) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x30000000u, 0x30000000u));
        DISPATCH();
    }
    mm_func = NULL;
    goto do_tailcall_cfunc;

/* 24: TAILCALL_M */
op_tailcall_m: {
    uint32_t ft = ra->t & 0xfu;
    if (ft == HKS_TCFUNCTION || ft == HKS_TIFUNCTION) {
        hks_wr_u32((uint32_t *)pc, hks_rewrite_insn(insn, op, 0x48000000u, 0x4a000000u));
        DISPATCH();
    }
    uint32_t b = hks_b8(insn);
    HksObject *args_end = (b == 0) ? (HksObject *)hks_rd_ptr(L + 0x48) : (ra + b);
    hks_flush_pc(L, pc);
    uint64_t ca[3] = {(uint64_t)(uintptr_t)L, (uint64_t)(uintptr_t)ra, (uint64_t)(uintptr_t)args_end};
    mm_func = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_CALL_MM_RESOLVE, 3, ca);
    base = (HksObject *)hks_rd_ptr(L + 0x50);
    ra = &base[a];
    ft = ra->t & 0xfu;
    if (ft == HKS_TCFUNCTION) goto do_tailcall_cfunc;
    if (ft == HKS_TIFUNCTION) { r1 = *ra; goto do_tailcall_ifunc; }
    hks_err_attempt_type(cpu, L, ft);
    DO_NEXT();
}

/* 37: TAILCALL */
op_tailcall: {
    uint32_t ft = ra->t & 0xfu;
    mm_func = NULL;
    if (ft == HKS_TCFUNCTION) goto do_tailcall_cfunc;
    if (ft == HKS_TIFUNCTION) { r1 = *ra; goto do_tailcall_ifunc; }
    {
        uint32_t b = hks_b8(insn);
        HksObject *args_end = (b == 0) ? (HksObject *)hks_rd_ptr(L + 0x48) : (ra + b);
        hks_flush_pc(L, pc);
        uint64_t ca[3] = {(uint64_t)(uintptr_t)L, (uint64_t)(uintptr_t)ra, (uint64_t)(uintptr_t)args_end};
        mm_func = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_CALL_MM_RESOLVE, 3, ca);
        base = (HksObject *)hks_rd_ptr(L + 0x50);
        ra = &base[a];
        ft = ra->t & 0xfu;
        if (ft == HKS_TCFUNCTION) goto do_tailcall_cfunc;
        if (ft == HKS_TIFUNCTION) { r1 = *ra; goto do_tailcall_ifunc; }
        hks_err_attempt_type(cpu, L, ft);
    }
    DO_NEXT();
}

/* Shared CALL_I frame push */
do_call_ifunc: {
    uint32_t b = hks_b8(insn);
    int32_t nres = (int32_t)hks_c8(insn) - 1;
    HksObject *top = mm_func ? (HksObject *)mm_func : (b == 0 ? (HksObject *)hks_rd_ptr(L + 0x48) : (ra + b));
    uint8_t *ncl = (uint8_t *)r1.v.ptr;
    *ra = r1;
    uint8_t *ci = hks_rd_ptr(L + 0x28);
    ci += 0x18;
    if (ci == hks_rd_ptr(L + 0x20)) {
        hks_grow_callstack(cpu, L);
        ci = hks_rd_ptr(L + 0x28) + 0x18;
    }
    hks_wr_ptr(L + 0x28, ci);
    hks_wr_ptr(ci + 0x00, base);
    hks_wr_ptr(ci + 0x08, pc + 1);
    hks_wr_i16(ci + 0x10, 0);
    hks_wr_i16(ci + 0x12, 0);
    hks_wr_i32(ci + 0x14, nres);

    uint8_t *stack = hks_rd_ptr(L + 0x60);
    ptrdiff_t ra_off = (uint8_t *)ra - stack;
    ptrdiff_t top_off = (uint8_t *)top - stack;
    uint16_t nregs = hks_rd_u16(ncl + 0x31);
    uint8_t nparams = ncl[0x34];
    HksObject *need_end = ra + 1 + nregs;
    if (need_end > (HksObject *)hks_rd_ptr(L + 0x58)) {
        int32_t delta = (int32_t)(need_end - (HksObject *)hks_rd_ptr(L + 0x48));
        hks_grow_stack(cpu, L, delta);
        stack = hks_rd_ptr(L + 0x60);
        ra = (HksObject *)(stack + ra_off);
        top = (HksObject *)(stack + top_off);
    }
    HksObject *nbase = ra + 1;
    if (ncl[0x33] & 2u) {
        /* Vararg function: move fixed params and varargs below nbase */
        int32_t nvar = (int32_t)(top - (nbase + nparams));
        if (nvar < 0) nvar = 0;
        if (nvar > 0) {
            int32_t total = (int32_t)(top - ra);
            hks_wr_i16(ci + 0x12, (int16_t)nvar);
            hks_reverse_objs(ra, 0, total - 1 - nvar);
            hks_reverse_objs(ra, total - nvar, total - 1);
            hks_reverse_objs(ra, 0, total - 1);
            nbase = ra + 1 + nvar;
        }
        if (ncl[0x33] & 4u) {
            /* Needs `arg` table */
            uint64_t ta[3] = {(uint64_t)(uintptr_t)L, (uint64_t)nvar, 1u};
            uint8_t *atbl = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_TABLE_NEW, 3, ta);
            nbase[nparams].t = HKS_TTABLE;
            nbase[nparams].v.ptr = atbl;
            HksObject nv = {HKS_TNUMBER, 0, {.number = (float)nvar}};
            uint8_t *gg = hks_rd_ptr(L + 0x10);
            uint64_t sa[4] = {(uint64_t)(uintptr_t)atbl, (uint64_t)(uintptr_t)L,
                              (uint64_t)(uintptr_t)(gg + 0x348), (uint64_t)(uintptr_t)&nv};
            hks_call_off(cpu, HKS_FN_TABLE_SET_RAW, 4, sa);
            uint64_t aa[5] = {(uint64_t)(uintptr_t)atbl, (uint64_t)(uintptr_t)L,
                              1u, (uint64_t)nvar, (uint64_t)(uintptr_t)ra};
            hks_call_off(cpu, HKS_FN_TABLE_SETARRAY, 5, aa);
        } else {
            nbase[nparams].t = HKS_TNIL;
        }
    }
    for (HksObject *p = top; p < nbase + nparams; ++p) p->t = HKS_TNIL;
    hks_wr_ptr(L + 0x50, nbase);
    hks_wr_ptr(L + 0x48, nbase + nregs);
    base = nbase;
    cl = ncl;
    k = (HksObject *)hks_rd_ptr(cl + 0x21);
    pc = (const uint32_t *)hks_rd_ptr(cl + 0x29);
    nexeccalls++;
    if (dbg_on) hks_dbg_call_enter(L, dbg);
    DISPATCH();
}

/* Shared TAILCALL_I frame reuse */
do_tailcall_ifunc: {
    uint32_t b = hks_b8(insn);
    HksObject *top = mm_func ? (HksObject *)mm_func : (b == 0 ? (HksObject *)hks_rd_ptr(L + 0x48) : (ra + b));
    uint8_t *old_cl = cl;
    if (old_cl[0x20] != 0) hks_close_upvals(cpu, L, base);
    uint8_t *ncl = (uint8_t *)r1.v.ptr;
    *ra = r1;
    uint8_t *ci = hks_rd_ptr(L + 0x28);
    int32_t old_nvar = hks_rd_i16(ci + 0x12);
    hks_wr_i16(ci + 0x10, (int16_t)(hks_rd_i16(ci + 0x10) + 1));
    hks_wr_i16(ci + 0x12, 0);
    HksObject *dst = base - old_nvar - 1;
    int32_t total = (int32_t)(top - ra);
    for (int32_t i = 0; i < total; ++i) dst[i] = ra[i];
    base = dst + 1;
    hks_wr_ptr(L + 0x50, base);
    ra = dst;
    top = dst + total;
    uint8_t *stack = hks_rd_ptr(L + 0x60);
    ptrdiff_t ra_off = (uint8_t *)ra - stack;
    ptrdiff_t top_off = (uint8_t *)top - stack;
    uint16_t nregs = hks_rd_u16(ncl + 0x31);
    uint8_t nparams = ncl[0x34];
    HksObject *need_end = top + 1 + nregs;
    if (need_end > (HksObject *)hks_rd_ptr(L + 0x58)) {
        int32_t delta = (int32_t)(need_end - (HksObject *)hks_rd_ptr(L + 0x48));
        hks_grow_stack(cpu, L, delta);
        stack = hks_rd_ptr(L + 0x60);
        ra = (HksObject *)(stack + ra_off);
        top = (HksObject *)(stack + top_off);
        base = ra + 1;
    }
    if (ncl[0x33] & 2u) {
        int32_t nvar = (int32_t)(top - (base + nparams));
        if (nvar < 0) nvar = 0;
        if (nvar > 0) {
            hks_wr_i16(ci + 0x12, (int16_t)nvar);
            hks_reverse_objs(ra, 0, total - 1 - nvar);
            hks_reverse_objs(ra, total - nvar, total - 1);
            hks_reverse_objs(ra, 0, total - 1);
            base = ra + 1 + nvar;
        }
        if (ncl[0x33] & 4u) {
            uint64_t ta[3] = {(uint64_t)(uintptr_t)L, (uint64_t)nvar, 1u};
            uint8_t *atbl = (uint8_t *)(uintptr_t)hks_call_off(cpu, HKS_FN_TABLE_NEW, 3, ta);
            base[nparams].t = HKS_TTABLE;
            base[nparams].v.ptr = atbl;
            HksObject nv = {HKS_TNUMBER, 0, {.number = (float)nvar}};
            uint8_t *gg = hks_rd_ptr(L + 0x10);
            uint64_t sa[4] = {(uint64_t)(uintptr_t)atbl, (uint64_t)(uintptr_t)L,
                              (uint64_t)(uintptr_t)(gg + 0x348), (uint64_t)(uintptr_t)&nv};
            hks_call_off(cpu, HKS_FN_TABLE_SET_RAW, 4, sa);
            uint64_t aa[5] = {(uint64_t)(uintptr_t)atbl, (uint64_t)(uintptr_t)L,
                              1u, (uint64_t)nvar, (uint64_t)(uintptr_t)ra};
            hks_call_off(cpu, HKS_FN_TABLE_SETARRAY, 5, aa);
        } else {
            base[nparams].t = HKS_TNIL;
        }
    }
    for (HksObject *p = top; p < base + nparams; ++p) p->t = HKS_TNIL;
    hks_wr_ptr(L + 0x50, base);
    hks_wr_ptr(L + 0x48, base + nregs);
    cl = ncl;
    k = (HksObject *)hks_rd_ptr(cl + 0x21);
    pc = (const uint32_t *)hks_rd_ptr(cl + 0x29);
    if (dbg_on) hks_dbg_call_enter(L, dbg);
    DISPATCH();
}

/* Shared CALL_C */
do_call_cfunc: {
    uint32_t b = hks_b8(insn);
    int32_t nres = (int32_t)hks_c8(insn) - 1;
    HksObject *top = mm_func ? (HksObject *)mm_func : (b == 0 ? (HksObject *)hks_rd_ptr(L + 0x48) : (ra + b));
    uint8_t *ccl = (uint8_t *)ra->v.ptr;
    uint8_t *ci = hks_rd_ptr(L + 0x28);
    ci += 0x18;
    if (ci == hks_rd_ptr(L + 0x20)) {
        hks_grow_callstack(cpu, L);
        ci = hks_rd_ptr(L + 0x28) + 0x18;
    }
    hks_wr_ptr(L + 0x28, ci);
    hks_wr_ptr(ci + 0x00, base);
    hks_wr_ptr(ci + 0x08, pc + 1);
    hks_wr_i16(ci + 0x10, 0);
    hks_wr_i16(ci + 0x12, 0);
    hks_wr_i32(ci + 0x14, nres);
    hks_wr_ptr(L + 0x50, ra + 1);
    hks_wr_ptr(L + 0x48, top);
    if ((HksObject *)hks_rd_ptr(L + 0x58) < top + 20) {
        hks_grow_stack(cpu, L, 20);
    }
    hks_flush_pc(L, pc);
    int32_t nret = hks_call_cclosure(cpu, L, dbg, dbg_on, ccl, pc, nres);
    if (nret < 0) {
        if (dbg_on) hks_dbg_call_leave(cpu, L, dbg);
        return nret;
    }
    ci = hks_rd_ptr(L + 0x28);
    int32_t wanted = hks_rd_i32(ci + 0x14);
    HksObject *cbase = (HksObject *)hks_rd_ptr(L + 0x50);
    HksObject *ctop = (HksObject *)hks_rd_ptr(L + 0x48);
    HksObject *res_dst = cbase - 1;
    int32_t ncopy = (wanted == HKS_MULTRET || nret < wanted) ? nret : wanted;
    HksObject *src = ctop - nret;
    for (int32_t i = 0; i < ncopy; ++i) res_dst[i] = src[i];
    HksObject *caller_base = (HksObject *)hks_rd_ptr(ci + 0x00);
    if (wanted == HKS_MULTRET) {
        hks_wr_ptr(L + 0x48, res_dst + ncopy);
    } else {
        HksObject *end = caller_base + hks_rd_u16(cl + 0x31);
        for (HksObject *p = res_dst + ncopy; p < end; ++p) p->t = HKS_TNIL;
        hks_wr_ptr(L + 0x48, end);
    }
    hks_wr_ptr(L + 0x50, caller_base);
    hks_wr_ptr(L + 0x28, ci - 0x18);
    base = caller_base;
    DO_NEXT();
}

/* Shared TAILCALL_C (matches image.elf 2badedb..2bae370: push C CallInfo with wanted=-1,
 * run cclosure in place without closing upvalues or moving dst, pop C CallInfo, and advance
 * to pc+1 so the compiler-emitted trailing RETURN handles close/return/yield/nexeccalls). */
do_tailcall_cfunc: {
    uint32_t b = hks_b8(insn);
    HksObject *top = mm_func ? (HksObject *)mm_func : (b == 0 ? (HksObject *)hks_rd_ptr(L + 0x48) : (ra + b));
    uint8_t *ccl = (uint8_t *)ra->v.ptr;
    uint8_t *ci = hks_rd_ptr(L + 0x28);
    ci += 0x18;
    if (ci == hks_rd_ptr(L + 0x20)) {
        hks_grow_callstack(cpu, L);
        ci = hks_rd_ptr(L + 0x28) + 0x18;
    }
    hks_wr_ptr(L + 0x28, ci);
    hks_wr_ptr(ci + 0x00, base);
    hks_wr_ptr(ci + 0x08, pc + 1);
    hks_wr_i16(ci + 0x10, 0);
    hks_wr_i16(ci + 0x12, 0);
    hks_wr_i32(ci + 0x14, HKS_MULTRET);
    hks_wr_ptr(L + 0x50, ra + 1);
    hks_wr_ptr(L + 0x48, top);
    if ((HksObject *)hks_rd_ptr(L + 0x58) < top + 20) {
        hks_grow_stack(cpu, L, 20);
    }
    hks_flush_pc(L, pc);
    int32_t nret = hks_call_cclosure(cpu, L, dbg, dbg_on, ccl, pc, HKS_MULTRET);
    if (nret < 0) {
        if (dbg_on) hks_dbg_call_leave(cpu, L, dbg);
        return nret;
    }
    ci = hks_rd_ptr(L + 0x28);
    HksObject *cbase = (HksObject *)hks_rd_ptr(L + 0x50);
    HksObject *ctop = (HksObject *)hks_rd_ptr(L + 0x48);
    HksObject *res_dst = cbase - 1;
    HksObject *src = ctop - nret;
    for (int32_t i = 0; i < nret; ++i) res_dst[i] = src[i];
    HksObject *caller_base = (HksObject *)hks_rd_ptr(ci + 0x00);
    hks_wr_ptr(L + 0x48, res_dst + nret);
    hks_wr_ptr(L + 0x50, caller_base);
    hks_wr_ptr(L + 0x28, ci - 0x18);
    base = caller_base;
    DO_NEXT();
}

/* 9: RETURN */
op_return: {
    if (cl[0x20] != 0) hks_close_upvals(cpu, L, base);
    uint8_t *ci = hks_rd_ptr(L + 0x28);
    if (dbg_on) {
        int32_t tcd = hks_rd_i16(ci + 0x10);
        for (int32_t i = 0; i < tcd; ++i) hks_dbg_call_leave(cpu, L, dbg);
        hks_dbg_call_leave(cpu, L, dbg);
    }
    uint32_t b = hks_b8(insn);
    int32_t nres = (int32_t)b - 1;
    if (nexeccalls <= 0) {
        if (b == 0) {
            return (int32_t)(((HksObject *)hks_rd_ptr(L + 0x48)) - ra);
        }
        hks_wr_ptr(L + 0x48, ra + nres);
        return nres;
    }
    HksObject *top = (HksObject *)hks_rd_ptr(L + 0x48);
    int32_t avail = (int32_t)(top - ra);
    int32_t nret = (b == 0 || avail < nres) ? avail : nres;
    int32_t wanted = hks_rd_i32(ci + 0x14);
    int32_t ncopy = (wanted == HKS_MULTRET || nret < wanted) ? nret : wanted;
    int32_t old_nvar = hks_rd_i16(ci + 0x12);
    HksObject *dst = base - old_nvar - 1;
    for (int32_t i = 0; i < ncopy; ++i) dst[i] = ra[i];
    HksObject *caller_base = (HksObject *)hks_rd_ptr(ci + 0x00);
    const uint32_t *ret_pc = (const uint32_t *)hks_rd_ptr(ci + 0x08);
    if (wanted == HKS_MULTRET) {
        hks_wr_ptr(L + 0x48, dst + ncopy);
    } else {
        uint8_t *caller_cl = hks_rd_ptr((uint8_t *)caller_base - 8);
        HksObject *end = caller_base + hks_rd_u16(caller_cl + 0x31);
        for (HksObject *p = dst + ncopy; p < end; ++p) p->t = HKS_TNIL;
        hks_wr_ptr(L + 0x48, end);
    }
    hks_wr_ptr(L + 0x50, caller_base);
    hks_wr_ptr(L + 0x28, ci - 0x18);
    base = caller_base;
    cl = hks_rd_ptr((uint8_t *)base - 8);
    k = (HksObject *)hks_rd_ptr(cl + 0x21);
    pc = ret_pc;
    nexeccalls--;
    DISPATCH();
}
}

/* Host ABI entry */
static int32_t native_luaV_execute(uint64_t L, uint64_t pc, int32_t nexeccalls) {
    BbCpu *cpu = bbcpu_current_cpu_if_any();
    return hks_vm_execute_core(cpu, (uint8_t *)(uintptr_t)L,
                               (const uint32_t *)(uintptr_t)pc, nexeccalls);
}

/* Direct recompiled-ABI entry: leaves caller's guest return address on RSP during all nested
 * calls so sub-calls allocate strictly below the caller's stack frame and never disturb any
 * active longjmp buffer (0x25cdc00). Pops RSP only on normal/yield epilogue. */
static void native_luaV_execute_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    int32_t ret = hks_vm_execute_core(cpu,
                                      (uint8_t *)(uintptr_t)regs->r[7],        /* RDI = L */
                                      (const uint32_t *)(uintptr_t)regs->r[6], /* RSI = pc */
                                      (int32_t)regs->r[2]);                    /* EDX = nexeccalls */
    regs->r[0] = (uint64_t)(uint32_t)ret;                                      /* EAX */
    uint64_t guest_ret = 0;
    memcpy(&guest_ret, (const void *)(uintptr_t)regs->r[4], sizeof(guest_ret));
    regs->r[4] += 8;
    regs->rip = guest_ret;
}

void runtime_lua_native_load(uint64_t image_base) {
    const char *env = getenv("BB_LUA_NATIVE");
    if (env && env[0] == '0' && env[1] == '\0') {
        g_lua_enabled = 0;
        printf("LuaNative: disabled (BB_LUA_NATIVE=0)\n");
        return;
    }
    if (!image_base) return;
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + HKS_VM_EXECUTE_OFFSET);
    uint64_t hash = hks_fnv1a_64(code, HKS_VM_EXECUTE_SIZE);
    if (hash != HKS_VM_EXECUTE_FNV1A) {
        fprintf(stderr,
                "LuaNative: hash mismatch at 0x%x (got 0x%016llx, want 0x%016llx), skipping\n",
                HKS_VM_EXECUTE_OFFSET,
                (unsigned long long)hash,
                (unsigned long long)HKS_VM_EXECUTE_FNV1A);
        return;
    }
    g_lua_image_base = image_base;
    g_lua_enabled = 1;
    uint64_t addr = image_base + HKS_VM_EXECUTE_OFFSET;
    bbcpu_set_native(addr, (const void *)native_luaV_execute);
    bbcpu_set_native_rc(addr, native_luaV_execute_rc);
    bbcpu_recomp_exclude(addr, HKS_VM_EXECUTE_SIZE);
    printf("LuaNative: installed HKS vm_execute at 0x%x (%u B)\n",
           HKS_VM_EXECUTE_OFFSET, HKS_VM_EXECUTE_SIZE);
}

void runtime_lua_native_report(void) {
    if (!g_lua_enabled) return;
    uint64_t n = atomic_load_explicit(&g_lua_exec_calls, memory_order_relaxed);
    printf("LuaNative: %llu vm_execute calls\n", (unsigned long long)n);
}

#else /* !BB_HAVE_BBCPU */

void runtime_lua_native_load(uint64_t image_base) { (void)image_base; }
void runtime_lua_native_report(void) {}

#endif /* BB_HAVE_BBCPU */

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
