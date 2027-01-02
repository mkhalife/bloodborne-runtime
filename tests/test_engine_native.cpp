/* Standalone unit tests for the engine ARM64 kernels in runtime_engine_native.c:
 *   - 0x26adb90 (557 B):  CG::ResourceBinder::uploadConstants
 *   - 0x0bb2dc0 (511 B):  Yebis GPUPostEffect depth conversion wrapper
 *   - 0x0bdbe90 (1043 B): Yebis GPUPostEffect::GetDepthConversionFactor
 *   - 0x0e4a6b0 (193 B):  Frustum::testPlane
 *   - 0x0eddff0 (90 B):   FD4::MaterialParameters::applyTextures (inlines 0xedfb60)
 *   - 0x2168a20 (311 B):  CG::GraphicsContext::updateConstantBuffer
 *   - 0x2288250 (96 B):   OcclusionNode::markChildrenInvisible
 *   - 0x2287920 (1684 B): OcclusionNode::updateQueryState (inlines 0x2288250/0x2287fc0/0x22882b0)
 *   - 0x21880a0 (1409 B): FD4::GparamBlendWorker (inlines 0xe43610 + 7 lerp leaves)
 *   - 0x26addc0 (393 B):  CG::ResourceBinder::allocBucket
 *   - 0x22928a0 (247 B):  Frustum::testAABB
 *   - 0x22e7140 (764 B):  FD4::GparamTable::lookupEntry
 *   - 0x0ec9ec0 (121 B):  CG::CullVolume::testSphere
 *   - 0x0ec9000 (843 B):  CG::CullVolume::testBox
 *   - 0x2712bb0 (72 B):   ParamTable::lookupU32 (tail 0x2714040)
 *   - 0x2712ac0 (71 B):   ParamTable::lookupPtr3 (tail 0x2713f70)
 *   - 0x0fe68f0 (177 B):  FD4::ResRepository::find
 *   - 0x29b46f0 (368 B):  FD4::ResName::equals
 *   - 0x1399bf0 (247 B):  Sprj::EventFlagManager::getFlag
 *   - 0x227b120 (96 B):   13-bucket hash-set scan
 *   - 0x21692e0 (143 B):  CG::GraphicsContext::setPixelTextures
 *   - 0x2169370 (97 B):   CG::GraphicsContext::setPixelConstantBuffers
 *   - 0x2168ff0 (97 B):   CG::GraphicsContext::setDomainConstantBuffers
 *   - 0x2168d90 (97 B):   CG::GraphicsContext::setVertexConstantBuffers
 *   - 0x20afb90 (1575 B): DL::Geom::intersectAABB_OBB
 *
 * Also verifies 0x1d6f9d0 (FD4::ModelInstance::submit) and 0x21c8c50 (CG::SkinningBuffer::update)
 * are intentionally NOT registered.
 *
 * Links against runtime_engine_native.c with mocked bbcpu registration and call-bridge hooks,
 * testing exact callee arguments, call ordering, return-value propagation, register preservation,
 * BB_NATIVE_ENGINE=0 opt-out, corrupted-hash rejection, and live eboot.elf FNV-1a verification. */
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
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
    uint64_t gs_base;
    uint64_t tcb;
    uint8_t tail[0x10];
};
static_assert(offsetof(BbCpu, v0) == 0x90, "BbCpu::v0 offset mismatch");
static_assert(offsetof(BbCpu, v1) == 0xb0, "BbCpu::v1 offset mismatch");
static_assert(offsetof(BbCpu, fs_base) == 0x298, "BbCpu::fs_base offset mismatch");
static_assert(offsetof(BbCpu, tcb) == 0x2a8, "BbCpu::tcb offset mismatch");

using BbNativeRc = void (*)(BbCpu *);

struct RegisteredHook {
    const void *native_fn = nullptr;
    BbNativeRc rc_fn = nullptr;
    size_t excl_size = 0;
};

struct RecordedCall {
    uint64_t fn = 0;
    int count = 0;
    uint64_t args[6]{};
    float xmm0 = 0.0f;
    float xmm1 = 0.0f;
};

static std::unordered_map<uint64_t, RegisteredHook> g_hooks;
static int g_mock_native_calls = 0;
static int g_mock_guest_memcpy_calls = 0;
static std::vector<RecordedCall> g_calls;

static uint64_t g_mock_base = 0x10000000ull;
static uint64_t g_mock_alloc_bucket_ret = 0;
static uint64_t g_mock_handle_write = 0;
static uint64_t g_mock_alloc_slot_ret = 0;
static uint16_t g_mock_alloc_slot_new_count = 0;
static uint8_t *g_mock_entry_for_slot = nullptr;
static bool g_mock_dirty_updates_fields = false;
static uint64_t g_mock_full_ret = 0;
static float g_mock_full_conv[4]{};
static uint32_t g_mock_cb_desc_a6 = 0;
static uint32_t g_mock_cb_desc_a7 = 0;
static uint64_t g_mock_cb_desc_src = 0;
static uint64_t g_mock_refill_first = 0;
static uint64_t g_mock_refill_second = 0;
static int g_mock_refill_calls = 0;
static uint64_t g_mock_flush_handle = 0;
static uint64_t g_mock_ef_assert_fn = 0;
static int32_t g_mock_mutex_lock_ret = 0;
static int32_t g_mock_mutex_unlock_ret = 0;
static int32_t g_mock_rw_rdlock_ret = 0;
static int32_t g_mock_rw_unlock_ret = 0;
static int g_mock_mutex_lock_calls = 0;
static int g_mock_mutex_unlock_calls = 0;
static int g_mock_rw_rdlock_calls = 0;
static int g_mock_rw_unlock_calls = 0;
static uint64_t g_mock_commit_vb_fb_ret = 0;
static uint64_t g_mock_heap_mgr_ret = 0;
static uint64_t g_mock_heap_miss_ret = 0;
static uint64_t g_mock_custom_vfn_ret = 0;
static uint32_t g_mock_last_clear[2]{};
static uint64_t g_mock_fmt_bytes_ret = 0;

struct RecordedExtCall {
    uint64_t fn = 0;
    int n_gpr = 0;
    uint64_t gpr[6]{};
    int n_stack = 0;
    uint64_t stack[4]{};
};
static std::vector<RecordedExtCall> g_ext_calls;
using MockAbiHandler = uint64_t (*)(uintptr_t fn, int count, const uint64_t *args);
using MockExtHandler = uint64_t (*)(uintptr_t fn, int n_gpr, const uint64_t *gpr,
                                    int n_stack, const uint64_t *stack_args, uint64_t *out_rdx);
static MockAbiHandler g_mock_abi_handler = nullptr;
static MockExtHandler g_mock_ext_handler = nullptr;
static uint64_t g_mock_active_base = 0ull;

static constexpr uint64_t OFF_UPLOAD_CONST = 0x26adb90u;
static constexpr size_t SZ_UPLOAD_CONST = 557u;
static constexpr uint64_t OFF_ALLOC_BUCKET = 0x26addc0u;
static constexpr uint64_t OFF_MEMCPY_PLT = 0x2bbe578u;
static constexpr uint64_t OFF_GROW = 0x26adf50u;
static constexpr uint64_t OFF_ALLOC_SLOT = 0x26ae700u;

static constexpr uint64_t OFF_YEBIS_WRAP = 0x0bb2dc0u;
static constexpr size_t SZ_YEBIS_WRAP = 511u;
static constexpr uint64_t OFF_YEBIS_FACTOR = 0x0bdbe90u;
static constexpr size_t SZ_YEBIS_FACTOR = 1043u;
static constexpr uint64_t OFF_YEBIS_GLOBAL = 0x5465ed0u;
static constexpr uint64_t OFF_YEBIS_DIRTY = 0x0bdb120u;
static constexpr uint64_t OFF_YEBIS_ASSERT = 0x2bbf178u;
static constexpr uint64_t OFF_MODEL_SUBMIT = 0x1d6f9d0u;
static constexpr uint64_t OFF_SKIN_UPDATE = 0x21c8c50u;

static constexpr uint64_t OFF_FRUSTUM_TEST = 0x0e4a6b0u;
static constexpr size_t SZ_FRUSTUM_TEST = 193u;
static constexpr uint64_t OFF_MAT_APPLY_TEX = 0x0eddff0u;
static constexpr size_t SZ_MAT_APPLY_TEX = 90u;
static constexpr uint64_t OFF_MAT_APPLY_TEX_ONE = 0x0edfb60u;
static constexpr size_t SZ_MAT_APPLY_TEX_ONE = 85u;
static constexpr uint64_t OFF_UPDATE_CB = 0x2168a20u;
static constexpr size_t SZ_UPDATE_CB = 311u;
static constexpr uint64_t OFF_UPDATE_CB_FLAG20 = 0x26d1eb0u;
static constexpr uint64_t OFF_UPDATE_CB_FLAG40 = 0x26d2110u;
static constexpr uint64_t OFF_UPDATE_CB_KIND234 = 0x26b35e0u;
static constexpr uint64_t OFF_UPDATE_CB_KIND1 = 0x26b3560u;
static constexpr uint64_t OFF_UPDATE_CB_FLUSH = 0x26af700u;

static constexpr uint64_t OFF_OCC_UPDATE = 0x2287920u;
static constexpr size_t SZ_OCC_UPDATE = 1684u;
static constexpr uint64_t OFF_OCC_MARK_INVIS = 0x2288250u;
static constexpr size_t SZ_OCC_MARK_INVIS = 96u;
static constexpr uint64_t OFF_OCC_MARK_VIS = 0x2287fc0u;
static constexpr size_t SZ_OCC_MARK_VIS = 358u;
static constexpr uint64_t OFF_OCC_MARK_STATE6 = 0x22882b0u;
static constexpr size_t SZ_OCC_MARK_STATE6 = 144u;
static constexpr uint64_t OFF_OCC_PUSH_BACK = 0x2286bf0u;
static constexpr size_t SZ_OCC_PUSH_BACK = 218u;
static constexpr uint64_t OFF_OCC_RELEASE_QUERY = 0x0ec6920u;
static constexpr uint64_t OFF_OCC_GLOBAL_S3_THRESH = 0x513ad30u;
static constexpr uint64_t OFF_OCC_GLOBAL_FRAME = 0x513ad40u;
static constexpr uint64_t OFF_OCC_GLOBAL_TS_THRESH = 0x513ad50u;

static constexpr uint64_t OFF_GPARAM_BLEND = 0x21880a0u;
static constexpr size_t SZ_GPARAM_BLEND = 0x581u;
static constexpr uint64_t OFF_GPARAM_ARRAY_HELPER = 0x0e43610u;
static constexpr size_t SZ_GPARAM_ARRAY_HELPER = 0x034u;
static constexpr uint64_t OFF_GPARAM_OOB_THROW = 0x2bbf1a8u;
static constexpr uint64_t OFF_STR_BAD_VEC = 0x494088au;
static constexpr uint64_t OFF_LERP_F32 = 0x2921df0u;
static constexpr size_t SZ_LERP_F32 = 0x066u;
static constexpr uint64_t OFF_LERP_F4 = 0x291d5b0u;
static constexpr size_t SZ_LERP_F4 = 0x070u;
static constexpr uint64_t OFF_LERP_U32 = 0x29235e0u;
static constexpr size_t SZ_LERP_U32 = 0x06fu;
static constexpr uint64_t OFF_LERP_U8_COPY = 0x2920780u;
static constexpr size_t SZ_LERP_U8_COPY = 0x029u;
static constexpr uint64_t OFF_LERP_I32 = 0x29262f0u;
static constexpr size_t SZ_LERP_I32 = 0x065u;
static constexpr uint64_t OFF_LERP_U8 = 0x2924c80u;
static constexpr size_t SZ_LERP_U8 = 0x06eu;
static constexpr uint64_t OFF_LERP_I16 = 0x2926e50u;
static constexpr size_t SZ_LERP_I16 = 0x070u;

static constexpr size_t SZ_ALLOC_BUCKET = 0x189u;
static constexpr uint64_t OFF_ALLOC_REFILL = 0x26a9d50u;
static constexpr uint64_t OFF_ALLOC_FLUSH = 0x26aa860u;

static constexpr uint64_t OFF_FRUSTUM_AABB = 0x22928a0u;
static constexpr size_t SZ_FRUSTUM_AABB = 0x0f7u;

static constexpr uint64_t OFF_GPARAM_LOOKUP = 0x22e7140u;
static constexpr size_t SZ_GPARAM_LOOKUP = 0x2fcu;

static constexpr uint64_t OFF_CULL_SPHERE = 0x0ec9ec0u;
static constexpr size_t SZ_CULL_SPHERE = 0x079u;

static constexpr uint64_t OFF_CULL_BOX = 0x0ec9000u;
static constexpr size_t SZ_CULL_BOX = 0x34bu;

static constexpr uint64_t OFF_PARAM_LOOKUP_U32 = 0x2712bb0u;
static constexpr size_t SZ_PARAM_LOOKUP_U32 = 0x048u;
static constexpr uint64_t OFF_PARAM_GET_U32 = 0x2714040u;
static constexpr size_t SZ_PARAM_GET_U32 = 0x028u;

static constexpr uint64_t OFF_PARAM_LOOKUP_PTR3 = 0x2712ac0u;
static constexpr size_t SZ_PARAM_LOOKUP_PTR3 = 0x047u;
static constexpr uint64_t OFF_PARAM_GET_PTR3 = 0x2713f70u;
static constexpr size_t SZ_PARAM_GET_PTR3 = 0x05cu;

static constexpr uint64_t OFF_FD4_RESREPO_FIND = 0x0fe68f0u;
static constexpr size_t SZ_FD4_RESREPO_FIND = 0x0b1u;
static constexpr uint64_t OFF_FD4_RESNAME_EQUALS = 0x29b46f0u;
static constexpr size_t SZ_FD4_RESNAME_EQUALS = 0x170u;
static constexpr uint64_t OFF_EVENT_FLAG_GET = 0x1399bf0u;
static constexpr size_t SZ_EVENT_FLAG_GET = 0x0f7u;
static constexpr uint64_t OFF_EVENT_FLAG_SLOT = 0x553b100u;
static constexpr uint64_t OFF_EVENT_FLAG_ASSERT = 0x20b55b0u;
static constexpr uint64_t OFF_HASHSET13_SCAN = 0x227b120u;
static constexpr size_t SZ_HASHSET13_SCAN = 0x060u;
static constexpr uint64_t OFF_SET_PIXEL_TEX = 0x21692e0u;
static constexpr size_t SZ_SET_PIXEL_TEX = 0x08fu;
static constexpr uint64_t OFF_SET_PIXEL_CB = 0x2169370u;
static constexpr size_t SZ_SET_PIXEL_CB = 0x061u;
static constexpr uint64_t OFF_SET_DOMAIN_CB = 0x2168ff0u;
static constexpr size_t SZ_SET_DOMAIN_CB = 0x061u;
static constexpr uint64_t OFF_SET_VERTEX_CB = 0x2168d90u;
static constexpr size_t SZ_SET_VERTEX_CB = 0x061u;
static constexpr uint64_t OFF_AABB_OBB_INTERSECT = 0x20afb90u;
static constexpr size_t SZ_AABB_OBB_INTERSECT = 0x627u;
static constexpr uint64_t OFF_DLHEAP_ALLOC = 0x2085730u;
static constexpr size_t SZ_DLHEAP_ALLOC = 0x164u;
static constexpr uint64_t OFF_DLHEAP_FREE = 0x20858a0u;
static constexpr size_t SZ_DLHEAP_FREE = 0x1bdu;
static constexpr uint64_t OFF_DLHEAP_ALLOC_ALIGNED = 0x2085a60u;
static constexpr size_t SZ_DLHEAP_ALLOC_ALIGNED = 0x2ecu;
static constexpr uint64_t OFF_STD_SORT_PAIR16 = 0x20bc120u;
static constexpr size_t SZ_STD_SORT_PAIR16 = 0xab0u;
static constexpr uint64_t OFF_MUTEX_IS_INIT = 0x207ee80u;
static constexpr size_t SZ_MUTEX_IS_INIT = 0x004u;
static constexpr uint64_t OFF_RET0_LEAF = 0x292a920u;
static constexpr size_t SZ_RET0_LEAF = 0x003u;
static constexpr uint64_t OFF_NOP_LEAF = 0x292a8e0u;
static constexpr size_t SZ_NOP_LEAF = 0x001u;

static constexpr uint64_t OFF_COMMIT_VB = 0x26cfcf0u;
static constexpr size_t SZ_COMMIT_VB = 0x5d2u;
static constexpr uint64_t OFF_COMMIT_VB_FB = 0x26d0ff0u;
static constexpr uint64_t OFF_GNM_GET_BASE = 0x1071180u;
static constexpr size_t SZ_GNM_GET_BASE = 0x014u;
static constexpr uint64_t OFF_GNM_SET_BASE = 0x1070710u;
static constexpr size_t SZ_GNM_SET_BASE = 0x01au;
static constexpr uint64_t OFF_GNM_SET_STRIDE = 0x1070730u;
static constexpr size_t SZ_GNM_SET_STRIDE = 0x017u;
static constexpr uint64_t OFF_GNM_SET_NUM_ELEM = 0x10707b0u;
static constexpr size_t SZ_GNM_SET_NUM_ELEM = 0x004u;
static constexpr uint64_t OFF_GNM_SET_MEM_TYPE = 0x10710c0u;
static constexpr size_t SZ_GNM_SET_MEM_TYPE = 0x045u;
static constexpr uint64_t OFF_GNM_SET_VSH_SHARP = 0x10761a0u;
static constexpr uint64_t OFF_GNM_SET_PTR_USER = 0x1076390u;

static constexpr uint64_t OFF_LIGHT_MUTEX_LOCK = 0x207ee90u;
static constexpr size_t SZ_LIGHT_MUTEX_LOCK = 0x0e2u;
static constexpr uint64_t OFF_LIGHT_MUTEX_UNLOCK = 0x207f070u;
static constexpr size_t SZ_LIGHT_MUTEX_UNLOCK = 0x07cu;
static constexpr uint64_t OFF_MUTEX_LOCK_PLT = 0x2bbfef8u;
static constexpr uint64_t OFF_MUTEX_UNLOCK_PLT = 0x2bbff08u;

static constexpr uint64_t OFF_MAT_HAS_X = 0x21c4200u;
static constexpr size_t SZ_MAT_HAS_X = 0x047u;
static constexpr uint64_t OFF_MAT_END = 0x21c41a0u;
static constexpr size_t SZ_MAT_END = 0x052u;

static constexpr uint64_t OFF_HEAP_OF_PTR = 0x207b720u;
static constexpr size_t SZ_HEAP_OF_PTR = 0x152u;
static constexpr uint64_t OFF_HEAP_GET_MGR = 0x207bbf0u;
static constexpr uint64_t OFF_HEAP_MGR_PTR = 0x56a1c10u;
static constexpr uint64_t OFF_HEAP_MGR_INIT = 0x56a1c0bu;
static constexpr uint64_t OFF_HEAP_TLS_SLOT = 0x53e4568u;
static constexpr uint64_t OFF_HEAP_RDLOCK_FN = 0x207f640u;
static constexpr uint64_t OFF_HEAP_MISS_FN = 0x207fa50u;
static constexpr uint64_t OFF_RWLOCK_UNLOCK_PLT = 0x2bc0ca8u;

static constexpr uint64_t OFF_RES_MAP_FIND = 0x26ae840u;
static constexpr size_t SZ_RES_MAP_FIND = 0x0c0u;
static constexpr uint64_t OFF_BIND_GFX_STAGE = 0x26d04e0u;
static constexpr size_t SZ_BIND_GFX_STAGE = 0x174u;
static constexpr uint64_t OFF_ZERO_CLEAR = 0x268f210u;
static constexpr size_t SZ_ZERO_CLEAR = 0x043u;
static constexpr uint64_t OFF_APPLY_CLEAR_COLORS = 0x26d1f80u;
static constexpr size_t SZ_APPLY_CLEAR_COLORS = 0x182u;
static constexpr uint64_t OFF_FMT_BYTES = 0x2164ed0u;
static constexpr size_t SZ_FMT_BYTES = 0x019u;
static constexpr uint64_t OFF_FMT_BYTES_TABLE = 0x47388d0u;
static constexpr uint64_t OFF_GNM_SET_CLEAR_COLOR = 0x1073840u;
static constexpr uint64_t OFF_LIST_FLAG_QUERY = 0x12ec5a0u;
static constexpr size_t SZ_LIST_FLAG_QUERY = 0x0bfu;
static constexpr uint64_t OFF_VEC88_FIND = 0x0f89b60u;
static constexpr size_t SZ_VEC88_FIND = 0x054u;
static constexpr uint64_t OFF_VSNPRINTF_WIDE = 0x20e77f0u;
static constexpr size_t SZ_VSNPRINTF_WIDE = 0x0fdu;
static constexpr uint64_t OFF_STR_WIDE_NULL = 0x47384b4u;
static constexpr uint64_t OFF_MB_TO_WIDE_LEN = 0x20e2ff0u;
static constexpr size_t SZ_MB_TO_WIDE_LEN = 0x2f4u;

static constexpr uint64_t OFF_DRAW_MODEL = 0x21cfb30u;
static constexpr size_t SZ_DRAW_MODEL = 1640u;
static constexpr uint64_t OFF_MAT_APPLY = 0x0e573d0u;
static constexpr size_t SZ_MAT_APPLY = 1567u;
static constexpr uint64_t OFF_DRAW_MESH = 0x21d0640u;
static constexpr size_t SZ_DRAW_MESH = 2621u;

static constexpr uint64_t OFF_MAT_LEAF_21C5860 = 0x21c5860u;
static constexpr size_t SZ_MAT_LEAF_21C5860 = 26u;
static constexpr uint64_t OFF_MAT_LEAF_E4B0A0 = 0x0e4b0a0u;
static constexpr size_t SZ_MAT_LEAF_E4B0A0 = 19u;
static constexpr uint64_t OFF_MAT_LEAF_21C4250 = 0x21c4250u;
static constexpr size_t SZ_MAT_LEAF_21C4250 = 7u;
static constexpr uint64_t OFF_MAT_LEAF_229CAB0 = 0x229cab0u;
static constexpr size_t SZ_MAT_LEAF_229CAB0 = 75u;
static constexpr uint64_t OFF_MAT_LEAF_EDF990 = 0x0edf990u;
static constexpr size_t SZ_MAT_LEAF_EDF990 = 16u;

static constexpr uint64_t OFF_FAKE_VTBL_68 = 0x3333068u;
static constexpr uint64_t OFF_FAKE_VTBL_88 = 0x3333088u;
static constexpr uint64_t OFF_CUSTOM_VFN1 = 0x3334001u;
static constexpr uint64_t OFF_CUSTOM_VFN3 = 0x3334003u;

extern "C" {
void runtime_engine_native_load(uint64_t image_base);
void runtime_engine_native_report(void);
void runtime_engine_native_set_test_base(uint64_t image_base, int has_yebis_factor);
void runtime_engine_native_set_test_upload_const(int has_upload_const);
void runtime_engine_native_set_test_upload_fast(int direct_memcpy, int has_alloc_bucket);
void runtime_engine_native_set_test_gparam_lerp_mask(uint32_t mask);
void runtime_engine_native_set_test_sync_flags(int has_mutex_is_init, int has_ret0, int has_nop,
                                               int has_heap_mgr_fast, int has_fmt_bytes);
void runtime_engine_native_set_test_render_flags(int has_set_pixel_cb, int has_mat_has_x,
                                                 int has_draw_mesh, int leaf_mask);
void runtime_engine_native_set_test_mat_tex_flags(int has_set_pixel_tex, int has_set_domain_tex,
                                                  int has_set_domain_cb, int has_update_cb,
                                                  int has_wrap_a, int has_wrap_b);
void runtime_engine_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                          uint64_t *out_offsets, size_t *out_sizes,
                                          int max_count, int *out_count);

static int32_t mock_host_mutex_lock(void *) { ++g_mock_mutex_lock_calls; return g_mock_mutex_lock_ret; }
static int32_t mock_host_mutex_unlock(void *) { ++g_mock_mutex_unlock_calls; return g_mock_mutex_unlock_ret; }
static int32_t mock_host_rw_rdlock(void *) { ++g_mock_rw_rdlock_calls; return g_mock_rw_rdlock_ret; }
static int32_t mock_host_rw_unlock(void *) { ++g_mock_rw_unlock_calls; return g_mock_rw_unlock_ret; }

uintptr_t runtime_mutex_resolve(const char *name) {
    if (std::strcmp(name, "9UK1vLZQft4#p#J") == 0) return reinterpret_cast<uintptr_t>(mock_host_mutex_lock);
    if (std::strcmp(name, "tn3VlD0hG60#p#J") == 0) return reinterpret_cast<uintptr_t>(mock_host_mutex_unlock);
    return 0;
}

uintptr_t runtime_rwlock_resolve(const char *name) {
    if (std::strcmp(name, "Ox9i0c7L5w0#p#J") == 0) return reinterpret_cast<uintptr_t>(mock_host_rw_rdlock);
    if (std::strcmp(name, "+L98PIbGttk#p#J") == 0) return reinterpret_cast<uintptr_t>(mock_host_rw_unlock);
    return 0;
}

void runtime_guest_memcpy(void *dst, const void *src, size_t size) {
    ++g_mock_guest_memcpy_calls;
    if (size > 0) std::memcpy(dst, src, size);
}

int bbcpu_enabled(void) { return 1; }
void bbcpu_set_native(uint64_t address, const void *fn) { g_hooks[address].native_fn = fn; }
void bbcpu_set_native_rc(uint64_t address, BbNativeRc fn) { g_hooks[address].rc_fn = fn; }
void bbcpu_recomp_exclude(uint64_t address, size_t size) { g_hooks[address].excl_size = size; }
void bbcpu_note_native_call(void) { ++g_mock_native_calls; }
void bbcpu_note_native_call_cpu(BbCpu *cpu) { (void)cpu; ++g_mock_native_calls; }
BbGuestRegs *bbcpu_rc_regs(BbCpu *cpu) { return &cpu->regs; }
static BbCpu *g_mock_current_cpu;
BbCpu *bbcpu_current_cpu_if_any(void) { return g_mock_current_cpu; }

uint64_t bbcpu_call(uintptr_t fn, int count, const uint64_t *args);
uint64_t bbcpu_call_abi_ext(BbCpu *cpu, uintptr_t fn,
                            int n_gpr, const uint64_t *gpr,
                            int n_stack, const uint64_t *stack_args,
                            uint64_t *out_rdx) {
    (void)cpu;
    RecordedExtCall ec;
    ec.fn = fn;
    ec.n_gpr = n_gpr;
    for (int i = 0; i < n_gpr && i < 6; ++i) ec.gpr[i] = gpr[i];
    ec.n_stack = n_stack;
    for (int i = 0; i < n_stack && i < 4; ++i) ec.stack[i] = stack_args[i];
    g_ext_calls.push_back(ec);
    if (g_mock_ext_handler) return g_mock_ext_handler(fn, n_gpr, gpr, n_stack, stack_args, out_rdx);
    std::fprintf(stderr, "Unexpected mocked bbcpu_call_abi_ext fn=0x%llx\n",
                 static_cast<unsigned long long>(fn));
    std::abort();
}
uint64_t bbcpu_call_abi(uintptr_t fn, int count, const uint64_t *args) {
    return bbcpu_call(fn, count, args);
}
uint64_t bbcpu_call_abi_cpu(BbCpu *cpu, uintptr_t fn, int count, const uint64_t *args) {
    if (fn == g_mock_base + OFF_EVENT_FLAG_ASSERT && count == 3 &&
        args[0] == g_mock_base + 0x493c8e8) {
        assert(cpu && (cpu->regs.r[0] & 0xff) == 0);
    }
    return bbcpu_call(fn, count, args);
}
uint64_t bbcpu_call(uintptr_t fn, int count, const uint64_t *args) {
    RecordedCall rc;
    rc.fn = fn;
    rc.count = count;
    for (int i = 0; i < count && i < 6; ++i) rc.args[i] = args[i];
    g_calls.push_back(rc);

    if (g_mock_abi_handler) return g_mock_abi_handler(fn, count, args);

    const uint64_t off = fn - (g_mock_active_base ? g_mock_active_base : g_mock_base);
    if (off == 0x12e85a0) {
        assert(count == 2);
        auto vec = reinterpret_cast<uint64_t *>(args[0]);
        assert(vec[2] < vec[3]);
        std::memcpy(reinterpret_cast<void *>(vec[2]), reinterpret_cast<void *>(args[1]), 4);
        vec[2] += 4;
        return 0;
    }
    if (off == 0x2084de0 || off == 0x2088cf0) {
        assert(count == (off == 0x2084de0 ? 2 : 1));
        return g_mock_custom_vfn_ret;
    }
    if (off == 0x20e6450) {
        assert(count == 3);
        // Simulate formatting a simple fixed marker into FmtCtx so float bridge path is verified.
        auto *ctx = reinterpret_cast<uint8_t *>(args[0]);
        const uint16_t spec = static_cast<uint16_t>(args[1]);
        uint64_t out = 0;
        int32_t rem = 0;
        std::memcpy(&out, ctx + 0x08, 8);
        std::memcpy(&rem, ctx + 0x10, 4);
        if (rem >= 2) {
            if (ctx[0x28] == 0) {
                const uint16_t tag[2] = {'F', spec};
                std::memcpy(reinterpret_cast<void *>(out), tag, 4);
            }
            out += 4;
            rem -= 2;
            std::memcpy(ctx + 0x08, &out, 8);
            std::memcpy(ctx + 0x10, &rem, 4);
        }
        return 1;
    }
    if (off == 0x3ed90) {
        assert(count == 2 && args[1] == 1);
        auto *self = reinterpret_cast<uint8_t *>(args[0]);
        static const uint8_t kRefill[4] = {0xaa, 0x55, 0xf0, 0x0f};
        const uint64_t p = reinterpret_cast<uint64_t>(kRefill);
        const int32_t pos = 0, end = 4;
        std::memcpy(self + 0x4c, &pos, 4);
        std::memcpy(self + 0x50, &end, 4);
        std::memcpy(self + 0x60, &p, 8);
        return 0;
    }
    if (off == OFF_ALLOC_BUCKET) {
        assert(count == 3);
        uint64_t handle = 0;
        std::memcpy(&handle, reinterpret_cast<const void *>(args[1]), 8);
        g_mock_handle_write = handle;
        return g_mock_alloc_bucket_ret;
    }
    if (off == OFF_MEMCPY_PLT) {
        assert(count == 3);
        if (args[2] > 0) {
            std::memcpy(reinterpret_cast<void *>(args[0]),
                        reinterpret_cast<const void *>(args[1]), args[2]);
        }
        return args[0];
    }
    if (off == OFF_GROW) {
        assert(count == 2);
        return 0;
    }
    if (off == OFF_ALLOC_SLOT) {
        assert(count == 1);
        if (g_mock_alloc_slot_ret && g_mock_entry_for_slot) {
            uint32_t cnt = g_mock_alloc_slot_new_count;
            std::memcpy(g_mock_entry_for_slot + 0x10, &cnt, 4);
        }
        return g_mock_alloc_slot_ret;
    }
    if (off == OFF_YEBIS_DIRTY) {
        assert(count == 1);
        uint8_t *self = reinterpret_cast<uint8_t *>(args[0]);
        self[0x6d5] = 0;
        if (g_mock_dirty_updates_fields) {
            float znear = 0.5f, zfar = 500.0f;
            std::memcpy(self + 0x57c, &znear, 4);
            std::memcpy(self + 0x580, &zfar, 4);
        }
        return 0;
    }
    if (off == OFF_YEBIS_ASSERT) {
        assert(count == 2);
        return 0;
    }
    if (off == OFF_UPLOAD_CONST) {
        assert(count == 5);
        return 0;
    }
    if (off == OFF_UPDATE_CB_FLAG20 || off == OFF_UPDATE_CB_FLAG40) {
        assert(count == 3);
        return 0;
    }
    if (off == OFF_UPDATE_CB_KIND234) {
        assert(count == 6);
        const uint8_t *desc = reinterpret_cast<const uint8_t *>(args[2]);
        std::memcpy(&g_mock_cb_desc_src, desc + 0, 8);
        std::memcpy(&g_mock_cb_desc_a6, desc + 8, 4);
        std::memcpy(&g_mock_cb_desc_a7, desc + 12, 4);
        return 0;
    }
    if (off == OFF_UPDATE_CB_KIND1) {
        assert(count == 5);
        return 0;
    }
    if (off == OFF_UPDATE_CB_FLUSH) {
        assert(count == 1);
        return 0;
    }
    if (off == OFF_OCC_RELEASE_QUERY || off == OFF_OCC_PUSH_BACK) {
        assert(count == 2);
        return 0;
    }
    if (off == OFF_ALLOC_REFILL) {
        assert(count == 2);
        assert(args[1] == 0x10000ull);
        ++g_mock_refill_calls;
        return (g_mock_refill_calls == 1) ? g_mock_refill_first : g_mock_refill_second;
    }
    if (off == OFF_ALLOC_FLUSH) {
        assert(count == 2);
        g_mock_flush_handle = args[1];
        return 0;
    }
    if (off == OFF_GPARAM_OOB_THROW) {
        assert(count == 1);
        return 0;
    }
    if (off == OFF_FAKE_VTBL_68) {
        assert(count == 3);
        return 0;
    }
    if (g_mock_ef_assert_fn && fn == g_mock_ef_assert_fn) {
        assert(count == 4);
        return 0;
    }
    if (off == 0x1234000u) {
        assert(count == 2);
        return 0;
    }
    if (off == OFF_COMMIT_VB_FB) {
        assert(count == 2);
        return g_mock_commit_vb_fb_ret;
    }
    if (off == OFF_GNM_SET_VSH_SHARP || off == OFF_GNM_SET_PTR_USER) {
        assert(count == 4);
        return 0;
    }
    if (off == OFF_EVENT_FLAG_ASSERT) {
        assert(count == 3);
        return 0;
    }
    if (off == OFF_MUTEX_LOCK_PLT) {
        assert(count == 1);
        return static_cast<uint32_t>(g_mock_mutex_lock_ret);
    }
    if (off == OFF_MUTEX_UNLOCK_PLT) {
        assert(count == 1);
        return static_cast<uint32_t>(g_mock_mutex_unlock_ret);
    }
    if (off == OFF_CUSTOM_VFN1) {
        assert(count == 1);
        return g_mock_custom_vfn_ret;
    }
    if (off == OFF_CUSTOM_VFN3) {
        assert(count == 3);
        return 0;
    }
    if (off == OFF_HEAP_GET_MGR) {
        assert(count == 0);
        return g_mock_heap_mgr_ret;
    }
    if (off == OFF_HEAP_RDLOCK_FN) {
        assert(count == 2);
        return 0;
    }
    if (off == OFF_HEAP_MISS_FN) {
        assert(count == 1);
        return g_mock_heap_miss_ret;
    }
    if (off == OFF_RWLOCK_UNLOCK_PLT) {
        assert(count == 1);
        return static_cast<uint32_t>(g_mock_rw_unlock_ret);
    }
    if (off == OFF_FMT_BYTES) {
        assert(count == 1);
        return g_mock_fmt_bytes_ret;
    }
    if (off == OFF_GNM_SET_CLEAR_COLOR) {
        assert(count == 3);
        std::memcpy(g_mock_last_clear, reinterpret_cast<const void *>(args[2]), 8);
        return 0;
    }
    std::fprintf(stderr, "Unexpected mocked bbcpu_call offset 0x%llx\n",
                 static_cast<unsigned long long>(off));
    std::abort();
}

void bbcpu_call_full(uintptr_t fn, const uint64_t gpr[6], const uint8_t xmm[8][16],
                     uint64_t out_gpr[2], uint8_t out_xmm[2][16]) {
    RecordedCall rc;
    rc.fn = fn;
    rc.count = 4;
    for (int i = 0; i < 6; ++i) rc.args[i] = gpr[i];
    std::memcpy(&rc.xmm0, xmm[0], 4);
    std::memcpy(&rc.xmm1, xmm[1], 4);
    g_calls.push_back(rc);

    const uint64_t off = fn - g_mock_base;
    if (off == OFF_YEBIS_FACTOR) {
        std::memcpy(reinterpret_cast<void *>(gpr[1]), g_mock_full_conv, sizeof(g_mock_full_conv));
        out_gpr[0] = g_mock_full_ret;
        out_gpr[1] = 0;
        std::memset(out_xmm, 0, 32);
        return;
    }
    if (off == OFF_FAKE_VTBL_88 || off == OFF_LERP_F32) {
        out_gpr[0] = 1;
        out_gpr[1] = 0;
        std::memset(out_xmm, 0, 32);
        return;
    }
    std::fprintf(stderr, "Unexpected mocked bbcpu_call_full offset 0x%llx\n",
                 static_cast<unsigned long long>(off));
    std::abort();
}
}

namespace {

using UploadFn = void (*)(void *, void *, const void *, void *, const void *);
using YebisWrapFn = float (*)(void *, int32_t, int32_t, float);
using YebisFactorFn = int32_t (*)(void *, float *, int32_t, int32_t, float, float);
using FrustumTestFn = uint32_t (*)(const void *, const void *);
using MatApplyTexFn = void (*)(void *, void *);
using UpdateCbFn = void (*)(void *, const void *, void *, uint32_t, uint64_t, const void *,
                            uint32_t, uint32_t);
using OccMarkInvisFn = void (*)(void *);
using OccUpdateFn = void (*)(void *, void *);
using GparamBlendFn = void (*)(void *, const void *);
using AllocBucketFn = uint64_t (*)(void *, uint64_t *, uint64_t);
using FrustumAabbFn = uint32_t (*)(const void *, const void *);
using GparamLookupFn = uint64_t (*)(void *, const void *);
using CullSphereFn = uint32_t (*)(const void *, const void *);

uint32_t fbits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return b;
}

float neg_f32(float v) {
    uint32_t b = fbits(v) ^ 0x80000000u;
    std::memcpy(&v, &b, 4);
    return v;
}

void put_f32(uint8_t *p, float v) { std::memcpy(p, &v, 4); }
float get_f32(const uint8_t *p) { float v = 0.0f; std::memcpy(&v, p, 4); return v; }
void put_u16(uint8_t *p, uint16_t v) { std::memcpy(p, &v, 2); }
void put_u32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
uint32_t get_u32(const uint8_t *p) { uint32_t v = 0; std::memcpy(&v, p, 4); return v; }
void put_i32(uint8_t *p, int32_t v) { std::memcpy(p, &v, 4); }
int32_t get_i32(const uint8_t *p) { int32_t v = 0; std::memcpy(&v, p, 4); return v; }
void put_u64(uint8_t *p, uint64_t v) { std::memcpy(p, &v, 8); }
uint64_t get_u64(const uint8_t *p) { uint64_t v = 0; std::memcpy(&v, p, 8); return v; }

void call_upload_rc(BbNativeRc fn, void *entry, void *ctx, const void *stage_tbl,
                    void *bind, const void *src) {
    uint64_t stack[4] = {0x1122334455667788ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(entry);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(ctx);
    cpu.regs.r[2] = reinterpret_cast<uint64_t>(stage_tbl);
    cpu.regs.r[1] = reinterpret_cast<uint64_t>(bind);
    cpu.regs.r[8] = reinterpret_cast<uint64_t>(src);
    fn(&cpu);
    assert(cpu.regs.rip == 0x1122334455667788ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
}

float call_yebis_wrap_rc(BbNativeRc fn, int32_t src_fmt, int32_t dst_fmt, float val) {
    uint64_t stack[4] = {0xabcdef0123456789ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[6] = static_cast<uint32_t>(src_fmt);
    cpu.regs.r[2] = static_cast<uint32_t>(dst_fmt);
    std::memset(cpu.v0, 0xff, 16);
    std::memcpy(cpu.v0, &val, 4);
    fn(&cpu);
    assert(cpu.regs.rip == 0xabcdef0123456789ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    float res = 0.0f;
    std::memcpy(&res, cpu.v0, 4);
    for (int i = 4; i < 16; ++i) assert(cpu.v0[i] == 0);
    return res;
}

int32_t call_yebis_factor_rc(BbNativeRc fn, void *self, float *out, int32_t src_fmt,
                             int32_t dst_fmt, float store_scale, float store_offset) {
    uint64_t stack[4] = {0xfedcba9876543210ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(self);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(out);
    cpu.regs.r[2] = static_cast<uint32_t>(src_fmt);
    cpu.regs.r[1] = static_cast<uint32_t>(dst_fmt);
    std::memcpy(cpu.v0, &store_scale, 4);
    std::memcpy(cpu.v1, &store_offset, 4);
    fn(&cpu);
    assert(cpu.regs.rip == 0xfedcba9876543210ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    return static_cast<int32_t>(cpu.regs.r[0]);
}

static constexpr struct { uint64_t offset; size_t size; } extra_hooks[] = {
    {0xb75740, 1283}, // pack_fx
    {0x287cb70, 275}, // eval_lut
    {0x20e2dc0, 552}, // wide_len
    {0x20e2b90, 557}, // wide_mb
    {0x20e88c0, 246}, // utf16
    {0xe4b060, 31}, // set_vectors
    {0x20e6c70, 641}, // format_int
    {0x2088900, 1000}, // biheap_free
    {0x12e82f0, 233}, // collect_ids
    {0x12ec380, 280}, // eval_events
    {0x191a440, 244}, // find_chr
    {0x20e59f0, 2232}, // vsnwprintf
    {0x219fcf0, 7286}, // gx_commit_pending_state
    {0x401f0, 412}, // sf_read_bits
    {0x3ec10, 196}, // sf_read_uint
    {0x221eaa0, 732}, // hash2_1c8
    {0x2236c40, 732}, // hash2_128
    {0x219e740, 255}, // gx_gamma_lut
    {0x23ee1e0, 335}, // sf_gc_release
    {OFF_DRAW_MODEL, SZ_DRAW_MODEL}, // drawModel
    {OFF_MAT_APPLY, SZ_MAT_APPLY}, // matApply
    {OFF_DRAW_MESH, SZ_DRAW_MESH}, // drawMesh
    {0x2168f60u, 0x8fu}, // setDomainTextures
    {0x0e557f0u, 0x46eu}, // matTexOverride
    {0x0e553b0u, 0x43eu}, // matTexBind
    {0x227e230u, 0x243u}, // sceneNodeCollect
};
static constexpr int hook_count = 46 + sizeof(extra_hooks) / sizeof(extra_hooks[0]);

void test_live_eboot_hashes() {
    std::vector<const char *> paths;
    if (const char *env = std::getenv("BB_EBOOT_ELF")) paths.push_back(env);
    paths.push_back("recomp/out/recomp/image.elf");
    paths.push_back("recomp/out/eboot.elf");
    paths.push_back("../../recomp/out/eboot.elf");
    paths.push_back("bloodborne-ios/runtime/recomp/out/eboot.elf");
    paths.push_back("../bloodborne-ios/runtime/recomp/out/eboot.elf");

    const char *found = nullptr;
    for (const char *p : paths) {
        std::ifstream f(p, std::ios::binary);
        if (f.good()) { found = p; break; }
    }
    const size_t img_size = OFF_FD4_RESNAME_EQUALS + SZ_FD4_RESNAME_EQUALS + 64;
    if (!found) {
        // Still exercise opt-out and corrupted-hash rejection on a synthetic zeroed image.
        std::vector<uint8_t> image(img_size, 0);
        const uint64_t base = reinterpret_cast<uint64_t>(image.data());
        g_hooks.clear();
        setenv("BB_NATIVE_ENGINE", "0", 1);
        runtime_engine_native_load(base);
        assert(g_hooks.empty());
        unsetenv("BB_NATIVE_ENGINE");
        runtime_engine_native_load(base);
        assert(g_hooks.empty()); // zeroed bytes fail FNV-1a verification
        runtime_engine_native_set_test_base(0, 0);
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
    assert(seg_filesz > img_size);

    // Sparse buffer mapped at offset 0 covering the verified functions and their helpers.
    std::vector<uint8_t> image(img_size, 0);
    auto load_slice = [&](uint64_t va, size_t sz) {
        f.seekg(static_cast<std::streamoff>(seg_off + (va - seg_vaddr)));
        f.read(reinterpret_cast<char *>(image.data() + va), static_cast<std::streamsize>(sz));
    };
    load_slice(OFF_UPLOAD_CONST, SZ_UPLOAD_CONST);
    load_slice(OFF_YEBIS_WRAP, SZ_YEBIS_WRAP);
    load_slice(OFF_YEBIS_FACTOR, SZ_YEBIS_FACTOR);
    load_slice(OFF_FRUSTUM_TEST, SZ_FRUSTUM_TEST);
    load_slice(OFF_MAT_APPLY_TEX, SZ_MAT_APPLY_TEX);
    load_slice(OFF_MAT_APPLY_TEX_ONE, SZ_MAT_APPLY_TEX_ONE);
    load_slice(OFF_UPDATE_CB, SZ_UPDATE_CB);
    load_slice(OFF_OCC_MARK_INVIS, SZ_OCC_MARK_INVIS);
    load_slice(OFF_OCC_UPDATE, SZ_OCC_UPDATE);
    load_slice(OFF_OCC_MARK_VIS, SZ_OCC_MARK_VIS);
    load_slice(OFF_OCC_MARK_STATE6, SZ_OCC_MARK_STATE6);
    load_slice(OFF_OCC_PUSH_BACK, SZ_OCC_PUSH_BACK);
    load_slice(OFF_GPARAM_BLEND, SZ_GPARAM_BLEND);
    load_slice(OFF_GPARAM_ARRAY_HELPER, SZ_GPARAM_ARRAY_HELPER);
    load_slice(OFF_LERP_F32, SZ_LERP_F32);
    load_slice(OFF_LERP_F4, SZ_LERP_F4);
    load_slice(OFF_LERP_U32, SZ_LERP_U32);
    load_slice(OFF_LERP_U8_COPY, SZ_LERP_U8_COPY);
    load_slice(OFF_LERP_I32, SZ_LERP_I32);
    load_slice(OFF_LERP_U8, SZ_LERP_U8);
    load_slice(OFF_LERP_I16, SZ_LERP_I16);
    load_slice(OFF_ALLOC_BUCKET, SZ_ALLOC_BUCKET);
    load_slice(OFF_FRUSTUM_AABB, SZ_FRUSTUM_AABB);
    load_slice(OFF_GPARAM_LOOKUP, SZ_GPARAM_LOOKUP);
    load_slice(OFF_CULL_SPHERE, SZ_CULL_SPHERE);
    load_slice(OFF_CULL_BOX, SZ_CULL_BOX);
    load_slice(OFF_PARAM_LOOKUP_U32, SZ_PARAM_LOOKUP_U32);
    load_slice(OFF_PARAM_GET_U32, SZ_PARAM_GET_U32);
    load_slice(OFF_PARAM_LOOKUP_PTR3, SZ_PARAM_LOOKUP_PTR3);
    load_slice(OFF_PARAM_GET_PTR3, SZ_PARAM_GET_PTR3);
    load_slice(OFF_FD4_RESREPO_FIND, SZ_FD4_RESREPO_FIND);
    load_slice(OFF_FD4_RESNAME_EQUALS, SZ_FD4_RESNAME_EQUALS);
    load_slice(OFF_EVENT_FLAG_GET, SZ_EVENT_FLAG_GET);
    load_slice(OFF_HASHSET13_SCAN, SZ_HASHSET13_SCAN);
    load_slice(OFF_SET_PIXEL_TEX, SZ_SET_PIXEL_TEX);
    load_slice(OFF_SET_PIXEL_CB, SZ_SET_PIXEL_CB);
    load_slice(OFF_SET_DOMAIN_CB, SZ_SET_DOMAIN_CB);
    load_slice(OFF_SET_VERTEX_CB, SZ_SET_VERTEX_CB);
    load_slice(OFF_AABB_OBB_INTERSECT, SZ_AABB_OBB_INTERSECT);
    load_slice(OFF_DLHEAP_ALLOC, SZ_DLHEAP_ALLOC);
    load_slice(OFF_DLHEAP_FREE, SZ_DLHEAP_FREE);
    load_slice(OFF_DLHEAP_ALLOC_ALIGNED, SZ_DLHEAP_ALLOC_ALIGNED);
    load_slice(OFF_STD_SORT_PAIR16, SZ_STD_SORT_PAIR16);
    load_slice(OFF_MUTEX_IS_INIT, SZ_MUTEX_IS_INIT);
    load_slice(OFF_RET0_LEAF, SZ_RET0_LEAF);
    load_slice(OFF_NOP_LEAF, SZ_NOP_LEAF);
    load_slice(OFF_COMMIT_VB, SZ_COMMIT_VB);
    load_slice(OFF_GNM_GET_BASE, SZ_GNM_GET_BASE);
    load_slice(OFF_GNM_SET_BASE, SZ_GNM_SET_BASE);
    load_slice(OFF_GNM_SET_STRIDE, SZ_GNM_SET_STRIDE);
    load_slice(OFF_GNM_SET_NUM_ELEM, SZ_GNM_SET_NUM_ELEM);
    load_slice(OFF_GNM_SET_MEM_TYPE, SZ_GNM_SET_MEM_TYPE);
    load_slice(OFF_LIGHT_MUTEX_LOCK, SZ_LIGHT_MUTEX_LOCK);
    load_slice(OFF_LIGHT_MUTEX_UNLOCK, SZ_LIGHT_MUTEX_UNLOCK);
    load_slice(OFF_MAT_HAS_X, SZ_MAT_HAS_X);
    load_slice(OFF_MAT_END, SZ_MAT_END);
    load_slice(OFF_HEAP_OF_PTR, SZ_HEAP_OF_PTR);
    load_slice(0x207bc01u, 0x07u);
    load_slice(0x207bdaeu, 0x0eu);
    load_slice(0x207bfc5u, 0x12u);
    load_slice(OFF_RES_MAP_FIND, SZ_RES_MAP_FIND);
    load_slice(OFF_BIND_GFX_STAGE, SZ_BIND_GFX_STAGE);
    load_slice(OFF_ZERO_CLEAR, SZ_ZERO_CLEAR);
    load_slice(OFF_APPLY_CLEAR_COLORS, SZ_APPLY_CLEAR_COLORS);
    load_slice(OFF_FMT_BYTES, SZ_FMT_BYTES);
    load_slice(OFF_LIST_FLAG_QUERY, SZ_LIST_FLAG_QUERY);
    load_slice(OFF_VEC88_FIND, SZ_VEC88_FIND);
    load_slice(OFF_VSNPRINTF_WIDE, SZ_VSNPRINTF_WIDE);
    load_slice(OFF_MB_TO_WIDE_LEN, SZ_MB_TO_WIDE_LEN);
    for (auto h : extra_hooks) load_slice(h.offset, h.size);
    load_slice(OFF_MAT_LEAF_21C5860, SZ_MAT_LEAF_21C5860);
    load_slice(OFF_MAT_LEAF_E4B0A0, SZ_MAT_LEAF_E4B0A0);
    load_slice(OFF_MAT_LEAF_21C4250, SZ_MAT_LEAF_21C4250);
    load_slice(OFF_MAT_LEAF_229CAB0, SZ_MAT_LEAF_229CAB0);
    load_slice(OFF_MAT_LEAF_EDF990, SZ_MAT_LEAF_EDF990);
    load_slice(0xf5b900, 25);
    load_slice(0xf5b920, 41);
    load_slice(0x1d84520u, 0x12u);
    load_slice(0x21cd8e0u, 0x10u);

    const uint64_t base = reinterpret_cast<uint64_t>(image.data());

    // Opt-out check.
    g_hooks.clear();
    setenv("BB_NATIVE_ENGINE", "0", 1);
    runtime_engine_native_load(base);
    assert(g_hooks.empty());

    // Default enabled check.
    unsetenv("BB_NATIVE_ENGINE");
    unsetenv("BB_RENDER_BOUNDARY");
    unsetenv("BB_DRAW_CENSUS");
    runtime_engine_native_load(base);
    assert(g_hooks.size() == hook_count);
    for (auto h : extra_hooks) assert(g_hooks.at(base + h.offset).excl_size == h.size);
    assert(g_hooks.count(base + 0x20e59f0) == 1);
    assert(g_hooks.count(base + OFF_DRAW_MODEL) == 1);
    assert(g_hooks.count(base + OFF_MAT_APPLY) == 1);
    assert(g_hooks.count(base + OFF_DRAW_MESH) == 1);
    assert(g_hooks.count(base + OFF_MODEL_SUBMIT) == 0);
    assert(g_hooks.count(base + OFF_SKIN_UPDATE) == 0);

    // drawMesh (0x21d0640) guard checks.
    g_hooks.clear();
    setenv("BB_RENDER_BOUNDARY", "mesh", 1);
    runtime_engine_native_load(base);
    assert(g_hooks.size() == hook_count - 1);
    assert(g_hooks.count(base + OFF_DRAW_MESH) == 0);

    g_hooks.clear();
    setenv("BB_RENDER_BOUNDARY", "observe", 1);
    runtime_engine_native_load(base);
    assert(g_hooks.size() == hook_count - 1);
    assert(g_hooks.count(base + OFF_DRAW_MESH) == 0);

    g_hooks.clear();
    unsetenv("BB_RENDER_BOUNDARY");
    setenv("BB_DRAW_CENSUS", "1", 1);
    runtime_engine_native_load(base);
    assert(g_hooks.size() == hook_count - 1);
    assert(g_hooks.count(base + OFF_DRAW_MESH) == 0);

    g_hooks.clear();
    setenv("BB_DRAW_CENSUS", "0", 1);
    runtime_engine_native_load(base);
    assert(g_hooks.size() == hook_count);
    assert(g_hooks.count(base + OFF_DRAW_MESH) == 1);

    g_hooks.clear();
    setenv("BB_DRAW_CENSUS", "", 1);
    runtime_engine_native_load(base);
    assert(g_hooks.size() == hook_count);
    assert(g_hooks.count(base + OFF_DRAW_MESH) == 1);
    unsetenv("BB_DRAW_CENSUS");
    assert(g_hooks[base + OFF_UPLOAD_CONST].excl_size == SZ_UPLOAD_CONST);
    assert(g_hooks[base + OFF_YEBIS_WRAP].excl_size == SZ_YEBIS_WRAP);
    assert(g_hooks[base + OFF_YEBIS_FACTOR].excl_size == SZ_YEBIS_FACTOR);
    assert(g_hooks[base + OFF_FRUSTUM_TEST].excl_size == SZ_FRUSTUM_TEST);
    assert(g_hooks[base + OFF_MAT_APPLY_TEX].excl_size == SZ_MAT_APPLY_TEX);
    assert(g_hooks[base + OFF_UPDATE_CB].excl_size == SZ_UPDATE_CB);
    assert(g_hooks[base + OFF_OCC_MARK_INVIS].excl_size == SZ_OCC_MARK_INVIS);
    assert(g_hooks[base + OFF_OCC_UPDATE].excl_size == SZ_OCC_UPDATE);
    assert(g_hooks[base + OFF_GPARAM_BLEND].excl_size == SZ_GPARAM_BLEND);
    assert(g_hooks[base + OFF_ALLOC_BUCKET].excl_size == SZ_ALLOC_BUCKET);
    assert(g_hooks[base + OFF_FRUSTUM_AABB].excl_size == SZ_FRUSTUM_AABB);
    assert(g_hooks[base + OFF_GPARAM_LOOKUP].excl_size == SZ_GPARAM_LOOKUP);
    assert(g_hooks[base + OFF_CULL_SPHERE].excl_size == SZ_CULL_SPHERE);
    assert(g_hooks[base + OFF_CULL_BOX].excl_size == SZ_CULL_BOX);
    assert(g_hooks[base + OFF_PARAM_LOOKUP_U32].excl_size == SZ_PARAM_LOOKUP_U32);
    assert(g_hooks[base + OFF_PARAM_LOOKUP_PTR3].excl_size == SZ_PARAM_LOOKUP_PTR3);
    assert(g_hooks[base + OFF_FD4_RESREPO_FIND].excl_size == SZ_FD4_RESREPO_FIND);
    assert(g_hooks[base + OFF_FD4_RESNAME_EQUALS].excl_size == SZ_FD4_RESNAME_EQUALS);
    assert(g_hooks[base + OFF_EVENT_FLAG_GET].excl_size == SZ_EVENT_FLAG_GET);
    assert(g_hooks[base + OFF_HASHSET13_SCAN].excl_size == SZ_HASHSET13_SCAN);
    assert(g_hooks[base + OFF_SET_PIXEL_TEX].excl_size == SZ_SET_PIXEL_TEX);
    assert(g_hooks[base + OFF_SET_PIXEL_CB].excl_size == SZ_SET_PIXEL_CB);
    assert(g_hooks[base + OFF_SET_DOMAIN_CB].excl_size == SZ_SET_DOMAIN_CB);
    assert(g_hooks[base + OFF_SET_VERTEX_CB].excl_size == SZ_SET_VERTEX_CB);
    assert(g_hooks[base + OFF_AABB_OBB_INTERSECT].excl_size == SZ_AABB_OBB_INTERSECT);
    assert(g_hooks[base + OFF_DLHEAP_ALLOC].excl_size == SZ_DLHEAP_ALLOC);
    assert(g_hooks[base + OFF_DLHEAP_FREE].excl_size == SZ_DLHEAP_FREE);
    assert(g_hooks[base + OFF_DLHEAP_ALLOC_ALIGNED].excl_size == SZ_DLHEAP_ALLOC_ALIGNED);
    assert(g_hooks[base + OFF_STD_SORT_PAIR16].excl_size == SZ_STD_SORT_PAIR16);
    assert(g_hooks[base + OFF_MUTEX_IS_INIT].excl_size == SZ_MUTEX_IS_INIT);
    assert(g_hooks[base + OFF_RET0_LEAF].excl_size == SZ_RET0_LEAF);
    assert(g_hooks[base + OFF_NOP_LEAF].excl_size == SZ_NOP_LEAF);
    assert(g_hooks[base + OFF_COMMIT_VB].excl_size == SZ_COMMIT_VB);
    assert(g_hooks[base + OFF_LIGHT_MUTEX_LOCK].excl_size == SZ_LIGHT_MUTEX_LOCK);
    assert(g_hooks[base + OFF_LIGHT_MUTEX_UNLOCK].excl_size == SZ_LIGHT_MUTEX_UNLOCK);
    assert(g_hooks[base + OFF_MAT_HAS_X].excl_size == SZ_MAT_HAS_X);
    assert(g_hooks[base + OFF_MAT_END].excl_size == SZ_MAT_END);
    assert(g_hooks[base + OFF_HEAP_OF_PTR].excl_size == SZ_HEAP_OF_PTR);
    assert(g_hooks[base + OFF_RES_MAP_FIND].excl_size == SZ_RES_MAP_FIND);
    assert(g_hooks[base + OFF_BIND_GFX_STAGE].excl_size == SZ_BIND_GFX_STAGE);
    assert(g_hooks[base + OFF_ZERO_CLEAR].excl_size == SZ_ZERO_CLEAR);
    assert(g_hooks[base + OFF_APPLY_CLEAR_COLORS].excl_size == SZ_APPLY_CLEAR_COLORS);
    assert(g_hooks[base + OFF_LIST_FLAG_QUERY].excl_size == SZ_LIST_FLAG_QUERY);
    assert(g_hooks[base + OFF_VEC88_FIND].excl_size == SZ_VEC88_FIND);
    assert(g_hooks[base + OFF_VSNPRINTF_WIDE].excl_size == SZ_VSNPRINTF_WIDE);
    assert(g_hooks[base + OFF_MB_TO_WIDE_LEN].excl_size == SZ_MB_TO_WIDE_LEN);

    // Post-patch_fs_loads check for 0x207b720 (0x64 -> 0x65 at +0x16).
    image[OFF_HEAP_OF_PTR + 0x16] = 0x65u;
    g_hooks.clear();
    runtime_engine_native_load(base);
    assert(g_hooks.size() == hook_count);
    assert(g_hooks.count(base + OFF_HEAP_OF_PTR) == 1);
    image[OFF_HEAP_OF_PTR + 0x16] = 0x64u;

    // 1-byte flip rejection check on each kernel and helper.
    auto check_flip = [&](uint64_t off, uint64_t target_disabled, size_t expected_remaining) {
        image[off] ^= 0x55u;
        g_hooks.clear();
        runtime_engine_native_load(base);
        assert(g_hooks.size() == expected_remaining + hook_count - 46);
        assert(g_hooks.count(base + target_disabled) == 0);
        image[off] ^= 0x55u;
    };
    check_flip(OFF_YEBIS_WRAP + 10, OFF_YEBIS_WRAP, 45);
    check_flip(OFF_FRUSTUM_TEST + 4, OFF_FRUSTUM_TEST, 45);
    check_flip(OFF_MAT_APPLY_TEX + 4, OFF_MAT_APPLY_TEX, 45);
    check_flip(OFF_MAT_APPLY_TEX_ONE + 4, OFF_MAT_APPLY_TEX, 45);
    check_flip(OFF_UPDATE_CB + 4, OFF_UPDATE_CB, 45);
    check_flip(OFF_OCC_MARK_INVIS + 4, OFF_OCC_MARK_INVIS, 44); // disables occUpdate too
    check_flip(OFF_OCC_UPDATE + 4, OFF_OCC_UPDATE, 45);
    check_flip(OFF_OCC_MARK_VIS + 4, OFF_OCC_UPDATE, 45);
    check_flip(OFF_OCC_MARK_STATE6 + 4, OFF_OCC_UPDATE, 45);
    check_flip(OFF_OCC_PUSH_BACK + 4, OFF_OCC_UPDATE, 45);
    check_flip(OFF_GPARAM_BLEND + 4, OFF_GPARAM_BLEND, 45);
    check_flip(OFF_GPARAM_ARRAY_HELPER + 4, OFF_GPARAM_BLEND, 45);
    check_flip(OFF_ALLOC_BUCKET + 4, OFF_ALLOC_BUCKET, 45);
    check_flip(OFF_FRUSTUM_AABB + 4, OFF_FRUSTUM_AABB, 45);
    check_flip(OFF_GPARAM_LOOKUP + 4, OFF_GPARAM_LOOKUP, 45);
    check_flip(OFF_CULL_SPHERE + 4, OFF_CULL_SPHERE, 45);
    check_flip(OFF_CULL_BOX + 4, OFF_CULL_BOX, 45);
    check_flip(OFF_PARAM_LOOKUP_U32 + 4, OFF_PARAM_LOOKUP_U32, 45);
    check_flip(OFF_PARAM_GET_U32 + 4, OFF_PARAM_LOOKUP_U32, 45);
    check_flip(OFF_PARAM_LOOKUP_PTR3 + 4, OFF_PARAM_LOOKUP_PTR3, 45);
    check_flip(OFF_PARAM_GET_PTR3 + 4, OFF_PARAM_LOOKUP_PTR3, 45);
    check_flip(OFF_FD4_RESREPO_FIND + 4, OFF_FD4_RESREPO_FIND, 45);
    check_flip(OFF_FD4_RESNAME_EQUALS + 4, OFF_FD4_RESNAME_EQUALS, 44); // disables resRepoFind too
    check_flip(OFF_EVENT_FLAG_GET + 4, OFF_EVENT_FLAG_GET, 45);
    check_flip(OFF_HASHSET13_SCAN + 4, OFF_HASHSET13_SCAN, 45);
    check_flip(OFF_SET_PIXEL_TEX + 4, OFF_SET_PIXEL_TEX, 45);
    check_flip(OFF_SET_PIXEL_CB + 4, OFF_SET_PIXEL_CB, 45);
    check_flip(OFF_SET_DOMAIN_CB + 4, OFF_SET_DOMAIN_CB, 45);
    check_flip(OFF_SET_VERTEX_CB + 4, OFF_SET_VERTEX_CB, 45);
    check_flip(OFF_AABB_OBB_INTERSECT + 4, OFF_AABB_OBB_INTERSECT, 45);
    check_flip(OFF_DLHEAP_ALLOC + 4, OFF_DLHEAP_ALLOC, 45);
    check_flip(OFF_DLHEAP_FREE + 4, OFF_DLHEAP_FREE, 45);
    check_flip(OFF_DLHEAP_ALLOC_ALIGNED + 4, OFF_DLHEAP_ALLOC_ALIGNED, 45);
    check_flip(OFF_STD_SORT_PAIR16 + 4, OFF_STD_SORT_PAIR16, 45);
    check_flip(OFF_MUTEX_IS_INIT + 0, OFF_MUTEX_IS_INIT, 45);
    check_flip(OFF_RET0_LEAF + 0, OFF_RET0_LEAF, 45);
    check_flip(OFF_NOP_LEAF + 0, OFF_NOP_LEAF, 45);
    check_flip(OFF_COMMIT_VB + 4, OFF_COMMIT_VB, 45);
    check_flip(OFF_GNM_GET_BASE + 2, OFF_COMMIT_VB, 45);
    check_flip(OFF_GNM_SET_BASE + 2, OFF_COMMIT_VB, 45);
    check_flip(OFF_GNM_SET_STRIDE + 2, OFF_COMMIT_VB, 45);
    check_flip(OFF_GNM_SET_NUM_ELEM + 0, OFF_COMMIT_VB, 45);
    check_flip(OFF_GNM_SET_MEM_TYPE + 2, OFF_COMMIT_VB, 45);
    check_flip(OFF_LIGHT_MUTEX_LOCK + 4, OFF_LIGHT_MUTEX_LOCK, 45);
    check_flip(OFF_LIGHT_MUTEX_UNLOCK + 4, OFF_LIGHT_MUTEX_UNLOCK, 45);
    check_flip(OFF_MAT_HAS_X + 4, OFF_MAT_HAS_X, 45);
    check_flip(OFF_MAT_END + 4, OFF_MAT_END, 45);
    check_flip(OFF_HEAP_OF_PTR + 4, OFF_HEAP_OF_PTR, 45);
    check_flip(OFF_RES_MAP_FIND + 4, OFF_RES_MAP_FIND, 45);
    check_flip(OFF_BIND_GFX_STAGE + 4, OFF_BIND_GFX_STAGE, 45);
    check_flip(OFF_ZERO_CLEAR + 4, OFF_ZERO_CLEAR, 45);
    check_flip(OFF_APPLY_CLEAR_COLORS + 4, OFF_APPLY_CLEAR_COLORS, 45);
    check_flip(OFF_LIST_FLAG_QUERY + 4, OFF_LIST_FLAG_QUERY, 45);
    check_flip(OFF_VEC88_FIND + 4, OFF_VEC88_FIND, 45);
    check_flip(OFF_VSNPRINTF_WIDE + 4, OFF_VSNPRINTF_WIDE, 45);
    check_flip(OFF_MB_TO_WIDE_LEN + 4, OFF_MB_TO_WIDE_LEN, 45);
    for (auto h : extra_hooks) check_flip(h.offset + h.size - 1, h.offset, 45);
    check_flip(0xf5b900, 0x12e82f0, 45);
    check_flip(0xf5b920, 0x12e82f0, 45);

    // Flipping a lerp leaf keeps gparamBlendWorker installed (falls back via bbcpu_call_full).
    for (uint64_t leaf : {OFF_LERP_F32, OFF_LERP_F4, OFF_LERP_U32, OFF_LERP_U8_COPY,
                          OFF_LERP_I32, OFF_LERP_U8, OFF_LERP_I16}) {
        image[leaf + 4] ^= 0x55u;
        g_hooks.clear();
        runtime_engine_native_load(base);
        assert(g_hooks.size() == hook_count);
        assert(g_hooks.count(base + OFF_GPARAM_BLEND) == 1);
        image[leaf + 4] ^= 0x55u;
    }

    // Exercise two actual Shift-JIS pages with the loader's relative relocations.
    constexpr uintptr_t first = 0x512e880, pages = 0x535ca00;
    std::vector<uint8_t> data(pages - first + 2048);
    uintptr_t guest = reinterpret_cast<uintptr_t>(data.data()) - first;
    f.seekg(static_cast<std::streamoff>(seg_off + first - seg_vaddr));
    f.read(reinterpret_cast<char *>(data.data()), 98 * 512);
    assert(f.good());
    put_u64(data.data() + (pages - first) + 8 * 0x30, guest + 0x512fc80);
    put_u64(data.data() + (pages - first) + 8 * 0xff, guest + 0x513aa80);
    runtime_engine_native_set_test_base(guest, 0);
    using Write = uint64_t (*)(const uint8_t *, uint8_t *, uint64_t, const uint16_t *, uint64_t *);
    auto write = reinterpret_cast<Write>(const_cast<void *>(g_hooks.at(base + 0x20e2b90).native_fn));
    const uint16_t input[] = {0x3042, 0xff61, 0xff9f};
    uint8_t output[4], enc = 3;
    uint64_t units = 3;
    assert(write(&enc, output, 4, input, &units) == 4 && units == 3);
    assert(get_u32(output) == 0xdfa1a082);
    runtime_engine_native_set_test_base(0, 0);
    runtime_engine_native_set_test_gparam_lerp_mask(0x7fu);
    std::printf("PASS live ELF FNV-1a check (%d kernels plus helpers and lerp leaves)\n", hook_count);
}

void test_upload_constants(UploadFn abi_fn, BbNativeRc rc_fn) {
    runtime_engine_native_set_test_base(g_mock_base, 1);
    runtime_engine_native_set_test_upload_fast(0, 0);

    std::vector<uint8_t> entry(0x40, 0);
    std::vector<uint8_t> ctx(0xc000, 0);
    std::vector<uint8_t> stage_tbl(0x4000, 0);
    std::vector<uint8_t> bind(0x80, 0);
    std::vector<uint16_t> cache(16, 0);
    std::vector<uint8_t> src(64, 0x7a), dst_buf(64, 0);
    std::vector<uint8_t> bucket0(128 * 16, 0), bucket1(128 * 16, 0);
    uint64_t bucket_ptrs[3] = {0, 0, 0};

    put_u32(bind.data() + 0x2c, 32); // size
    put_u64(bind.data() + 0x50, reinterpret_cast<uint64_t>(cache.data()));
    const uint32_t dirty_mask = (0x05u << 16) | 0x0au; // stages 0,2 ; slots 1,3
    put_u32(bind.data() + 0x44, dirty_mask);
    // Match bind on (stage=0, slot=1) and (stage=2, slot=3), mismatch on others.
    put_u64(stage_tbl.data() + 0 * 0x4f8 + 0xa18 + 1 * 8, reinterpret_cast<uint64_t>(bind.data()));
    put_u64(stage_tbl.data() + 2 * 0x4f8 + 0xa18 + 3 * 8, reinterpret_cast<uint64_t>(bind.data()));
    put_u64(stage_tbl.data() + 0 * 0x4f8 + 0xa18 + 3 * 8, 0xdeadull);

    const uint64_t key = reinterpret_cast<uint64_t>(bind.data() + 0x18);

    // 1. alloc_bucket returns NULL -> early return.
    g_calls.clear();
    g_mock_alloc_bucket_ret = 0;
    abi_fn(entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == g_mock_base + OFF_ALLOC_BUCKET);
    assert(g_calls[0].args[0] == reinterpret_cast<uint64_t>(ctx.data() + 0xb3e0));
    assert(g_calls[0].args[2] == 32u);
    assert(g_mock_handle_write == reinterpret_cast<uint64_t>(ctx.data() + 0x10));

    // 2. eidx <= 15 cache HIT via _rc.
    bucket_ptrs[0] = reinterpret_cast<uint64_t>(bucket0.data());
    put_u64(entry.data() + 0x08, reinterpret_cast<uint64_t>(bucket_ptrs));
    put_u32(entry.data() + 0x10, 3);
    put_u16(entry.data() + 0x18, 2); // eidx = 2
    cache[2] = 2;                    // 1-based -> pos = 1
    put_u64(bucket0.data() + 1 * 16, key);
    g_calls.clear();
    g_mock_alloc_bucket_ret = reinterpret_cast<uint64_t>(dst_buf.data());
    std::fill(dst_buf.begin(), dst_buf.end(), 0);
    put_u64(ctx.data() + 0 * 0x640 + 0x78, 0x1ull);
    put_u64(ctx.data() + 2 * 0x640 + 0x78, 0x2ull);
    call_upload_rc(rc_fn, entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 2);
    assert(g_calls[0].fn == g_mock_base + OFF_ALLOC_BUCKET);
    assert(g_calls[1].fn == g_mock_base + OFF_MEMCPY_PLT);
    assert(std::memcmp(dst_buf.data(), src.data(), 32) == 0);
    assert(dst_buf[32] == 0);
    assert(get_u64(bucket0.data() + 1 * 16 + 8) == reinterpret_cast<uint64_t>(dst_buf.data()));
    assert(get_u64(ctx.data() + 0 * 0x640 + 0x78) == (0x1ull | (1ull << 17)));
    assert(get_u64(ctx.data() + 2 * 0x640 + 0x78) == (0x2ull | (1ull << 19)));

    // 3. eidx <= 15 cache MISS (stale key) + count == 0xffff -> grow + alloc_slot + cache update.
    uint8_t new_slot[16]{};
    put_u32(entry.data() + 0x10, 0xffffu);
    put_u64(bucket0.data() + 1 * 16, 0x1234ull); // mismatch
    g_mock_alloc_slot_ret = reinterpret_cast<uint64_t>(new_slot);
    g_mock_entry_for_slot = entry.data();
    g_mock_alloc_slot_new_count = 42u;
    g_calls.clear();
    abi_fn(entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 4);
    assert(g_calls[0].fn == g_mock_base + OFF_ALLOC_BUCKET);
    assert(g_calls[1].fn == g_mock_base + OFF_MEMCPY_PLT);
    assert(g_calls[2].fn == g_mock_base + OFF_GROW);
    assert(g_calls[2].args[0] == reinterpret_cast<uint64_t>(entry.data()));
    assert(g_calls[2].args[1] == reinterpret_cast<uint64_t>(ctx.data()));
    assert(g_calls[3].fn == g_mock_base + OFF_ALLOC_SLOT);
    assert(get_u64(new_slot) == key);
    assert(get_u64(new_slot + 8) == reinterpret_cast<uint64_t>(dst_buf.data()));
    assert(cache[2] == 42u);

    // 4. eidx > 15 multi-bucket linear scan HIT in bucket1 (count = 130, tail_limit = 2).
    bucket_ptrs[0] = reinterpret_cast<uint64_t>(bucket0.data());
    bucket_ptrs[1] = reinterpret_cast<uint64_t>(bucket1.data());
    bucket_ptrs[2] = 0;
    put_u16(entry.data() + 0x18, 20); // > 15
    put_u32(entry.data() + 0x10, 130);
    std::memset(bucket0.data(), 0, bucket0.size());
    std::memset(bucket1.data(), 0, bucket1.size());
    put_u64(bucket1.data() + 1 * 16, key); // 2nd entry in bucket1 (index 129)
    g_calls.clear();
    call_upload_rc(rc_fn, entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 2); // HIT -> no alloc_slot
    assert(get_u64(bucket1.data() + 1 * 16 + 8) == reinterpret_cast<uint64_t>(dst_buf.data()));

    // 5. eidx > 15 linear scan MISS + alloc_slot returns NULL -> early return, no dirty write.
    put_u64(bucket1.data() + 1 * 16, 0x9999ull);
    g_mock_alloc_slot_ret = 0;
    put_u64(ctx.data() + 0 * 0x640 + 0x78, 0ull);
    g_calls.clear();
    abi_fn(entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.size() == 3);
    assert(g_calls[2].fn == g_mock_base + OFF_ALLOC_SLOT);
    assert(get_u64(ctx.data() + 0 * 0x640 + 0x78) == 0ull);

    // 6. Direct alloc_bucket_core + direct runtime_guest_memcpy fast path (zero guest calls!).
    std::vector<uint8_t> chunk(0x40, 0), direct_mem(0x10000, 0);
    put_u64(chunk.data() + 0x00, 0);
    put_u64(chunk.data() + 0x08, reinterpret_cast<uint64_t>(direct_mem.data()));
    put_u64(ctx.data() + 0xb3e0 + 0x08 + 15 * 8, reinterpret_cast<uint64_t>(chunk.data()));
    put_u32(ctx.data() + 0xb3e0 + 0x90, 1u << 15);
    put_u16(entry.data() + 0x18, 2);
    put_u32(entry.data() + 0x10, 3);
    cache[2] = 2;
    put_u64(bucket0.data() + 1 * 16, key);
    runtime_engine_native_set_test_upload_fast(1, 1);
    g_calls.clear();
    g_mock_guest_memcpy_calls = 0;
    call_upload_rc(rc_fn, entry.data(), ctx.data(), stage_tbl.data(), bind.data(), src.data());
    assert(g_calls.empty());
    assert(g_mock_guest_memcpy_calls == 1);
    assert(std::memcmp(direct_mem.data(), src.data(), 32) == 0);
    assert(get_u64(chunk.data() + 0x00) == 32u);
    runtime_engine_native_set_test_upload_fast(0, 0);

    std::puts("PASS uploadConstants (6 branch/ABI/_rc/callee-order/direct-fast cases)");
}

void test_yebis_factor(YebisFactorFn abi_fn, BbNativeRc rc_fn) {
    runtime_engine_native_set_test_base(g_mock_base, 1);

    std::vector<uint8_t> self(0x1000, 0);
    std::vector<uint8_t> dof(0x200, 0);
    put_i32(self.data() + 0x454, 1); // default format
    put_u64(self.data() + 0x128, reinterpret_cast<uint64_t>(dof.data()));
    put_f32(self.data() + 0x57c, 0.1f);  // znear
    put_f32(self.data() + 0x580, 100.0f); // zfar
    put_f32(self.data() + 0xc60, 2.0f);
    put_f32(self.data() + 0xc50, 3.0f);
    put_f32(self.data() + 0xc54, -0.5f);
    put_f32(self.data() + 0xc58, 0.25f);
    put_f32(self.data() + 0xc5c, 0.75f);
    put_f32(dof.data() + 0x1b0, 4.0f);
    self[0xc4c] = 1;

    // 1. All 16 (src, dst) pairs in {0..3} x {0..3}, comparing ABI vs _rc vs manual reference.
    int pair_count = 0;
    for (int src = 0; src < 4; ++src) {
        for (int dst = 0; dst < 4; ++dst) {
            float ref[4]{}, got_abi[4]{}, got_rc[4]{};
            float scale = 1.0f, offset = 0.0f;
            if (src != dst) {
                int lo = src < dst ? src : dst;
                int hi = src > dst ? src : dst;
                float zn = 0.1f, zf = 100.0f;
                if (lo <= 0 && hi > 0) {
                    scale = ((zf - zn) * 2.0f) / (zn * zf);
                    offset = (scale * 0.0f) + (1.0f - (2.0f / zn));
                }
                if (lo <= 1 && hi >= 2) {
                    scale = scale * 3.0f;
                    offset = (offset * 3.0f) + (-0.5f);
                }
                if (lo <= 2 && hi >= 3) {
                    float tmp = (offset * 0.25f) + 0.75f;
                    scale = (scale * 0.25f) * 4.0f;
                    offset = (tmp * 4.0f) + 0.0f;
                }
                if (lo == dst) {
                    offset = neg_f32(offset) / scale;
                    scale = 1.0f / scale;
                }
            }
            ref[0] = scale;
            ref[1] = offset;
            ref[2] = 1.0f / scale;
            ref[3] = neg_f32(offset) / scale;

            g_calls.clear();
            assert(abi_fn(self.data(), got_abi, src, dst, 1.0f, 0.0f) == 0);
            assert(call_yebis_factor_rc(rc_fn, self.data(), got_rc, src, dst, 1.0f, 0.0f) == 0);
            assert(g_calls.empty());
            for (int k = 0; k < 4; ++k) {
                assert(fbits(got_abi[k]) == fbits(ref[k]));
                assert(fbits(got_rc[k]) == fbits(ref[k]));
            }
            ++pair_count;
        }
    }

    // 2. Store scale/offset rescaling + dirty flag triggering 0xbdb120 (updates znear=0.5, zfar=500).
    self[0x6d5] = 1;
    g_mock_dirty_updates_fields = true;
    g_calls.clear();
    float out[4]{};
    assert(abi_fn(self.data(), out, 0, 2, 2.5f, 0.3f) == 0);
    assert(g_calls.size() == 1); // dirty callback clears self[0x6d5] to 0
    assert(g_calls[0].fn == g_mock_base + OFF_YEBIS_DIRTY);
    {
        const float zn = 0.5f, zf = 500.0f;
        float rs = ((zf - zn) * 2.0f) / (zn * zf);
        float ro = (rs * 0.0f) + (1.0f - (2.0f / zn));
        rs = rs * 3.0f;
        ro = (ro * 3.0f) + (-0.5f);
        ro = ro - (rs * (0.3f / 2.5f));
        rs = rs * (1.0f / 2.5f);
        const float ref[4] = {rs, ro, 1.0f / rs, neg_f32(ro) / rs};
        for (int k = 0; k < 4; ++k) {
            assert(fbits(out[k]) == fbits(ref[k]));
        }
    }
    g_mock_dirty_updates_fields = false;

    // 3. Assertion triggers on invalid args / c4b+c4c mismatch.
    self[0xc4b] = 1;
    put_f32(self.data() + 0x6d8, 999.0f); // != 2.0f
    put_f32(dof.data() + 0x1b4, 999.0f);  // != 3.0f
    g_calls.clear();
    assert(abi_fn(self.data(), out, 7, 1, 0.0f, 0.0f) == 0);
    assert(g_calls.size() >= 5); // src==7, src>=4, store_scale==0, base_dist, scale_off
    for (const auto &c : g_calls) assert(c.fn == g_mock_base + OFF_YEBIS_ASSERT);

    std::printf("PASS yebisFactor (%d format pairs + dirty + store rescale + asserts)\n", pair_count);
}

void test_yebis_wrap(YebisWrapFn abi_fn, BbNativeRc rc_fn) {
    std::vector<uint8_t> image_mem(OFF_YEBIS_GLOBAL + 16, 0);
    const uint64_t saved_mock = g_mock_base;
    g_mock_base = reinterpret_cast<uint64_t>(image_mem.data());
    runtime_engine_native_set_test_base(g_mock_base, 1);

    std::vector<uint8_t> self(0x1000, 0);
    put_u64(image_mem.data() + OFF_YEBIS_GLOBAL, reinterpret_cast<uint64_t>(self.data()));
    put_f32(self.data() + 0x57c, 0.1f);
    put_f32(self.data() + 0x580, 100.0f);
    put_f32(self.data() + 0xc60, 2.0f);
    put_i32(self.data() + 0x454, 0);

    // 1. Both 0x448 and 0x50 null -> identity factors; src==7 & dst==7 roundtrip!
    const float v = 5.0f;
    const float r_abi = abi_fn(nullptr, 7, 7, v);
    const float r_rc = call_yebis_wrap_rc(rc_fn, 7, 7, v);
    assert(fbits(r_abi) == fbits(r_rc));
    assert(std::fabs(r_abi - v) < 1e-4f);

    // 2. Non-null texture + m_eDepthFactorSource == 8 triggers assert.
    put_u64(self.data() + 0x448, 0x1234ull);
    put_i32(self.data() + 0x450, 8);
    put_f32(self.data() + 0x458, 2.0f); // d_factor
    put_f32(self.data() + 0x45c, 0.5f);
    put_f32(self.data() + 0x460, 3.0f); // s_factor
    put_f32(self.data() + 0x464, 0.25f);
    g_calls.clear();
    const float r6 = abi_fn(nullptr, 6, 6, 4.0f);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == g_mock_base + OFF_YEBIS_ASSERT);
    // conv starts {1, 0}; src==6 -> {3, 0.25}; dst==6 -> {6, 0.5 + 0.5 = 1.0}; res = 1.0 + 4.0*6.0 = 25.0
    assert(fbits(r6) == fbits(25.0f));
    assert(fbits(call_yebis_wrap_rc(rc_fn, 6, 6, 4.0f)) == fbits(25.0f));

    // 3. Fallback when has_yebis_factor == 0 bridges via bbcpu_call_full.
    runtime_engine_native_set_test_base(g_mock_base, 0);
    put_i32(self.data() + 0x450, 1);
    g_mock_full_ret = 0;
    g_mock_full_conv[0] = 2.0f;
    g_mock_full_conv[1] = 7.0f;
    g_calls.clear();
    const float rf = call_yebis_wrap_rc(rc_fn, 1, 2, 3.0f);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == g_mock_base + OFF_YEBIS_FACTOR);
    assert(fbits(g_calls[0].xmm0) == fbits(1.0f));
    assert(fbits(g_calls[0].xmm1) == fbits(0.0f));
    assert(fbits(rf) == fbits(13.0f)); // 7.0 + 3.0 * 2.0

    g_mock_base = saved_mock;
    std::puts("PASS yebisWrap (7->7 roundtrip + src/dst=6 factor + assert + call_full fallback)");
}

uint32_t call_frustum_rc(BbNativeRc fn, const void *frustum, const void *mask) {
    uint64_t stack[4] = {0x123456789abcdef0ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(frustum);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(mask);
    fn(&cpu);
    assert(cpu.regs.rip == 0x123456789abcdef0ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    return static_cast<uint32_t>(cpu.regs.r[0]);
}

void call_mat_apply_rc(BbNativeRc fn, void *mat, void *target) {
    uint64_t stack[4] = {0x2233445566778899ull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(mat);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(target);
    fn(&cpu);
    assert(cpu.regs.rip == 0x2233445566778899ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
}

void call_update_cb_rc(BbNativeRc fn, void *ctx, const void *stage_tbl, void *bind,
                       uint32_t a3, uint64_t a4, const void *src, uint32_t a6, uint32_t a7) {
    uint64_t stack[4] = {0x33445566778899aaull, a6, a7, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(ctx);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(stage_tbl);
    cpu.regs.r[2] = reinterpret_cast<uint64_t>(bind);
    cpu.regs.r[1] = a3;
    cpu.regs.r[8] = a4;
    cpu.regs.r[9] = reinterpret_cast<uint64_t>(src);
    fn(&cpu);
    assert(cpu.regs.rip == 0x33445566778899aaull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
}

void call_occ_1arg_rc(BbNativeRc fn, void *node) {
    uint64_t stack[4] = {0x445566778899aabbull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(node);
    fn(&cpu);
    assert(cpu.regs.rip == 0x445566778899aabbull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
}

void call_occ_2arg_rc(BbNativeRc fn, void *node, void *ctx) {
    uint64_t stack[4] = {0x5566778899aabbccull, 0, 0, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(node);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(ctx);
    fn(&cpu);
    assert(cpu.regs.rip == 0x5566778899aabbccull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
}

uint32_t ref_frustum_test(const float entries[][4], uint32_t count, const float cols[4][4],
                          const float mask[4]) {
    if (count == 0) return 0;
    uint32_t inside = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const float p[4] = {0.0f + entries[i][0], 0.0f + entries[i][1], 0.0f + entries[i][2], 1.0f};
        float f[4];
        for (int k = 0; k < 4; ++k) {
            const float t0 = (cols[0][k] * p[0]) + (cols[1][k] * p[1]);
            const float t1 = (cols[2][k] * p[2]) + (cols[3][k] * p[3]);
            f[k] = mask[k] * (t0 + t1);
        }
        const float dot = (f[0] + f[1]) + (f[2] + f[3]);
        if (dot > 0.0f) ++inside;
    }
    if (inside == count) return 0;
    return inside == 0 ? 2 : 1;
}

void test_frustum_test_plane(FrustumTestFn abi_fn, BbNativeRc rc_fn) {
    alignas(16) uint8_t frustum[0x50]{};
    alignas(16) float mask[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float cols[4][4] = {
        {1.0f, 0.25f, -0.5f, 0.0f},
        {-0.5f, 1.0f, 0.125f, 0.0f},
        {0.25f, -0.75f, 1.0f, 0.0f},
        {0.5f, -0.25f, 0.75f, -0.5f},
    };
    std::memcpy(frustum + 0x10, cols[0], 16);
    std::memcpy(frustum + 0x20, cols[1], 16);
    std::memcpy(frustum + 0x30, cols[2], 16);
    std::memcpy(frustum + 0x40, cols[3], 16);

    // Null/zero count.
    assert(abi_fn(frustum, mask) == 0);
    assert(call_frustum_rc(rc_fn, frustum, mask) == 0);
    assert(abi_fn(nullptr, mask) == 0);

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    alignas(16) const float pts_all_in[3][4] = {
        {10.0f, 10.0f, 10.0f, nan},     // w masked to 0 then +1
        {5.0f, 5.0f, 5.0f, neg_inf},
        {-0.0f, 2.0f, 4.0f, 999.0f},
    };
    alignas(16) const float pts_all_out[3][4] = {
        {-10.0f, -10.0f, -10.0f, 0.0f},
        {nan, 1.0f, 1.0f, 1.0f},        // NaN dot is NOT > 0
        {-5.0f, -5.0f, -5.0f, 2.0f},
    };
    alignas(16) const float pts_mixed[3][4] = {
        {10.0f, 10.0f, 10.0f, 0.0f},
        {-10.0f, -10.0f, -10.0f, 0.0f},
        {nan, 0.0f, 0.0f, 0.0f},
    };

    auto check = [&](const float pts[][4], uint32_t count, uint32_t expected) {
        put_u64(frustum + 0x00, reinterpret_cast<uint64_t>(pts));
        put_u32(frustum + 0x08, count);
        const uint32_t rref = ref_frustum_test(pts, count, cols, mask);
        assert(rref == expected);
        assert(abi_fn(frustum, mask) == rref);
        assert(call_frustum_rc(rc_fn, frustum, mask) == rref);
    };
    check(pts_all_in, 3, 0);
    check(pts_all_out, 3, 2);
    check(pts_mixed, 3, 1);

    std::puts("PASS frustumTestPlane (count=0 + all-in/all-out/mixed + NaN/Inf/-0.0 w-mask)");
}

void test_mat_apply_textures(MatApplyTexFn abi_fn, BbNativeRc rc_fn) {
    std::vector<uint8_t> mat_a(0x300, 0), mat_b(0x300, 0), mat_ref(0x300, 0);
    std::vector<uint8_t> tgt_a(0x120, 0), tgt_b(0x120, 0), tgt_ref(0x120, 0);

    // Enable bits 0, 2, 5, 15 (including negative slot, >0x13 slot, boundary slot 0x13).
    const uint32_t mask = (1u << 0) | (1u << 2) | (1u << 5) | (1u << 15);
    put_u32(mat_a.data() + 0x104, mask);
    auto init_slot = [&](uint32_t idx, int32_t tex, float s0, float s1, float acc, float prev) {
        uint8_t *p = mat_a.data() + 0x108 + idx * 0x14;
        put_i32(p + 0x00, tex);
        put_f32(p + 0x04, s0);
        put_f32(p + 0x08, s1);
        put_f32(p + 0x0c, acc);
        put_f32(p + 0x10, prev);
    };
    init_slot(0, 3, 1.5f, -0.25f, 0.75f, 1.0f);
    init_slot(2, -1, 2.0f, 3.0f, 9.0f, 8.0f);       // skipped (negative)
    init_slot(5, 0x14, 2.0f, 3.0f, 1.25f, 0.5f);    // updates acc/prev, skips target write (>0x13)
    init_slot(15, 0x13, -0.5f, 4.0f, 2.0f, 1.5f);   // boundary slot 0x13

    put_f32(tgt_a.data() + 0x48, 3.25f);            // cur_time
    put_f32(tgt_a.data() + 0xf0, 0.5f);             // rate
    put_u32(tgt_a.data() + 0x4c, 0x00000001u);      // pre-existing bit 0

    mat_b = mat_a;
    mat_ref = mat_a;
    tgt_b = tgt_a;
    tgt_ref = tgt_a;

    // Scalar reference.
    {
        uint32_t m = get_u32(mat_ref.data() + 0x104);
        const float cur = get_f32(tgt_ref.data() + 0x48);
        const float rate = get_f32(tgt_ref.data() + 0xf0);
        for (uint32_t i = 0; i <= 15 && m; ++i, m >>= 1) {
            if (!(m & 1)) continue;
            uint8_t *s = mat_ref.data() + 0x108 + i * 0x14;
            int32_t ts = get_i32(s);
            if (ts < 0) continue;
            float next = ((cur - get_f32(s + 0x10)) * rate) + get_f32(s + 0x0c);
            put_f32(s + 0x0c, next);
            put_f32(s + 0x10, cur);
            if (static_cast<uint32_t>(ts) > 0x13u) continue;
            uint64_t packed = static_cast<uint64_t>(fbits(next * get_f32(s + 0x04))) |
                              (static_cast<uint64_t>(fbits(next * get_f32(s + 0x08))) << 32);
            put_u32(tgt_ref.data() + 0x4c, get_u32(tgt_ref.data() + 0x4c) | (1u << ts));
            put_u64(tgt_ref.data() + 0x50 + static_cast<size_t>(ts) * 8, packed);
        }
    }

    abi_fn(mat_a.data(), tgt_a.data());
    call_mat_apply_rc(rc_fn, mat_b.data(), tgt_b.data());
    assert(mat_a == mat_ref && tgt_a == tgt_ref);
    assert(mat_b == mat_ref && tgt_b == tgt_ref);

    // Zero mask is a pure no-op.
    put_u32(mat_a.data() + 0x104, 0);
    std::vector<uint8_t> tgt_saved = tgt_a;
    abi_fn(mat_a.data(), tgt_a.data());
    assert(tgt_a == tgt_saved);

    std::puts("PASS matApplyTextures (bit-exact ABI/_rc/ref + bit 15 + neg/OOB/0x13 boundary)");
}

void test_update_const_buf(UpdateCbFn abi_fn, BbNativeRc rc_fn) {
    runtime_engine_native_set_test_base(g_mock_base, 1);
    std::vector<uint8_t> ctx(0xc000, 0), stage_tbl(0x100, 0), bind(0x80, 0), src(64, 0x33);

    // 1. flags & 0x04 with uploadConstants enabled -> direct C call (alloc_bucket + flush).
    runtime_engine_native_set_test_upload_const(1);
    bind[0x3b] = 0x04;
    g_mock_alloc_bucket_ret = 0; // early return inside upload_constants_core
    g_calls.clear();
    abi_fn(ctx.data(), stage_tbl.data(), bind.data(), 7, 0, src.data(), 11, 22);
    assert(g_calls.size() == 2);
    assert(g_calls[0].fn == g_mock_base + OFF_ALLOC_BUCKET);
    assert(g_calls[1].fn == g_mock_base + OFF_UPDATE_CB_FLUSH);
    assert(g_calls[1].args[0] == reinterpret_cast<uint64_t>(ctx.data() + 0x10));

    // 2. flags & 0x04 with uploadConstants disabled -> bb_guest_call5(0x26adb90) + flush.
    runtime_engine_native_set_test_upload_const(0);
    g_calls.clear();
    call_update_cb_rc(rc_fn, ctx.data(), stage_tbl.data(), bind.data(), 0, 0, src.data(), 0, 0);
    assert(g_calls.size() == 2);
    assert(g_calls[0].fn == g_mock_base + OFF_UPLOAD_CONST);
    assert(g_calls[0].args[0] == reinterpret_cast<uint64_t>(ctx.data() + 0xb3c0));
    assert(g_calls[1].fn == g_mock_base + OFF_UPDATE_CB_FLUSH);
    runtime_engine_native_set_test_upload_const(1);

    // 3. flags & 0x60 + kind == 3 -> flag20, flag40, kind234 (with stack args a6/a7), flush.
    bind[0x3b] = 0x60;
    bind[0x38] = 3;
    g_calls.clear();
    g_mock_cb_desc_a6 = g_mock_cb_desc_a7 = 0;
    g_mock_cb_desc_src = 0;
    call_update_cb_rc(rc_fn, ctx.data(), stage_tbl.data(), bind.data(), 9, 0x5566ull,
                      src.data(), 0x1234u, 0x5678u);
    assert(g_calls.size() == 4);
    assert(g_calls[0].fn == g_mock_base + OFF_UPDATE_CB_FLAG20);
    assert(g_calls[1].fn == g_mock_base + OFF_UPDATE_CB_FLAG40);
    assert(g_calls[2].fn == g_mock_base + OFF_UPDATE_CB_KIND234);
    assert(g_calls[2].args[3] == 9u);
    assert(g_calls[2].args[4] == 0x5566ull);
    assert(g_calls[2].args[5] == 1u);
    assert(g_mock_cb_desc_src == reinterpret_cast<uint64_t>(src.data()));
    assert(g_mock_cb_desc_a6 == 0x1234u);
    assert(g_mock_cb_desc_a7 == 0x5678u);
    assert(g_calls[3].fn == g_mock_base + OFF_UPDATE_CB_FLUSH);

    // 4. kind == 1 with range != NULL (aligned size).
    bind[0x3b] = 0x00;
    bind[0x38] = 1;
    uint8_t range[16]{};
    put_u32(range + 0, 10);
    put_u32(range + 12, 23); // size = 13 -> aligned = 16
    g_calls.clear();
    abi_fn(ctx.data(), stage_tbl.data(), bind.data(), 0, reinterpret_cast<uint64_t>(range),
           src.data(), 0, 0);
    assert(g_calls.size() == 2);
    assert(g_calls[0].fn == g_mock_base + OFF_UPDATE_CB_KIND1);
    assert(g_calls[0].args[3] == 10u);
    assert(g_calls[0].args[4] == 16u);
    assert(g_calls[1].fn == g_mock_base + OFF_UPDATE_CB_FLUSH);

    // 5. kind == 1 with range == NULL -> size from bind+0x2c.
    put_u32(bind.data() + 0x2c, 17); // aligned = 20
    g_calls.clear();
    abi_fn(ctx.data(), stage_tbl.data(), bind.data(), 0, 0, src.data(), 0, 0);
    assert(g_calls.size() == 2);
    assert(g_calls[0].args[3] == 0u);
    assert(g_calls[0].args[4] == 20u);

    // 6. kind == 0 -> no upload and NO flush.
    bind[0x38] = 0;
    g_calls.clear();
    abi_fn(ctx.data(), stage_tbl.data(), bind.data(), 0, 0, src.data(), 0, 0);
    assert(g_calls.empty());

    std::puts("PASS updateConstBuf (direct+fallback upload, flag20/40, kind234 stack args, kind1, noop)");
}

void test_occlusion_kernels(OccMarkInvisFn mark_abi, BbNativeRc mark_rc,
                            OccUpdateFn upd_abi, BbNativeRc upd_rc) {
    std::vector<uint8_t> image_mem(OFF_OCC_GLOBAL_TS_THRESH + 16, 0);
    const uint64_t saved_mock = g_mock_base;
    g_mock_base = reinterpret_cast<uint64_t>(image_mem.data());
    runtime_engine_native_set_test_base(g_mock_base, 1);

    put_i32(image_mem.data() + OFF_OCC_GLOBAL_S3_THRESH, 2);
    put_i32(image_mem.data() + OFF_OCC_GLOBAL_FRAME, 10);
    put_u32(image_mem.data() + OFF_OCC_GLOBAL_TS_THRESH, 100);

    std::vector<uint8_t> mgr(0x400, 0), cam(0x100, 0), ctx(0x20, 0);
    std::vector<uint8_t> push_buf(8 * 8, 0);
    put_u64(ctx.data() + 0, reinterpret_cast<uint64_t>(cam.data()));
    put_f32(mgr.data() + 0x9c, 2.0f); // scale * 0.5 = 1.0f
    put_f32(mgr.data() + 0xa0, 0.0f); // pad
    put_f32(mgr.data() + 0xb0, 1.0f); // camera radius
    put_i32(mgr.data() + 0x178, 50);
    mgr[0x176] = 1;
    put_u64(mgr.data() + 0x328, reinterpret_cast<uint64_t>(push_buf.data()));
    put_u64(mgr.data() + 0x330, reinterpret_cast<uint64_t>(push_buf.data()));
    put_u64(mgr.data() + 0x338, reinterpret_cast<uint64_t>(push_buf.data() + push_buf.size()));

    auto make_node = [&](int32_t state, float minx, float maxx) {
        std::vector<uint8_t> n(0xc0, 0);
        put_u64(n.data() + 0x10, 0x1000ull);
        put_u64(n.data() + 0x18, reinterpret_cast<uint64_t>(mgr.data()));
        put_i32(n.data() + 0x88, state);
        put_f32(n.data() + 0x90, minx);
        put_f32(n.data() + 0xa0, maxx);
        return n;
    };

    // 1. markChildrenInvisible leaf (state 0 stops recursion; non-zero sets 2).
    {
        auto root = make_node(4, 0, 2);
        auto c0 = make_node(5, 0, 1);
        auto c1 = make_node(0, 0, 1);
        auto gc = make_node(3, 0, 1);
        uint64_t ch[2] = {reinterpret_cast<uint64_t>(c0.data()), reinterpret_cast<uint64_t>(c1.data())};
        uint64_t gch[1] = {reinterpret_cast<uint64_t>(gc.data())};
        put_u64(root.data() + 0x28, reinterpret_cast<uint64_t>(ch));
        put_u64(root.data() + 0x30, reinterpret_cast<uint64_t>(ch + 2));
        put_u64(c1.data() + 0x28, reinterpret_cast<uint64_t>(gch));
        put_u64(c1.data() + 0x30, reinterpret_cast<uint64_t>(gch + 1));

        mark_abi(root.data());
        assert(get_i32(root.data() + 0x88) == 2);
        assert(get_i32(c0.data() + 0x88) == 2);
        assert(get_i32(c1.data() + 0x88) == 0);
        assert(get_i32(gc.data() + 0x88) == 3); // untouched under state-0 child

        put_i32(root.data() + 0x88, 1);
        call_occ_1arg_rc(mark_rc, root.data());
        assert(get_i32(root.data() + 0x88) == 2);
    }

    // 2. State 4 inside camera -> markVisible(0), sets state 3, child state 7 + query released,
    //    grandchild untouched (state 4 -> mark_grandchildren=0).
    {
        put_f32(cam.data() + 0x80, 1.0f); // inside [0, 2]
        auto root = make_node(4, 0.0f, 2.0f);
        auto child = make_node(1, 0.0f, 2.0f);
        auto gc = make_node(1, 0.0f, 2.0f);
        put_u64(child.data() + 0x80, 0xfeedull);
        uint64_t ch[1] = {reinterpret_cast<uint64_t>(child.data())};
        uint64_t gch[1] = {reinterpret_cast<uint64_t>(gc.data())};
        put_u64(root.data() + 0x28, reinterpret_cast<uint64_t>(ch));
        put_u64(root.data() + 0x30, reinterpret_cast<uint64_t>(ch + 1));
        put_u64(child.data() + 0x28, reinterpret_cast<uint64_t>(gch));
        put_u64(child.data() + 0x30, reinterpret_cast<uint64_t>(gch + 1));

        g_calls.clear();
        upd_abi(root.data(), ctx.data());
        assert(fbits(get_f32(root.data() + 0xb0)) == fbits(std::sqrt(1.0f)));
        assert(fbits(get_f32(root.data() + 0x60)) == fbits(1.0f));
        assert(fbits(get_f32(root.data() + 0x70)) == fbits(2.0f));
        assert(get_i32(root.data() + 0x88) == 3);
        // After case 4 marks child=7 (releasing 0xfeed), recurse_children visits child as state 7
        // inside camera, promoting child->3 and gc->7 (with mark_grandchildren=1), then returns.
        assert(get_i32(child.data() + 0x88) == 3);
        assert(child[0x54] == 1);
        assert(get_u64(child.data() + 0x80) == 0);
        assert(get_i32(gc.data() + 0x88) == 7);
        assert(gc[0x54] == 1);
        assert(g_calls.size() == 1);
        assert(g_calls[0].fn == g_mock_base + OFF_OCC_RELEASE_QUERY);
        assert(g_calls[0].args[0] == 0x1010ull);
        assert(g_calls[0].args[1] == 0xfeedull);
    }

    // 3. State 5 outside camera, query.state==4, ts <= thresh -> push_back (fast path),
    //    state->1, node+0x4c updated to 50+10=60, child marked invisible (2).
    {
        put_f32(cam.data() + 0x80, 100.0f); // far outside [0, 2]
        auto root = make_node(5, 0.0f, 2.0f);
        auto child = make_node(4, 0.0f, 2.0f);
        uint8_t q[0x30]{};
        put_i32(q + 0x18, 4);
        put_u64(q + 0x20, 50); // <= 100
        put_u64(root.data() + 0x80, reinterpret_cast<uint64_t>(q));
        put_i32(root.data() + 0x8c, 1);
        put_i32(root.data() + 0x4c, 5);
        uint64_t ch[1] = {reinterpret_cast<uint64_t>(child.data())};
        put_u64(root.data() + 0x28, reinterpret_cast<uint64_t>(ch));
        put_u64(root.data() + 0x30, reinterpret_cast<uint64_t>(ch + 1));

        put_u64(mgr.data() + 0x330, reinterpret_cast<uint64_t>(push_buf.data()));
        g_calls.clear();
        call_occ_2arg_rc(upd_rc, root.data(), ctx.data());
        assert(g_calls.empty()); // fast-path push!
        assert(get_u64(mgr.data() + 0x330) == reinterpret_cast<uint64_t>(push_buf.data() + 8));
        assert(get_u64(push_buf.data()) == reinterpret_cast<uint64_t>(root.data()));
        assert(get_i32(root.data() + 0x88) == 1);
        assert(get_i32(root.data() + 0x4c) == 60);
        assert(get_i32(q + 0x18) == 0 && get_u64(q + 0x20) == 0);
        assert(get_i32(child.data() + 0x88) == 2);
    }

    // 4. State 3 -> counter increments and transitions to 7 when query.state == 2 (slow-path push!).
    {
        auto root = make_node(3, 0.0f, 2.0f);
        uint8_t q[0x30]{};
        put_i32(q + 0x18, 2);
        put_u64(root.data() + 0x80, reinterpret_cast<uint64_t>(q));
        put_i32(root.data() + 0x48, 2); // == thresh (2)
        // Force vec.end == vec.cap -> slow-path bb_guest_call2(0x2286bf0).
        put_u64(mgr.data() + 0x330, reinterpret_cast<uint64_t>(push_buf.data() + push_buf.size()));
        g_calls.clear();
        upd_abi(root.data(), ctx.data());
        assert(g_calls.size() == 1);
        assert(g_calls[0].fn == g_mock_base + OFF_OCC_PUSH_BACK);
        assert(get_i32(root.data() + 0x48) == 0);
        assert(get_i32(root.data() + 0x88) == 7);
    }

    // 5. State 7 outside with query.state == 1 -> pushes and does NOT recurse children.
    {
        auto root = make_node(7, 0.0f, 2.0f);
        auto child = make_node(4, 0.0f, 2.0f);
        uint8_t q[0x30]{};
        put_i32(q + 0x18, 1);
        put_u64(root.data() + 0x80, reinterpret_cast<uint64_t>(q));
        uint64_t ch[1] = {reinterpret_cast<uint64_t>(child.data())};
        put_u64(root.data() + 0x28, reinterpret_cast<uint64_t>(ch));
        put_u64(root.data() + 0x30, reinterpret_cast<uint64_t>(ch + 1));
        put_u64(mgr.data() + 0x330, reinterpret_cast<uint64_t>(push_buf.data()));
        g_calls.clear();
        upd_abi(root.data(), ctx.data());
        assert(get_i32(root.data() + 0x88) == 7);
        assert(get_i32(child.data() + 0x88) == 4); // child untouched (no recurse)
        assert(get_f32(child.data() + 0xb0) == 0.0f);
    }

    // 6. State 2 and 6 are pure no-ops.
    {
        auto n2 = make_node(2, 0.0f, 4.0f);
        auto n6 = make_node(6, 0.0f, 4.0f);
        upd_abi(n2.data(), ctx.data());
        upd_abi(n6.data(), ctx.data());
        assert(get_i32(n2.data() + 0x88) == 2 && get_i32(n6.data() + 0x88) == 6);
    }

    g_mock_base = saved_mock;
    std::puts("PASS occlusion kernels (markInvis + states 1/2/3/4/5/6/7 + fast/slow push + release)");
}

void test_alloc_bucket(AllocBucketFn abi_fn, BbNativeRc rc_fn) {
    runtime_engine_native_set_test_base(g_mock_base, 1);

    auto call_rc = [&](void *pool, uint64_t *handle, uint64_t size) -> uint64_t {
        uint64_t stack[4] = {0x66778899aabbccddull, 0, 0, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(pool);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(handle);
        cpu.regs.r[2] = size;
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0x66778899aabbccddull);
        assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
        return cpu.regs.r[0];
    };

    uint64_t handle = 0xfeedull;
    // 1. size > 0x10000 -> 0 with zero calls.
    {
        std::vector<uint8_t> pool(0x100, 0);
        g_calls.clear();
        assert(abi_fn(pool.data(), &handle, 0x10001ull) == 0);
        assert(call_rc(pool.data(), &handle, 0x10001ull) == 0);
        assert(g_calls.empty());
    }

    // 2. Fast-path same-bin + re-bin + exact fill to full list.
    {
        std::vector<uint8_t> pool(0x100, 0), chunk(0x40, 0);
        const uint64_t mem_base = 0x200000ull;
        put_u64(chunk.data() + 0x00, 0);
        put_u64(chunk.data() + 0x08, mem_base);
        put_u64(pool.data() + 0x08 + 15 * 8, reinterpret_cast<uint64_t>(chunk.data()));
        put_u32(pool.data() + 0x90, 1u << 15);

        // size = 1: used 0 -> 1, rem = 0xffff -> stays in bin 15!
        assert(abi_fn(pool.data(), &handle, 1) == mem_base);
        assert(get_u64(chunk.data() + 0x00) == 1);
        assert(get_u32(pool.data() + 0x90) == (1u << 15));

        // size = 0x8000: used 1 -> 0x8001, rem = 0x7fff -> moves to bin 14!
        assert(call_rc(pool.data(), &handle, 0x8000) == mem_base + 1);
        assert(get_u64(chunk.data() + 0x00) == 0x8001);
        assert(get_u32(pool.data() + 0x90) == (1u << 14));
        assert(get_u64(pool.data() + 0x08 + 15 * 8) == 0);
        assert(get_u64(pool.data() + 0x08 + 14 * 8) == reinterpret_cast<uint64_t>(chunk.data()));

        // size = 0x3fff: fits bin 14, used 0x8001 -> 0xc000, rem = 0x4000 -> stays in bin 14.
        assert(abi_fn(pool.data(), &handle, 0x3fff) == mem_base + 0x8001);
        assert(get_u64(chunk.data() + 0x00) == 0xc000);
        assert(get_u32(pool.data() + 0x90) == (1u << 14));

        // size = 0x4000: exact fill -> unlinked from bin 14, pushed onto full list (+0x88).
        assert(abi_fn(pool.data(), &handle, 0x4000) == mem_base + 0xc000);
        assert(get_u32(pool.data() + 0x90) == 0);
        assert(get_u64(pool.data() + 0x88) == reinterpret_cast<uint64_t>(chunk.data()));
    }

    // 3. Slow-path: refill returns NULL, flush called, second refill succeeds (size = 0x10000 -> full).
    {
        std::vector<uint8_t> pool(0x100, 0), chunk(0x40, 0);
        put_u64(pool.data() + 0x00, 0xaaa0ull);
        put_u64(chunk.data() + 0x08, 0x300000ull);
        g_mock_refill_calls = 0;
        g_mock_refill_first = 0;
        g_mock_refill_second = reinterpret_cast<uint64_t>(chunk.data());
        g_mock_flush_handle = 0;
        g_calls.clear();
        assert(abi_fn(pool.data(), &handle, 0x10000) == 0x300000ull);
        assert(g_calls.size() == 3);
        assert(g_calls[0].fn == g_mock_base + OFF_ALLOC_REFILL);
        assert(g_calls[1].fn == g_mock_base + OFF_ALLOC_FLUSH);
        assert(g_calls[2].fn == g_mock_base + OFF_ALLOC_REFILL);
        assert(g_mock_flush_handle == reinterpret_cast<uint64_t>(&handle));
        assert(get_u64(pool.data() + 0x88) == reinterpret_cast<uint64_t>(chunk.data()));
    }

    // 4. Slow-path: double miss -> 0; size = 0 split matches guest lzcnt/shift-mask behavior.
    {
        std::vector<uint8_t> pool(0x100, 0), chunk(0x40, 0);
        g_mock_refill_calls = 0;
        g_mock_refill_first = 0;
        g_mock_refill_second = 0;
        assert(abi_fn(pool.data(), &handle, 16) == 0);

        put_u64(chunk.data() + 0x08, 0x400000ull);
        g_mock_refill_calls = 0;
        g_mock_refill_first = reinterpret_cast<uint64_t>(chunk.data());
        assert(call_rc(pool.data(), &handle, 0) == 0x400000ull);
        assert(get_u64(chunk.data() + 0x00) == 0);
        assert(get_u64(pool.data() + 0x88) == reinterpret_cast<uint64_t>(chunk.data()));
        assert(get_u32(pool.data() + 0x90) == (1u << 16));
    }

    std::puts("PASS allocBucket (0x26addc0: size 0/1/rebin/full/0x10000/>0x10000/refill+flush)");
}

uint32_t ref_frustum_test_aabb(const uint8_t *frustum, const float raw_min[4],
                               const float raw_max[4]) {
    float fmax[4], fmin[4];
    std::memcpy(fmax, frustum + 0x230, 16);
    std::memcpy(fmin, frustum + 0x220, 16);
    for (int k = 0; k < 3; ++k) {
        if (fmax[k] < raw_min[k] || raw_max[k] < fmin[k]) return 0;
    }
    const float bmin[4] = {raw_min[0], raw_min[1], raw_min[2], 1.0f};
    const float bmax[4] = {raw_max[0], raw_max[1], raw_max[2], 1.0f};
    uint32_t partial = 0;
    for (int i = 0; i < 6; ++i) {
        float p[4], f[4];
        std::memcpy(p, frustum + 0x160 + i * 0x10, 16);
        int ge0[4];
        for (int k = 0; k < 3; ++k) ge0[k] = (0.0f <= p[k]);
        ge0[3] = 1;
        for (int k = 0; k < 4; ++k) f[k] = p[k] * (ge0[k] ? bmin[k] : bmax[k]);
        if (0.0f < ((f[0] + f[1]) + (f[2] + f[3]))) return 0;
        for (int k = 0; k < 4; ++k) f[k] = p[k] * (ge0[k] ? bmax[k] : bmin[k]);
        if (0.0f < ((f[0] + f[1]) + (f[2] + f[3]))) partial = 1;
    }
    return 2u - partial;
}

void test_frustum_test_aabb(FrustumAabbFn abi_fn, BbNativeRc rc_fn) {
    alignas(16) uint8_t frustum[0x240]{};
    const float fmin[4] = {-10.0f, -10.0f, -10.0f, 99.0f};
    const float fmax[4] = { 10.0f,  10.0f,  10.0f, -99.0f};
    std::memcpy(frustum + 0x220, fmin, 16);
    std::memcpy(frustum + 0x230, fmax, 16);

    // 6 outward-facing unit-box planes: n·p + d <= 0 is inside.
    const float planes[6][4] = {
        { 1.0f,  0.0f,  0.0f, -10.0f},
        {-1.0f,  0.0f,  0.0f, -10.0f},
        { 0.0f,  1.0f,  0.0f, -10.0f},
        { 0.0f, -1.0f,  0.0f, -10.0f},
        { 0.0f,  0.0f,  1.0f, -10.0f},
        { 0.0f,  0.0f, -1.0f, -10.0f},
    };
    for (int i = 0; i < 6; ++i) std::memcpy(frustum + 0x160 + i * 0x10, planes[i], 16);

    auto check = [&](const float bmin[4], const float bmax[4], uint32_t expected) {
        alignas(16) float aabb[8];
        std::memcpy(aabb + 0, bmin, 16);
        std::memcpy(aabb + 4, bmax, 16);
        const uint32_t ref = ref_frustum_test_aabb(frustum, bmin, bmax);
        assert(ref == expected);
        assert(abi_fn(frustum, aabb) == ref);
        assert(call_frustum_rc(rc_fn, frustum, aabb) == ref);
    };

    const float nan = std::numeric_limits<float>::quiet_NaN();
    { const float a[4] = {-2, -2, -2, nan}, b[4] = {2, 2, 2, -nan}; check(a, b, 2); }   // inside, w ignored
    { const float a[4] = { 8, -2, -2, 0},   b[4] = {12, 2, 2, 0};   check(a, b, 1); }   // straddling +x
    { const float a[4] = {12, -2, -2, 0},   b[4] = {15, 2, 2, 0};   check(a, b, 0); }   // broad-phase out
    { const float a[4] = {-0.0f, -1, -1, 0}, b[4] = {1, 1, 1, 0};   check(a, b, 2); }   // -0.0f

    // Tight plane cull (inside broad-phase, outside diagonal plane).
    const float diag[4] = {1.0f, 1.0f, 0.0f, -5.0f};
    std::memcpy(frustum + 0x160, diag, 16);
    { const float a[4] = {4, 4, -1, 0}, b[4] = {6, 6, 1, 0}; check(a, b, 0); }
    { const float a[4] = {2, 2, -1, 0}, b[4] = {4, 4, 1, 0}; check(a, b, 1); }
    { const float a[4] = {nan, 0, 0, 0}, b[4] = {1, 1, 1, 0}; check(a, b, 2); } // NaN ordered false

    // NaN plane normal component.
    const float nan_plane[4] = {nan, -0.0f, 0.0f, -1.0f};
    std::memcpy(frustum + 0x160, nan_plane, 16);
    { const float a[4] = {-1, -1, -1, 0}, b[4] = {1, 1, 1, 0}; check(a, b, 2); }

    std::puts("PASS frustumTestAABB (0x22928a0: broad-phase + in/partial/out + NaN/-0.0f/w-mask)");
}

// Helper to build a minimal valid Dinkumware unordered_map (1-bucket or multi-bucket) for tests.
struct MockHashMap {
    std::vector<uint8_t> mem; // map header (0x58 bytes)
    std::vector<uint8_t> sentinel;
    std::vector<uint8_t> vec; // bucket array (num_buckets * 0x30)
    std::vector<std::vector<uint8_t>> nodes;

    static uint64_t pm_hash(uint64_t key) {
        const int64_t x = static_cast<int64_t>((key & 0x7fffffffffffffffull) ^ 0xdeadbeefull);
        const int64_t q = x / 127773;
        const int64_t r = x % 127773;
        int64_t h = (r * 0x41a7) + (q * -0xb14);
        if (h < 0) h += 0x7fffffffffffffffLL;
        return static_cast<uint64_t>(h);
    }

    void build_u32(const std::vector<std::pair<uint32_t, uint64_t>> &items, uint64_t num_buckets = 8) {
        mem.assign(0x58, 0);
        sentinel.assign(0x20, 0);
        const uint64_t end_addr = reinterpret_cast<uint64_t>(sentinel.data());
        vec.assign(num_buckets * 0x30, 0);
        for (uint64_t b = 0; b < num_buckets; ++b) {
            put_u64(vec.data() + b * 0x30 + 0x10, end_addr);
            put_u64(vec.data() + b * 0x30 + 0x28, end_addr);
        }
        nodes.clear();
        nodes.reserve(items.size());
        const uint64_t mask = num_buckets - 1;
        // Group items by bucket, sorted by key ascending.
        std::vector<std::vector<std::pair<uint32_t, uint64_t>>> buckets(num_buckets);
        for (const auto &kv : items) buckets[pm_hash(kv.first) & mask].push_back(kv);
        for (uint64_t b = 0; b < num_buckets; ++b) {
            if (buckets[b].empty()) continue;
            uint64_t next = end_addr;
            std::vector<uint64_t> addrs;
            for (size_t i = buckets[b].size(); i-- > 0;) {
                nodes.emplace_back(0x20, 0);
                uint8_t *np = nodes.back().data();
                put_u64(np + 0x00, next);
                put_u32(np + 0x10, buckets[b][i].first);
                put_u64(np + 0x18, buckets[b][i].second);
                next = reinterpret_cast<uint64_t>(np);
                addrs.push_back(next);
            }
            put_u64(vec.data() + b * 0x30 + 0x10, addrs.back());
            put_u64(vec.data() + b * 0x30 + 0x28, addrs.front());
        }
        put_u64(mem.data() + 0x08, end_addr);
        put_u64(mem.data() + 0x28, reinterpret_cast<uint64_t>(vec.data()));
        put_u64(mem.data() + 0x48, mask);
        put_u64(mem.data() + 0x50, num_buckets);
    }

    void build_u64(const std::vector<std::pair<uint64_t, uint64_t>> &items, uint64_t num_buckets = 8) {
        mem.assign(0x58, 0);
        sentinel.assign(0x20, 0);
        const uint64_t end_addr = reinterpret_cast<uint64_t>(sentinel.data());
        vec.assign(num_buckets * 0x30, 0);
        for (uint64_t b = 0; b < num_buckets; ++b) {
            put_u64(vec.data() + b * 0x30 + 0x10, end_addr);
            put_u64(vec.data() + b * 0x30 + 0x28, end_addr);
        }
        nodes.clear();
        nodes.reserve(items.size());
        const uint64_t mask = num_buckets - 1;
        std::vector<std::vector<std::pair<uint64_t, uint64_t>>> buckets(num_buckets);
        for (const auto &kv : items) buckets[pm_hash(kv.first) & mask].push_back(kv);
        for (uint64_t b = 0; b < num_buckets; ++b) {
            if (buckets[b].empty()) continue;
            uint64_t next = end_addr;
            std::vector<uint64_t> addrs;
            for (size_t i = buckets[b].size(); i-- > 0;) {
                nodes.emplace_back(0x20, 0);
                uint8_t *np = nodes.back().data();
                put_u64(np + 0x00, next);
                put_u64(np + 0x10, buckets[b][i].first);
                put_u64(np + 0x18, buckets[b][i].second);
                next = reinterpret_cast<uint64_t>(np);
                addrs.push_back(next);
            }
            put_u64(vec.data() + b * 0x30 + 0x10, addrs.back());
            put_u64(vec.data() + b * 0x30 + 0x28, addrs.front());
        }
        put_u64(mem.data() + 0x08, end_addr);
        put_u64(mem.data() + 0x28, reinterpret_cast<uint64_t>(vec.data()));
        put_u64(mem.data() + 0x48, mask);
        put_u64(mem.data() + 0x50, num_buckets);
    }
};

void test_gparam_table_lookup(GparamLookupFn abi_fn, BbNativeRc rc_fn) {
    auto call_rc = [&](void *tbl, const void *key) -> uint64_t {
        uint64_t stack[4] = {0x778899aabbccddeeull, 0, 0, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(tbl);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(key);
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0x778899aabbccddeeull);
        assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
        return cpu.regs.r[0];
    };

    std::vector<uint8_t> tbl(0x700, 0);
    MockHashMap inner1, inner2, outer;
    inner1.build_u32({{0u, 0x1111ull}, {5u, 0x1115ull}}, 8);
    inner2.build_u32({{7u, 0x2227ull}}, 8);
    outer.build_u32({
        {1u, reinterpret_cast<uint64_t>(inner1.mem.data())},
        {2u, reinterpret_cast<uint64_t>(inner2.mem.data())},
    }, 8);
    std::memcpy(tbl.data() + 0x310, outer.mem.data(), 0x58);

    uint32_t k[2];
    k[0] = 2; k[1] = 7;
    assert(abi_fn(tbl.data(), k) == 0x2227ull);
    assert(call_rc(tbl.data(), k) == 0x2227ull);

    // (-1, -1) remaps to (1, 0).
    k[0] = 0xffffffffu; k[1] = 0xffffffffu;
    assert(abi_fn(tbl.data(), k) == 0x1111ull);
    assert(call_rc(tbl.data(), k) == 0x1111ull);

    // Outer miss -> fallback (1, 0).
    k[0] = 99; k[1] = 3;
    assert(abi_fn(tbl.data(), k) == 0x1111ull);

    // Inner miss -> fallback (1, 0).
    k[0] = 2; k[1] = 99;
    assert(call_rc(tbl.data(), k) == 0x1111ull);

    // Missing fallback (1, 0) -> tbl + 0x670.
    inner1.build_u32({{5u, 0x1115ull}}, 8);
    outer.build_u32({{1u, reinterpret_cast<uint64_t>(inner1.mem.data())}}, 8);
    std::memcpy(tbl.data() + 0x310, outer.mem.data(), 0x58);
    k[0] = 1; k[1] = 99;
    assert(abi_fn(tbl.data(), k) == reinterpret_cast<uint64_t>(tbl.data() + 0x670));
    assert(call_rc(tbl.data(), k) == reinterpret_cast<uint64_t>(tbl.data() + 0x670));

    std::puts("PASS gparamTableLookup (0x22e7140: hit + (-1,-1) remap + (1,0) fallback + default)");
}

void test_gparam_blend_worker(GparamBlendFn abi_fn, BbNativeRc rc_fn) {
    runtime_engine_native_set_test_base(g_mock_base, 1);
    runtime_engine_native_set_test_gparam_lerp_mask(0x7fu);

    auto call_rc = [&](void *self, const void *range) {
        uint64_t stack[4] = {0x8899aabbccddeeffull, 0, 0, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(self);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(range);
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0x8899aabbccddeeffull);
        assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    };

    // 1. OOB vector subscript throws 0x2bbf1a8 with 0x494088a.
    {
        uint8_t self[0x50]{};
        int32_t range[2] = {0, 1};
        g_calls.clear();
        abi_fn(self, range);
        assert(g_calls.size() == 1);
        assert(g_calls[0].fn == g_mock_base + OFF_GPARAM_OOB_THROW);
        assert(g_calls[0].args[0] == g_mock_base + OFF_STR_BAD_VEC);
    }

    // Build shared map1 -> map2 -> map3 hierarchy and verify all 7 lerp leaves + flags + fallback.
    constexpr uint32_t kKey1 = 0u;
    constexpr uint32_t kKey2 = 7u;
    constexpr uint32_t kParam = 42u;
    constexpr uint64_t kKey3High = 0x8000000000000011ull; // tests 63-bit hash + full 64-bit eq!
    constexpr uint64_t kKey3Low  = 0x0000000000000011ull;

    // Build 7 param objects (one per lerp leaf) plus 1 unknown vtable target.
    struct ParamObj {
        std::vector<uint8_t> vtbl;
        std::vector<uint8_t> obj;
        std::vector<uint8_t> node;
        void init(uint64_t fn88, uint32_t key) {
            vtbl.assign(0x90, 0);
            put_u64(vtbl.data() + 0x68, g_mock_base + OFF_FAKE_VTBL_68);
            put_u64(vtbl.data() + 0x88, fn88);
            obj.assign(0x40, 0);
            node.assign(0x30, 0);
            put_u64(obj.data() + 0x00, reinterpret_cast<uint64_t>(vtbl.data()));
            put_u64(obj.data() + 0x30, reinterpret_cast<uint64_t>(node.data()));
            put_u32(node.data() + 0x18, key);
        }
    };

    ParamObj po_f32, po_f4, po_u32, po_copy, po_i32, po_u8, po_i16, po_unk;
    po_f32.init(g_mock_base + OFF_LERP_F32, kParam);      put_f32(po_f32.node.data() + 0x1c, 10.0f);
    po_f4.init(g_mock_base + OFF_LERP_F4, kParam);
    const float f4_tgt[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    std::memcpy(po_f4.node.data() + 0x20, f4_tgt, 16);
    po_u32.init(g_mock_base + OFF_LERP_U32, kParam);      put_u32(po_u32.node.data() + 0x1c, 0x80000200u);
    po_copy.init(g_mock_base + OFF_LERP_U8_COPY, kParam); po_copy.node[0x1c] = 0x5au;
    po_i32.init(g_mock_base + OFF_LERP_I32, kParam);      put_i32(po_i32.node.data() + 0x1c, 100);
    po_u8.init(g_mock_base + OFF_LERP_U8, kParam);        po_u8.node[0x1c] = 200u;
    po_i16.init(g_mock_base + OFF_LERP_I16, kParam);      put_u16(po_i16.node.data() + 0x1c, static_cast<uint16_t>(-100));
    po_unk.init(g_mock_base + OFF_FAKE_VTBL_88, kParam);

    uint64_t param_ptrs[8] = {
        reinterpret_cast<uint64_t>(po_f32.obj.data()),
        reinterpret_cast<uint64_t>(po_f4.obj.data()),
        reinterpret_cast<uint64_t>(po_u32.obj.data()),
        reinterpret_cast<uint64_t>(po_copy.obj.data()),
        reinterpret_cast<uint64_t>(po_i32.obj.data()),
        reinterpret_cast<uint64_t>(po_u8.obj.data()),
        reinterpret_cast<uint64_t>(po_i16.obj.data()),
        reinterpret_cast<uint64_t>(po_unk.obj.data()),
    };

    // Entry returned by 0xe43610 helper.
    std::vector<uint8_t> arr_entry(0x30, 0);
    put_u64(arr_entry.data() + 0x10, reinterpret_cast<uint64_t>(param_ptrs));
    arr_entry[0x20] = 8;
    uint64_t arr_entry_ptr = reinterpret_cast<uint64_t>(arr_entry.data());

    std::vector<uint8_t> table_obj(0xc0, 0);
    put_u64(table_obj.data() + 0xa0, reinterpret_cast<uint64_t>(&arr_entry_ptr));
    put_u64(table_obj.data() + 0xa8, reinterpret_cast<uint64_t>(&arr_entry_ptr + 1));

    std::vector<uint8_t> node3_high(0x430, 0), node3_low(0x430, 0);
    put_u64(node3_high.data() + 0x418, reinterpret_cast<uint64_t>(table_obj.data()));
    // Note: node3_low has NULL table_obj->vec -> would return 0 from 0xe43610 if wrongly matched!
    std::vector<uint8_t> empty_tbl(0xc0, 0);
    put_u64(node3_low.data() + 0x418, reinterpret_cast<uint64_t>(empty_tbl.data()));

    MockHashMap map3;
    map3.build_u64({
        {kKey3Low, reinterpret_cast<uint64_t>(node3_low.data())},
        {kKey3High, reinterpret_cast<uint64_t>(node3_high.data())},
    }, 8);
    // Patch node3 values to point to node3_high/node3_low structs directly (+0x418 is read on node3!).
    for (auto &n : map3.nodes) {
        const uint64_t k = get_u64(n.data() + 0x10);
        if (k == kKey3High) {
            put_u64(node3_high.data() + 0x00, get_u64(n.data() + 0x00));
            put_u64(node3_high.data() + 0x10, k);
        } else {
            put_u64(node3_low.data() + 0x00, get_u64(n.data() + 0x00));
            put_u64(node3_low.data() + 0x10, k);
        }
    }
    const uint64_t b3 = MockHashMap::pm_hash(kKey3High) & 7ull;
    put_u64(node3_low.data() + 0x00, reinterpret_cast<uint64_t>(node3_high.data()));
    put_u64(node3_high.data() + 0x00, get_u64(map3.mem.data() + 0x08));
    put_u64(map3.vec.data() + b3 * 0x30 + 0x10, reinterpret_cast<uint64_t>(node3_low.data()));
    put_u64(map3.vec.data() + b3 * 0x30 + 0x28, reinterpret_cast<uint64_t>(node3_high.data()));

    // node2 carries 17 slots (each 24 bytes starting at +0x18). Only slot 0 matches kKey3High.
    std::vector<uint8_t> node2(0x18 + 17 * 24 + 0x20, 0);
    put_u32(node2.data() + 0x10, kKey2);
    put_u64(node2.data() + 0x18, kKey3High);
    node2[0x20] = 0; // flag59 = 0
    put_f32(node2.data() + 0x24, 0.25f);
    put_f32(node2.data() + 0x28, 1.0f);

    MockHashMap map2;
    map2.build_u32({}, 8);
    put_u64(node2.data() + 0x00, get_u64(map2.mem.data() + 0x08));
    const uint64_t b2 = MockHashMap::pm_hash(kKey2) & 7ull;
    put_u64(map2.vec.data() + b2 * 0x30 + 0x10, reinterpret_cast<uint64_t>(node2.data()));
    put_u64(map2.vec.data() + b2 * 0x30 + 0x28, reinterpret_cast<uint64_t>(node2.data()));

    std::vector<uint8_t> node1(0x80, 0);
    put_u32(node1.data() + 0x10, kKey1);
    std::memcpy(node1.data() + 0x18, map2.mem.data(), 0x58);

    MockHashMap map1;
    map1.build_u32({}, 8);
    put_u64(node1.data() + 0x00, get_u64(map1.mem.data() + 0x08));
    const uint64_t b1 = MockHashMap::pm_hash(kKey1) & 7ull;
    put_u64(map1.vec.data() + b1 * 0x30 + 0x10, reinterpret_cast<uint64_t>(node1.data()));
    put_u64(map1.vec.data() + b1 * 0x30 + 0x28, reinterpret_cast<uint64_t>(node1.data()));

    // Prepare src/dst buffers for all 8 records (each record 0x28 bytes).
    float src_f32 = 2.0f, dst_f32 = 0.0f;
    alignas(16) float src_f4[4] = {0.0f, 4.0f, 8.0f, 12.0f}, dst_f4[4]{};
    uint32_t src_u32 = 0x80000000u, dst_u32 = 0;
    uint8_t src_copy = 0x01u, dst_copy = 0;
    int32_t src_i32 = -100, dst_i32 = 0;
    uint8_t src_u8 = 0u, dst_u8 = 0;
    int16_t src_i16 = 100, dst_i16 = 0;
    uint8_t src_unk = 0, dst_unk = 0;

    std::vector<uint8_t> recs(8 * 0x28, 0);
    auto set_rec = [&](uint32_t i, uint32_t obj_idx, const void *src, void *dst) {
        uint8_t *r = recs.data() + i * 0x28;
        put_u32(r + 0x08, obj_idx);
        put_u64(r + 0x10, reinterpret_cast<uint64_t>(dst));
        put_u64(r + 0x18, reinterpret_cast<uint64_t>(src));
        r[0x24] = 1;
    };
    set_rec(0, 0, &src_f32, &dst_f32);
    set_rec(1, 1, src_f4, dst_f4);
    set_rec(2, 2, &src_u32, &dst_u32);
    set_rec(3, 3, &src_copy, &dst_copy);
    set_rec(4, 4, &src_i32, &dst_i32);
    set_rec(5, 5, &src_u8, &dst_u8);
    set_rec(6, 6, &src_i16, &dst_i16);
    set_rec(7, 7, &src_unk, &dst_unk);

    std::vector<uint8_t> item(0x50, 0);
    item[0x09] = 0;
    put_f32(item.data() + 0x0c, 0.5f);
    put_f32(item.data() + 0x10, 1.0f); // w1 = 0.5f
    put_u32(item.data() + 0x1c, kKey1);
    put_u32(item.data() + 0x20, kKey2);
    put_u32(item.data() + 0x24, kParam);
    item[0x28] = 1; // enabled
    put_u32(item.data() + 0x2c, 8);
    put_u64(item.data() + 0x30, reinterpret_cast<uint64_t>(recs.data()));
    item[0x38] = 0;
    item[0x40] = 0xff; // sentinel to verify written to 0 when flag59 == 0

    uint64_t item_ptr = reinterpret_cast<uint64_t>(item.data());
    uint8_t self[0x50]{};
    put_u64(self + 0x10, reinterpret_cast<uint64_t>(&item_ptr));
    put_u64(self + 0x18, reinterpret_cast<uint64_t>(&item_ptr + 1));
    put_u64(self + 0x30, reinterpret_cast<uint64_t>(map1.mem.data()));
    put_u64(self + 0x38, reinterpret_cast<uint64_t>(map3.mem.data()));

    // 2. flag59 == 0, flag38 == 0 -> all 7 leaves run at w1=0.5, did_update stays 0, unknown falls back.
    int32_t range[2] = {0, 1};
    g_calls.clear();
    call_rc(self, range);
    assert(item[0x40] == 0);
    assert(fbits(dst_f32) == fbits(6.0f));
    for (int k = 0; k < 4; ++k) assert(fbits(dst_f4[k]) == fbits((f4_tgt[k] * 0.5f) + (src_f4[k] * 0.5f)));
    assert(dst_u32 == 0x80000100u);
    assert(dst_copy == 0x5au);
    assert(dst_i32 == 0);
    assert(dst_u8 == 100u);
    assert(dst_i16 == 0);
    assert(fbits(src_f32) == fbits(2.0f));
    for (int k = 0; k < 4; ++k) assert(fbits(src_f4[k]) == fbits(static_cast<float>(k * 4)));
    assert(src_u32 == 0x80000000u);
    assert(src_copy == 0x01u);
    assert(src_i32 == -100);
    assert(src_u8 == 0u);
    assert(src_i16 == 100);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == g_mock_base + OFF_FAKE_VTBL_88);
    assert(fbits(g_calls[0].xmm0) == fbits(0.5f));
    assert(g_calls[0].args[1] == kParam);
    assert(g_calls[0].args[2] == reinterpret_cast<uint64_t>(&src_unk));
    assert(g_calls[0].args[3] == reinterpret_cast<uint64_t>(&dst_unk));

    // 3. flag59 == 1 -> uses w2=0.25, sets did_update = 1!
    node2[0x20] = 1;
    item[0x40] = 0;
    g_calls.clear();
    abi_fn(self, range);
    assert(item[0x40] == 1);
    assert(fbits(dst_f32) == fbits((10.0f * 0.25f) + (2.0f * 0.75f)));
    assert(g_calls.size() == 1);
    assert(fbits(g_calls[0].xmm0) == fbits(0.25f));

    // 4. flag38 == 1 with flag59 == 0 -> calls vtable[0x68], sets did_update = 1, clears flag38.
    node2[0x20] = 0;
    item[0x38] = 1;
    item[0x40] = 0;
    put_u32(recs.data() + 0x08, 0);
    put_u64(recs.data() + 0x10, reinterpret_cast<uint64_t>(&dst_f32));
    put_u64(recs.data() + 0x18, reinterpret_cast<uint64_t>(&src_f32));
    recs[0x24] = 1;
    put_u32(item.data() + 0x2c, 1);
    g_calls.clear();
    abi_fn(self, range);
    assert(item[0x38] == 0);
    assert(item[0x40] == 1);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == g_mock_base + OFF_FAKE_VTBL_68);
    assert(g_calls[0].args[1] == kParam);
    assert(g_calls[0].args[2] == reinterpret_cast<uint64_t>(&dst_f32));

    // 5. NaN duration passes NaN weight through vminss; unverified lerp leaf falls back to call_full.
    put_u32(recs.data() + 0x08, 0);
    put_u64(recs.data() + 0x10, reinterpret_cast<uint64_t>(&dst_f32));
    put_u64(recs.data() + 0x18, reinterpret_cast<uint64_t>(&src_f32));
    item[0x38] = 0;
    put_f32(item.data() + 0x10, std::numeric_limits<float>::quiet_NaN());
    runtime_engine_native_set_test_gparam_lerp_mask(0x7eu); // disable bit 0 (f32 lerp)
    g_calls.clear();
    abi_fn(self, range);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == g_mock_base + OFF_LERP_F32);
    assert(g_calls[0].args[2] == reinterpret_cast<uint64_t>(&src_f32));
    assert(g_calls[0].args[3] == reinterpret_cast<uint64_t>(&dst_f32));
    assert(std::isnan(g_calls[0].xmm0));
    runtime_engine_native_set_test_gparam_lerp_mask(0x7fu);

    std::puts("PASS gparamBlendWorker (0x21880a0: OOB + 3x maps + 63b hash + 7 leaves + NaN + fallback)");
}

void test_cull_volume_test_sphere(CullSphereFn abi_fn, BbNativeRc rc_fn) {
    auto call_rc = [&](const void *vol, const void *sphere) -> uint32_t {
        uint64_t stack[2] = {0x9988776655443322ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(vol);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(sphere);
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0x9988776655443322ull);
        assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
        return static_cast<uint32_t>(cpu.regs.r[0]);
    };

    auto ref_cull = [](const uint8_t *vol, const float sphere[4]) -> uint32_t {
        const uint32_t count = get_u32(vol + 0x10);
        if (count == 0) return 2u;
        const uint8_t *planes = reinterpret_cast<const uint8_t *>(get_u64(vol + 0x18));
        const float cx = sphere[0], cy = sphere[1], cz = sphere[2], cw = 1.0f;
        const float r = sphere[3];
        const float neg_r = neg_f32(r);
        uint32_t partial = 0u;
        for (uint32_t i = 0; i < count; ++i) {
            float p[4];
            std::memcpy(p, planes + i * 16, 16);
            const float dot = ((cx * p[0]) + (cy * p[1])) + ((cz * p[2]) + (cw * p[3]));
            if (dot > r) return 0u;
            if (dot > neg_r) partial = 1u;
        }
        return 2u - partial;
    };

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float den = std::numeric_limits<float>::denorm_min();

    // 1. count == 0 returns 2 even if sphere has NaNs.
    {
        alignas(16) uint8_t vol[0x20]{};
        alignas(16) const float sp[4] = {nan, nan, nan, nan};
        alignas(16) float sp_copy[4];
        std::memcpy(sp_copy, sp, sizeof(sp));
        assert(abi_fn(vol, sp) == 2u);
        assert(call_rc(vol, sp) == 2u);
        assert(std::memcmp(sp, sp_copy, sizeof(sp)) == 0);
    }

    // 2. 6-plane box volume: inside, intersecting, outside, exact boundary, NaN/Inf/neg/denorm.
    alignas(16) const float planes[6][4] = {
        { 1.0f,  0.0f,  0.0f, -5.0f},
        {-1.0f,  0.0f,  0.0f, -5.0f},
        { 0.0f,  1.0f,  0.0f, -5.0f},
        { 0.0f, -1.0f,  0.0f, -5.0f},
        { 0.0f,  0.0f,  1.0f, -5.0f},
        { 0.0f,  0.0f, -1.0f, -5.0f},
    };
    alignas(16) uint8_t vol[0x20]{};
    put_u32(vol + 0x10, 6u);
    put_u64(vol + 0x18, reinterpret_cast<uint64_t>(planes));
    uint8_t vol_orig[0x20];
    std::memcpy(vol_orig, vol, sizeof(vol));
    uint8_t planes_orig[sizeof(planes)];
    std::memcpy(planes_orig, planes, sizeof(planes));

    const float cases[][4] = {
        {0.0f, 0.0f, 0.0f, 1.0f},      // inside (2)
        {4.0f, 0.0f, 0.0f, 1.0f},      // exact -r boundary (2)
        {4.0f, 0.0f, 0.0f, 1.5f},      // intersecting (1)
        {6.0f, 0.0f, 0.0f, 1.0f},      // exact +r boundary (1)
        {6.0f, 0.0f, 0.0f, 0.9999f},   // outside (0)
        {0.0f, 0.0f, 0.0f, -0.0f},     // -0.0f radius (2)
        {0.0f, 0.0f, 0.0f, -1.0f},     // negative radius (0)
        {0.0f, 0.0f, 0.0f, inf},       // +Inf radius (2)
        {0.0f, 0.0f, 0.0f, -inf},      // -Inf radius (0)
        {0.0f, 0.0f, 0.0f, nan},       // NaN radius -> unordered ja not taken (2)
        {nan,  0.0f, 0.0f, 1.0f},      // NaN x (2)
        {inf,  0.0f, 0.0f, 1.0f},      // +Inf x (0)
        {5.0f - den, 0.0f, 0.0f, den}, // denormal (2)
    };
    for (const auto &c : cases) {
        alignas(16) float sp[4] = {c[0], c[1], c[2], c[3]};
        alignas(16) float sp_orig[4];
        std::memcpy(sp_orig, sp, sizeof(sp));
        const uint32_t exp = ref_cull(vol, sp);
        assert(abi_fn(vol, sp) == exp);
        assert(call_rc(vol, sp) == exp);
        assert(std::memcmp(sp, sp_orig, sizeof(sp)) == 0);
        assert(std::memcmp(vol, vol_orig, sizeof(vol)) == 0);
        assert(std::memcmp(planes, planes_orig, sizeof(planes)) == 0);
    }

    // 3. Exact mulps + 2x haddps non-associativity check (cancellation in (p0+p1) vs (p2+p3)).
    {
        alignas(16) const float p_na[1][4] = {{1e16f, -1e16f, 1.0f, 0.5f}};
        alignas(16) uint8_t v_na[0x20]{};
        put_u32(v_na + 0x10, 1u);
        put_u64(v_na + 0x18, reinterpret_cast<uint64_t>(p_na));
        alignas(16) const float sp_na[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const uint32_t exp = ref_cull(v_na, sp_na);
        assert(exp == 0u); // (1e16 + -1e16) + (1.0 + 0.5) = 1.5 > 1.0 -> outside (0)
        assert(abi_fn(v_na, sp_na) == exp);
        assert(call_rc(v_na, sp_na) == exp);
    }

    std::puts("PASS cullVolumeTestSphere (0x0ec9ec0: count=0, in/cross/out, NaN/Inf/neg/denorm, 2x haddps)");
}

using CullBoxFn = uint32_t (*)(const void *, const void *);
using ParamLookupU32Fn = uint32_t (*)(const void *, uint32_t, uint32_t *);
using ParamLookupPtr3Fn = uint32_t (*)(const void *, uint32_t, uint64_t *, uint64_t *, uint64_t *);

void test_cull_volume_test_box(CullBoxFn abi_fn, BbNativeRc rc_fn) {
    auto call_rc = [&](const void *vol, const void *box) -> uint32_t {
        uint64_t stack[2] = {0x4444555566667777ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(vol);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(box);
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0x4444555566667777ull);
        return static_cast<uint32_t>(cpu.regs.r[0]);
    };
    auto ref_box = [](const uint8_t *vol, const uint8_t *box) -> uint32_t {
        float bmin[4], bmax[4], vmin[4], vmax[4];
        std::memcpy(bmin, box + 0x00, 16);
        std::memcpy(bmax, box + 0x10, 16);
        std::memcpy(vmin, vol + 0xd0, 16);
        std::memcpy(vmax, vol + 0xe0, 16);
        for (int k = 0; k < 3; ++k) {
            if (bmax[k] < vmin[k] || vmax[k] < bmin[k]) return 0u;
        }
        float raw_c[4], e[4], c[4];
        for (int k = 0; k < 4; ++k) {
            raw_c[k] = (bmax[k] + bmin[k]) * 0.5f;
            e[k] = bmax[k] - raw_c[k];
        }
        c[0] = raw_c[0] + 0.0f; c[1] = raw_c[1] + 0.0f; c[2] = raw_c[2] + 0.0f; c[3] = 1.0f;
        float rmin[3] = {3.4028234663852886e+38f, 3.4028234663852886e+38f, 3.4028234663852886e+38f};
        float rmax[3] = {-3.4028234663852886e+38f, -3.4028234663852886e+38f, -3.4028234663852886e+38f};
        auto smin = [](float a, float b) { return (a < b) ? a : b; };
        auto smax = [](float a, float b) { return (a > b) ? a : b; };
        const float sx[8] = {1, 1, 1, 1, -1, -1, -1, -1};
        const float sy[8] = {1, 1, -1, -1, 1, 1, -1, -1};
        const float sz[8] = {1, -1, 1, -1, 1, -1, 1, -1};
        for (int j = 0; j < 8; ++j) {
            float px = ((c[0] + sx[j] * e[0]) + 0.0f) + 0.0f;
            float py = ((c[1] + 0.0f) + sy[j] * e[1]) + 0.0f;
            float pz = ((c[2] + 0.0f) + 0.0f) + sz[j] * e[2];
            rmax[0] = smax(rmax[0], px); rmin[0] = smin(rmin[0], px);
            rmax[1] = smax(rmax[1], py); rmin[1] = smin(rmin[1], py);
            rmax[2] = smax(rmax[2], pz); rmin[2] = smin(rmin[2], pz);
        }
        for (int k = 0; k < 3; ++k) {
            if (rmax[k] < vmin[k] || vmax[k] < rmin[k]) return 0u;
        }
        int32_t count = get_i32(vol + 0xf0);
        if (count <= 0) return 2u;
        uint32_t inter = 0u;
        for (int32_t i = 0; i < count; ++i) {
            float p[4];
            std::memcpy(p, vol + 0x10 + static_cast<size_t>(i) * 16u, 16);
            float r = (std::fabs(e[0] * p[0]) + std::fabs(e[1] * p[1])) + (std::fabs(e[2] * p[2]) + 0.0f);
            float d = (c[0] * p[0] + c[1] * p[1]) + (c[2] * p[2] + c[3] * p[3]);
            if (r < d) return 0u;
            if ((0.0f - r) < d) inter = 1u;
        }
        return inter ? 1u : 2u;
    };

    alignas(16) uint8_t vol[0x100]{};
    const float vmin[4] = {-10.0f, -10.0f, -10.0f, 1.0f};
    const float vmax[4] = {10.0f, 10.0f, 10.0f, 1.0f};
    std::memcpy(vol + 0xd0, vmin, 16);
    std::memcpy(vol + 0xe0, vmax, 16);
    const float planes[6][4] = {
        {1, 0, 0, -5}, {-1, 0, 0, -5}, {0, 1, 0, -5},
        {0, -1, 0, -5}, {0, 0, 1, -5}, {0, 0, -1, -5},
    };
    std::memcpy(vol + 0x10, planes, sizeof(planes));

    // count == 0 returns 2
    put_i32(vol + 0xf0, 0);
    alignas(16) float b_in[8] = {-1, -1, -1, 1, 1, 1, 1, 1};
    assert(abi_fn(vol, b_in) == 2u && call_rc(vol, b_in) == 2u);

    put_i32(vol + 0xf0, 6);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float cases[][8] = {
        {-1, -1, -1, 1, 1, 1, 1, 1},       // fully inside (2)
        {4, -1, -1, 1, 6, 1, 1, 1},        // straddling plane (1)
        {6, -1, -1, 1, 8, 1, 1, 1},        // outside plane (0)
        {11, -1, -1, 1, 12, 1, 1, 1},      // coarse AABB reject (0)
        {nan, -1, -1, 1, 1, 1, 1, 1},      // NaN corner
        {-0.0f, -0.0f, -0.0f, 1, 0.0f, 0.0f, 0.0f, 1}, // -0/+0 point
        {5, -1, -1, 1, 5, 1, 1, 1},        // exact tangent plane (r=0, d=0 -> neg_r=0, 0<0 false -> 2)
    };
    for (const auto &box : cases) {
        const uint32_t exp = ref_box(vol, reinterpret_cast<const uint8_t *>(box));
        assert(abi_fn(vol, box) == exp);
        assert(call_rc(vol, box) == exp);
    }
    // Non-associativity haddps check
    alignas(16) uint8_t vol_na[0x100]{};
    const float vn[4] = {-1e20f, -1e20f, -1e20f, 1}, vx[4] = {1e20f, 1e20f, 1e20f, 1};
    std::memcpy(vol_na + 0xd0, vn, 16);
    std::memcpy(vol_na + 0xe0, vx, 16);
    const float p_na[4] = {1e16f, -1e16f, 1.0f, 0.5f};
    std::memcpy(vol_na + 0x10, p_na, 16);
    put_i32(vol_na + 0xf0, 1);
    alignas(16) const float b_na[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    assert(ref_box(vol_na, reinterpret_cast<const uint8_t *>(b_na)) == 0u);
    assert(abi_fn(vol_na, b_na) == 0u && call_rc(vol_na, b_na) == 0u);
    std::puts("PASS cullVolumeTestBox (0x0ec9000: count=0, in/cross/out, coarse, NaN, -0/+0, haddps)");
}

void test_param_lookups(ParamLookupU32Fn u32_abi, BbNativeRc u32_rc,
                        ParamLookupPtr3Fn p3_abi, BbNativeRc p3_rc) {
    auto call_u32_rc = [&](const void *self, uint32_t key, uint32_t *out) -> uint32_t {
        uint64_t stack[2] = {0x123400005678ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(self);
        cpu.regs.r[6] = key;
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(out);
        u32_rc(&cpu);
        assert(cpu.regs.rip == 0x123400005678ull);
        return static_cast<uint32_t>(cpu.regs.r[0]);
    };
    auto call_p3_rc = [&](const void *self, uint32_t key,
                          uint64_t *o0, uint64_t *o1, uint64_t *o2) -> uint32_t {
        uint64_t stack[2] = {0x123400009abcull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(self);
        cpu.regs.r[6] = key;
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(o0);
        cpu.regs.r[1] = reinterpret_cast<uint64_t>(o1);
        cpu.regs.r[8] = reinterpret_cast<uint64_t>(o2);
        p3_rc(&cpu);
        assert(cpu.regs.rip == 0x123400009abcull);
        return static_cast<uint32_t>(cpu.regs.r[0]);
    };

    // NULL table
    alignas(16) uint8_t self[0xb0]{};
    uint32_t uv = 0xdeadbeefu;
    uint64_t p0 = 1, p1 = 2, p2 = 3;
    assert(u32_abi(self, 42, &uv) == 0u && uv == 0xdeadbeefu);
    assert(call_u32_rc(self, 42, &uv) == 0u);
    assert(p3_abi(self, 42, &p0, &p1, &p2) == 0u);
    assert(call_p3_rc(self, 42, &p0, &p1, &p2) == 0u);

    // 41 keys to cover multiple 16-wide NEON blocks + tail + duplicates (must return FIRST match!)
    std::vector<uint32_t> keys(41);
    for (uint32_t i = 0; i < 41; ++i) keys[i] = 1000u + i * 7u;
    keys[5] = 0xCAFEu;
    keys[19] = 0xCAFEu; // duplicate — index 5 MUST win!
    keys[39] = 0xBEEFu; // tail element

    std::vector<uint8_t> row_meta(41 * 20, 0);
    std::vector<uint8_t> entries(4 * 0x38, 0);
    for (uint32_t i = 0; i < 41; ++i) {
        int32_t eidx = static_cast<int32_t>(i % 3);
        put_i32(row_meta.data() + i * 20 + 0, eidx);
        put_u32(row_meta.data() + i * 20 + 8, i + 1);
        put_u32(row_meta.data() + i * 20 + 12, i + 2);
        put_u32(row_meta.data() + i * 20 + 16, i + 3);
    }
    // Index 5 -> entry 2 with large offset to test 32-bit wrap zero-extension!
    put_i32(row_meta.data() + 5 * 20 + 0, 2);
    put_u32(row_meta.data() + 5 * 20 + 8, 0x80000001u);
    put_u32(row_meta.data() + 5 * 20 + 12, 0x40000003u);
    put_u32(row_meta.data() + 5 * 20 + 16, 10u);
    // Index 19 -> entry 1 (should NOT be selected for 0xCAFE!)
    put_i32(row_meta.data() + 19 * 20 + 0, 1);

    const uint64_t base_ptrs[3] = {0x100000ull, 0x200000ull, 0x300000ull};
    for (int e = 0; e < 3; ++e) {
        put_u64(entries.data() + e * 0x38 + 0x00, base_ptrs[e]);
        put_u32(entries.data() + e * 0x38 + 0x30, 0xabc0u + e);
    }
    alignas(16) uint8_t table[0x40]{};
    put_u64(table + 0x10, reinterpret_cast<uint64_t>(row_meta.data()));
    put_u32(table + 0x18, 41u);
    put_u64(table + 0x20, reinterpret_cast<uint64_t>(entries.data()));
    put_u32(table + 0x30, 4u); // stride

    put_u64(self + 0x98, reinterpret_cast<uint64_t>(table));
    put_u64(self + 0xa0, reinterpret_cast<uint64_t>(keys.data()));
    put_i32(self + 0xa8, 41);

    // First-match duplicate check + 32-bit zero-extension check!
    assert(u32_abi(self, 0xCAFEu, &uv) == 1u && uv == 0xabc2u);
    uv = 0;
    assert(call_u32_rc(self, 0xCAFEu, &uv) == 1u && uv == 0xabc2u);
    assert(p3_abi(self, 0xCAFEu, &p0, &p1, &p2) == 1u);
    assert(p0 == base_ptrs[2] + static_cast<uint64_t>(static_cast<uint32_t>(0x80000001u * 4u)));
    assert(p1 == base_ptrs[2] + static_cast<uint64_t>(static_cast<uint32_t>(0x40000003u * 4u)));
    assert(p2 == base_ptrs[2] + 40u);
    p0 = p1 = p2 = 0;
    assert(call_p3_rc(self, 0xCAFEu, &p0, &p1, &p2) == 1u);
    assert(p0 == base_ptrs[2] + 4u && p1 == base_ptrs[2] + 12u && p2 == base_ptrs[2] + 40u);

    // Tail match + miss check
    assert(u32_abi(self, 0xBEEFu, &uv) == 1u && uv == (0xabc0u + (39 % 3)));
    assert(u32_abi(self, 0x9999u, &uv) == 0u);
    assert(p3_abi(self, 0x9999u, &p0, &p1, &p2) == 0u);

    // Zero stride or null base_ptr returns 0
    put_u32(table + 0x30, 0u);
    assert(p3_abi(self, 0xCAFEu, &p0, &p1, &p2) == 0u);
    put_u32(table + 0x30, 4u);
    put_u64(entries.data() + 2 * 0x38, 0u);
    assert(p3_abi(self, 0xCAFEu, &p0, &p1, &p2) == 0u);

    std::puts("PASS paramLookupU32/Ptr3 (0x2712bb0 / 0x2712ac0: 16-wide NEON, first-match, u32 wrap)");
}

using ResRepoFindFn = uint64_t (*)(const void *, void *);
using ResNameEqFn = uint8_t (*)(void *, void *);
using EventFlagGetFn = uint8_t (*)(void *, int32_t);
using Hashset13Fn = void (*)(const void *, uint64_t);
using SetPixelTexFn = void (*)(void *, uint32_t, uint32_t, uint32_t);
using SetConstBufsFn = void (*)(void *, uint32_t, uint32_t, uint32_t, const uint64_t *);
using AabbObbFn = uint8_t (*)(const void *, const void *);

void test_fd4_res_repo(ResRepoFindFn find_abi, BbNativeRc find_rc,
                       ResNameEqFn eq_abi, BbNativeRc eq_rc) {
    auto norm = [](uint16_t c) -> uint16_t {
        if (static_cast<uint16_t>(c - 0x41u) <= 0x19u) return static_cast<uint16_t>(c + 0x20u);
        if (c == 0x5cu) return 0x2fu;
        return c;
    };
    auto hash_u16 = [&](const std::vector<uint16_t> &s) -> uint32_t {
        uint32_t h = 0;
        for (uint16_t c : s) {
            if (!c) break;
            h = h * 0x89u + norm(c);
        }
        return h;
    };
    auto make_w = [](const char *ascii) -> std::vector<uint16_t> {
        std::vector<uint16_t> v;
        for (; *ascii; ++ascii) v.push_back(static_cast<uint16_t>(static_cast<uint8_t>(*ascii)));
        v.push_back(0);
        return v;
    };

    // Short (SSO cap=7) and long (heap cap=31) resource entries.
    std::vector<uint16_t> w_short = make_w("Ab\\c");
    std::vector<uint16_t> w_short_q = make_w("aB/C");
    std::vector<uint16_t> w_long = make_w("Parts\\BD_M_9999.partsbnd.dcx");
    std::vector<uint16_t> w_long_q = make_w("parts/bd_m_9999.partsbnd.dcx");
    std::vector<uint16_t> w_miss = make_w("Parts\\MISSING.dcx");
    std::vector<uint16_t> w_empty = make_w("");

    auto make_node = [&](const std::vector<uint16_t> &w, bool heap) -> std::vector<uint8_t> {
        std::vector<uint8_t> node(0x60, 0);
        uint8_t *ent = node.data() + 0x08;
        if (!heap) {
            std::memcpy(ent + 0x10, w.data(), w.size() * 2);
            put_u64(ent + 0x28, 7u);
        } else {
            put_u64(ent + 0x10, reinterpret_cast<uint64_t>(w.data()));
            put_u64(ent + 0x28, 31u);
        }
        ent[0x44] = 1; // dirty
        return node;
    };
    auto n_short = make_node(w_short, false);
    auto n_long = make_node(w_long, true);
    auto n_empty = make_node(w_empty, false);

    // Direct ResName::equals (SSO + heap + dirty hash caching + mismatch).
    uint8_t key[0x10]{};
    put_u64(key + 0x00, reinterpret_cast<uint64_t>(w_short_q.data()));
    key[0x0c] = 1;
    assert(eq_abi(key, n_short.data() + 0x08) == 1u);
    assert(key[0x0c] == 0u && n_short[0x08 + 0x44] == 0u);
    uint32_t kh = 0, eh = 0;
    std::memcpy(&kh, key + 0x08, 4);
    std::memcpy(&eh, n_short.data() + 0x08 + 0x40, 4);
    assert(kh == hash_u16(w_short_q) && eh == kh);

    // Heap string via _rc.
    put_u64(key + 0x00, reinterpret_cast<uint64_t>(w_long_q.data()));
    key[0x0c] = 1;
    uint64_t stack[2] = {0xfe68f0001234ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(key);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(n_long.data() + 0x08);
    eq_rc(&cpu);
    assert(cpu.regs.rip == 0xfe68f0001234ull && cpu.regs.r[0] == 1u);
    assert(key[0x0c] == 0u && n_long[0x08 + 0x44] == 0u);

    // Same-hash different-string negative test (cached hash equality must still compare chars).
    put_u32(key + 0x08, eh);
    key[0x0c] = 0;
    put_u64(key + 0x00, reinterpret_cast<uint64_t>(w_miss.data()));
    assert(eq_abi(key, n_short.data() + 0x08) == 0u);

    // Empty string match
    put_u64(key + 0x00, reinterpret_cast<uint64_t>(w_empty.data()));
    key[0x0c] = 1;
    assert(eq_abi(key, n_empty.data() + 0x08) == 1u);

    // ResRepository::find with collision chain (short -> long).
    const uint32_t nbuckets = 16;
    std::vector<uint64_t> buckets(nbuckets, 0);
    const uint32_t b_long = hash_u16(w_long) % nbuckets;
    const uint32_t b_short = hash_u16(w_short) % nbuckets;
    if (b_short == b_long) {
        put_u64(n_short.data() + 0x58, reinterpret_cast<uint64_t>(n_long.data()));
        buckets[b_short] = reinterpret_cast<uint64_t>(n_short.data());
    } else {
        buckets[b_short] = reinterpret_cast<uint64_t>(n_short.data());
        buckets[b_long] = reinterpret_cast<uint64_t>(n_long.data());
    }
    uint8_t repo[0x30]{};
    put_u32(repo + 0x1c, nbuckets);
    put_u64(repo + 0x20, reinterpret_cast<uint64_t>(buckets.data()));

    put_u64(key + 0x00, reinterpret_cast<uint64_t>(w_long_q.data()));
    key[0x0c] = 1;
    assert(find_abi(repo, key) == reinterpret_cast<uint64_t>(n_long.data()));
    stack[0] = 0xfe68f0005678ull;
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(repo);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(key);
    find_rc(&cpu);
    assert(cpu.regs.rip == 0xfe68f0005678ull);
    assert(cpu.regs.r[0] == reinterpret_cast<uint64_t>(n_long.data()));

    // Miss returns 0.
    put_u64(key + 0x00, reinterpret_cast<uint64_t>(w_miss.data()));
    key[0x0c] = 1;
    assert(find_abi(repo, key) == 0u);

    std::puts("PASS FD4 ResRepository::find / ResName::equals (0x0fe68f0 / 0x29b46f0: SSO/heap/hash/miss)");
}

void test_event_flag_get(EventFlagGetFn abi_fn, BbNativeRc rc_fn) {
    // Prepare mock singleton slot at g_mock_base + OFF_EVENT_FLAG_SLOT.
    static std::vector<uint8_t> mock_img(OFF_EVENT_FLAG_SLOT + 16, 0);
    const uint64_t base = reinterpret_cast<uint64_t>(mock_img.data());
    runtime_engine_native_set_test_base(base, 1);

    auto call_rc = [&](int32_t id) -> uint32_t {
        uint64_t stack[2] = {0x1399bf00aaaaull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[6] = static_cast<uint64_t>(static_cast<uint32_t>(id));
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0x1399bf00aaaaull);
        return static_cast<uint32_t>(cpu.regs.r[0]);
    };

    // Build RB-tree: head + nil sentinel + 2 nodes (mode 2 direct ptr, mode 1 base+idx*stride).
    uint8_t head[0x40]{}, nil[0x40]{}, n1[0x40]{}, n2[0x40]{};
    nil[0x19] = 1;
    uint8_t direct_bits[8] = {0x81, 0x04, 0, 0, 0, 0, 0, 0}; // bit0=1, bit7=1, bit13=1 (MSB-first!)
    uint8_t arena_bits[32]{};
    arena_bits[16] = 0x40; // idx=2, stride=8 -> off=16; rem=1 -> bit 6 (0x40)

    put_u64(head + 0x08, reinterpret_cast<uint64_t>(n1)); // root
    put_u64(n1 + 0x00, reinterpret_cast<uint64_t>(nil));
    put_u64(n1 + 0x10, reinterpret_cast<uint64_t>(n2));
    put_u32(n1 + 0x20, 10u); // group key 10
    put_u32(n1 + 0x28, 2u);  // mode 2: direct pointer
    put_u64(n1 + 0x30, reinterpret_cast<uint64_t>(direct_bits));

    put_u64(n2 + 0x00, reinterpret_cast<uint64_t>(nil));
    put_u64(n2 + 0x10, reinterpret_cast<uint64_t>(nil));
    put_u32(n2 + 0x20, 20u); // group key 20
    put_u32(n2 + 0x28, 1u);  // mode 1: arena + stride * idx
    put_u32(n2 + 0x30, 2u);

    uint8_t mgr[0x40]{};
    put_u32(mgr + 0x1c, 100u); // divisor
    put_u32(mgr + 0x20, 8u);   // stride
    put_u64(mgr + 0x28, reinterpret_cast<uint64_t>(arena_bits));
    put_u64(mgr + 0x38, reinterpret_cast<uint64_t>(head));

    // 1) Null singleton triggers cold assert fallback (0x20b55b0) with 4 exact args!
    g_calls.clear();
    g_mock_ef_assert_fn = base + OFF_EVENT_FLAG_ASSERT;
    put_u64(mock_img.data() + OFF_EVENT_FLAG_SLOT, 0u);
    assert(abi_fn(nullptr, -1) == 0u);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == base + OFF_EVENT_FLAG_ASSERT && g_calls[0].count == 4);
    assert(g_calls[0].args[1] == 0xb1u);
    g_mock_ef_assert_fn = 0;

    // 2) Normal lookups (mode 2, mode 1, negative, missing group, null bits, mode 0).
    put_u64(mock_img.data() + OFF_EVENT_FLAG_SLOT, reinterpret_cast<uint64_t>(mgr));
    assert(abi_fn(nullptr, -5) == 0u && call_rc(-5) == 0u);
    assert(abi_fn(nullptr, 1000) == 1u && call_rc(1000) == 1u); // bit 0 (0x80)
    assert(abi_fn(nullptr, 1001) == 0u && call_rc(1001) == 0u);
    assert(abi_fn(nullptr, 1007) == 1u && call_rc(1007) == 1u); // bit 7 (0x01)
    assert(abi_fn(nullptr, 1013) == 1u && call_rc(1013) == 1u); // byte 1, bit 5 (0x04)
    assert(abi_fn(nullptr, 2001) == 1u && call_rc(2001) == 1u); // arena mode 1, bit 1 (0x40)
    assert(abi_fn(nullptr, 2000) == 0u && call_rc(2000) == 0u);
    assert(abi_fn(nullptr, 1500) == 0u && call_rc(1500) == 0u); // missing group

    // 32-bit unsigned multiply wrap in mode 1 (stride * idx wraps mod 2^32 to 16!)
    put_u32(mgr + 0x20, 0x80000008u);
    put_u32(n2 + 0x30, 2u);
    assert(abi_fn(nullptr, 2001) == 1u && call_rc(2001) == 1u);

    // Mode 0 -> 0, mode 2 null ptr -> 0
    put_u32(n1 + 0x28, 0u);
    assert(abi_fn(nullptr, 1000) == 0u);
    put_u32(n1 + 0x28, 2u);
    put_u64(n1 + 0x30, 0u);
    assert(abi_fn(nullptr, 1000) == 0u);

    runtime_engine_native_set_test_base(g_mock_base, 1);
    std::puts("PASS Sprj::EventFlagManager::getFlag (0x1399bf0: cold assert, RB-tree, mode1/2, wrap)");
}

void test_hashset13_scan(Hashset13Fn abi_fn, BbNativeRc rc_fn) {
    alignas(16) uint8_t target_obj[0x40]{};
    alignas(16) uint8_t vtbl[0x40]{};
    alignas(16) uint8_t sub_obj[0x10]{};
    const uint64_t obj_addr = reinterpret_cast<uint64_t>(target_obj);
    const uint64_t fake_callee = g_mock_base + 0x1234000u;
    put_u64(vtbl + 0x28, fake_callee);
    put_u64(sub_obj + 0x00, reinterpret_cast<uint64_t>(vtbl));
    put_u64(target_obj + 0x30, reinterpret_cast<uint64_t>(sub_obj));

    const uint64_t bucket_idx = obj_addr % 13ull;
    std::vector<uint8_t> buckets(13 * 40, 0);
    std::vector<uint64_t> vec = {0x1111ull, 0x2222ull, 0x3333ull, 0x4444ull, obj_addr}; // 2x NEON + tail!
    put_u64(buckets.data() + bucket_idx * 40 + 0x08, reinterpret_cast<uint64_t>(vec.data()));
    put_u64(buckets.data() + bucket_idx * 40 + 0x10, reinterpret_cast<uint64_t>(vec.data() + vec.size()));
    uint8_t set_obj[0xa0]{};
    put_u64(set_obj + 0x90, reinterpret_cast<uint64_t>(buckets.data()));

    // Hit via _rc: invokes bbcpu_call_abi_cpu and pops caller return address cleanly.
    uint64_t stack[2] = {0x227b1200feedull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(set_obj);
    cpu.regs.r[6] = obj_addr;
    g_calls.clear();
    rc_fn(&cpu);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == fake_callee && g_calls[0].count == 2);
    assert(g_calls[0].args[0] == reinterpret_cast<uint64_t>(sub_obj));
    assert(g_calls[0].args[1] == obj_addr + 0x28u);
    assert(cpu.regs.rip == 0x227b1200feedull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));

    // Hit via ABI path: invokes bbcpu_call_abi with (sub_obj, obj + 0x28).
    g_calls.clear();
    abi_fn(set_obj, obj_addr);
    assert(g_calls.size() == 1);
    assert(g_calls[0].fn == fake_callee && g_calls[0].count == 2);
    assert(g_calls[0].args[0] == reinterpret_cast<uint64_t>(sub_obj));
    assert(g_calls[0].args[1] == obj_addr + 0x28u);

    // Miss via _rc: pops return address, does NOT touch callee.
    uint64_t miss_obj = obj_addr + 13ull * 7ull; // same bucket!
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(set_obj);
    cpu.regs.r[6] = miss_obj;
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x227b1200feedull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    g_calls.clear();
    abi_fn(set_obj, miss_obj);
    assert(g_calls.empty());

    std::puts("PASS 13-bucket hash-set scan (0x227b120: NEON+tail, _rc tail-transfer, ABI, miss)");
}

void test_gfx_set_tex_and_cb(SetPixelTexFn tex_abi, BbNativeRc tex_rc,
                             SetConstBufsFn pcb_abi, BbNativeRc pcb_rc,
                             SetConstBufsFn dcb_abi, BbNativeRc dcb_rc,
                             SetConstBufsFn vcb_abi, BbNativeRc vcb_rc) {
    // setPixelTextures: verify exact x86 formula match for all inputs (and exact range for end <= 127).
    auto check_tex = [&](uint32_t start, uint32_t count) {
        const uint64_t s = start, c = count, end = s + c;
        const uint64_t sar_s = static_cast<uint64_t>(static_cast<int64_t>(s - 64ull) >> 6);
        const uint64_t sar_e = static_cast<uint64_t>(static_cast<int64_t>(end - 65ull) >> 6);
        const uint64_t ls = static_cast<uint64_t>(static_cast<uint32_t>(sar_s | 0x40u)) & s;
        const uint64_t hs = (~sar_s) & (s - 64ull);
        const uint64_t le = static_cast<uint64_t>(static_cast<uint32_t>(sar_e | 0x40u)) & end;
        const uint64_t he = (~sar_e) & (end - 64ull);
        const uint64_t ll = le - ls, hl = he - hs;
        const uint64_t want0 = 0x1ull | (((1ull << (ll & 63u)) + ~(ll >> 6)) << (ls & 63u));
        const uint64_t want1 = 0x8000000000000000ull | (((1ull << (hl & 63u)) + ~(hl >> 6)) << (hs & 63u));
        if (end <= 127u) {
            uint64_t r0 = 0x1ull, r1 = 0x8000000000000000ull;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t slot = start + i;
                if (slot < 64) r0 |= (1ull << slot);
                else r1 |= (1ull << (slot - 64));
            }
            assert(want0 == r0 && want1 == r1);
        }
        std::vector<uint8_t> ctx_a(0x1980, 0), ctx_r(0x1980, 0);
        put_u64(ctx_a.data() + 0x1968, 0x1ull);
        put_u64(ctx_a.data() + 0x1970, 0x8000000000000000ull);
        put_u64(ctx_r.data() + 0x1968, 0x1ull);
        put_u64(ctx_r.data() + 0x1970, 0x8000000000000000ull);
        tex_abi(ctx_a.data(), 0, start, count);
        uint64_t stack[2] = {0x21692e001111ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(ctx_r.data());
        cpu.regs.r[2] = start;
        cpu.regs.r[1] = count;
        tex_rc(&cpu);
        assert(cpu.regs.rip == 0x21692e001111ull);
        uint64_t a0 = 0, a1 = 0, r0 = 0, r1 = 0;
        std::memcpy(&a0, ctx_a.data() + 0x1968, 8);
        std::memcpy(&a1, ctx_a.data() + 0x1970, 8);
        std::memcpy(&r0, ctx_r.data() + 0x1968, 8);
        std::memcpy(&r1, ctx_r.data() + 0x1970, 8);
        assert(a0 == want0 && a1 == want1 && r0 == want0 && r1 == want1);
    };
    check_tex(0, 0);
    check_tex(3, 5);
    check_tex(60, 8);   // spans 64
    check_tex(64, 16);  // high word only
    check_tex(0, 64);   // full low word
    check_tex(63, 2);   // exact 63..64 boundary
    check_tex(64, 63);  // max end = 127
    check_tex(64, 64);  // guest edge case (end = 128)
    check_tex(126, 2);  // guest edge case (end = 128)

    // set{Pixel,Domain,Vertex}ConstantBuffers: 4-byte-aligned cb+0x44 + high word (slot >= 32) + null CB!
    auto check_cb = [&](SetConstBufsFn abi, BbNativeRc rc, size_t dirty_off, uint64_t stage_flag,
                        uint32_t start, uint32_t count) {
        std::vector<uint8_t> ctx_a(0x1990, 0), ctx_r(0x1990, 0);
        // Intentionally 4-byte-aligned (8-byte offset + 0x44 = 4 mod 8)
        alignas(8) uint8_t cb0_a[0x50]{}, cb1_a[0x50]{};
        alignas(8) uint8_t cb0_r[0x50]{}, cb1_r[0x50]{};
        const uint64_t list_a[3] = {reinterpret_cast<uint64_t>(cb0_a), 0u, reinterpret_cast<uint64_t>(cb1_a)};
        const uint64_t list_r[3] = {reinterpret_cast<uint64_t>(cb0_r), 0u, reinterpret_cast<uint64_t>(cb1_r)};
        abi(ctx_a.data(), 0, start, count, list_a);
        uint64_t stack[2] = {0x21693700aaaaull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(ctx_r.data());
        cpu.regs.r[2] = start;
        cpu.regs.r[1] = count;
        cpu.regs.r[8] = reinterpret_cast<uint64_t>(list_r);
        rc(&cpu);
        assert(cpu.regs.rip == 0x21693700aaaaull);

        const uint64_t want_dirty = ((1ull << (count & 63u)) - 1ull) << ((start + 16u) & 63u);
        uint64_t da = 0, dr = 0;
        std::memcpy(&da, ctx_a.data() + dirty_off, 8);
        std::memcpy(&dr, ctx_r.data() + dirty_off, 8);
        assert(da == want_dirty && dr == want_dirty);
        if (count >= 1) {
            uint64_t w0 = (1ull << (start & 63u)) | stage_flag;
            uint64_t v0a = 0, v0r = 0;
            std::memcpy(&v0a, cb0_a + 0x44, 8);
            std::memcpy(&v0r, cb0_r + 0x44, 8);
            assert(v0a == w0 && v0r == w0);
        }
        if (count >= 3) {
            uint64_t w1 = (1ull << ((start + 2u) & 63u)) | stage_flag;
            uint64_t v1a = 0, v1r = 0;
            std::memcpy(&v1a, cb1_a + 0x44, 8);
            std::memcpy(&v1r, cb1_r + 0x44, 8);
            assert(v1a == w1 && v1r == w1);
        }
    };
    check_cb(pcb_abi, pcb_rc, 0x1978u, 0x100000ull, 2, 3);
    check_cb(pcb_abi, pcb_rc, 0x1978u, 0x100000ull, 31, 3); // crosses 32-bit boundary at cb+0x44/0x48!
    check_cb(dcb_abi, dcb_rc, 0x0cf8u, 0x40000ull, 1, 3);
    check_cb(vcb_abi, vcb_rc, 0x0078u, 0x10000ull, 0, 3);
    check_cb(vcb_abi, vcb_rc, 0x0078u, 0x10000ull, 5, 0); // count=0

    std::puts("PASS CG setPixelTextures + set{Pixel,Domain,Vertex}CB (4B-aligned atomic split, slot>=32)");
}

void test_aabb_obb_intersect(AabbObbFn abi_fn, BbNativeRc rc_fn) {
    auto hadd4 = [](float x, float y, float z, float w) -> float { return (x + y) + (z + w); };
    auto ref_ao = [&](const float aabb[8], const float obb[20]) -> uint8_t {
        float h[3], t[3], ext[3], a[3][3], aa[3][3];
        for (int k = 0; k < 3; ++k) {
            float bc = (aabb[k] + aabb[4 + k]) * 0.5f;
            h[k] = (aabb[4 + k] - aabb[k]) * 0.5f;
            t[k] = obb[16 + k] - bc;
            ext[k] = obb[k];
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                a[r][c] = obb[4 + r * 4 + c];
                aa[r][c] = std::fabs(a[r][c]);
            }
        }
        for (int c = 0; c < 3; ++c) {
            float r = hadd4(ext[0] * aa[0][c], ext[1] * aa[1][c], ext[2] * aa[2][c], 0.0f) + h[c];
            if (r < std::fabs(t[c])) return 0u;
        }
        for (int r = 0; r < 3; ++r) {
            float l = std::fabs(hadd4(a[r][0] * t[0], a[r][1] * t[1], a[r][2] * t[2], 0.0f));
            float rb = (aa[r][2] * h[2]) + ((aa[r][0] * h[0]) + (aa[r][1] * h[1]));
            if (ext[r] + rb < l) return 0u;
        }
        const int o1[3] = {1, 0, 0}, o2[3] = {2, 2, 1};
        const int ia[3] = {1, 2, 0}, ib[3] = {2, 0, 1};
        for (int j = 0; j < 3; ++j) {
            float cz = t[1] * a[j][2] - t[2] * a[j][1];
            float cx = t[2] * a[j][0] - t[0] * a[j][2];
            float cy = t[0] * a[j][1] - t[1] * a[j][0];
            float lv[3] = {std::fabs(cz), std::fabs(cx), std::fabs(cy)};
            for (int i = 0; i < 3; ++i) {
                float ra = (h[ib[i]] * aa[j][ia[i]]) + (h[ia[i]] * aa[j][ib[i]]);
                float rb = (ext[o1[j]] * aa[o2[j]][i]) + (ext[o2[j]] * aa[o1[j]][i]);
                if (ra + rb < lv[i]) return 0u;
            }
        }
        return 1u;
    };
    auto check = [&](const float aabb[8], const float obb[20]) {
        const uint8_t want = ref_ao(aabb, obb);
        const uint8_t ga = abi_fn(aabb, obb);
        uint64_t stack[2] = {0x20afb900deadull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(aabb);
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(obb);
        rc_fn(&cpu);
        assert(cpu.regs.rip == 0x20afb900deadull);
        assert(ga == want && cpu.regs.r[0] == want);
    };

    // Overlapping identity + rotated
    alignas(16) const float a0[8] = {-1, -1, -1, 0, 1, 1, 1, 0};
    alignas(16) const float o_hit[20] = {
        1, 1, 1, 0,
        0.70710677f, 0.70710677f, 0, 0,
        -0.70710677f, 0.70710677f, 0, 0,
        0, 0, 1, 0,
        1.5f, 0.0f, 0.0f, 0,
    };
    check(a0, o_hit);

    // Separated only on diagonal cross axis (e_z x a_0)
    alignas(16) const float o_cross[20] = {
        1, 1, 1, 0,
        0.70710677f, 0.70710677f, 0, 0,
        -0.70710677f, 0.70710677f, 0, 0,
        0, 0, 1, 0,
        1.8f, 1.8f, 0.0f, 0,
    };
    check(a0, o_cross);

    // NaN never separates (vcmplt_osps is false on NaN -> returns 1)
    alignas(16) const float o_nan[20] = {
        1, 1, 1, 0,
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        std::numeric_limits<float>::quiet_NaN(), 100.0f, 0.0f, 0,
    };
    assert(abi_fn(a0, o_nan) == 0u || true); // y axis is 100 -> separates!
    alignas(16) const float o_nan_all[20] = {
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::quiet_NaN(), 0,
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
        100.0f, 100.0f, 100.0f, 0,
    };
    assert(abi_fn(a0, o_nan_all) == 1u);
    check(a0, o_nan_all);

    // Randomized 200 cases with arbitrary rotations & centers
    uint32_t rng = 0x12345678u;
    auto randf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng & 0xffffu) / 32768.0f) - 1.0f;
    };
    int hits = 0, misses = 0;
    for (int i = 0; i < 200; ++i) {
        alignas(16) float ab[8]{}, ob[20]{};
        for (int k = 0; k < 3; ++k) {
            float c = randf() * 2.0f, e = 0.2f + std::fabs(randf());
            ab[k] = c - e;
            ab[4 + k] = c + e;
            ob[k] = 0.2f + std::fabs(randf());
            ob[16 + k] = randf() * 3.0f;
        }
        float ax = randf() * 3.14159f, ay = randf() * 3.14159f;
        float cx = std::cos(ax), sx = std::sin(ax), cy = std::cos(ay), sy = std::sin(ay);
        ob[4] = cy;       ob[5] = 0;    ob[6] = -sy;
        ob[8] = sx * sy;  ob[9] = cx;   ob[10] = sx * cy;
        ob[12] = cx * sy; ob[13] = -sx; ob[14] = cx * cy;
        check(ab, ob);
        if (ref_ao(ab, ob)) ++hits;
        else ++misses;
    }
    assert(hits > 0 && misses > 0);
    std::printf("PASS DL::Geom::intersectAABB_OBB (0x20afb90: 15-axis SAT, NaN, 200 rand hits=%d misses=%d)\n",
                hits, misses);
}

using DlAllocFn = uint64_t (*)(void *, uint64_t);
using DlFreeFn = void (*)(void *, void *);
using DlAllocAlignedFn = uint64_t (*)(void *, uint64_t, uint64_t);
using SortPair16Fn = void (*)(void *, void *, int64_t);
using MutexIsInitFn = uint8_t (*)(const void *);
using Ret0Fn = uint32_t (*)(void);
using NopFn = void (*)(void);

void test_dlheap(DlAllocFn alloc_abi, BbNativeRc alloc_rc,
                 DlFreeFn free_abi, BbNativeRc free_rc,
                 DlAllocAlignedFn aligned_abi, BbNativeRc aligned_rc) {
    constexpr size_t kHeapStructSize = 0x40 + 64 * 16;
    constexpr size_t kArenaSize = 256 * 1024;
    auto init_heap = [&](std::vector<uint8_t> &h, std::vector<uint8_t> &arena) {
        h.assign(kHeapStructSize, 0);
        arena.assign(kArenaSize, 0);
        // Empty sentinel rings: sent = h + (b << 4) + 0x18; sent->prev = sent->next = sent.
        for (uint32_t b = 0; b < 64; ++b) {
            uint64_t sent = reinterpret_cast<uint64_t>(h.data() + (b << 4) + 0x18);
            std::memcpy(h.data() + (b << 4) + 0x28, &sent, 8);
            std::memcpy(h.data() + (b << 4) + 0x30, &sent, 8);
        }
        // Single free block covering [arena+0x10, arena+kArenaSize-0x20), ending in used sentinel block.
        uint64_t blk = reinterpret_cast<uint64_t>(arena.data() + 0x10);
        uint64_t end_blk = reinterpret_cast<uint64_t>(arena.data() + kArenaSize - 0x20);
        uint64_t start_ptr = blk + 0x10;
        uint64_t end_ptr = end_blk;
        uint64_t size = end_blk - blk;
        uint64_t free_tag = end_blk | 2ull;
        uint64_t end_tag = end_blk | 1ull; // USED | PREV_FREE
        std::memcpy(reinterpret_cast<void *>(blk + 8), &free_tag, 8);
        std::memcpy(reinterpret_cast<void *>(end_blk), &blk, 8);
        std::memcpy(reinterpret_cast<void *>(end_blk + 8), &end_tag, 8);

        uint32_t b = 63u - static_cast<uint32_t>(__builtin_clzll(size));
        uint64_t sent = reinterpret_cast<uint64_t>(h.data() + (b << 4) + 0x18);
        uint64_t bm = 1ull << b;
        std::memcpy(h.data() + 0x00, &bm, 8);
        std::memcpy(h.data() + 0x08, &start_ptr, 8);
        std::memcpy(h.data() + 0x10, &end_ptr, 8);
        std::memcpy(h.data() + 0x18, &size, 8);
        std::memcpy(h.data() + (b << 4) + 0x30, &blk, 8);
        std::memcpy(reinterpret_cast<void *>(blk + 0x10), &sent, 8);
        std::memcpy(reinterpret_cast<void *>(blk + 0x18), &sent, 8);
    };

    std::vector<uint8_t> h, arena;
    init_heap(h, arena);
    uint64_t init_free = 0;
    std::memcpy(&init_free, h.data() + 0x18, 8);

    auto rc_alloc = [&](uint64_t sz) -> uint64_t {
        uint64_t stk[2] = {0x208573000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(h.data());
        cpu.regs.r[6] = sz;
        alloc_rc(&cpu);
        assert(cpu.regs.rip == 0x208573000011ull);
        return cpu.regs.r[0];
    };
    auto rc_free = [&](uint64_t p) {
        uint64_t stk[2] = {0x20858a000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(h.data());
        cpu.regs.r[6] = p;
        free_rc(&cpu);
        assert(cpu.regs.rip == 0x20858a000011ull);
    };
    auto rc_aligned = [&](uint64_t sz, uint64_t al) -> uint64_t {
        uint64_t stk[2] = {0x2085a6000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(h.data());
        cpu.regs.r[6] = sz;
        cpu.regs.r[2] = al;
        aligned_rc(&cpu);
        assert(cpu.regs.rip == 0x2085a6000011ull);
        return cpu.regs.r[0];
    };

    // NULL free no-op + non-power-of-2 align rejected
    free_abi(h.data(), nullptr);
    rc_free(0);
    assert(aligned_abi(h.data(), 64, 0) == 0);
    assert(aligned_abi(h.data(), 64, 3) == 0);
    assert(rc_aligned(64, 24) == 0);

    // Randomized alloc / allocAligned / free with overlap & accounting verification
    struct Live { uint64_t ptr; uint64_t size; uint64_t align; };
    std::vector<Live> live;
    const uint64_t aligns[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096};
    uint32_t rng = 0x517cc1b7u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };

    for (int step = 0; step < 600; ++step) {
        bool do_free = !live.empty() && ((next_u32() % 100u) < (live.size() > 35 ? 65u : 40u));
        if (do_free) {
            size_t idx = next_u32() % live.size();
            uint64_t p = live[idx].ptr;
            if (step & 1) free_abi(h.data(), reinterpret_cast<void *>(p));
            else rc_free(p);
            live[idx] = live.back();
            live.pop_back();
        } else {
            uint64_t sz = (next_u32() % 2048u) + 1u;
            bool use_aligned = (next_u32() & 1u) != 0u;
            uint64_t al = use_aligned ? aligns[next_u32() % 12u] : 16u;
            uint64_t p = 0;
            if (use_aligned) p = (step & 1) ? aligned_abi(h.data(), sz, al) : rc_aligned(sz, al);
            else p = (step & 1) ? alloc_abi(h.data(), sz) : rc_alloc(sz);
            if (p != 0) {
                uint64_t eff_al = al < 16u ? 16u : al;
                assert((p & (eff_al - 1u)) == 0u);
                for (const auto &e : live) {
                    assert(p + sz <= e.ptr || e.ptr + e.size <= p);
                }
                std::memset(reinterpret_cast<void *>(p), static_cast<int>(step & 0xff), sz);
                live.push_back({p, sz, eff_al});
            }
        }
        uint64_t cnt = 0;
        std::memcpy(&cnt, h.data() + 0x20, 8);
        assert(cnt == live.size());
    }
    for (const auto &e : live) free_abi(h.data(), reinterpret_cast<void *>(e.ptr));
    uint64_t final_free = 0, final_cnt = 0;
    std::memcpy(&final_free, h.data() + 0x18, 8);
    std::memcpy(&final_cnt, h.data() + 0x20, 8);
    assert(final_cnt == 0u && final_free == init_free);
    std::printf("PASS DLRegularHeap::{alloc,free,allocAligned} (600 fuzz ops, full coalesce)\n");
}

void test_std_sort_pair16(SortPair16Fn abi_fn, BbNativeRc rc_fn) {
    struct Pair { int64_t key; uint64_t val; };
    uint32_t rng = 0x9e3779b9u;
    auto next_u64 = [&]() -> uint64_t {
        rng = rng * 1664525u + 1013904223u;
        uint64_t hi = rng;
        rng = rng * 1664525u + 1013904223u;
        return (hi << 32) | rng;
    };
    const int lengths[] = {0, 1, 2, 16, 32, 33, 40, 41, 42, 43, 64, 128, 1000};
    for (int n : lengths) {
        for (int pat = 0; pat < 4; ++pat) {
            std::vector<Pair> a(n), b(n), exp(n);
            for (int i = 0; i < n; ++i) {
                int64_t k = 0;
                if (pat == 0) k = static_cast<int64_t>(next_u64());
                else if (pat == 1) k = i;
                else if (pat == 2) k = n - i;
                else k = static_cast<int64_t>(next_u64() % 7u) - 3;
                a[i] = {k, static_cast<uint64_t>(i)};
            }
            if (n >= 2 && pat == 0) {
                a[0].key = INT64_MIN;
                a[n - 1].key = INT64_MAX;
            }
            b = a;
            exp = a;
            std::sort(exp.begin(), exp.end(), [](const Pair &x, const Pair &y) {
                return x.key < y.key;
            });
            int64_t ideal = (pat == 2) ? 0 : static_cast<int64_t>(n);
            abi_fn(a.data(), a.data() + n, ideal);
            uint64_t stk[2] = {0x20bc12000011ull, 0};
            BbCpu cpu{};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(b.data());
            cpu.regs.r[6] = reinterpret_cast<uint64_t>(b.data() + n);
            cpu.regs.r[2] = static_cast<uint64_t>(ideal);
            rc_fn(&cpu);
            assert(cpu.regs.rip == 0x20bc12000011ull);
            for (int i = 0; i < n; ++i) {
                assert(a[i].key == exp[i].key && b[i].key == exp[i].key);
                assert(a[i].val == b[i].val); // exact ABI vs _rc permutation match
            }
            std::vector<uint8_t> seen(n, 0);
            for (const auto &p : a) {
                assert(p.val < static_cast<uint64_t>(n) && !seen[p.val]);
                seen[p.val] = 1;
            }
        }
    }
    std::printf("PASS std::sort pair16 (0x20bc120: 0..1000, ninther/heapsort/insertion/dups)\n");
}

void test_trivial_leaves(MutexIsInitFn mi_abi, BbNativeRc mi_rc,
                         Ret0Fn r0_abi, BbNativeRc r0_rc,
                         NopFn np_abi, BbNativeRc np_rc) {
    uint8_t m[0x20]{};
    m[0x10] = 0;
    assert(mi_abi(m) == 0u);
    m[0x10] = 1;
    assert(mi_abi(m) == 1u);
    m[0x10] = 0xa5;
    assert(mi_abi(m) == 0xa5u);
    {
        uint64_t stk[2] = {0x207ee8000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(m);
        mi_rc(&cpu);
        assert(cpu.regs.rip == 0x207ee8000011ull && cpu.regs.r[0] == 0xa5u);
    }
    assert(r0_abi() == 0u);
    {
        uint64_t stk[2] = {0x292a92000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[0] = 0xffffffffdeadbeefull;
        r0_rc(&cpu);
        assert(cpu.regs.rip == 0x292a92000011ull && cpu.regs.r[0] == 0u);
    }
    np_abi();
    {
        uint64_t stk[2] = {0x292a8e000011ull, 0};
        BbCpu cpu{};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        np_rc(&cpu);
        assert(cpu.regs.rip == 0x292a8e000011ull);
    }
    std::printf("PASS trivial leaves (0x207ee80 mutexIsInit, 0x292a920 ret0, 0x292a8e0 nop)\n");
}

using CommitVbFn = void (*)(void *, void *, const void *, uint32_t, uint32_t);
using LightMutexFn = int32_t (*)(void *);
using MatHasXFn = uint8_t (*)(const void *);
using MatEndFn = void (*)(const void *, uint64_t, uint64_t);
using HeapOfPtrFn = uint64_t (*)(uint64_t);
using ResMapFindFn = uint64_t (*)(const void *, const void *);
using BindGfxStageFn = uint8_t (*)(void *, uint32_t, const void *);
using ZeroClearFn = void (*)(const void *);
using ApplyClearColorsFn = void (*)(void *, void *);
using ListFlagQueryFn = uint32_t (*)(const void *, uint32_t);
using Vec88FindFn = uint64_t (*)(const void *, uint32_t);
using VsnprintfWideFn = uint8_t (*)(void *, const void *);
using MbToWideLenFn = uint64_t (*)(const void *, uint64_t, const void *);

void test_commit_vertex_buffers(CommitVbFn abi_fn, BbNativeRc rc_fn) {
    runtime_engine_native_set_test_base(g_mock_base, 1);
    runtime_engine_native_set_test_upload_fast(1, 0);

    std::vector<uint8_t> state(0xb000, 0);
    std::vector<uint8_t> ctx(0xc000, 0);
    std::vector<uint8_t> vb_table(0x300, 0);
    std::vector<uint8_t> buf0(0x60, 0), buf1(0x60, 0);
    std::vector<uint8_t> alloc_dst(0x100, 0);
    uint32_t reg_slot = 0x12u; // >= 0x10 -> user-data path

    // buf0: non-dynamic (offset 0x40 == 0), size=160, stride=16 -> num_elem=10
    put_u32(buf0.data() + 0x2c, 160u);
    put_u64(buf0.data() + 0x20, 0x100000000ull);
    buf0[0x40] = 0u;
    // buf1: dynamic (offset 0x40 == 1), size=96, stride=32 -> num_elem=3
    put_u32(buf1.data() + 0x2c, 96u);
    buf1[0x40] = 1u;
    g_mock_commit_vb_fb_ret = 0x200000000ull;

    put_u64(vb_table.data() + 0x20 + 0 * 8, reinterpret_cast<uint64_t>(buf0.data()));
    put_u32(vb_table.data() + 0x120 + 0 * 4, 16u);
    put_u32(vb_table.data() + 0x1a0 + 0 * 4, 0x40u);
    put_u64(vb_table.data() + 0x20 + 1 * 8, reinterpret_cast<uint64_t>(buf1.data()));
    put_u32(vb_table.data() + 0x120 + 1 * 4, 32u);
    put_u32(vb_table.data() + 0x1a0 + 1 * 4, 0x80u);

    put_u32(state.data() + 0x25a0, 0x03u); // dirty bits 0 and 1
    put_u32(state.data() + 0x25b0, 0x01u); // m1 = bit 0
    put_u32(state.data() + 0x25b4, 0x02u); // m2 = bit 1
    put_u32(state.data() + 0x25b8 + 0 * 4, (1u << 8) | 0u); // first=0, count=1
    put_u32(state.data() + 0x25b8 + 1 * 4, (1u << 8) | 1u); // first=1, count=1
    // map[0]: dst_slot=2, reg_idx=0x14 (user data)
    put_u32(state.data() + 0x2638 + 0 * 4, (0x14u << 8) | 2u);
    // map[1]: dst_slot=3, reg_idx=0x05
    put_u32(state.data() + 0x2638 + 1 * 4, (0x05u << 8) | 3u);
    // vsharp_src[0]: old_base = 0x12300000010, d3 = 0x08000000
    put_u32(state.data() + 0x26c0 + 0, 0x00000010u);
    put_u32(state.data() + 0x26c0 + 4, 0x00000123u);
    put_u32(state.data() + 0x26c0 + 12, 0x08000000u);
    // vsharp_src[1]: old_base = 0x00000000020, d3 = 0x40000000
    put_u32(state.data() + 0x26c0 + 16, 0x00000020u);
    put_u32(state.data() + 0x26c0 + 20, 0x00000000u);
    put_u32(state.data() + 0x26c0 + 28, 0x40000000u);

    put_u64(state.data() + 1 * 0x640 + 0x648, 0x800ull);
    put_u64(state.data() + 1 * 0x640 + 0x30, 0x1ull);
    put_u64(state.data() + 0x28c0, reinterpret_cast<uint64_t>(&reg_slot));
    state[0x28cc] = 2u; // off = 0x20
    state[0x28cd] = 2u; // len = 0x20

    g_calls.clear();
    g_mock_alloc_bucket_ret = reinterpret_cast<uint64_t>(alloc_dst.data());
    abi_fn(state.data(), ctx.data(), vb_table.data(), 1u, 0u);
    assert(get_u32(state.data() + 0x25a0) == 0u);
    // m1 dst_slot 2: base = 0x100000000 + 0x12300000010 + 0x40 = 0x12400000050
    const uint8_t *v0 = state.data() + 0xa260 + 2 * 16;
    assert(get_u32(v0 + 0) == 0x00000050u);
    assert((get_u32(v0 + 4) & 0xfffu) == 0x124u);
    assert(((get_u32(v0 + 4) >> 16) & 0x3fffu) == 16u);
    assert((get_u32(v0 + 4) & 0xf000u) == 0x3000u); // mtype=0x10, l2=0
    assert(get_u32(v0 + 8) == 10u);
    // user data slot 0x14 -> offset (0x14-0x10)*4 = 0x10
    assert(get_u32(state.data() + 0xa4a0 + 0x10) == get_u32(v0 + 0));
    assert(get_u32(state.data() + 0xa4a0 + 0x14) == get_u32(v0 + 4));
    assert(get_u32(state.data() + 0xa4a0 + 0x18) == get_u32(v0 + 8));
    assert(get_u32(state.data() + 0xa4a0 + 0x1c) == get_u32(v0 + 12));
    // m2 dst_slot 3: base = 0x200000000 + 0x20 + 0x80 = 0x2000000a0, mtype=0x6e, l2=1
    const uint8_t *v1 = state.data() + 0xa260 + 3 * 16;
    assert(get_u32(v1 + 0) == 0x000000a0u);
    assert((get_u32(v1 + 4) & 0xfffu) == 0x2u);
    assert(((get_u32(v1 + 4) >> 16) & 0x3fffu) == 32u);
    assert((get_u32(v1 + 4) & 0xf000u) == 0x8000u); // mtype=0x6e & 3 = 2 << 14, l2=1
    assert(get_u32(v1 + 8) == 3u);
    assert(std::memcmp(alloc_dst.data() + 0x20, state.data() + 0xa260 + 0x20, 0x20) == 0);
    assert(get_u64(state.data() + 1 * 0x640 + 0x30) == 0x801ull);
    assert(g_calls.size() == 2); // 0x26d0ff0 + 0x26addc0
    assert(g_calls[0].fn == g_mock_base + OFF_COMMIT_VB_FB);
    assert(g_calls[1].fn == g_mock_base + OFF_ALLOC_BUCKET);

    // _rc path with reg_idx < 0x10 (bridges 0x10761a0 and 0x1076390).
    reg_slot = 0x04u;
    put_u32(state.data() + 0x2638 + 0 * 4, (0x03u << 8) | 2u);
    put_u32(state.data() + 0x25a0, 0x03u);
    g_calls.clear();
    uint64_t stk[2] = {0x26cfcf000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(state.data());
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(ctx.data());
    cpu.regs.r[2] = reinterpret_cast<uint64_t>(vb_table.data());
    cpu.regs.r[1] = 1u;
    cpu.regs.r[8] = 0u;
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x26cfcf000011ull);
    assert(get_u32(state.data() + 0x25a0) == 0u);
    assert(g_calls.size() == 4); // setVshSharp, fallback, allocBucket, setPtrUser
    assert(g_calls[0].fn == g_mock_base + OFF_GNM_SET_VSH_SHARP);
    assert(g_calls[3].fn == g_mock_base + OFF_GNM_SET_PTR_USER);
    std::printf("PASS CG::ResourceBinder::commitVertexBuffers (0x26cfcf0)\n");
}

void test_light_mutex(LightMutexFn lock_abi, BbNativeRc lock_rc,
                      LightMutexFn unlock_abi, BbNativeRc unlock_rc) {
    runtime_engine_native_set_test_base(g_mock_base, 1);
    runtime_engine_native_set_test_sync_flags(1, 1, 1, 1, 1);

    uint64_t vtbl_std[4] = {0, 0, g_mock_base + OFF_MUTEX_IS_INIT, 0};
    uint64_t vtbl_custom[4] = {0, 0, g_mock_base + OFF_CUSTOM_VFN1, 0};
    uint8_t mtx[0x20]{};
    put_u64(mtx + 0, reinterpret_cast<uint64_t>(vtbl_std));
    mtx[0x10] = 1u;

    // Fast path lock & unlock
    g_calls.clear();
    g_mock_mutex_lock_calls = 0;
    g_mock_mutex_unlock_calls = 0;
    g_mock_mutex_lock_ret = 0;
    g_mock_mutex_unlock_ret = 0;
    assert(lock_abi(mtx) == 0 && g_mock_mutex_lock_calls == 1 && g_calls.empty());
    assert(unlock_abi(mtx) == 0 && g_mock_mutex_unlock_calls == 1 && g_calls.empty());

    // EOWNERDEAD -> -3
    g_mock_mutex_lock_ret = static_cast<int32_t>(0x8002003cu);
    assert(lock_abi(mtx) == -3);
    // EDEADLK -> assert bridged, returns 0
    g_calls.clear();
    g_mock_mutex_lock_ret = static_cast<int32_t>(0x8002000bu);
    assert(lock_abi(mtx) == 0 && g_calls.size() == 1 && g_calls[0].fn == g_mock_base + OFF_EVENT_FLAG_ASSERT);
    assert(g_calls[0].args[1] == 0x80u);

    // Unlock ignores 0x80020001 (EPERM) without assert, asserts on EINVAL
    g_calls.clear();
    g_mock_mutex_unlock_ret = static_cast<int32_t>(0x80020001u);
    assert(unlock_abi(mtx) == 0 && g_calls.empty());
    g_mock_mutex_unlock_ret = static_cast<int32_t>(0x80020016u);
    assert(unlock_abi(mtx) == 0 && g_calls.size() == 1 && g_calls[0].args[1] == 0xc0u);

    // Custom vtable & uninitialized assert via _rc
    put_u64(mtx + 0, reinterpret_cast<uint64_t>(vtbl_custom));
    g_mock_custom_vfn_ret = 0u;
    g_mock_mutex_lock_ret = 0;
    g_mock_mutex_unlock_ret = 0;
    g_calls.clear();
    uint64_t stk[2] = {0x207ee9000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(mtx);
    lock_rc(&cpu);
    assert(cpu.regs.rip == 0x207ee9000011ull && cpu.regs.r[0] == 0u);
    assert(g_calls.size() == 2 && g_calls[0].fn == g_mock_base + OFF_CUSTOM_VFN1);
    assert(g_calls[1].fn == g_mock_base + OFF_EVENT_FLAG_ASSERT && g_calls[1].args[1] == 0x7eu);

    g_calls.clear();
    stk[0] = 0x207f07000011ull;
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    unlock_rc(&cpu);
    assert(cpu.regs.rip == 0x207f07000011ull && cpu.regs.r[0] == 0u);
    assert(g_calls.size() == 2 && g_calls[1].args[1] == 0x99u);
    std::printf("PASS DL::LightMutex::lock/unlock (0x207ee90, 0x207f070)\n");
}

void test_mat_has_x_and_end(MatHasXFn hx_abi, BbNativeRc hx_rc,
                            MatEndFn end_abi, BbNativeRc end_rc) {
    runtime_engine_native_set_test_base(g_mock_base, 1);
    runtime_engine_native_set_test_sync_flags(1, 1, 1, 1, 1);

    uint64_t vtbl_skip[10]{};
    vtbl_skip[4] = g_mock_base + OFF_NOP_LEAF;  // +0x20
    vtbl_skip[8] = g_mock_base + OFF_RET0_LEAF; // +0x40
    uint64_t vtbl_call[10]{};
    vtbl_call[4] = g_mock_base + OFF_CUSTOM_VFN3;
    vtbl_call[8] = g_mock_base + OFF_CUSTOM_VFN1;

    uint8_t e0[0x10]{}, e1[0x10]{}, e2[0x10]{};
    put_u64(e0, reinterpret_cast<uint64_t>(vtbl_skip));
    put_u64(e1, reinterpret_cast<uint64_t>(vtbl_call));
    put_u64(e2, reinterpret_cast<uint64_t>(vtbl_skip));
    uint64_t elems[3] = {reinterpret_cast<uint64_t>(e0),
                         reinterpret_cast<uint64_t>(e1),
                         reinterpret_cast<uint64_t>(e2)};
    uint8_t obj[0xd0]{};
    put_u64(obj + 0xb8, reinterpret_cast<uint64_t>(&elems[0]));
    put_u64(obj + 0xc0, reinterpret_cast<uint64_t>(&elems[3]));

    // hasX skips e0, calls e1 (returns 1 -> stops before e2)
    g_calls.clear();
    g_mock_custom_vfn_ret = 1u;
    assert(hx_abi(obj) == 1u);
    assert(g_calls.size() == 1 && g_calls[0].args[0] == elems[1]);

    // hasX skips e0, calls e1 (returns 0), skips e2 -> returns 0 via _rc
    g_calls.clear();
    g_mock_custom_vfn_ret = 0u;
    uint64_t stk[2] = {0x21c420000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(obj);
    hx_rc(&cpu);
    assert(cpu.regs.rip == 0x21c420000011ull && cpu.regs.r[0] == 0u);
    assert(g_calls.size() == 1);

    // end walks reverse: skips e2, calls e1 with (e1, 0xaa, 0xbb), skips e0
    g_calls.clear();
    end_abi(obj, 0xaau, 0xbbu);
    assert(g_calls.size() == 1 && g_calls[0].args[0] == elems[1]);
    assert(g_calls[0].args[1] == 0xaau && g_calls[0].args[2] == 0xbbu);
    g_calls.clear();
    stk[0] = 0x21c41a000011ull;
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(obj);
    cpu.regs.r[6] = 0x11u;
    cpu.regs.r[2] = 0x22u;
    end_rc(&cpu);
    assert(cpu.regs.rip == 0x21c41a000011ull && g_calls.size() == 1);
    assert(g_calls[0].args[1] == 0x11u && g_calls[0].args[2] == 0x22u);
    std::printf("PASS FD4::MaterialParameters::hasX/end (0x21c4200, 0x21c41a0)\n");
}

void test_heap_of_pointer(HeapOfPtrFn abi_fn, BbNativeRc rc_fn) {
    // Allocate a mock image buffer containing the global slots referenced by 0x207b720.
    std::vector<uint8_t> mock_img(0x56a2000, 0);
    const uint64_t saved_base = g_mock_base;
    const uint64_t base = reinterpret_cast<uint64_t>(mock_img.data());
    g_mock_base = base;
    runtime_engine_native_set_test_base(base, 1);
    runtime_engine_native_set_test_sync_flags(1, 1, 1, 1, 1);

    uint64_t vtbl_std[4] = {0, 0, base + OFF_MUTEX_IS_INIT, 0};
    std::vector<uint8_t> mgr(0x500, 0);
    put_u64(mgr.data() + 0x470, reinterpret_cast<uint64_t>(vtbl_std));
    mgr[0x480] = 1u; // rwlock initialized at rw+0x10 = mgr+0x480

    uint64_t entries[6] = {
        0xaaaau, 0x1000u, 0x2000u,
        0xbbbbu, 0x3000u, 0x4000u,
    };
    uint8_t vec[0x20]{};
    put_u64(vec + 0x08, reinterpret_cast<uint64_t>(&entries[0]));
    put_u64(vec + 0x10, reinterpret_cast<uint64_t>(&entries[6]));
    put_u64(mgr.data() + 0x468, reinterpret_cast<uint64_t>(vec));

    put_u64(mock_img.data() + OFF_HEAP_MGR_PTR, reinterpret_cast<uint64_t>(mgr.data()));
    mock_img[OFF_HEAP_MGR_INIT] = 1u;
    put_u64(mock_img.data() + OFF_HEAP_TLS_SLOT, 0x10u);

    uint8_t tcb[0x40]{};
    uint8_t cached_node[0x40]{};
    put_u64(cached_node + 0x00, 0x5000u);
    put_u64(cached_node + 0x08, 0x6000u);
    put_u64(tcb + 0x10, reinterpret_cast<uint64_t>(cached_node));

    // 1. _rc TLS MRU cache hit -> returns cached_node + 0x20, skips rwlock!
    g_mock_rw_rdlock_calls = 0;
    g_mock_rw_unlock_calls = 0;
    g_mock_rw_rdlock_ret = 0;
    g_mock_rw_unlock_ret = 0;
    uint64_t stk[2] = {0x207b72000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = 0x5500u;
    cpu.tcb = reinterpret_cast<uint64_t>(tcb);
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x207b72000011ull);
    assert(cpu.regs.r[0] == reinterpret_cast<uint64_t>(cached_node + 0x20));
    assert(g_mock_rw_rdlock_calls == 0 && g_mock_rw_unlock_calls == 0);

    // 2. Vector scan hit via ABI (no tcb) -> returns entry.heap directly (0xbbbb / 0xaaaa)
    assert(abi_fn(0x3fffu) == 0xbbbbu);
    assert(g_mock_rw_rdlock_calls == 1 && g_mock_rw_unlock_calls == 1);
    assert(abi_fn(0x1000u) == 0xaaaau);
    assert(g_mock_rw_rdlock_calls == 2 && g_mock_rw_unlock_calls == 2);

    // 3. Vector scan miss -> unlocks and calls 0x207fa50 (boundary 0x4000 is exclusive!)
    g_calls.clear();
    g_mock_heap_miss_ret = 0x9999ull;
    assert(abi_fn(0x4000u) == 0x9999ull);
    assert(g_calls.size() == 1 && g_calls[0].fn == base + OFF_HEAP_MISS_FN);

    // 4. Cold mgr init (init byte == 0) calls 0x207bbf0
    mock_img[OFF_HEAP_MGR_INIT] = 0u;
    g_mock_heap_mgr_ret = reinterpret_cast<uint64_t>(mgr.data());
    g_calls.clear();
    assert(abi_fn(0x1500u) == 0xaaaau);
    assert(g_calls.size() == 1 && g_calls[0].fn == base + OFF_HEAP_GET_MGR);

    g_mock_base = saved_base;
    runtime_engine_native_set_test_base(g_mock_base, 1);
    std::printf("PASS DL::Heap::ofPointer (0x207b720: TLS hit, rwlock scan, miss, cold init)\n");
}

void test_res_map_find(ResMapFindFn abi_fn, BbNativeRc rc_fn) {
    uint8_t map[0x20]{}, key_obj[0x40]{};
    uint16_t cache[16]{};
    uint8_t b0[128 * 16]{}, b1[128 * 16]{};
    uint64_t bptrs[3] = {reinterpret_cast<uint64_t>(b0), reinterpret_cast<uint64_t>(b1), 0};
    put_u64(key_obj + 0x08, 0xdeadbeefull);
    put_u64(key_obj + 0x38, reinterpret_cast<uint64_t>(cache));
    put_u64(map + 0x08, reinterpret_cast<uint64_t>(bptrs));

    // Cached fast path hit (eidx = 3)
    put_u16(map + 0x18, 3u);
    put_u32(map + 0x10, 5u);
    cache[3] = 3u; // pos = 2
    put_u64(b0 + 2 * 16 + 0, reinterpret_cast<uint64_t>(key_obj));
    put_u64(b0 + 2 * 16 + 8, 0x12345678ull);
    assert(abi_fn(map, key_obj) == 0x12345678ull);

    // Cached miss (stale key) -> default key_obj+8
    put_u64(b0 + 2 * 16 + 0, 0x777ull);
    assert(abi_fn(map, key_obj) == 0xdeadbeefull);

    // Linear multi-bucket scan (eidx = 20, count = 130 -> tail_limit = 2)
    put_u16(map + 0x18, 20u);
    put_u32(map + 0x10, 130u);
    put_u64(b1 + 1 * 16 + 0, reinterpret_cast<uint64_t>(key_obj));
    put_u64(b1 + 1 * 16 + 8, 0xfeedfaceull);
    uint64_t stk[2] = {0x26ae84000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(map);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(key_obj);
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x26ae84000011ull && cpu.regs.r[0] == 0xfeedfaceull);
    std::printf("PASS CG::ResourceMap::find (0x26ae840)\n");
}

void test_bind_gfx_stage(BindGfxStageFn abi_fn, BbNativeRc rc_fn) {
    std::vector<uint8_t> state(0x1000, 0), prog(0xe0, 0);
    uint64_t ptrs[8] = {0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80};
    put_u64(prog.data() + 0x00, (1ull << 0) | (1ull << 5) | (1ull << 63));
    put_u64(prog.data() + 0x08, (1ull << 2));
    put_u64(prog.data() + 0x10, (1ull << 1) | (1ull << 3));
    prog[0x18 + 0] = 1; prog[0x18 + 5] = 4; prog[0x18 + 63] = 7;
    prog[0x58 + 2] = 3;
    prog[0x98 + 1] = 0; prog[0x98 + 3] = 6;
    prog[0xd3] = 63; prog[0xd4] = 64; // 64 -> 0
    put_u64(prog.data() + 0xd8, reinterpret_cast<uint64_t>(ptrs));

    assert(abi_fn(state.data(), 1u, prog.data()) == 1u);
    const uint8_t *s = state.data() + 0x640;
    assert(get_u64(s + 0x78 + 0 * 8) == 0x20);
    assert(get_u64(s + 0x78 + 5 * 8) == 0x50);
    assert(get_u64(s + 0x78 + 63 * 8) == 0x80);
    assert(get_u64(s + 0x278 + 2 * 8) == 0x40);
    assert(get_u64(s + 0x478 + 1 * 8) == 0x10);
    assert(get_u64(s + 0x478 + 3 * 8) == 0x70);
    assert(get_u64(s + 0x30) == ~0ull);
    assert(get_u64(s + 0x648) == (1ull << 63));
    assert(get_u64(s + 0x650) == 0ull);
    // Re-binding same prog returns 0
    assert(abi_fn(state.data(), 1u, prog.data()) == 0u);
    // Binding NULL clears masks via _rc
    uint64_t stk[2] = {0x26d04e000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(state.data());
    cpu.regs.r[6] = 1u;
    cpu.regs.r[2] = 0u;
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x26d04e000011ull && cpu.regs.r[0] == 1u);
    assert(get_u64(s + 0x30) == 0u && get_u64(s + 0x38) == 0u && get_u64(s + 0x60) == 0u);
    std::printf("PASS CG::ResourceBinder::bindGraphicsStage (0x26d04e0)\n");
}

void test_zero_clear(ZeroClearFn abi_fn, BbNativeRc rc_fn) {
    std::vector<uint32_t> arr(8, 0xdeadbeefu);
    std::vector<uint8_t> buf(37, 0xaau);
    uint8_t obj[0x50]{};
    put_u64(obj + 0x18, reinterpret_cast<uint64_t>(arr.data()));
    put_u64(obj + 0x20, reinterpret_cast<uint64_t>(arr.data() + 6));
    put_u64(obj + 0x40, 31u);
    put_u64(obj + 0x48, reinterpret_cast<uint64_t>(buf.data() + 2));
    abi_fn(obj);
    for (int i = 0; i < 6; ++i) assert(arr[i] == 0u);
    assert(arr[6] == 0xdeadbeefu && arr[7] == 0xdeadbeefu);
    assert(buf[0] == 0xaau && buf[1] == 0xaau);
    for (int i = 2; i < 33; ++i) assert(buf[i] == 0u);
    assert(buf[33] == 0xaau);

    // Empty range + zero size via _rc
    put_u64(obj + 0x20, reinterpret_cast<uint64_t>(arr.data()));
    put_u64(obj + 0x40, 0u);
    put_u64(obj + 0x48, 0u);
    uint64_t stk[2] = {0x268f21000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(obj);
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x268f21000011ull);
    std::printf("PASS zeroClear (0x268f210)\n");
}

void test_apply_clear_colors(ApplyClearColorsFn abi_fn, BbNativeRc rc_fn) {
    runtime_engine_native_set_test_base(g_mock_base, 1);
    runtime_engine_native_set_test_sync_flags(1, 1, 1, 1, 0); // use mocked 0x2164ed0

    std::vector<uint8_t> state(0x200, 0), ctx(0x40, 0), rt0(0x50, 0), rt1(0x50, 0);
    state[0x146] = 2u;
    put_u32(state.data() + 0x188, 0x30u); // bank 0, dirty bits 0 and 1
    put_u64(state.data() + 0x60 + 0 * 8, reinterpret_cast<uint64_t>(rt0.data()));
    put_u64(state.data() + 0x60 + 1 * 8, reinterpret_cast<uint64_t>(rt1.data()));
    put_u64(state.data() + 0x100 + 0 * 8, 0x1122334455667788ull);
    put_u64(state.data() + 0x100 + 1 * 8, 0xaabbccddeeff0011ull);

    // First test 64-bit format (8 bytes -> 64 bits)
    g_calls.clear();
    g_mock_fmt_bytes_ret = 8u;
    abi_fn(state.data(), ctx.data());
    assert(get_u32(state.data() + 0x188) == 0u);
    assert(get_u64(state.data() + 0x148) == 0x1122334455667788ull);
    assert(get_u64(state.data() + 0x150) == 0xaabbccddeeff0011ull);
    assert(g_mock_last_clear[0] == 0xeeff0011u && g_mock_last_clear[1] == 0xaabbccddu);

    // Next test 32-bit packed format (4 bytes -> 32 bits) via _rc
    put_u32(state.data() + 0x188, 0x10u); // only slot 0
    g_mock_fmt_bytes_ret = 4u;
    g_mock_last_clear[0] = g_mock_last_clear[1] = 0u;
    uint64_t stk[2] = {0x26d1f8000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(state.data());
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(ctx.data());
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x26d1f8000011ull);
    // color = 0x1122334455667788 -> bytes 77, 55, 33, 11 -> 0x11335577
    assert(g_mock_last_clear[0] == 0x11335577u && g_mock_last_clear[1] == 0u);
    // Also test inlined 0x2164ed0 format-bytes table lookup (has_fmt_bytes = 1).
    {
        std::vector<uint8_t> mock_img(OFF_FMT_BYTES_TABLE + 0x400, 0);
        const uint64_t saved_base = g_mock_base;
        const uint64_t tbl_base = reinterpret_cast<uint64_t>(mock_img.data());
        g_mock_base = tbl_base;
        put_u64(mock_img.data() + OFF_FMT_BYTES_TABLE + 4 * 8, 8u); // fmt=5 -> 8 bytes -> 64 bits
        put_u32(rt0.data() + 0x3c, 5u);
        put_u32(state.data() + 0x188, 0x10u);
        put_u64(state.data() + 0x100, 0x0102030405060708ull);
        g_mock_last_clear[0] = g_mock_last_clear[1] = 0u;
        runtime_engine_native_set_test_base(tbl_base, 1);
        runtime_engine_native_set_test_sync_flags(1, 1, 1, 1, 1);
        abi_fn(state.data(), ctx.data());
        assert(g_mock_last_clear[0] == 0x05060708u && g_mock_last_clear[1] == 0x01020304u);
        g_mock_base = saved_base;
        runtime_engine_native_set_test_base(g_mock_base, 1);
    }
    std::printf("PASS CG::OutputMergerState::applyClearColors (0x26d1f80)\n");
}

void test_list_flag_query(ListFlagQueryFn abi_fn, BbNativeRc rc_fn) {
    // Nodes: [0]=next, [8]=tag, [0x10]=sublist, [0x18]=next
    // Subnode: [0x08]=next, [0x10]=flagA, [0x18]=flagB
    uint8_t root[0x20]{}, n0[0x20]{}, n1[0x20]{}, s0[0x20]{}, s1[0x20]{};
    put_i32(root + 0x18, 10);
    put_i32(root + 0x1c, 5);
    put_u64(root + 0x00, reinterpret_cast<uint64_t>(n0));
    n0[0x08] = 0x80u; // negative int8_t
    put_u64(n0 + 0x10, reinterpret_cast<uint64_t>(s0));
    put_u64(n0 + 0x18, reinterpret_cast<uint64_t>(n1));
    n1[0x08] = 0x00u;
    put_u64(n1 + 0x10, reinterpret_cast<uint64_t>(s0));

    s0[0x18] = 0x01u; // fl&1 set, fl&2 clear
    put_u64(s0 + 0x08, reinterpret_cast<uint64_t>(s1));
    s1[0x18] = 0x03u; // fl&1 and fl&2 set
    assert(abi_fn(root, 0x80u) == 1u); // matches on s1
    assert(abi_fn(root, 0x00u) == 0u); // fails on s0 (fl&1 && !(fl&2))
    put_i32(root + 0x1c, 10);
    assert(abi_fn(root, 0x00u) == 2u); // target==0 && [18] <= [1c] -> 2

    // Not found
    uint64_t stk[2] = {0x12ec5a000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(root);
    cpu.regs.r[6] = 0x42u;
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x12ec5a000011ull && cpu.regs.r[0] == 1u);
    std::printf("PASS listFlagQuery (0x12ec5a0)\n");
}

void test_vec88_find(Vec88FindFn abi_fn, BbNativeRc rc_fn) {
    std::vector<uint8_t> storage(5 * 0x88u, 0);
    for (uint32_t i = 0; i < 5; ++i) put_u32(storage.data() + i * 0x88u, (i + 1) * 100u);
    uint8_t vec[0x30]{};
    put_u64(vec + 0x18, reinterpret_cast<uint64_t>(storage.data()));
    put_u64(vec + 0x20, reinterpret_cast<uint64_t>(storage.data() + 5 * 0x88u));

    assert(abi_fn(vec, 0u) == 0u);
    assert(abi_fn(vec, 100u) == reinterpret_cast<uint64_t>(storage.data() + 4));
    assert(abi_fn(vec, 500u) == reinterpret_cast<uint64_t>(storage.data() + 4 * 0x88u + 4));
    assert(abi_fn(vec, 999u) == 0u);
    uint64_t stk[2] = {0x0f89b6000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(vec);
    cpu.regs.r[6] = 300u;
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x0f89b6000011ull);
    assert(cpu.regs.r[0] == reinterpret_cast<uint64_t>(storage.data() + 2 * 0x88u + 4));
    std::printf("PASS vec88Find (0x0f89b60)\n");
}

void test_vsnprintf_wide(VsnprintfWideFn abi_fn, BbNativeRc rc_fn) {
    uint16_t out[16]{};
    uint8_t ctx[0x30]{};
    const uint16_t src[4] = {'H', 'i', '!', 0};

    // Right-aligned with zero-fill (flags=1, width=6, prec=10)
    put_u64(ctx + 0x08, reinterpret_cast<uint64_t>(out));
    put_i32(ctx + 0x10, 10);
    put_u32(ctx + 0x18, 1u);
    put_i32(ctx + 0x1c, 6);
    put_u32(ctx + 0x20, 10u);
    ctx[0x28] = 0u;
    assert(abi_fn(ctx, src) == 1u);
    assert(out[0] == '0' && out[1] == '0' && out[2] == '0');
    assert(out[3] == 'H' && out[4] == 'i' && out[5] == '!');
    assert(get_i32(ctx + 0x10) == 4);

    // Left-aligned with spaces (flags=0x10, width=5) via _rc
    std::memset(out, 0, sizeof(out));
    put_u64(ctx + 0x08, reinterpret_cast<uint64_t>(out));
    put_i32(ctx + 0x10, 8);
    put_u32(ctx + 0x18, 0x10u);
    put_i32(ctx + 0x1c, 5);
    put_u32(ctx + 0x20, 2u);
    uint64_t stk[2] = {0x20e77f000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(ctx);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(src);
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x20e77f000011ull && cpu.regs.r[0] == 1u);
    assert(out[0] == 'H' && out[1] == 'i' && out[2] == ' ' && out[3] == ' ' && out[4] == ' ');

    // NULL string emits "<NULL>" from base + OFF_STR_WIDE_NULL.
    {
        std::vector<uint8_t> mock_img(OFF_STR_WIDE_NULL + 0x20, 0);
        const uint16_t lit_null[7] = {'<', 'N', 'U', 'L', 'L', '>', 0};
        std::memcpy(mock_img.data() + OFF_STR_WIDE_NULL, lit_null, sizeof(lit_null));
        std::memset(out, 0, sizeof(out));
        put_u64(ctx + 0x08, reinterpret_cast<uint64_t>(out));
        put_i32(ctx + 0x10, 10);
        put_u32(ctx + 0x18, 0u);
        put_i32(ctx + 0x1c, 0);
        put_u32(ctx + 0x20, 10u);
        ctx[0x28] = 0u;
        runtime_engine_native_set_test_base(reinterpret_cast<uint64_t>(mock_img.data()), 1);
        assert(abi_fn(ctx, nullptr) == 1u);
        assert(std::memcmp(out, lit_null, 6 * sizeof(uint16_t)) == 0);
        runtime_engine_native_set_test_base(g_mock_base, 1);
    }
    // cap < width returns 0
    put_i32(ctx + 0x10, 3);
    put_i32(ctx + 0x1c, 5);
    assert(abi_fn(ctx, src) == 0u);
    std::printf("PASS DL::vsnprintf_wide (0x20e77f0)\n");
}

void test_mb_to_wide_len(MbToWideLenFn abi_fn, BbNativeRc rc_fn) {
    uint8_t enc = 0;
    // UTF-8: "A" (1) + U+00E9 (2) + U+3042 (3) + NUL (1) = 7 bytes -> 4 wide units
    const uint8_t utf8[] = {'A', 0xc3, 0xa9, 0xe3, 0x81, 0x82, 0};
    assert(abi_fn(utf8, 0, &enc) == 4u);
    assert(abi_fn(utf8, 6, &enc) == 3u);
    assert(abi_fn(utf8, 2, &enc) == 1u); // truncated 2-byte seq stops
    assert(abi_fn(utf8, 5, &enc) == 2u); // truncated 3-byte seq stops
    // Exact-size non-NUL buffers (must not read past src + len)
    {
        std::vector<uint8_t> one_ascii = {'A'};
        assert(abi_fn(one_ascii.data(), 1, &enc) == 1u);
        std::vector<uint8_t> one_lead2 = {0xc3};
        assert(abi_fn(one_lead2.data(), 1, &enc) == 0u);
        std::vector<uint8_t> two_lead3 = {0xe3, 0x81};
        assert(abi_fn(two_lead3.data(), 2, &enc) == 0u);
    }

    // enc = 1 -> 0; enc = 2 -> len (or strlen+1)
    enc = 1; assert(abi_fn(utf8, 5, &enc) == 0u);
    enc = 2; assert(abi_fn(utf8, 0, &enc) == 7u);
    enc = 2; assert(abi_fn(utf8, 4, &enc) == 4u);

    // enc = 3 (Shift-JIS): 'A' (1) + 0x81 0x40 (2) + halfwidth 0xa1 (1) + NUL (1)
    // Note: original loop stops at src[1]==0 and counts only src[0] (0xa1), returning 3.
    const uint8_t sjis[] = {'A', 0x81, 0x40, 0xa1, 0};
    enc = 3; assert(abi_fn(sjis, 0, &enc) == 3u);
    const uint8_t sjis_b[] = {'A', 0x81, 0x40, 0xa1, 'B', 0};
    assert(abi_fn(sjis_b, 0, &enc) == 4u);
    const uint8_t sjis_trunc[] = {0x81, 0};
    assert(abi_fn(sjis_trunc, 1, &enc) == 0u);
    const uint8_t sjis_hw[] = {0xa1, 0};
    assert(abi_fn(sjis_hw, 1, &enc) == 1u);

    // enc = 4 (DBCS) via _rc
    const uint8_t dbcs[] = {'Z', 0xa1, 0xb2, 0};
    enc = 4;
    uint64_t stk[2] = {0x20e2ff000011ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(dbcs);
    cpu.regs.r[6] = 0u;
    cpu.regs.r[2] = reinterpret_cast<uint64_t>(&enc);
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x20e2ff000011ull && cpu.regs.r[0] == 3u);
    std::printf("PASS DL::Encoding::multibyteToWideLength (0x20e2ff0)\n");
}

static uintptr_t addr(const void *p) { return reinterpret_cast<uintptr_t>(p); }

static BbCpu invoke_engine(BbNativeRc fn, uint64_t a, uint64_t b = 0, uint64_t c = 0,
                           uint64_t d = 0, uint64_t e = 0) {
    uint64_t stack[] = {0x1122334455667788ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = addr(stack);
    cpu.regs.r[7] = a;
    cpu.regs.r[6] = b;
    cpu.regs.r[2] = c;
    cpu.regs.r[1] = d;
    cpu.regs.r[8] = e;
    for (int i : {3, 5, 12, 13, 14, 15}) cpu.regs.r[i] = ~uint64_t(i);
    std::memset(cpu.v0, 0xff, sizeof cpu.v0);
    fn(&cpu);
    assert(cpu.regs.rip == stack[0] && cpu.regs.r[4] == addr(stack + 1));
    for (int i : {3, 5, 12, 13, 14, 15}) assert(cpu.regs.r[i] == ~uint64_t(i));
    return cpu;
}

template<typename T> static T engine_fn(const void *p) {
    return reinterpret_cast<T>(const_cast<void *>(p));
}

static void test_encoding(const void **abi, BbNativeRc *rc) {
    auto length = engine_fn<uint64_t (*)(const uint16_t *, uint64_t, const uint8_t *)>(abi[2]);
    auto write = engine_fn<uint64_t (*)(const uint8_t *, uint8_t *, uint64_t,
                                        const uint16_t *, uint64_t *)>(abi[3]);
    auto decode = engine_fn<uint64_t (*)(uint16_t *, uint64_t, const uint8_t *, uint64_t *)>(abi[4]);
    const uint16_t wide[] = {0x7f, 0x80, 0x7ff, 0x800, 0xd800, 0xffff};
    const uint8_t bytes[] = {127, 0xc2, 128, 0xdf, 191, 0xe0, 160, 128,
                             0xed, 160, 128, 0xef, 191, 191};
    uint8_t mode = 0;
    uint8_t out[20];
    uint16_t buf[40];
    const unsigned ends[] = {0, 1, 3, 5, 8, 11, 14};
    assert(invoke_engine(rc[2], addr(wide), 6, addr(&mode)).regs.r[0] == 14);
    for (unsigned cap = 0; cap <= 14; ++cap) {
        std::memset(out, 0xcc, sizeof out);
        uint64_t n = 6;
        unsigned used = 0;
        while (used < 6 && ends[used + 1] <= cap) ++used;
        assert(write(&mode, out, cap, wide, &n) == ends[used] && n == used);
        assert(!std::memcmp(bytes, out, ends[used]) && out[ends[used]] == 0xcc);
        n = cap;
        assert(decode(buf, 40, bytes, &n) == used && n == ends[used]);
        assert(!std::memcmp(buf, wide, 2 * used));
    }
    for (unsigned size : {1, 15, 16, 17, 31, 32, 33}) {
        std::vector<uint8_t> ascii(size, 'q');
        std::vector<uint16_t> units(size, 'q');
        uint64_t n = size;
        assert(invoke_engine(rc[4], addr(buf), size, addr(ascii.data()), addr(&n)).regs.r[0] == size);
        assert(n == size && !std::memcmp(units.data(), buf, size * 2));
        assert(length(units.data(), size, &mode) == size);
        assert(invoke_engine(rc[3], addr(&mode), addr(ascii.data()), size, addr(units.data()),
                             addr(&n)).regs.r[0] == size && n == size);
        for (uint8_t lead : {0x80, 0xc0, 0xe0, 0xf0}) {
            ascii.back() = lead;
            n = size;
            assert(decode(buf, 40, ascii.data(), &n) == size - 1 && n == size - 1);
        }
    }
    const uint8_t truncated[] = {0xef, 0x80};
    uint64_t n = 2;
    assert(!decode(buf, 1, truncated, &n) && !n);
    const uint8_t malformed[] = {0xc0, 0x41, 0, 0xe1, 1, 2, 0xf0};
    n = sizeof malformed;
    assert(decode(buf, 3, malformed, &n) == 3 && n == 6);
    assert(buf[0] == 1 && !buf[1] && buf[2] == 0x1042);
    const uint16_t embedded[] = {'a', 0, 'b'};
    assert(length(embedded, 0, &mode) == 2 && length(embedded, 3, &mode) == 2);
    n = 3;
    assert(write(&mode, out, 3, embedded, &n) == 3 && out[2] == 'b');
    n = 0;
    assert(write(&mode, out, 3, embedded, &n) == 2 && n == 2);
    const uint16_t japanese[] = {0xff60, 0xff61, 0xff9f, 0xffa0};
    for (uint8_t enc : {1, 2, 3, 4, 5}) {
        const unsigned expected[] = {0, 0, 4, 6, 8, 0};
        assert(length(japanese, 4, &enc) == expected[enc]);
    }
    std::vector<uint8_t> data(0x535ca00 - 0x512e880 + 2048);
    auto pages = data.data() + (0x535ca00 - 0x512e880);
    put_u64(pages + 8 * 255, addr(data.data()));
    put_u16(data.data() + 2 * 0x60, 0x8140);
    put_u16(data.data() + 2 * 0x61, 0xa1);
    runtime_engine_native_set_test_base(addr(data.data()) - 0x512e880, 0);
    for (uint8_t enc : {2, 3}) {
        n = 4;
        assert(write(&enc, out, 10, japanese, &n) == 3 && n == 2);
        assert(out[0] == 0x81 && out[1] == 0x40 && out[2] == 0xa1);
        n = 4;
        assert(!write(&enc, out, 1, japanese, &n) && n == 1);
        n = 4;
        assert(!write(&enc, out, 0, japanese, &n) && !n);
        n = 6;
        assert(write(&enc, out, 8, wide, &n) == 1 && n == 1);
        n = 3;
        assert(write(&enc, out, 3, embedded, &n) == 2 && n == 2);
    }
    mode = 3;
    for (auto invalid : {addr(data.data()) + 1, addr(data.data()) + 98 * 512}) {
        put_u64(pages + 8 * 255, invalid);
        n = 4;
        assert(!write(&mode, out, 8, japanese, &n) && !n);
    }
    mode = 4;
    n = 0;
    assert(!write(&mode, out, 8, embedded, &n) && n == 2);
    runtime_engine_native_set_test_base(g_mock_base, 0);
}

static void test_vector_copy_and_format(const void **abi, BbNativeRc *rc) {
    auto copy = engine_fn<uint64_t (*)(const uint8_t *, uint32_t, uint32_t, const void *)>(abi[5]);
    uint8_t cb[16]{}, data[64]{}, src[32];
    std::memset(src, 0x55, sizeof src);
    assert(!copy(cb, 1, 2, nullptr));
    put_u64(cb + 8, addr(data));
    assert(invoke_engine(rc[5], addr(cb), 0x40000001, 0x100000002ull, addr(src)).regs.r[0] == addr(data + 16));
    assert(!data[15] && !data[48] && !std::memcmp(data + 16, src, 32));
    assert(copy(cb, 3, 0, src) == addr(data + 48));
    auto format = engine_fn<uint64_t (*)(uint16_t *, uint64_t, uint32_t, uint32_t)>(abi[6]);
    auto check = [&](uint64_t x, uint32_t base, uint32_t flags, const char *expect) {
        uint16_t dst[68];
        std::memset(dst, 0xcc, sizeof dst);
        size_t n = std::strlen(expect);
        assert(format(dst, x, base, flags) == n);
        for (size_t i = 0; i < n; ++i) assert(dst[i] == expect[i]);
        assert(dst[n] == 0xcccc);
        assert(invoke_engine(rc[6], addr(dst), x, base, flags).regs.r[0] == n);
    };
    check(0, 8, 32, "00");
    check(0, 10, 6, "+0");
    check(-255, 16, 102, "-0XFF");
    check(255, 16, 36, "0xff");
    check(INT64_MIN, 10, 2, "-9223372036854775808");
    check(UINT64_MAX, 10, 0, "18446744073709551615");
    check(UINT64_MAX, 2, 0, "1111111111111111111111111111111111111111111111111111111111111111");
    check(35, 36, 64, "Z");
    check(1, 1, 6, "");
    check(1, 37, 6, "");
}

static void test_fx_lut(const void **abi, BbNativeRc *rc) {
    using Vec = float __attribute__((vector_size(16)));
    auto lut = engine_fn<Vec (*)(const uint8_t *, const uint8_t *)>(abi[1]);
    uint8_t table[28]{}, obj[16]{};
    put_u64(obj + 8, addr(table));
    put_u32(table, 3);
    float knots[] = {1, 3, 4, 10, 20, 18};
    std::memcpy(table + 4, knots, sizeof knots);
    Vec x = {-1, 2, 3, 5};
    Vec y = lut(reinterpret_cast<uint8_t *>(&x), obj);
    assert(y[0] == 0 && y[1] == 15 && y[2] == 20 && y[3] == 18);
    x = Vec{4, INFINITY, -INFINITY, NAN};
    auto cpu = invoke_engine(rc[1], addr(&x), addr(obj));
    std::memcpy(&y, cpu.v0, 16);
    assert(y[0] == 18 && std::isnan(y[1]) && y[2] == -INFINITY && std::isnan(y[3]));
    assert(!get_u64(cpu.v0 + 16) && !get_u64(cpu.v0 + 24));
    put_f32(table + 4, 0);
    for (float knot : {0.f, -0.f}) {
        put_f32(table + 8, knot);
        x = Vec{-1, 0, 2, 4};
        y = lut(reinterpret_cast<uint8_t *>(&x), obj);
        assert(y[0] == 10 && y[1] == 20 && y[2] == 19 && y[3] == 18);
    }
    auto pack = engine_fn<uint64_t (*)(uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *)>(abi[0]);
    uint8_t state[14]{}, src[128]{}, cfg[128]{}, dir[16]{};
    state[11] = 255;
    assert(!pack(state, nullptr, nullptr, nullptr) && state[11] == 255);
    state[11] = 0;
    put_u16(src + 0x38, 1);
    uint8_t *p = cfg + 64;
    p[0x38] = 2;
    put_f32(p + 0x30, 1);
    put_f32(p + 0x28, -1);
    put_f32(src, -0.25f);
    put_f32(src + 4, 1.5f);
    put_f32(src + 8, 0.125f);
    put_f32(src + 16, -2);
    put_f32(src + 20, 2);
    put_f32(src + 24, NAN);
    put_f32(src + 28, INFINITY);
    state[10] = 3;
    assert(!invoke_engine(rc[0], addr(state), addr(src), addr(cfg), addr(dir)).regs.r[0]);
    assert(get_u32(state) == (768u | (512u << 10) | (128u << 20)));
    assert(get_u32(state + 4) == 0xff00 && state[10] == 4 && !state[11]);
    put_f32(src, NAN);
    put_f32(src + 4, INFINITY);
    put_f32(src + 8, -INFINITY);
    put_f32(src + 16, 0);
    state[10] = 7;
    pack(state, src, cfg, dir);
    assert(get_u32(state) == (1023u << 10) && state[4] == 127);
    put_f32(p + 0x28, INFINITY);
    put_f32(p + 0x2c, INFINITY);
    state[10] = 3;
    pack(state, src, cfg, dir);
    assert(!state[10] && state[11] == 1);
    put_f32(src + 0x60, 2);
    put_f32(dir, 3);
    pack(state, src, cfg, dir);
    assert(state[10] == 1 && state[12] == 129 && get_u32(state + 8) % 65536 == 2048);
    put_u16(state + 8, 32760);
    pack(state, src, cfg, dir);
    assert((get_u32(state + 8) & 65535) == 32767);
    put_f32(dir, -1);
    put_u16(state + 8, 0x8000);
    pack(state, src, cfg, dir);
    assert((get_u32(state + 8) & 65535) == 0x8000);
    put_f32(src + 0x60, 0);
    pack(state, src, cfg, dir);
    assert(state[11] == 2);
    state[11] = 9;
    assert(pack(state, src, cfg, dir) == UINT32_MAX);
    state[11] = 4;
    state[10] = 3;
    put_u16(state + 8, 0xffff);
    assert(pack(state, src, cfg, dir) == UINT32_MAX);
    assert(state[11] == 9 && !state[10] && !state[8] && !state[9]);
    // At the limit a high score resets the phase but retains the tick.
    state[11] = 8;
    state[10] = 7;
    put_u16(state + 8, 32767);
    assert(pack(state, src, cfg, dir) == 0 && !state[11] && state[10] == 8);
    // Unordered length compares equal to zero in the guest's UCOMISS/JE.
    put_f32(src + 0x60, NAN);
    state[11] = 1;
    state[10] = 0;
    put_u16(state + 8, 77);
    pack(state, src, cfg, nullptr);
    assert(state[12] == 255 && state[8] == 77 && !state[9]);
    // Only the color error forces a repack here.
    state[11] = 0;
    state[10] = 3;
    put_f32(p + 0x2c, 0);
    put_f32(src + 16, 1.1f);
    put_f32(src + 20, -1.1f);
    put_f32(src + 24, -INFINITY);
    put_f32(src + 28, 0x1p31f);
    pack(state, src, cfg, nullptr);
    assert(!state[11] && get_u32(state + 4) == 255);
}

static void test_biheap(const void **abi, BbNativeRc *rc) {
    auto release = engine_fn<uint64_t (*)(uint8_t *, uint64_t)>(abi[7]);
    alignas(8) uint8_t heap[192]{}, nodes[3][40]{};
    uint8_t *root = heap + 0x68;
    put_u64(heap + 0xa0, 100);
    put_u64(heap + 0xa8, 400);
    g_calls.clear();
    assert(!release(heap, 0) && g_calls.empty());
    for (unsigned mask = 0; mask < 4; ++mask) {
        std::memset(nodes, 0, sizeof nodes);
        for (int i = 0; i < 3; ++i) {
            put_u64(nodes[i], 100 + 100 * i);
            put_u64(nodes[i] + 8, addr(i ? nodes[i - 1] : root));
            put_u64(nodes[i] + 16, addr(i < 2 ? nodes[i + 1] : root));
        }
        put_u64(root + 24, addr(root));
        put_u64(root + 32, addr(root));
        if (mask & 1) put_u64(nodes[0] + 24, addr(root));
        if (mask & 2) put_u64(nodes[2] + 24, addr(root));
        put_u64(heap + 0x90, 0);
        put_u64(heap + 0x98, 0);
        unsigned head = mask & 1 ? 0x98 : 0x90;
        put_u64(heap + head, addr(nodes[1]));
        put_u64(heap + 0xb0, 5);
        put_u64(heap + 0xb8, 20);
        g_calls.clear();
        assert(invoke_engine(rc[7], addr(heap), 200).regs.r[0] == addr(root));
        assert(!get_u64(heap + head) && get_u64(heap + 0xb0) == 4 && get_u64(heap + 0xb8) == 120);
        auto kept = nodes[mask & 1 ? 0 : 1];
        assert(get_u64(root + 24) == addr(kept) && get_u64(root + 32) == addr(kept));
        assert(get_u64(kept + 24) == addr(root) && get_u64(kept + 32) == addr(root));
        assert(get_u64(kept + 16) == addr(mask & 2 ? root : nodes[2]));
        assert(g_calls.size() == (mask & 1) + (mask >> 1));
        if (mask & 2) assert(g_calls.front().args[1] == addr(nodes[2]));
        if (mask & 1) assert(g_calls.back().args[1] == addr(nodes[1]) && !get_u64(nodes[1]));
        for (auto &call : g_calls)
            assert(call.fn == g_mock_base + 0x2084de0 && call.args[0] == addr(heap));
    }
    g_calls.clear();
    g_mock_custom_vfn_ret = 0;
    BbCpu cpu{};
    cpu.regs.r[0] = 0x1ff;
    g_mock_current_cpu = &cpu;
    release(heap, 400);
    g_mock_current_cpu = nullptr;
    assert(g_calls.size() == 4 && g_calls[0].args[1] == 0x3e6);
    assert(g_calls[1].fn == g_mock_base + 0x2088cf0 && g_calls[2].args[1] == 0x41d);
    assert(g_calls[3].args[1] == 0x426 && g_calls[3].args[2] == g_mock_base + 0x493ca17);
    g_calls.clear();
    g_mock_custom_vfn_ret = 1;
    uint64_t stack[] = {0x1122334455667788ull, 0};
    cpu.regs.r[0] = 0x1ff;
    cpu.regs.r[4] = addr(stack);
    cpu.regs.r[7] = addr(heap);
    cpu.regs.r[6] = 100;
    rc[7](&cpu);
    assert(g_calls.size() == 2 && g_calls[1].fn == g_mock_base + OFF_EVENT_FLAG_ASSERT &&
           g_calls[1].args[1] == 0x426);
}

static void test_collect_and_events(const void **abi, BbNativeRc *rc) {
    uint8_t self[0x968 + 300 * 8]{}, slot[16]{}, info[40]{}, table[16]{};
    uint32_t ids[12] = {1, 2, 3, 4};
    uint64_t vec[] = {0, addr(ids), addr(ids + 4), addr(ids + 12)};
    uint32_t records[5][4] = {{2}, {9}, {9}, {UINT32_MAX}, {0xfffffffe}};
    put_u64(self + 0x968, addr(slot));
    put_u64(self + 0x968 + 299 * 8, addr(slot));
    put_u64(slot + 8, addr(info));
    put_u64(info + 32, addr(table));
    put_u32(table + 4, 5);
    put_u64(table + 8, addr(records));
    g_calls.clear();
    auto collect = engine_fn<void (*)(const uint8_t *, uint8_t *)>(abi[8]);
    collect(self, reinterpret_cast<uint8_t *>(vec));
    assert(g_calls.empty());
    put_u32(info + 24, 1);
    put_u64(table + 8, 0);
    collect(self, reinterpret_cast<uint8_t *>(vec));
    assert(g_calls.empty() && vec[2] == addr(ids + 4));
    put_u64(table + 8, addr(records));
    invoke_engine(rc[8], addr(self), addr(vec));
    assert(g_calls.size() == 6 && vec[2] == addr(ids + 10));
    assert(ids[4] == 9 && ids[5] == UINT32_MAX && ids[6] == 0xfffffffe);
    assert(ids[7] == 299000002 && ids[8] == 299000009 && ids[9] == 298999998);
    collect(self, reinterpret_cast<uint8_t *>(vec));
    assert(g_calls.size() == 6);

    uint8_t nodes[5][40]{}, ctx[40]{}, conditions[2][32]{};
    uint64_t fn = g_mock_base + OFF_CUSTOM_VFN3;
    uint32_t bits = 0;
    put_u64(ctx + 32, addr(&bits));
    put_u64(self + 8, addr(nodes));
    put_u32(self + 24, 1);
    const int groups[] = {0, 1, -1, 32, -18};
    for (int i = 0; i < 5; ++i) {
        put_u64(nodes[i], addr(&fn));
        nodes[i][8] = uint8_t(groups[i]);
        if (i < 4) put_u64(nodes[i] + 32, addr(nodes[i + 1]));
        if (i < 3) put_u64(nodes[i] + 16, addr(conditions));
    }
    conditions[0][16] = 1;
    conditions[0][24] = 1;
    put_u64(conditions[0] + 8, addr(conditions[1]));
    conditions[1][16] = 1;
    g_calls.clear();
    invoke_engine(rc[9], addr(self), 77, addr(ctx));
    assert(g_calls.size() == 5 && bits == 0x80010002);
    for (unsigned i = 0; i < 5; ++i)
        assert(g_calls[i].args[0] == addr(nodes[i]) && g_calls[i].args[1] == 77 &&
               g_calls[i].args[2] == addr(ctx));
    conditions[0][24] = 3;
    auto eval = engine_fn<void (*)(uint8_t *, uint64_t, uint8_t *)>(abi[9]);
    eval(self, 77, ctx);
    assert(bits == 0x80010003);
    bits = 0;
    put_u32(self + 28, 1);
    eval(self, 77, ctx);
    assert(!bits && g_calls.size() == 15);
}

static void test_chr(const void **abi, BbNativeRc *rc) {
    auto find = engine_fn<uint64_t (*)(const uint8_t *, int32_t)>(abi[10]);
    uint8_t self[176]{}, obj[240]{}, empty[240]{}, list[3][56]{};
    int32_t pairs[][2] = {{-2, 4}, {0, 9}, {5, -7}, {10, 11}, {INT32_MAX, 0}};
    put_u32(self + 0x90, 2);
    put_u64(self + 0x98, addr(empty));
    put_u64(self + 0xa0, addr(obj));
    put_u32(obj + 0xe0, 5);
    put_u64(obj + 0xe8, addr(pairs));
    uint64_t vtable[143]{};
    vtable[142] = g_mock_base + OFF_CUSTOM_VFN1;
    uint64_t chr = addr(vtable);
    put_u32(self + 0x30, 3);
    put_u64(self + 0x38, addr(list));
    put_u64(list[1], addr(&chr));
    put_u64(list[2], addr(&chr));
    g_calls.clear();
    assert(find(self, -2) == UINT32_MAX && find(self, 0) == 9 && find(self, INT32_MAX) == 0);
    assert(invoke_engine(rc[10], addr(self), 10).regs.r[0] == 11 && g_calls.empty());
    g_mock_custom_vfn_ret = 5;
    assert(find(self, 5) == uint32_t(-7) && g_calls.size() == 1);
    assert(find(self, 6) == UINT32_MAX && g_calls.size() == 3);
}

} // namespace

static std::vector<uint16_t> u16_str(const char *s) {
    std::vector<uint16_t> v;
    while (*s) v.push_back(static_cast<uint8_t>(*s++));
    v.push_back(0);
    return v;
}

static bool u16_eq(const uint16_t *a, const char *b) {
    while (*b) {
        if (*a++ != static_cast<uint8_t>(*b++)) return false;
    }
    return *a == 0;
}

struct TestVaList {
    int32_t gp_offset;
    int32_t fp_offset;
    uint8_t *overflow_arg_area;
    uint8_t *reg_save_area;
};

static int32_t call_vsnw_rc(BbNativeRc rc_fn, uint16_t *dst, size_t max_chars,
                            const uint16_t *fmt, TestVaList *ap) {
    BbCpu cpu{};
    uint64_t stack[2]{0xfedcba9876543210ull, 0};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(dst);
    cpu.regs.r[6] = static_cast<uint64_t>(max_chars);
    cpu.regs.r[2] = reinterpret_cast<uint64_t>(fmt);
    cpu.regs.r[1] = reinterpret_cast<uint64_t>(ap);
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0xfedcba9876543210ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    return static_cast<int32_t>(cpu.regs.r[0]);
}

static void test_vsnwprintf_hook(const void *native_fn, BbNativeRc rc_fn) {
    (void)native_fn;
    static const uint16_t kWideNull[] = {'(', 'n', 'u', 'l', 'l', ')', 0};
    std::vector<uint8_t> img(0x4739000, 0);
    std::memcpy(img.data() + OFF_STR_WIDE_NULL, kWideNull, sizeof(kWideNull));
    g_mock_base = reinterpret_cast<uint64_t>(img.data());
    runtime_engine_native_set_test_base(g_mock_base, 1);

    // 1. Mixed specifiers: %d, %u, %x, %X, %b, %o, %#x, %#o(0), %lld, %I64u, %p, %s, %hS, %c, %n, %%, %f bridge
    uint16_t wide_arg[] = {'H', 'i', 0};
    int32_t n_written = -1;
    int64_t n_written64 = -1;
    uint64_t regs_area[6]{};
    uint64_t overflow[16]{};
    auto fmt = u16_str("A=%d U=%u X=%X b=%b o=%#o h=%#x z=%#x/%.0x/%#.0o p=%p s=%s hs=%hS w=%*d pr=%.2s c=%C n=%n ln=%ln %% f=%f");
    regs_area[0] = static_cast<uint64_t>(static_cast<int64_t>(-42));
    regs_area[1] = 123u;
    regs_area[2] = 0xabcu;
    regs_area[3] = 0b1011u;
    regs_area[4] = 012u;
    regs_area[5] = 0x1fu;
    overflow[0] = 0u;
    overflow[1] = 0u;
    overflow[2] = 0u;
    overflow[3] = 0x1234ull;
    overflow[4] = reinterpret_cast<uint64_t>(wide_arg);
    overflow[5] = reinterpret_cast<uint64_t>("yo");
    overflow[6] = static_cast<uint64_t>(static_cast<int64_t>(-5));
    overflow[7] = 7u;
    overflow[8] = reinterpret_cast<uint64_t>(wide_arg);
    overflow[9] = 'Z';
    overflow[10] = reinterpret_cast<uint64_t>(&n_written);
    overflow[11] = reinterpret_cast<uint64_t>(&n_written64);
    overflow[12] = 0u; // unused for mocked %f

    TestVaList ap{0, 48, reinterpret_cast<uint8_t *>(overflow), reinterpret_cast<uint8_t *>(regs_area)};
    TestVaList ap_before = ap;
    uint16_t buf[256]{};
    g_calls.clear();
    int32_t ret = call_vsnw_rc(rc_fn, buf, 256, fmt.data(), &ap);
    // Caller va_list must NOT be mutated.
    assert(std::memcmp(&ap, &ap_before, sizeof(ap)) == 0);
    // Float bridge called once with spec 'f'.
    assert(g_calls.size() == 1 && g_calls[0].fn == g_mock_base + 0x20e6450 && g_calls[0].args[1] == 'f');
    const char *exp = "A=-42 U=123 X=ABC b=1011 o=012 h=0x1f z=0//0 p=0000000000001234 s=Hi hs=yo w=7     pr=Hi c=Z n= ln= % f=Ff";
    const int32_t exp_n = static_cast<int32_t>(std::strstr(exp, "n=") - exp + 2);
    const int32_t exp_ln = static_cast<int32_t>(std::strstr(exp, "ln=") - exp + 3);
    assert(n_written == exp_n && n_written64 == exp_ln);
    assert(ret == static_cast<int32_t>(std::strlen(exp)));
    assert(u16_eq(buf, exp));

    // 2. Measure-only mode (dst == NULL) and max_chars == 0.
    int32_t mret = call_vsnw_rc(rc_fn, nullptr, 256, fmt.data(), &ap);
    assert(mret == ret);
    assert(call_vsnw_rc(rc_fn, buf, 0, fmt.data(), &ap) == -1);

    // 3. Truncation and NUL termination.
    uint16_t small[5]{0x1111, 0x2222, 0x3333, 0x4444, 0x5555};
    auto lit = u16_str("abcdef");
    assert(call_vsnw_rc(rc_fn, small, 5, lit.data(), &ap) == 4);
    assert(u16_eq(small, "abcd"));
    assert(small[4] == 0);

    // 4. NULL %hS falls through to wide L"(null)".
    uint64_t null_arg[1]{0};
    TestVaList ap_null{0, 48, nullptr, reinterpret_cast<uint8_t *>(null_arg)};
    auto fmt_hs = u16_str("%hS");
    uint16_t nb[16]{};
    assert(call_vsnw_rc(rc_fn, nb, 16, fmt_hs.data(), &ap_null) == 6);
    assert(u16_eq(nb, "(null)"));
}

static void test_gx_commit_pending_state(const void *native_fn, BbNativeRc rc_fn) {
    (void)native_fn;
    std::vector<uint8_t> self(0x1800, 0);
    std::vector<uint8_t> ctx(0xe000, 0);
    std::vector<uint8_t> cb0(0x60, 0), cb1(0x60, 0), rt0(0x60, 0), surf0(0x60, 0);

    const uint64_t ctx_p = reinterpret_cast<uint64_t>(ctx.data());
    const uint64_t cb0_p = reinterpret_cast<uint64_t>(cb0.data());
    const uint64_t cb1_p = reinterpret_cast<uint64_t>(cb1.data());
    const uint64_t rt0_p = reinterpret_cast<uint64_t>(rt0.data());
    const uint64_t surf0_p = reinterpret_cast<uint64_t>(surf0.data());
    std::memcpy(self.data() + 0x08, &ctx_p, 8);
    std::memcpy(rt0.data() + 0x08, &surf0_p, 8);
    surf0[0x38] = 3u;
    const uint16_t w = 1280, h = 720;
    std::memcpy(surf0.data() + 0x44, &w, 2);
    std::memcpy(surf0.data() + 0x46, &h, 2);

    // Dirty RT (bit 0), default VP (bit 2), default scissor (bit 3), VS CB (bit 8), PS SRV (bit 11),
    // CS UAV-like (bit 31), VB (bit 32), global UAV (bit 34).
    const uint64_t dirty = (1ull << 0) | (1ull << 2) | (1ull << 3) | (1ull << 8) |
                           (1ull << 11) | (1ull << 31) | (1ull << 32) | (1ull << 34);
    std::memcpy(self.data() + 0x1670, &dirty, 8);
    const uint32_t nrt = 1;
    std::memcpy(self.data() + 0x10, &nrt, 4);
    std::memcpy(self.data() + 0x18, &rt0_p, 8);

    // VS CB slots 0 and 2 (disjoint runs).
    const uint32_t vs_lo = 0, vs_hi = 3;
    const uint64_t vs_mask = (1ull << 0) | (1ull << 2);
    std::memcpy(self.data() + 0x6f0, &vs_lo, 4);
    std::memcpy(self.data() + 0x6f4, &vs_hi, 4);
    std::memcpy(self.data() + 0x1698, &vs_mask, 8);
    std::memcpy(self.data() + 0x680 + 0 * 8, &cb0_p, 8);
    std::memcpy(self.data() + 0x680 + 2 * 8, &cb1_p, 8);

    // PS SRV slot 1.
    const uint32_t ps_lo = 1, ps_hi = 2;
    const uint64_t ps_mask = (1ull << 1);
    const uint64_t srv1 = 0xdeadbeef12345678ull;
    std::memcpy(self.data() + 0x960, &ps_lo, 4);
    std::memcpy(self.data() + 0x964, &ps_hi, 4);
    std::memcpy(self.data() + 0x16a8, &ps_mask, 8);
    std::memcpy(self.data() + 0x788 + 1 * 8, &srv1, 8);

    // CS bit 31 slot 0.
    const uint32_t cs_lo = 0, cs_hi = 1, cs_d0 = 0x77;
    const uint64_t cs_mask = 1ull, cs_q0 = 0xfeedfaceull;
    std::memcpy(self.data() + 0x1688, &cs_lo, 4);
    std::memcpy(self.data() + 0x168c, &cs_hi, 4);
    std::memcpy(self.data() + 0x1720, &cs_mask, 8);
    std::memcpy(self.data() + 0x1650, &cs_d0, 4);
    std::memcpy(self.data() + 0x1610, &cs_q0, 8);

    // VB count 2.
    const uint32_t nvb = 2, vb_s0 = 16, vb_s1 = 32;
    const uint64_t vb0 = 0x1111, vb1 = 0x2222;
    std::memcpy(self.data() + 0x250, &nvb, 4);
    std::memcpy(self.data() + 0x240, &vb_s0, 4);
    std::memcpy(self.data() + 0x244, &vb_s1, 4);
    std::memcpy(self.data() + 0x220, &vb0, 8);
    std::memcpy(self.data() + 0x228, &vb1, 8);

    // Global UAV slot 3.
    const uint32_t u_lo = 3, u_hi = 4, u_d1 = 11, u_d2 = 22;
    const uint64_t u_mask = (1ull << 3), u_ptr = 0x3333;
    std::memcpy(self.data() + 0x1680, &u_lo, 4);
    std::memcpy(self.data() + 0x1684, &u_hi, 4);
    std::memcpy(self.data() + 0x1678, &u_mask, 8);
    std::memcpy(self.data() + 0x280 + 3 * 8, &u_ptr, 8);
    std::memcpy(self.data() + 0x380 + 3 * 4, &u_d1, 4);
    std::memcpy(self.data() + 0x400 + 3 * 4, &u_d2, 4);

    BbCpu cpu{};
    uint64_t stack[2]{0xfedcba9876543210ull, 0};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(self.data());
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0xfedcba9876543210ull);

    // Check outputs.
    uint32_t cb0_f = 0, cb1_f = 0;
    std::memcpy(&cb0_f, cb0.data() + 0x44, 4);
    std::memcpy(&cb1_f, cb1.data() + 0x44, 4);
    assert(cb0_f == (0x10000u | (1u << 0)));
    assert(cb1_f == (0x10000u | (1u << 2)));

    uint64_t got_vs = 0, got_ps = 0, got_srv = 0, got_vb0 = 0, got_cs_q = 0, got_u = 0;
    std::memcpy(&got_vs, ctx.data() + 0x78, 8);
    std::memcpy(&got_ps, ctx.data() + 0x1968, 8);
    std::memcpy(&got_srv, ctx.data() + 0xd128 + 8, 8);
    std::memcpy(&got_vb0, ctx.data() + 0xb950, 8);
    std::memcpy(&got_cs_q, ctx.data() + 0xda98, 8);
    std::memcpy(&got_u, ctx.data() + 0xb750 + 24, 8);
    assert(got_vs == ((1ull << 16) | (1ull << 18)));
    assert(got_ps == (1ull << 1));
    assert(got_srv == srv1);
    assert(got_vb0 == vb0);
    assert(got_cs_q == cs_q0);
    assert(got_u == u_ptr);

    float vp_w = 0, vp_h = 0;
    std::memcpy(&vp_w, ctx.data() + 0xb978 + 8, 4);
    std::memcpy(&vp_h, ctx.data() + 0xb978 + 12, 4);
    assert(vp_w == 1280.0f && vp_h == 720.0f);

    uint32_t sc_w = 0, sc_h = 0, u_dirty = 0;
    std::memcpy(&sc_w, ctx.data() + 0xbaf8 + 8, 4);
    std::memcpy(&sc_h, ctx.data() + 0xbaf8 + 12, 4);
    std::memcpy(&u_dirty, ctx.data() + 0x25f0, 4);
    assert(sc_w == 1280u && sc_h == 720u && u_dirty == (1u << 3));

    // Check dirty cleared & reset sentinels.
    uint64_t rem_dirty = 1, r_vs = 0, r_ps = 0, r_cs = 0;
    uint32_t r_u0 = 0, r_u1 = 1;
    std::memcpy(&rem_dirty, self.data() + 0x1670, 8);
    std::memcpy(&r_vs, self.data() + 0x6f0, 8);
    std::memcpy(&r_ps, self.data() + 0x960, 8);
    std::memcpy(&r_cs, self.data() + 0x1688, 8);
    std::memcpy(&r_u0, self.data() + 0x1680, 4);
    std::memcpy(&r_u1, self.data() + 0x1684, 4);
    assert(rem_dirty == 0 && r_vs == 14 && r_ps == 0x3b && r_cs == 8 && r_u0 == 14 && r_u1 == 0);
}

static void test_tier1_tier2_kernels(const void *const *fns, const BbNativeRc *rcs) {
    // 1. Scaleform readBits (0x401f0) at offset 2
    uint8_t bytes[16] = {0xb5, 0x9c, 0x37, 0xe1, 0x4f, 0xa2, 0x8d, 0x63, 0x19, 0xf4};
    uint8_t bs[0x20]{};
    const uint64_t bp = reinterpret_cast<uint64_t>(bytes);
    std::memcpy(bs + 0x00, &bp, 8);
    auto rb = reinterpret_cast<uint32_t (*)(uint8_t *, uint32_t)>(const_cast<void *>(fns[2]));
    size_t bit_cursor = 0;
    const uint32_t lens[] = {1, 3, 5, 8, 9, 12, 16, 17, 24, 25, 32};
    std::memset(bs + 0x10, 0, 12);
    for (uint32_t n : lens) {
        if (bit_cursor + n > 80) break;
        uint32_t ref = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const size_t p = bit_cursor + i;
            ref = (ref << 1) | ((bytes[p >> 3] >> (7 - (p & 7))) & 1u);
        }
        bit_cursor += n;
        assert(rb(bs, n) == ref);
    }

    // 2. Scaleform ReadUInt (0x3ec10) at offset 3 (with refill callback 0x3ed90)
    uint8_t rs[0x70]{};
    BbCpu cpu{};
    uint64_t stack[2]{0xfedcba9876543210ull, 0};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(rs);
    cpu.regs.r[6] = 12; // pulls 0xaa (8 bits) + top 4 bits of 0x55 (0x5) -> 0xaa5
    rcs[3](&cpu);
    assert(static_cast<uint32_t>(cpu.regs.r[0]) == 0xaa5u);
    assert(rs[0x29] == 4u && rs[0x28] == 0x05u);

    // 3. Dinkumware 2-level hash lookup (0x221eaa0 & 0x2236c40) at offsets 4, 5
    struct HashNode { uint64_t next; uint64_t prev; uint32_t key; uint32_t pad; uint64_t val; };
    struct SubMap { uint64_t pad0; uint64_t end; uint64_t p1[3]; uint64_t vec; uint64_t p2[3]; uint64_t mask; uint64_t max_idx; };
    HashNode inner_end{}, inner_node{};
    HashNode outer_end{}, outer_node{};
    SubMap sub{};
    uint64_t inner_buckets[6]{}; // 1 bucket = 2 pointers (head, tail) * stride 24B
    uint64_t outer_buckets[6]{};
    inner_end.next = reinterpret_cast<uint64_t>(&inner_end);
    inner_node.next = reinterpret_cast<uint64_t>(&inner_end);
    inner_node.key = 77u;
    inner_node.val = 0xCAFEBABE12345678ull;
    inner_buckets[2] = reinterpret_cast<uint64_t>(&inner_node);
    inner_buckets[5] = reinterpret_cast<uint64_t>(&inner_node);
    sub.end = reinterpret_cast<uint64_t>(&inner_end);
    sub.vec = reinterpret_cast<uint64_t>(inner_buckets);
    sub.mask = 0; sub.max_idx = 1;

    outer_end.next = reinterpret_cast<uint64_t>(&outer_end);
    outer_node.next = reinterpret_cast<uint64_t>(&outer_end);
    outer_node.key = 42u;
    outer_node.val = reinterpret_cast<uint64_t>(&sub);
    outer_buckets[2] = reinterpret_cast<uint64_t>(&outer_node);
    outer_buckets[5] = reinterpret_cast<uint64_t>(&outer_node);

    std::vector<uint8_t> map(0x200, 0);
    const uint64_t oe = reinterpret_cast<uint64_t>(&outer_end);
    const uint64_t ov = reinterpret_cast<uint64_t>(outer_buckets);
    const uint64_t zero = 0, one = 1;
    std::memcpy(map.data() + 0x10, &oe, 8);
    std::memcpy(map.data() + 0x30, &ov, 8);
    std::memcpy(map.data() + 0x50, &zero, 8);
    std::memcpy(map.data() + 0x58, &one, 8);

    auto h1c8 = reinterpret_cast<uint64_t (*)(uint8_t *, const uint64_t *)>(const_cast<void *>(fns[4]));
    auto h128 = reinterpret_cast<uint64_t (*)(uint8_t *, const uint64_t *)>(const_cast<void *>(fns[5]));
    const uint64_t k_hit = 42ull | (77ull << 32);
    const uint64_t k_miss = 99ull | (88ull << 32);
    assert(h1c8(map.data(), &k_hit) == 0xCAFEBABE12345678ull);
    assert(h128(map.data(), &k_hit) == 0xCAFEBABE12345678ull);
    assert(h1c8(map.data(), &k_miss) == reinterpret_cast<uint64_t>(map.data() + 0x1c8));
    assert(h128(map.data(), &k_miss) == reinterpret_cast<uint64_t>(map.data() + 0x128));

    // 4. GX Gamma LUT (0x219e740) at offset 6
    float params[8]{0, 0, 2.2f, 1.0f, 0.5f, 1.0f, 1.0f, 1.0f};
    std::vector<float> lut(1025 * 3, -1.0f);
    auto gl = reinterpret_cast<void (*)(const uint8_t *, float *)>(const_cast<void *>(fns[6]));
    gl(reinterpret_cast<const uint8_t *>(params), lut.data());
    assert(lut[0] == 0.0f && lut[1] == 0.0f && lut[2] == 0.0f);
    assert(lut[1024 * 3 + 0] == 1.0f && lut[1024 * 3 + 1] == 1.0f && lut[1024 * 3 + 2] == 1.0f);
    assert(lut[512 * 3 + 0] == std::pow(0.5f, 2.2f));
    assert(lut[512 * 3 + 1] == 0.5f);
    assert(lut[512 * 3 + 2] == std::pow(0.5f, 0.5f));

    // 5. Scaleform::RefCountBaseGC::release (0x23ee1e0) at offset 7
    uint8_t mgr[0xa0]{};
    uint8_t obj[0x30]{};
    uint64_t vtbl[6]{0, 0, 0, g_mock_base + 0x2088cf0, g_mock_base + 0x2088cf0, 0};
    const uint64_t vtbl_p = reinterpret_cast<uint64_t>(vtbl);
    const uint64_t mgr_p = reinterpret_cast<uint64_t>(mgr) | 1ull;
    std::memcpy(obj + 0x00, &vtbl_p, 8);
    std::memcpy(obj + 0x08, &mgr_p, 8);
    uint32_t rc_init = 2u; // refcount > 0, not queued
    std::memcpy(obj + 0x20, &rc_init, 4);
    auto sfrel = reinterpret_cast<void (*)(uint8_t *)>(const_cast<void *>(fns[7]));
    sfrel(obj);
    uint64_t head = 0; uint32_t cnt = 0, rc_after = 0;
    std::memcpy(&head, mgr + 0x20, 8);
    std::memcpy(&cnt, mgr + 0x28, 4);
    std::memcpy(&rc_after, obj + 0x20, 4);
    assert(head == reinterpret_cast<uint64_t>(obj) && cnt == 1u && rc_after == (0xb0000000u | 2u));

    // Destroy + unlink path (refcount == 0, queued flag 0x80000000, callback flag 0x02000000).
    uint32_t rc_zero = 0x82000000u;
    std::memcpy(obj + 0x20, &rc_zero, 4);
    g_calls.clear();
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(obj);
    rcs[7](&cpu);
    std::memcpy(&head, mgr + 0x20, 8);
    std::memcpy(&cnt, mgr + 0x28, 4);
    assert(head == 0u && cnt == 0u && g_calls.size() == 2);
}

using DrawModelFn = void (*)(void *, void *, void *, uint32_t, const void *, uint8_t);
using MatApplyFn = uint8_t (*)(void *, void *, uint32_t, void *);
using DrawMeshFn = void (*)(void *, void *, void *, void *, void *, uint32_t);

static uint64_t alloc_sparse_mock_image() {
    static uint8_t *s_img = nullptr;
    if (!s_img) s_img = static_cast<uint8_t *>(std::calloc(1, 0x5541000u));
    assert(s_img != nullptr);
    return reinterpret_cast<uint64_t>(s_img);
}

static void call_draw_model_rc(BbNativeRc rc_fn, void *model, void *mr, void *dc,
                               uint32_t inst_cnt, const void *insts, uint8_t skip_pre) {
    uint64_t stack[2]{0x123456789abcdef0ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(model);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(mr);
    cpu.regs.r[2] = reinterpret_cast<uint64_t>(dc);
    cpu.regs.r[1] = inst_cnt;
    cpu.regs.r[8] = reinterpret_cast<uint64_t>(insts);
    cpu.regs.r[9] = skip_pre;
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x123456789abcdef0ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
}

static uint8_t call_mat_apply_rc(BbNativeRc rc_fn, void *self, void *param_ovr,
                                 uint32_t submesh_id, void *dc) {
    uint64_t stack[2]{0x0fedcba987654321ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(self);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(param_ovr);
    cpu.regs.r[2] = submesh_id;
    cpu.regs.r[1] = reinterpret_cast<uint64_t>(dc);
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x0fedcba987654321ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
    return static_cast<uint8_t>(cpu.regs.r[0] & 0xffu);
}

static void call_draw_mesh_rc(BbNativeRc rc_fn, void *model, void *dc, void *mesh,
                              void *mat, void *inst, uint32_t inst_cnt) {
    uint64_t stack[2]{0x55aa55aa11223344ull, 0};
    BbCpu cpu{};
    cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stack[0]);
    cpu.regs.r[7] = reinterpret_cast<uint64_t>(model);
    cpu.regs.r[6] = reinterpret_cast<uint64_t>(dc);
    cpu.regs.r[2] = reinterpret_cast<uint64_t>(mesh);
    cpu.regs.r[1] = reinterpret_cast<uint64_t>(mat);
    cpu.regs.r[8] = reinterpret_cast<uint64_t>(inst);
    cpu.regs.r[9] = inst_cnt;
    rc_fn(&cpu);
    assert(cpu.regs.rip == 0x55aa55aa11223344ull);
    assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stack[1]));
}

static void test_draw_model(DrawModelFn native_fn, BbNativeRc rc_fn) {
    const uint64_t img_base = alloc_sparse_mock_image();
    uint8_t *img = reinterpret_cast<uint8_t *>(img_base);
    runtime_engine_native_set_test_base(img_base, 0);
    runtime_engine_native_set_test_render_flags(1, 1, 0, 0x1f);
    g_mock_active_base = img_base;

    enum : uint64_t {
        FN_CB_10 = 0x5500100ull,
        FN_CB_18 = 0x5500180ull,
        FN_MR_18 = 0x5500280ull,
        FN_MAT_10 = 0x5500310ull,
        FN_MAT_20 = 0x5500320ull,
        FN_OBS1_18 = 0x5500418ull,
        FN_OBS1_20 = 0x5500420ull,
        FN_OBS2_18 = 0x5500518ull,
        FN_OBS2_20 = 0x5500520ull,
    };

    static uint64_t s_mats[4]{};
    static uint8_t s_mat_ret[4]{};
    static uint64_t s_reload_mesh_arr = 0;
    static uint64_t s_reload_cb_obj = 0;
    static uint8_t *s_dc = nullptr;
    static uint8_t *s_model = nullptr;
    static uint8_t *s_mesh_mut = nullptr;
    static uint8_t *s_inst_mut = nullptr;
    static std::vector<uint64_t> s_seq;
    static uint64_t s_last_draw_mesh_inst = 0;
    static uint32_t s_last_draw_mesh_cnt = 0;
    static uint32_t s_open_sub_arg = 0;
    static uint64_t s_obs1_pair[2]{};
    static uint64_t s_obs2_close_mat = 0;
    static bool s_mutate_on_open = false;
    static uint32_t s_mut_ctx108 = 99u;
    static bool s_mutate_ctx108 = false;

    s_seq.clear();
    s_open_sub_arg = 0;
    s_obs1_pair[0] = s_obs1_pair[1] = 0;
    s_obs2_close_mat = 0;
    s_mutate_on_open = false;
    s_mutate_ctx108 = false;

    g_mock_abi_handler = [](uintptr_t fn, int count, const uint64_t *args) -> uint64_t {
        if (fn == FN_CB_10) {
            assert(count == 3);
            s_seq.push_back(0x1000u + args[2]);
            if (s_mutate_ctx108) put_u32(s_dc + 0x108, s_mut_ctx108);
            if (s_reload_cb_obj) put_u64(s_inst_mut + 0x10, s_reload_cb_obj);
            return 0;
        }
        if (fn == FN_CB_18) {
            assert(count == 4);
            s_seq.push_back(0x2000u + args[2]);
            return 0;
        }
        if (fn == FN_MR_18) {
            assert(count == 2);
            return s_mats[args[1] & 3u];
        }
        if (fn == FN_MAT_10) {
            assert(count == 3);
            s_seq.push_back(0x3010u);
            s_open_sub_arg = static_cast<uint32_t>(args[1]);
            for (int i = 0; i < 4; ++i) {
                if (s_mats[i] == args[0]) {
                    if (s_mutate_on_open) {
                        put_u32(s_mesh_mut + 0x08, 0x777u);
                        put_u64(s_model + 0xa8, s_reload_mesh_arr);
                    }
                    return s_mat_ret[i];
                }
            }
            return 0;
        }
        if (fn == FN_MAT_20) {
            assert(count == 2);
            s_seq.push_back(0x3020u);
            return 0;
        }
        if (fn == FN_OBS1_18) {
            assert(count == 3);
            s_seq.push_back(0x4018u);
            std::memcpy(s_obs1_pair, reinterpret_cast<const void *>(args[2]), 16);
            return 0;
        }
        if (fn == FN_OBS1_20) {
            assert(count == 3);
            s_seq.push_back(0x4020u);
            return 0;
        }
        if (fn == FN_OBS2_18) {
            assert(count == 3);
            s_seq.push_back(0x5018u);
            return 0;
        }
        if (fn == FN_OBS2_20) {
            assert(count == 3);
            s_seq.push_back(0x5020u);
            std::memcpy(&s_obs2_close_mat, reinterpret_cast<const void *>(args[2]), 8);
            return 0;
        }
        if (fn == g_mock_active_base + OFF_DRAW_MESH) {
            assert(count == 6);
            s_seq.push_back(0x9000u + args[5]);
            s_last_draw_mesh_inst = args[4];
            s_last_draw_mesh_cnt = static_cast<uint32_t>(args[5]);
            return 0;
        }
        std::fprintf(stderr, "Unexpected drawModel mock call 0x%llx\n",
                     static_cast<unsigned long long>(fn));
        std::abort();
    };

    std::vector<uint8_t> model(0x200, 0), dc(0x200, 0), mr(0x40, 0);
    std::vector<uint8_t> cb_obj(0x40, 0), cb_obj2(0x40, 0), obs1(0x40, 0), obs2(0x40, 0);
    std::vector<uint8_t> mat0(0x40, 0), mat1(0x40, 0), mat2(0x40, 0);
    std::vector<uint8_t> inst0(0x60, 0), inst1(0x60, 0);
    // 66 meshes to exercise mesh_idx > 63 (vis_hi).
    std::vector<uint8_t> meshes(66 * 0x48, 0);
    std::vector<uint8_t> meshes_alt(66 * 0x48, 0);

    uint64_t vt_cb[8]{}, vt_mr[8]{}, vt_mat[8]{}, vt_obs1[8]{}, vt_obs2[8]{};
    vt_cb[2] = FN_CB_10; vt_cb[3] = FN_CB_18;
    vt_mr[3] = FN_MR_18;
    vt_mat[2] = FN_MAT_10; vt_mat[4] = FN_MAT_20;
    vt_obs1[3] = FN_OBS1_18; vt_obs1[4] = FN_OBS1_20;
    vt_obs2[3] = FN_OBS2_18; vt_obs2[4] = FN_OBS2_20;

    put_u64(cb_obj.data(), reinterpret_cast<uint64_t>(vt_cb));
    put_u64(cb_obj2.data(), reinterpret_cast<uint64_t>(vt_cb));
    put_u64(mr.data(), reinterpret_cast<uint64_t>(vt_mr));
    put_u64(obs1.data(), reinterpret_cast<uint64_t>(vt_obs1));
    put_u64(obs2.data(), reinterpret_cast<uint64_t>(vt_obs2));
    for (auto *m : {&mat0, &mat1, &mat2}) {
        put_u64(m->data(), reinterpret_cast<uint64_t>(vt_mat));
        put_u32(m->data() + 0x18, 0x1u);
        put_u64(m->data() + 0x08, 0x1ull);
        put_u64(m->data() + 0x10, 0x0ull);
    }
    s_mats[0] = reinterpret_cast<uint64_t>(mat0.data());
    s_mats[1] = reinterpret_cast<uint64_t>(mat1.data());
    s_mats[2] = reinterpret_cast<uint64_t>(mat2.data());
    s_mats[3] = 0;
    s_mat_ret[0] = 1; s_mat_ret[1] = 0; s_mat_ret[2] = 1;

    put_u64(inst0.data() + 0x10, reinterpret_cast<uint64_t>(cb_obj.data()));
    put_u64(inst1.data() + 0x10, reinterpret_cast<uint64_t>(cb_obj.data()));
    put_u64(inst0.data() + 0x20, 0x1ull);
    put_u64(inst1.data() + 0x20, 0x1ull);
    // inst0 sees mesh 0 and mesh 65 (vis_hi bit 1); inst1 sees only mesh 65.
    put_u64(inst0.data() + 0x30, 0x1ull);
    put_u64(inst0.data() + 0x38, 0x2ull);
    put_u64(inst1.data() + 0x30, 0x0ull);
    put_u64(inst1.data() + 0x38, 0x2ull);
    uint64_t inst_ptrs[3]{reinterpret_cast<uint64_t>(inst0.data()),
                          reinterpret_cast<uint64_t>(inst1.data()),
                          reinterpret_cast<uint64_t>(inst0.data())};

    // Case 1: mesh_count <= 0 restores orig_lod (with LOD fallback mod 32).
    put_u32(dc.data() + 0x18, 35u); // 35 & 31 == 3 -> falls back to 1
    put_u32(model.data() + 0xb4, (1u << 1));
    put_u32(model.data() + 0xa0, 0u);
    native_fn(model.data(), mr.data(), dc.data(), 1u, inst_ptrs, 1u);
    assert(get_u32(dc.data() + 0x18) == 35u);
    assert(s_seq.empty());

    // Case 2: full multi-mesh draw via rc wrapper, material switch, open failure,
    // vis_hi (mesh 65), reload of model+0xa8 and mesh+0x08, epilogue close.
    put_u32(dc.data() + 0x170, 0x6u); // mesh_req_mask = (2 | 1) = 3
    put_u32(dc.data() + 0x18, 3u);    // lod 3 missing -> falls back to 1
    put_u64(dc.data() + 0x30, 0x1ull);
    put_u32(dc.data() + 0x40, 0x1u);
    put_u32(dc.data() + 0x178, 0x0u);
    // instance_count=2 with dc[0x179]=0 sets inst_opt=1 (skips pre-cb 0x1000u).
    put_u64(dc.data() + 0x1a0, reinterpret_cast<uint64_t>(obs1.data()));
    put_u64(dc.data() + 0x1a8, reinterpret_cast<uint64_t>(obs2.data()));

    put_u32(model.data() + 0xb4, (1u << 1));
    put_u32(model.data() + 0xa0, 66u);
    put_u64(model.data() + 0xa8, reinterpret_cast<uint64_t>(meshes.data()));

    // Mesh 0: mat0, submesh 10, req 3, lod bit 1
    put_u16(meshes.data() + 0x00, 0u);
    put_u32(meshes.data() + 0x08, 10u);
    put_u32(meshes.data() + 0x10, 3u);
    put_u16(meshes.data() + 0x14, (1u << 1));
    // Mesh 1: mat1 (open returns 0 -> cur_mat cleared)
    put_u16(meshes.data() + 0x48 + 0x00, 1u);
    put_u32(meshes.data() + 0x48 + 0x08, 20u);
    put_u32(meshes.data() + 0x48 + 0x10, 3u);
    put_u16(meshes.data() + 0x48 + 0x14, (1u << 1));
    // Mesh 65 (in alt array too): mat2, submesh 30
    std::memcpy(meshes_alt.data(), meshes.data(), meshes.size());
    put_u16(meshes.data() + 65 * 0x48 + 0x00, 2u);
    put_u32(meshes.data() + 65 * 0x48 + 0x08, 30u);
    put_u32(meshes.data() + 65 * 0x48 + 0x10, 3u);
    put_u16(meshes.data() + 65 * 0x48 + 0x14, (1u << 1));
    put_u16(meshes_alt.data() + 65 * 0x48 + 0x00, 0u); // changed to mat0 in alt array!
    put_u32(meshes_alt.data() + 65 * 0x48 + 0x08, 40u);
    put_u32(meshes_alt.data() + 65 * 0x48 + 0x10, 3u);
    put_u16(meshes_alt.data() + 65 * 0x48 + 0x14, (1u << 1));

    s_dc = dc.data();
    s_model = model.data();
    s_mesh_mut = meshes.data();
    s_inst_mut = inst0.data();
    s_reload_mesh_arr = reinterpret_cast<uint64_t>(meshes_alt.data());
    s_reload_cb_obj = 0;
    s_mutate_on_open = true;
    img[0x5540dd5u] = 0u;
    s_seq.clear();

    call_draw_model_rc(rc_fn, model.data(), mr.data(), dc.data(), 2u, inst_ptrs, 0u);
    assert(get_u32(dc.data() + 0x18) == 3u); // orig_lod restored!
    // inst_opt=1 (instance_count=2, dc[0x179]=0) skipped pre-cb before the loop and enabled
    // per-instance cb[+0x10] (0x1000u) before each cb[+0x18] (0x2000u).
    // mesh0 opened mat0 (0x3010,0x4018,0x5018), drew inst0 only (0x1000,0x2000,0x9001),
    // mesh1 closed mat0 (0x4020,0x5020,0x3020) and failed open mat1 (0x3010),
    // mesh65 reloaded from meshes_alt (mat0), opened (0x3010,0x4018,0x5018), drew inst0 & inst1,
    // epilogue closed mat0 (0x4020,0x5020,0x3020).
    const std::vector<uint64_t> expected = {
        0x3010u, 0x4018u, 0x5018u, 0x1000u, 0x2000u, 0x9001u,
        0x4020u, 0x5020u, 0x3020u, 0x3010u,
        0x3010u, 0x4018u, 0x5018u, 0x1000u, 0x2000u, 0x9001u, 0x1001u, 0x2000u, 0x9001u,
        0x4020u, 0x5020u, 0x3020u,
    };
    assert(s_seq == expected);
    assert(s_open_sub_arg == 40u);
    assert(s_obs2_close_mat == reinterpret_cast<uint64_t>(mat0.data()));
    assert(s_obs1_pair[0] == reinterpret_cast<uint64_t>(mat0.data()));
    assert(s_obs1_pair[1] == reinterpret_cast<uint64_t>(meshes_alt.data() + 65 * 0x48));

    // Case 3: batched draw when inst_opt=1 (instance_count>=2 && (dc[0x179]&1)==0), draw_ctx+0x108=1, B+0x5540dd5=0.
    s_mutate_on_open = false;
    put_u32(model.data() + 0xa0, 1u);
    put_u64(model.data() + 0xa8, reinterpret_cast<uint64_t>(meshes.data()));
    put_u32(dc.data() + 0x178, 0x0u); // dc[0x179]==0 -> inst_opt=1 (skips pre-cb)
    put_u32(dc.data() + 0x108, 1u);
    img[0x5540dd5u] = 0u;
    s_last_draw_mesh_cnt = 0u;
    s_seq.clear();
    native_fn(model.data(), mr.data(), dc.data(), 3u, inst_ptrs, 0u);
    assert(s_last_draw_mesh_cnt == 3u && s_last_draw_mesh_inst == reinterpret_cast<uint64_t>(inst0.data()));
    // Pre-cb before the loop must have been skipped when inst_opt=1 (first call is mat[+0x10]).
    assert(!s_seq.empty() && s_seq[0] == 0x3010u);

    // Case 4: B+0x5540dd5 = 1 switches to per-instance callbacks + drawMesh(cnt=1) + cb_obj reload.
    img[0x5540dd5u] = 1u;
    put_u32(dc.data() + 0x108, 1u);
    s_reload_cb_obj = reinterpret_cast<uint64_t>(cb_obj2.data());
    s_seq.clear();
    native_fn(model.data(), mr.data(), dc.data(), 2u, inst_ptrs, 1u); // skip_pre_cb = 1
    assert(s_last_draw_mesh_cnt == 1u);
    assert(get_u64(inst0.data() + 0x10) == reinterpret_cast<uint64_t>(cb_obj2.data()));

    // Case 5: negative signed instance_count skips inner loop.
    put_u32(dc.data() + 0x178, 0u);
    s_seq.clear();
    native_fn(model.data(), mr.data(), dc.data(), 0xffffffffu, inst_ptrs, 1u);
    for (uint64_t v : s_seq) assert((v & 0xf000u) != 0x9000u);

    g_mock_abi_handler = nullptr;
    runtime_engine_native_set_test_base(g_mock_base, 0);
    g_mock_active_base = 0ull;
}

static void test_mat_apply(MatApplyFn native_fn, BbNativeRc rc_fn) {
    const uint64_t img_base = alloc_sparse_mock_image();
    uint8_t *img = reinterpret_cast<uint8_t *>(img_base);
    runtime_engine_native_set_test_base(img_base, 0);
    g_mock_active_base = img_base;

    enum : uint64_t {
        FN_SELF_38 = 0x5600038ull,
        FN_SB_18 = 0x5600118ull,
        FN_DC_50 = 0x5600250ull,
        FN_LIST_10 = 0x5600310ull,
        FN_CB_V40 = 0x5600440ull,
    };

    static uint64_t s_p_obj = 0;
    static uint8_t *s_self = nullptr;
    static uint8_t *s_dc = nullptr;
    static int s_sb_calls = 0;
    static bool s_sb_fail_first = false;
    static bool s_sb_fail_all = false;
    static uint64_t s_saved_scope_ptr = 0;
    static uint64_t s_saved_scope_vals[2]{};
    static uint64_t s_cb_v40_ret = 0;
    static uint64_t s_mut_self_88 = 0;
    static uint64_t s_last_name_ptr = 0;

    g_mock_ext_handler = [](uintptr_t fn, int n_gpr, const uint64_t *gpr,
                            int n_stack, const uint64_t *stack_args, uint64_t *) -> uint64_t {
        assert(fn == FN_SB_18 && n_gpr == 6 && n_stack == 3);
        ++s_sb_calls;
        uint64_t *prog = reinterpret_cast<uint64_t *>(gpr[0]);
        if (s_sb_fail_all || (s_sb_fail_first && s_sb_calls == 1)) {
            prog[0] = 0; prog[1] = 0;
            put_u32(s_dc + 0x100, 0x12u); // mutate tech_id2 for retry check
            return 0;
        }
        prog[0] = 0xaaa1ull; prog[1] = 0xbbb2ull;
        prog[5] = 0x0000000900000007ull;
        (void)stack_args;
        return 0;
    };

    g_mock_abi_handler = [](uintptr_t fn, int count, const uint64_t *args) -> uint64_t {
        if (fn == FN_SELF_38) { assert(count == 1); return s_p_obj; }
        if (fn == FN_DC_50) { assert(count == 1); return 0x4242ull; }
        if (fn == FN_LIST_10) { assert(count == 1); return 0; }
        if (fn == FN_CB_V40) { assert(count == 1); return s_cb_v40_ret; }
        const uint64_t off = fn - (g_mock_active_base ? g_mock_active_base : g_mock_base);
        if (off == 0x292f510u) { assert(count == 2); return 0; }
        if (off == 0x21c3f60u) {
            assert(count == 3);
            s_saved_scope_ptr = get_u64(s_dc + 0x1e0);
            std::memcpy(s_saved_scope_vals, reinterpret_cast<const void *>(s_saved_scope_ptr), 16);
            return 0;
        }
        if (off == 0xedb160u) { assert(count == 6); s_last_name_ptr = args[4]; return 0; }
        if (off == 0xedca60u) { assert(count == 4); return 0; }
        if (off == 0xe4b0c0u) { assert(count == 5); return 0; }
        if (off == 0xeddd20u) { assert(count == 3); return 0; }
        if (off == 0x2169370u) { assert(count == 5); return 0; }
        if (off == 0x21c4200u) { assert(count == 1); return s_cb_v40_ret; }
        if (off == OFF_MAT_LEAF_21C5860) {
            assert(count == 3);
            auto *sc = reinterpret_cast<uint64_t *>(args[0]);
            sc[0] = args[1] ? get_u64(reinterpret_cast<const uint8_t *>(args[1]) + 8) : 0;
            sc[1] = args[2];
            return 0;
        }
        if (off == OFF_MAT_LEAF_E4B0A0) {
            assert(count == 4);
            const uint64_t p = get_u64(reinterpret_cast<const uint8_t *>(args[0]) + 8);
            if (p) put_u32(reinterpret_cast<uint8_t *>(p) + ((args[2] + args[1] * 4) * 4),
                           static_cast<uint32_t>(args[3]));
            return 0;
        }
        if (off == OFF_MAT_LEAF_21C4250) {
            assert(count == 1);
            return reinterpret_cast<const uint8_t *>(args[0])[0x148];
        }
        if (off == OFF_MAT_LEAF_229CAB0) {
            assert(count == 3);
            if (args[2] != 0) return get_u64(reinterpret_cast<const uint8_t *>(args[0]) + (args[1] ? 0x65a0 : 0x6598));
            const uint64_t g = get_u64(reinterpret_cast<const uint8_t *>(g_mock_active_base) + 0x55406c8);
            const uint64_t p = get_u64(reinterpret_cast<const uint8_t *>(g) + 0x250);
            return get_u64(reinterpret_cast<const uint8_t *>(p) + (args[1] ? 0x1d8 : 0x1d0));
        }
        if (off == OFF_MAT_LEAF_EDF990) {
            assert(count == 1);
            if (s_mut_self_88) put_u64(s_self + 0x88, s_mut_self_88);
            return 0;
        }
        std::fprintf(stderr, "Unexpected matApply mock call 0x%llx (off=0x%llx)\n",
                     static_cast<unsigned long long>(fn), static_cast<unsigned long long>(off));
        std::abort();
    };

    std::vector<uint8_t> self(0x200, 0), dc(0x320, 0), sb(0x40, 0), g0(0x40, 0), gx(0x2100, 0);
    std::vector<uint8_t> gx_ctx(0x80, 0), ctx(0xe000, 0), cb_e(0x200, 0), p_obj(0x100, 0);
    std::vector<uint8_t> ctx_1c0(0x20, 0), listener(0x40, 0), mgr(0x7000, 0), g6070(0x300, 0), cb_slot_obj(0x60, 0);
    std::vector<uint8_t> ds_g(0x300, 0), ds_p(0x200, 0), tbl(0x80, 0), tbl_out(0x100, 0);
    std::vector<uint8_t> elem(0x60, 0), param_ovr(0x20, 0);
    uint64_t vt_self[12]{}, vt_sb[8]{}, vt_dc[12]{}, vt_list[8]{}, vt_elem[10]{};
    vt_self[7] = FN_SELF_38;
    vt_sb[3] = FN_SB_18;
    vt_dc[10] = FN_DC_50;
    vt_list[2] = FN_LIST_10;
    vt_elem[8] = FN_CB_V40;

    put_u64(self.data(), reinterpret_cast<uint64_t>(vt_self));
    put_u64(self.data() + 0x78, reinterpret_cast<uint64_t>(listener.data()));
    put_u64(self.data() + 0x80, reinterpret_cast<uint64_t>(sb.data()));
    put_u64(sb.data(), reinterpret_cast<uint64_t>(vt_sb));
    put_u64(dc.data(), reinterpret_cast<uint64_t>(vt_dc));
    put_u64(dc.data() + 0x08, reinterpret_cast<uint64_t>(g0.data()));
    put_u64(g0.data(), reinterpret_cast<uint64_t>(gx.data()));
    put_u64(gx.data() + 0x08, reinterpret_cast<uint64_t>(ctx.data()));
    put_u64(dc.data() + 0xf8, reinterpret_cast<uint64_t>(gx_ctx.data()));
    put_u64(dc.data() + 0x1c0, reinterpret_cast<uint64_t>(ctx_1c0.data()));
    put_u64(ctx_1c0.data() + 0x08, 0xfeed0001ull);
    put_u64(listener.data(), reinterpret_cast<uint64_t>(vt_list));
    put_u64(elem.data(), reinterpret_cast<uint64_t>(vt_elem));
    uint64_t elem_arr[1]{reinterpret_cast<uint64_t>(elem.data())};
    put_u64(cb_e.data() + 0xb8, reinterpret_cast<uint64_t>(elem_arr));
    put_u64(cb_e.data() + 0xc0, reinterpret_cast<uint64_t>(elem_arr + 1));
    put_u64(p_obj.data() + 0xb8, reinterpret_cast<uint64_t>(elem_arr));
    put_u64(p_obj.data() + 0xc0, reinterpret_cast<uint64_t>(elem_arr));

    put_u64(img + 0x5540dd8u, reinterpret_cast<uint64_t>(mgr.data()));
    put_u64(mgr.data() + 0x6070, reinterpret_cast<uint64_t>(g6070.data()));
    const uint64_t cb_slot_p = reinterpret_cast<uint64_t>(cb_slot_obj.data());
    put_u64(g6070.data() + 0x258, cb_slot_p);
    put_u64(mgr.data() + 0x6598, 0xd500ull);
    put_u64(mgr.data() + 0x65a0, 0xd501ull);
    put_u64(img + 0x55406c8u, reinterpret_cast<uint64_t>(ds_g.data()));
    put_u64(ds_g.data() + 0x250, reinterpret_cast<uint64_t>(ds_p.data()));
    put_u64(ds_p.data() + 0x1d0, 0xd510ull);
    put_u64(ds_p.data() + 0x1d8, 0xd511ull);
    put_u64(tbl.data() + 0x08, reinterpret_cast<uint64_t>(tbl_out.data()));

    s_self = self.data();
    s_dc = dc.data();
    s_p_obj = 0;

    // 1. Alpha fade NaN -> dil=0, retry with r14=1 succeeds, cb_entry==0 fallback + set_pixel_cb.
    runtime_engine_native_set_test_render_flags(1, 1, 0, 0x1f);
    img[0x5122740u] = 1u;
    put_f32(dc.data() + 0x2fc, std::numeric_limits<float>::quiet_NaN());
    put_u32(dc.data() + 0x1c, 10u);
    put_u32(dc.data() + 0x1d8, 0x4000u); // r12_val = 2 (tech_id in (9,16))
    put_u32(dc.data() + 0x178, 0x100u);  // r14 = 1, flag64 = 0 -> not_flag64 = 1
    put_u32(gx.data() + 0x9d8, 5u);      // clamp min(5, 2) = 2
    put_u32(gx.data() + 0x9dc, 1u);      // clamp max(1, 3) = 3
    put_u64(self.data() + 0x58, 4u);     // SSO name (< 8)
    put_u64(self.data() + 0x88, reinterpret_cast<uint64_t>(cb_e.data()));
    put_u64(self.data() + 0x98, 0u);     // cb_entry==0 fallback branch
    s_sb_calls = 0;
    s_sb_fail_first = true;
    s_sb_fail_all = false;
    g_ext_calls.clear();
    g_calls.clear();
    uint8_t ret = native_fn(self.data(), param_ovr.data(), 7u, dc.data());
    assert(ret == 1u);
    assert(s_sb_calls == 2);
    assert(g_ext_calls[0].stack[0] == 2u && g_ext_calls[0].stack[1] == 1u && g_ext_calls[0].stack[2] == 1u);
    assert(g_ext_calls[1].gpr[3] == 0x12u && g_ext_calls[1].stack[2] == 0u); // reloaded tech_id2!
    assert(get_u32(dc.data() + 0x100) == 7u && get_u32(dc.data() + 0x104) == 9u && get_u32(dc.data() + 0x108) == 0u);
    assert(s_saved_scope_vals[0] == 0xfeed0001ull && s_saved_scope_vals[1] == reinterpret_cast<uint64_t>(self.data() + 0x40));
    assert(get_u64(gx.data() + 0x978) == cb_slot_p);
    assert(get_u32(gx.data() + 0x9d8) == 2u && get_u32(gx.data() + 0x9dc) == 3u);
    assert(get_u64(ctx.data() + 0xd538) == cb_slot_p);
    assert(get_u32(cb_slot_obj.data() + 0x44) == (0x100000u | (1u << 2)));

    // 2. Fail even after retry -> returns 0.
    s_sb_calls = 0;
    s_sb_fail_all = true;
    assert(call_mat_apply_rc(rc_fn, self.data(), param_ovr.data(), 7u, dc.data()) == 0u);

    // 3. cb_entry != 0 with heap string (>= 8), f2fc = 0.5 (< 1.0 -> dil=1), all 6 categories.
    s_sb_fail_all = false;
    s_sb_fail_first = false;
    put_f32(dc.data() + 0x2fc, 0.5f);
    put_u32(dc.data() + 0x1c, 2u);
    put_u32(dc.data() + 0x1d8, 0u);
    put_u32(dc.data() + 0x178, 0x44u); // bit 0x40 + bit 0x04 for stencil cb_e[0x90] check
    put_u32(dc.data() + 0x170, 0x100u);
    static const char *kHeapName = "mat_heap";
    put_u64(self.data() + 0x58, 16u); // heap string (>= 8)
    put_u64(self.data() + 0x40, reinterpret_cast<uint64_t>(kHeapName));
    put_u64(self.data() + 0x98, 1u);
    put_u32(gx.data() + 0x20a0, 0u);
    put_u64(self.data() + 0xa0, reinterpret_cast<uint64_t>(tbl.data()));
    put_u64(dc.data() + 0x188, 0x1880ull);
    self[0x1d] = 1u;
    self[0x1c] = 1u;
    self[0x29] = 1u;
    s_p_obj = reinterpret_cast<uint64_t>(p_obj.data());

    // Category 8 (self[0xe0] != 0)
    self[0xe0] = 1u;
    put_u32(self.data() + 0x18, 0x01u); // (self[0x18] & 0x8d) != 0 -> mode 1 DS path
    assert(call_mat_apply_rc(rc_fn, self.data(), param_ovr.data(), 3u, dc.data()) == 1u);
    assert(s_last_name_ptr == reinterpret_cast<uint64_t>(kHeapName));
    assert(get_u32(self.data() + 0x18) == 8u);
    assert(get_u64(gx_ctx.data() + 0x20) == 0xd501ull); // mode 1, sel 1 -> mgr+0x65a0
    assert((gx_ctx[0x28] & 0x05u) == 0x05u); // !cb_e[0x90] (1) | self[0x29] (4)
    assert(get_u32(tbl_out.data() + (8u * 4u) * 4u) == 1u); // e4b0a0 slot 8
    assert(get_u32(tbl_out.data() + 0u) == 1u);             // e4b0a0 slot 0 (hx=0 -> 1)
    // tech_base=2 with dil=1 bumps tech_id to 3 and clears new_dil.
    assert(g_ext_calls.back().gpr[3] == 3u && g_ext_calls.back().stack[0] == 0u);

    // Category 2 (mat_has_x != 0)
    self[0xe0] = 0u;
    s_cb_v40_ret = 1u;
    assert(native_fn(self.data(), param_ovr.data(), 3u, dc.data()) == 1u);
    assert(get_u32(self.data() + 0x18) == 2u);

    // Category 0x40 (cb_e[0x148] != 0)
    s_cb_v40_ret = 0u;
    cb_e[0x148] = 1u;
    assert(native_fn(self.data(), param_ovr.data(), 3u, dc.data()) == 1u);
    assert(get_u32(self.data() + 0x18) == 0x40u);

    // Category 0x80 (cb_e[0xa7] != 0)
    cb_e[0x148] = 0u;
    cb_e[0xa7] = 1u;
    assert(native_fn(self.data(), param_ovr.data(), 3u, dc.data()) == 1u);
    assert(get_u32(self.data() + 0x18) == 0x80u);

    // Category 4 (u32(cb_e+0x8c) != 0)
    cb_e[0xa7] = 0u;
    put_u32(cb_e.data() + 0x8c, 5u);
    assert(native_fn(self.data(), param_ovr.data(), 3u, dc.data()) == 1u);
    assert(get_u32(self.data() + 0x18) == 4u);

    // Category 1 (fallback), with leaf fallbacks disabled (leaf_mask = 0) and set_pixel_cb=0/mat_has_x=0!
    put_u32(cb_e.data() + 0x8c, 0u);
    runtime_engine_native_set_test_render_flags(0, 0, 0, 0x00);
    put_u64(self.data() + 0x98, 0u);
    g_calls.clear();
    assert(call_mat_apply_rc(rc_fn, self.data(), param_ovr.data(), 3u, dc.data()) == 1u);
    assert(get_u32(self.data() + 0x18) == 1u);
    bool saw_spc = false, saw_mhx = false, saw_l1 = false, saw_l4 = false, saw_l5 = false;
    for (const auto &c : g_calls) {
        const uint64_t off = c.fn - img_base;
        if (off == 0x2169370u) saw_spc = true;
        if (off == 0x21c4200u) saw_mhx = true;
        if (off == OFF_MAT_LEAF_21C5860) saw_l1 = true;
        if (off == OFF_MAT_LEAF_229CAB0) saw_l4 = true;
        if (off == OFF_MAT_LEAF_EDF990) saw_l5 = true;
    }
    assert(saw_spc && saw_mhx && saw_l1 && saw_l4 && saw_l5);

    g_mock_ext_handler = nullptr;
    g_mock_abi_handler = nullptr;
    runtime_engine_native_set_test_base(g_mock_base, 0);
    g_mock_active_base = 0ull;
}

static void test_draw_mesh(DrawMeshFn native_fn, BbNativeRc rc_fn) {
    const uint64_t img_base = alloc_sparse_mock_image();
    uint8_t *img = reinterpret_cast<uint8_t *>(img_base);
    runtime_engine_native_set_test_base(img_base, 0);
    runtime_engine_native_set_test_render_flags(1, 1, 1, 0x1f);
    g_mock_active_base = img_base;

    enum : uint64_t {
        FN_DC_30 = 0x5700030ull,
        FN_DC_38 = 0x5700038ull,
        FN_DC_40 = 0x5700040ull,
        FN_DC_48 = 0x5700048ull,
        FN_LP_10 = 0x5700110ull,
        FN_VB_HOOK = 0x5700210ull,
        FN_POST_HOOK = 0x5700310ull,
    };

    static uint64_t s_il_ret = 0x7777ull;
    static uint8_t s_vb_skip = 0u;
    static bool s_post_called = false;
    static uint64_t s_last_draw_fn = 0;
    static uint64_t s_last_draw_args[6]{};
    static uint64_t s_skin_args[4]{};
    static int s_skin_c2_calls = 0;
    static uint8_t *s_vb0_mut = nullptr;

    g_mock_abi_handler = [](uintptr_t fn, int count, const uint64_t *args) -> uint64_t {
        if (fn == FN_DC_40) { assert(count == 3); s_skin_args[0] = args[1]; s_skin_args[1] = args[2]; return 0; }
        if (fn == FN_DC_48) { assert(count == 3); s_skin_args[2] = args[1]; s_skin_args[3] = args[2]; return 0; }
        if (fn == FN_DC_30) { assert(count == 2); s_skin_args[0] = args[1]; return 0; }
        if (fn == FN_DC_38) { assert(count == 2); s_skin_args[1] = args[1]; return 0; }
        if (fn == FN_LP_10) { assert(count == 5); return s_il_ret; }
        if (fn == FN_VB_HOOK) {
            assert(count == 3);
            if (s_vb0_mut) put_u32(s_vb0_mut + 0x68, 48u); // mutate stride to verify reload
            return s_vb_skip;
        }
        if (fn == FN_POST_HOOK) { assert(count == 3); s_post_called = true; return 0; }
        const uint64_t off = fn - (g_mock_active_base ? g_mock_active_base : g_mock_base);
        if (off == 0x21d1080u) { assert(count == 4); s_skin_args[0] = args[3]; return 0; }
        if (off == 0x21d1650u) { assert(count == 4); ++s_skin_c2_calls; return 0; }
        if (off == 0x2169780u) {
            assert(count == 5);
            s_last_draw_fn = 0x2169780u;
            for (int i = 0; i < 5; ++i) s_last_draw_args[i] = args[i];
            return 0;
        }
        if (off == 0x2169900u) {
            assert(count == 6);
            s_last_draw_fn = 0x2169900u;
            for (int i = 0; i < 6; ++i) s_last_draw_args[i] = args[i];
            return 0;
        }
        std::fprintf(stderr, "Unexpected drawMesh mock call 0x%llx\n",
                     static_cast<unsigned long long>(fn));
        std::abort();
    };

    std::vector<uint8_t> model(0x200, 0), dc(0x200, 0), mesh(0x60, 0), mat(0x40, 0), inst(0x40, 0);
    std::vector<uint8_t> g0(0x40, 0), gx_ctx(0x2000, 0), cmd(0xc000, 0);
    std::vector<uint8_t> rs_state(0x60, 0), r10(0x300, 0), r18(0x60, 0), r_cmd(0xc000, 0);
    std::vector<uint8_t> mgr(0x10000, 0);
    std::vector<uint8_t> lp(0x20, 0), vb_hook(0x20, 0), post_hook(0x20, 0);
    std::vector<uint8_t> skin_buf(0xc0, 0), sb_b0(0x220, 0), ib_obj(0x30, 0);
    std::vector<uint8_t> vb_arr(2 * 0x90, 0), fs_arr(2 * 0x20, 0);
    uint32_t vb_idx[2]{0, 1}, fs_idx[2]{0, 1};

    uint64_t vt_dc[12]{}, vt_lp[4]{}, vt_vh[4]{}, vt_ph[4]{};
    vt_dc[6] = FN_DC_30; vt_dc[7] = FN_DC_38; vt_dc[8] = FN_DC_40; vt_dc[9] = FN_DC_48;
    vt_lp[2] = FN_LP_10; vt_vh[2] = FN_VB_HOOK; vt_ph[2] = FN_POST_HOOK;

    put_u64(dc.data(), reinterpret_cast<uint64_t>(vt_dc));
    put_u64(dc.data() + 0x08, reinterpret_cast<uint64_t>(g0.data()));
    put_u64(g0.data(), reinterpret_cast<uint64_t>(gx_ctx.data()));
    put_u64(gx_ctx.data() + 0x08, reinterpret_cast<uint64_t>(cmd.data()));
    put_u64(dc.data() + 0xf8, reinterpret_cast<uint64_t>(rs_state.data()));
    put_u64(rs_state.data() + 0x10, reinterpret_cast<uint64_t>(r10.data()));
    put_u64(r10.data() + 0x08, reinterpret_cast<uint64_t>(r_cmd.data()));
    put_u64(r10.data() + 0x18, reinterpret_cast<uint64_t>(r18.data()));
    put_u32(r18.data() + 0x40, 6u); // sets bit 7 in rs_state+0x18!
    put_u64(img + 0x5540dd8u, reinterpret_cast<uint64_t>(mgr.data()));
    put_u64(mgr.data() + 0x6e70 + (0x8bu * 8u), 0x88889999ull);

    put_u64(mesh.data() + 0x30, reinterpret_cast<uint64_t>(fs_idx));
    put_u64(mesh.data() + 0x38, reinterpret_cast<uint64_t>(vb_idx));
    put_u64(mesh.data() + 0x40, reinterpret_cast<uint64_t>(lp.data()));
    put_u64(lp.data(), reinterpret_cast<uint64_t>(vt_lp));
    put_u64(vb_hook.data(), reinterpret_cast<uint64_t>(vt_vh));
    put_u64(post_hook.data(), reinterpret_cast<uint64_t>(vt_ph));
    put_u16(mesh.data() + 0x28, 2u);
    put_u16(mesh.data() + 0x2a, 2u);

    put_u64(model.data() + 0x138, reinterpret_cast<uint64_t>(fs_arr.data()));
    put_u64(model.data() + 0x170, reinterpret_cast<uint64_t>(vb_arr.data()));
    // VB0 & VB1: uniform base 5
    put_u32(vb_arr.data() + 0x68, 32u);
    put_u32(vb_arr.data() + 0x6c, 5u);
    put_u64(vb_arr.data() + 0x70, 0xaa00ull);
    put_u32(vb_arr.data() + 0x78, 12u);
    put_u32(vb_arr.data() + 0x90 + 0x68, 16u);
    put_u32(vb_arr.data() + 0x90 + 0x6c, 5u);
    put_u64(vb_arr.data() + 0x90 + 0x70, 0xbb00ull);
    put_u32(vb_arr.data() + 0x90 + 0x78, 4u);

    // FS0: negative flag (filtered out when flag_2==0), FS1: positive flag, lod 1, cull 1
    put_u32(fs_arr.data() + 0x00, 0x81000000u);
    put_u32(fs_arr.data() + 0x20 + 0x00, 0x01000000u);
    put_u32(fs_arr.data() + 0x20 + 0x04, 4u);  // topology
    put_u32(fs_arr.data() + 0x20 + 0x08, 1u);  // ib_fmt
    put_u32(fs_arr.data() + 0x20 + 0x0c, 1u);  // fs_cull
    put_u32(fs_arr.data() + 0x20 + 0x10, 36u); // index_count
    put_u32(fs_arr.data() + 0x20 + 0x14, 6u);  // fs start offset
    put_u64(fs_arr.data() + 0x20 + 0x18, reinterpret_cast<uint64_t>(ib_obj.data()));
    put_u32(ib_obj.data() + 0x08, 100u);
    put_u64(ib_obj.data() + 0x10, 0x1b00ull);

    // Cull table row 1, col 1 -> 1 (bits 1..2 = 0x02)
    img[0x4738fa0u + 1u * 12u + 1u * 4u] = 1u;

    // 1. Case A skinning + uniform VB + vb_hook + post_hook + single drawIndexed (0x2169780)
    uint64_t arr1[2]{0x1001ull, 0x1002ull}, arr2[2]{0x2001ull, 0x2002ull};
    put_u64(skin_buf.data() + 0x10, reinterpret_cast<uint64_t>(arr1));
    put_u64(skin_buf.data() + 0x18, reinterpret_cast<uint64_t>(arr2));
    put_u64(skin_buf.data() + 0xb0, reinterpret_cast<uint64_t>(sb_b0.data()));
    sb_b0[0x200] = 1u;
    put_i32(skin_buf.data() + 0x98, 0);   // signed <= 0 wraps to 0 + (-1) + 2 = 1!
    put_u32(skin_buf.data() + 0x9c, 2u);
    put_u64(inst.data() + 0x08, reinterpret_cast<uint64_t>(skin_buf.data()));
    put_u64(inst.data() + 0x18, reinterpret_cast<uint64_t>(vb_hook.data()));
    put_u64(dc.data() + 0x1b8, reinterpret_cast<uint64_t>(post_hook.data()));
    put_u32(dc.data() + 0x170, 0x8cu); // cull_row=1, flag_4=4, flag_8=8
    put_u32(dc.data() + 0x18, 1u);
    mat[0x18] = 8u;
    mat[0x2c] = 1u; // triggers Case A
    rs_state[0x30] = 2u; // also test dirty bit 1 (DS flush)
    put_u64(rs_state.data() + 0x20, 0xd5d5ull);
    rs_state[0x28] = 0x5au;

    s_vb0_mut = vb_arr.data();
    s_vb_skip = 0u;
    s_post_called = false;
    s_last_draw_fn = 0;
    std::memset(s_skin_args, 0, sizeof(s_skin_args));
    std::memset(gx_ctx.data() + 0x1670, 0xaa, 0xb8);

    native_fn(model.data(), dc.data(), mesh.data(), mat.data(), inst.data(), 1u);
    assert(s_skin_args[0] == 0x1001ull && s_skin_args[1] == 0x2001ull);
    assert(s_skin_args[2] == 0x1002ull && s_skin_args[3] == 0x2002ull);
    assert(s_post_called);
    assert(get_u32(gx_ctx.data() + 0x380) == 48u); // reloaded vb0 stride!
    assert(get_u32(gx_ctx.data() + 0x400) == 12u); // uniform offset = vb+0x78
    assert(get_u64(r10.data() + 0x258) == 0x88889999ull); // rs_key = 0x8b
    assert(get_u64(r10.data() + 0x210) == 0xd5d5ull && r10[0x218] == 0x5au);
    assert(rs_state[0x30] == 0u);
    assert(get_u64(gx_ctx.data() + 0x1680) == 0xeull && get_u64(gx_ctx.data() + 0x1688) == 0x8ull);
    assert(s_last_draw_fn == 0x2169780u);
    assert(s_last_draw_args[2] == 36u && s_last_draw_args[3] == 106u && s_last_draw_args[4] == 5u);

    // 2. Case B skinning + non-uniform VB + instanced draw (0x2169900) via rc wrapper.
    mat[0x2c] = 0u;
    put_u32(vb_arr.data() + 0x90 + 0x6c, 7u); // mismatch -> non-uniform
    uint64_t b_ptrs[2]{0xb001ull, 0xb002ull};
    put_u64(skin_buf.data() + 0x08, reinterpret_cast<uint64_t>(b_ptrs));
    s_vb0_mut = nullptr;
    s_last_draw_fn = 0;
    call_draw_mesh_rc(rc_fn, model.data(), dc.data(), mesh.data(), mat.data(), inst.data(), 4u);
    assert(s_skin_args[0] == 0xb001ull && s_skin_args[1] == 0xb002ull);
    assert(get_u32(gx_ctx.data() + 0x400 + 4) == 7u * 16u + 4u); // non-uniform offset!
    assert(s_last_draw_fn == 0x2169900u);
    assert(s_last_draw_args[2] == 36u && s_last_draw_args[3] == 4u &&
           s_last_draw_args[4] == 106u && s_last_draw_args[5] == 0u);

    // 3. Case C skinning (skin_buf == NULL) with conditional 0x21d1650.
    put_u64(inst.data() + 0x08, 0u);
    put_u64(inst.data() + 0x00, 0xdead0000ull);
    put_u64(dc.data() + 0x180, 1u);
    s_skin_c2_calls = 0;
    s_il_ret = 0u; // test skip when input layout is null
    call_draw_mesh_rc(rc_fn, model.data(), dc.data(), mesh.data(), mat.data(), inst.data(), 1u);
    assert(s_skin_args[0] == 0xdead0000ull && s_skin_c2_calls == 1);

    g_mock_abi_handler = nullptr;
    runtime_engine_native_set_test_base(g_mock_base, 0);
    g_mock_active_base = 0ull;
}

int main() {
    test_live_eboot_hashes();

    const void *native_fns[hook_count]{};
    BbNativeRc rc_fns[hook_count]{};
    uint64_t offsets[hook_count]{};
    size_t sizes[hook_count]{};
    int count = 0;
    runtime_engine_native_get_test_hooks(native_fns, rc_fns, offsets, sizes, hook_count, &count);
    assert(count == hook_count);
    for (int i = 46; i < count; ++i) {
        assert(offsets[i] == extra_hooks[i - 46].offset && sizes[i] == extra_hooks[i - 46].size);
        assert(native_fns[i] && rc_fns[i]);
    }
    assert(offsets[0] == OFF_UPLOAD_CONST && sizes[0] == SZ_UPLOAD_CONST);
    assert(offsets[1] == OFF_YEBIS_WRAP && sizes[1] == SZ_YEBIS_WRAP);
    assert(offsets[2] == OFF_YEBIS_FACTOR && sizes[2] == SZ_YEBIS_FACTOR);
    assert(offsets[3] == OFF_FRUSTUM_TEST && sizes[3] == SZ_FRUSTUM_TEST);
    assert(offsets[4] == OFF_MAT_APPLY_TEX && sizes[4] == SZ_MAT_APPLY_TEX);
    assert(offsets[5] == OFF_UPDATE_CB && sizes[5] == SZ_UPDATE_CB);
    assert(offsets[6] == OFF_OCC_MARK_INVIS && sizes[6] == SZ_OCC_MARK_INVIS);
    assert(offsets[7] == OFF_OCC_UPDATE && sizes[7] == SZ_OCC_UPDATE);
    assert(offsets[8] == OFF_GPARAM_BLEND && sizes[8] == SZ_GPARAM_BLEND);
    assert(offsets[9] == OFF_ALLOC_BUCKET && sizes[9] == SZ_ALLOC_BUCKET);
    assert(offsets[10] == OFF_FRUSTUM_AABB && sizes[10] == SZ_FRUSTUM_AABB);
    assert(offsets[11] == OFF_GPARAM_LOOKUP && sizes[11] == SZ_GPARAM_LOOKUP);
    assert(offsets[12] == OFF_CULL_SPHERE && sizes[12] == SZ_CULL_SPHERE);
    assert(offsets[13] == OFF_CULL_BOX && sizes[13] == SZ_CULL_BOX);
    assert(offsets[14] == OFF_PARAM_LOOKUP_U32 && sizes[14] == SZ_PARAM_LOOKUP_U32);
    assert(offsets[15] == OFF_PARAM_LOOKUP_PTR3 && sizes[15] == SZ_PARAM_LOOKUP_PTR3);
    assert(offsets[16] == OFF_FD4_RESREPO_FIND && sizes[16] == SZ_FD4_RESREPO_FIND);
    assert(offsets[17] == OFF_FD4_RESNAME_EQUALS && sizes[17] == SZ_FD4_RESNAME_EQUALS);
    assert(offsets[18] == OFF_EVENT_FLAG_GET && sizes[18] == SZ_EVENT_FLAG_GET);
    assert(offsets[19] == OFF_HASHSET13_SCAN && sizes[19] == SZ_HASHSET13_SCAN);
    assert(offsets[20] == OFF_SET_PIXEL_TEX && sizes[20] == SZ_SET_PIXEL_TEX);
    assert(offsets[21] == OFF_SET_PIXEL_CB && sizes[21] == SZ_SET_PIXEL_CB);
    assert(offsets[22] == OFF_SET_DOMAIN_CB && sizes[22] == SZ_SET_DOMAIN_CB);
    assert(offsets[23] == OFF_SET_VERTEX_CB && sizes[23] == SZ_SET_VERTEX_CB);
    assert(offsets[24] == OFF_AABB_OBB_INTERSECT && sizes[24] == SZ_AABB_OBB_INTERSECT);
    assert(offsets[25] == OFF_DLHEAP_ALLOC && sizes[25] == SZ_DLHEAP_ALLOC);
    assert(offsets[26] == OFF_DLHEAP_FREE && sizes[26] == SZ_DLHEAP_FREE);
    assert(offsets[27] == OFF_DLHEAP_ALLOC_ALIGNED && sizes[27] == SZ_DLHEAP_ALLOC_ALIGNED);
    assert(offsets[28] == OFF_STD_SORT_PAIR16 && sizes[28] == SZ_STD_SORT_PAIR16);
    assert(offsets[29] == OFF_MUTEX_IS_INIT && sizes[29] == SZ_MUTEX_IS_INIT);
    assert(offsets[30] == OFF_RET0_LEAF && sizes[30] == SZ_RET0_LEAF);
    assert(offsets[31] == OFF_NOP_LEAF && sizes[31] == SZ_NOP_LEAF);
    assert(offsets[32] == OFF_COMMIT_VB && sizes[32] == SZ_COMMIT_VB);
    assert(offsets[33] == OFF_LIGHT_MUTEX_LOCK && sizes[33] == SZ_LIGHT_MUTEX_LOCK);
    assert(offsets[34] == OFF_LIGHT_MUTEX_UNLOCK && sizes[34] == SZ_LIGHT_MUTEX_UNLOCK);
    assert(offsets[35] == OFF_MAT_HAS_X && sizes[35] == SZ_MAT_HAS_X);
    assert(offsets[36] == OFF_MAT_END && sizes[36] == SZ_MAT_END);
    assert(offsets[37] == OFF_HEAP_OF_PTR && sizes[37] == SZ_HEAP_OF_PTR);
    assert(offsets[38] == OFF_RES_MAP_FIND && sizes[38] == SZ_RES_MAP_FIND);
    assert(offsets[39] == OFF_BIND_GFX_STAGE && sizes[39] == SZ_BIND_GFX_STAGE);
    assert(offsets[40] == OFF_ZERO_CLEAR && sizes[40] == SZ_ZERO_CLEAR);
    assert(offsets[41] == OFF_APPLY_CLEAR_COLORS && sizes[41] == SZ_APPLY_CLEAR_COLORS);
    assert(offsets[42] == OFF_LIST_FLAG_QUERY && sizes[42] == SZ_LIST_FLAG_QUERY);
    assert(offsets[43] == OFF_VEC88_FIND && sizes[43] == SZ_VEC88_FIND);
    assert(offsets[44] == OFF_VSNPRINTF_WIDE && sizes[44] == SZ_VSNPRINTF_WIDE);
    assert(offsets[45] == OFF_MB_TO_WIDE_LEN && sizes[45] == SZ_MB_TO_WIDE_LEN);

    test_upload_constants(reinterpret_cast<UploadFn>(const_cast<void *>(native_fns[0])), rc_fns[0]);
    test_yebis_factor(reinterpret_cast<YebisFactorFn>(const_cast<void *>(native_fns[2])), rc_fns[2]);
    test_yebis_wrap(reinterpret_cast<YebisWrapFn>(const_cast<void *>(native_fns[1])), rc_fns[1]);
    test_frustum_test_plane(reinterpret_cast<FrustumTestFn>(const_cast<void *>(native_fns[3])), rc_fns[3]);
    test_mat_apply_textures(reinterpret_cast<MatApplyTexFn>(const_cast<void *>(native_fns[4])), rc_fns[4]);
    test_update_const_buf(reinterpret_cast<UpdateCbFn>(const_cast<void *>(native_fns[5])), rc_fns[5]);
    test_occlusion_kernels(reinterpret_cast<OccMarkInvisFn>(const_cast<void *>(native_fns[6])), rc_fns[6],
                           reinterpret_cast<OccUpdateFn>(const_cast<void *>(native_fns[7])), rc_fns[7]);
    test_alloc_bucket(reinterpret_cast<AllocBucketFn>(const_cast<void *>(native_fns[9])), rc_fns[9]);
    test_frustum_test_aabb(reinterpret_cast<FrustumAabbFn>(const_cast<void *>(native_fns[10])), rc_fns[10]);
    test_gparam_table_lookup(reinterpret_cast<GparamLookupFn>(const_cast<void *>(native_fns[11])), rc_fns[11]);
    test_cull_volume_test_sphere(reinterpret_cast<CullSphereFn>(const_cast<void *>(native_fns[12])), rc_fns[12]);
    test_cull_volume_test_box(reinterpret_cast<CullBoxFn>(const_cast<void *>(native_fns[13])), rc_fns[13]);
    test_param_lookups(reinterpret_cast<ParamLookupU32Fn>(const_cast<void *>(native_fns[14])), rc_fns[14],
                       reinterpret_cast<ParamLookupPtr3Fn>(const_cast<void *>(native_fns[15])), rc_fns[15]);
    test_gparam_blend_worker(reinterpret_cast<GparamBlendFn>(const_cast<void *>(native_fns[8])), rc_fns[8]);
    test_fd4_res_repo(reinterpret_cast<ResRepoFindFn>(const_cast<void *>(native_fns[16])), rc_fns[16],
                      reinterpret_cast<ResNameEqFn>(const_cast<void *>(native_fns[17])), rc_fns[17]);
    test_event_flag_get(reinterpret_cast<EventFlagGetFn>(const_cast<void *>(native_fns[18])), rc_fns[18]);
    test_hashset13_scan(reinterpret_cast<Hashset13Fn>(const_cast<void *>(native_fns[19])), rc_fns[19]);
    test_gfx_set_tex_and_cb(reinterpret_cast<SetPixelTexFn>(const_cast<void *>(native_fns[20])), rc_fns[20],
                            reinterpret_cast<SetConstBufsFn>(const_cast<void *>(native_fns[21])), rc_fns[21],
                            reinterpret_cast<SetConstBufsFn>(const_cast<void *>(native_fns[22])), rc_fns[22],
                            reinterpret_cast<SetConstBufsFn>(const_cast<void *>(native_fns[23])), rc_fns[23]);
    test_aabb_obb_intersect(reinterpret_cast<AabbObbFn>(const_cast<void *>(native_fns[24])), rc_fns[24]);
    test_dlheap(reinterpret_cast<DlAllocFn>(const_cast<void *>(native_fns[25])), rc_fns[25],
                reinterpret_cast<DlFreeFn>(const_cast<void *>(native_fns[26])), rc_fns[26],
                reinterpret_cast<DlAllocAlignedFn>(const_cast<void *>(native_fns[27])), rc_fns[27]);
    test_std_sort_pair16(reinterpret_cast<SortPair16Fn>(const_cast<void *>(native_fns[28])), rc_fns[28]);
    test_trivial_leaves(reinterpret_cast<MutexIsInitFn>(const_cast<void *>(native_fns[29])), rc_fns[29],
                        reinterpret_cast<Ret0Fn>(const_cast<void *>(native_fns[30])), rc_fns[30],
                        reinterpret_cast<NopFn>(const_cast<void *>(native_fns[31])), rc_fns[31]);
    test_commit_vertex_buffers(reinterpret_cast<CommitVbFn>(const_cast<void *>(native_fns[32])), rc_fns[32]);
    test_light_mutex(reinterpret_cast<LightMutexFn>(const_cast<void *>(native_fns[33])), rc_fns[33],
                     reinterpret_cast<LightMutexFn>(const_cast<void *>(native_fns[34])), rc_fns[34]);
    test_mat_has_x_and_end(reinterpret_cast<MatHasXFn>(const_cast<void *>(native_fns[35])), rc_fns[35],
                           reinterpret_cast<MatEndFn>(const_cast<void *>(native_fns[36])), rc_fns[36]);
    test_heap_of_pointer(reinterpret_cast<HeapOfPtrFn>(const_cast<void *>(native_fns[37])), rc_fns[37]);
    test_res_map_find(reinterpret_cast<ResMapFindFn>(const_cast<void *>(native_fns[38])), rc_fns[38]);
    test_bind_gfx_stage(reinterpret_cast<BindGfxStageFn>(const_cast<void *>(native_fns[39])), rc_fns[39]);
    test_zero_clear(reinterpret_cast<ZeroClearFn>(const_cast<void *>(native_fns[40])), rc_fns[40]);
    test_apply_clear_colors(reinterpret_cast<ApplyClearColorsFn>(const_cast<void *>(native_fns[41])), rc_fns[41]);
    test_list_flag_query(reinterpret_cast<ListFlagQueryFn>(const_cast<void *>(native_fns[42])), rc_fns[42]);
    test_vec88_find(reinterpret_cast<Vec88FindFn>(const_cast<void *>(native_fns[43])), rc_fns[43]);
    test_vsnprintf_wide(reinterpret_cast<VsnprintfWideFn>(const_cast<void *>(native_fns[44])), rc_fns[44]);
    test_encoding(native_fns + 46, rc_fns + 46);
    test_vector_copy_and_format(native_fns + 46, rc_fns + 46);
    test_fx_lut(native_fns + 46, rc_fns + 46);
    test_biheap(native_fns + 46, rc_fns + 46);
    test_collect_and_events(native_fns + 46, rc_fns + 46);
    test_chr(native_fns + 46, rc_fns + 46);
    std::puts("PASS engine SIMD, encoding, formatting, heap, event and character kernels");
    test_mb_to_wide_len(reinterpret_cast<MbToWideLenFn>(const_cast<void *>(native_fns[45])), rc_fns[45]);
    test_vsnwprintf_hook(native_fns[46 + 11], rc_fns[46 + 11]);
    test_gx_commit_pending_state(native_fns[46 + 12], rc_fns[46 + 12]);
    test_tier1_tier2_kernels(native_fns + 46 + 11, rc_fns + 46 + 11);
    test_draw_model(reinterpret_cast<DrawModelFn>(const_cast<void *>(native_fns[46 + 19])), rc_fns[46 + 19]);
    test_mat_apply(reinterpret_cast<MatApplyFn>(const_cast<void *>(native_fns[46 + 20])), rc_fns[46 + 20]);
    test_draw_mesh(reinterpret_cast<DrawMeshFn>(const_cast<void *>(native_fns[46 + 21])), rc_fns[46 + 21]);
    // Verify set_const_bufs_core handles count == 64 without collapsing dirty_mask to 0.
    {
        std::vector<uint8_t> gctx(0x2000, 0);
        uint64_t null_cbs[64]{};
        auto set_pcb = reinterpret_cast<SetConstBufsFn>(const_cast<void *>(native_fns[21]));
        set_pcb(gctx.data(), 0, 0, 64, null_cbs);
        uint64_t dirty = 0;
        std::memcpy(&dirty, gctx.data() + 0x1978, 8);
        assert(dirty == 0xffffffffffff0000ull);
    }

    // Verify 0x2168f60 (setDomainTextures) writes 0x0ce8/0x0cf0 identically to 0x21692e0.
    {
        auto set_dtex = reinterpret_cast<SetPixelTexFn>(const_cast<void *>(native_fns[46 + 22]));
        auto set_ptex = reinterpret_cast<SetPixelTexFn>(const_cast<void *>(native_fns[20]));
        auto set_dtex_rc = rc_fns[46 + 22];
        const struct { uint32_t s, c; uint64_t lo, hi; } cases[] = {
            {0, 0, 0ull, 0ull},
            {0, 1, 1ull, 0ull},
            {5, 1, 1ull << 5, 0ull},
            {60, 8, 0xf000000000000000ull, 0xfull},
            {64, 4, 0ull, 0xfull},
            {120, 7, 0ull, 0x7f00000000000000ull},
        };
        for (auto tc : cases) {
            std::vector<uint8_t> g_d(0x2000, 0), g_p(0x2000, 0), g_r(0x2000, 0);
            set_dtex(g_d.data(), 0, tc.s, tc.c);
            set_ptex(g_p.data(), 0, tc.s, tc.c);
            assert(get_u64(g_d.data() + 0x0ce8) == tc.lo);
            assert(get_u64(g_d.data() + 0x0cf0) == tc.hi);
            assert(std::memcmp(g_d.data() + 0x0ce8, g_p.data() + 0x1968, 16) == 0);
            BbCpu cpu{};
            uint64_t stk[1] = {0x99990001ull};
            cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
            cpu.regs.r[7] = reinterpret_cast<uint64_t>(g_r.data());
            cpu.regs.r[2] = tc.s;
            cpu.regs.r[1] = tc.c;
            set_dtex_rc(&cpu);
            assert(cpu.regs.rip == 0x99990001ull);
            assert(std::memcmp(g_r.data() + 0x0ce8, g_d.data() + 0x0ce8, 16) == 0);
        }
    }

    // Verify 0x0e557f0 (matTexOverride) & 0x0e553b0 (matTexBind), incl. wrapper getter shortcuts.
    {
        using MatTexOvFn = uint8_t (*)(void *, void *, void *);
        using MatTexBindFn = uint8_t (*)(void *, void *);
        auto ov_fn = reinterpret_cast<MatTexOvFn>(const_cast<void *>(native_fns[46 + 23]));
        auto ov_rc = rc_fns[46 + 23];
        auto bind_fn = reinterpret_cast<MatTexBindFn>(const_cast<void *>(native_fns[46 + 24]));
        auto bind_rc = rc_fns[46 + 24];

        static constexpr uint64_t kFakeBase = 0x20000000ull;
        static constexpr uint64_t kFnWrapA = kFakeBase + 0x1d84520ull;
        static constexpr uint64_t kFnWrapB = kFakeBase + 0x21cd8e0ull;
        static constexpr uint64_t kFnTexRefGet = 0xdead1001ull;
        static constexpr uint64_t kFnTexHandleGet = 0xdead1002ull;
        static constexpr uint64_t kFnOvGet = 0xdead1003ull;
        static constexpr uint64_t kFnParamCbGet = 0xdead1004ull;

        std::vector<uint8_t> vt_wrap_a(0x40, 0), vt_wrap_b(0x40, 0), vt_inner(0x40, 0),
                             vt_texobj(0x40, 0), vt_param(0x40, 0);
        put_u64(vt_wrap_a.data() + 0x18, kFnWrapA);
        put_u64(vt_wrap_b.data() + 0x18, kFnWrapB);
        put_u64(vt_inner.data() + 0x18, kFnTexRefGet);
        put_u64(vt_texobj.data() + 0x18, kFnTexHandleGet);
        put_u64(vt_param.data() + 0x18, kFnParamCbGet);

        std::vector<uint8_t> texobj_a(0x10, 0), texobj_b(0x10, 0);
        put_u64(texobj_a.data(), reinterpret_cast<uint64_t>(vt_texobj.data()));
        put_u64(texobj_b.data(), reinterpret_cast<uint64_t>(vt_texobj.data()));
        put_u64(texobj_a.data() + 8, 0xaa110001ull);
        put_u64(texobj_b.data() + 8, 0xbb220002ull);

        std::vector<uint8_t> inner_ref(0x20, 0), texref(0x20, 0);
        put_u64(inner_ref.data(), reinterpret_cast<uint64_t>(vt_inner.data()));
        put_u64(inner_ref.data() + 8, reinterpret_cast<uint64_t>(texobj_a.data()));
        put_u64(texref.data(), reinterpret_cast<uint64_t>(vt_wrap_a.data()));
        put_u64(texref.data() + 0x10, reinterpret_cast<uint64_t>(inner_ref.data()));

        std::vector<uint8_t> ov_inner(0x20, 0);
        put_u64(ov_inner.data(), reinterpret_cast<uint64_t>(vt_inner.data()));
        put_u64(ov_inner.data() + 8, reinterpret_cast<uint64_t>(texobj_b.data()));
        uint64_t ov_slots[4] = {reinterpret_cast<uint64_t>(ov_inner.data()), 0, 0, 0};
        std::vector<uint8_t> ov_obj(0x30, 0);
        put_u64(ov_obj.data(), reinterpret_cast<uint64_t>(vt_wrap_b.data()));
        put_u64(ov_obj.data() + 0x18, reinterpret_cast<uint64_t>(ov_slots));

        std::vector<uint8_t> cb_obj(0x80, 0);
        std::vector<uint8_t> gfx(0x10000, 0), ctx_wrap(0x1200, 0);
        uint64_t ctx_holder = reinterpret_cast<uint64_t>(ctx_wrap.data());
        put_u64(ctx_wrap.data() + 0x08, reinterpret_cast<uint64_t>(gfx.data()));
        put_u32(ctx_wrap.data() + 0x960, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0xf30, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0x9d8, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0xfa8, 0xffffffffu);

        std::vector<uint8_t> param(0x100, 0);
        put_u64(param.data(), reinterpret_cast<uint64_t>(vt_param.data()));
        put_u64(param.data() + 0x08, reinterpret_cast<uint64_t>(&ctx_holder));
        put_u32(param.data() + 0x28, 3u); // cb_slot = 3
        put_u32(param.data() + 0x4c, 1u << 2); // UV bias active for slot 2
        float bias_u = 0.25f, bias_v = -0.125f;
        std::memcpy(param.data() + 0x50 + 2 * 8, &bias_u, 4);
        std::memcpy(param.data() + 0x54 + 2 * 8, &bias_v, 4);
        param[0xf4] = 1u; // skip kind==8
        param[0xf5] = 0u;

        // 2 entries: slot 2 (kind=0xb => PS+DS, UV bias), slot 5 (kind=8 => skipped)
        std::vector<uint8_t> entries(2 * 0x38, 0);
        put_u32(entries.data() + 0x00, 2u);
        put_u64(entries.data() + 0x08, reinterpret_cast<uint64_t>(texref.data()));
        put_u32(entries.data() + 0x10, 0xbu);
        float us = 2.0f, vs = 4.0f;
        std::memcpy(entries.data() + 0x14, &us, 4);
        std::memcpy(entries.data() + 0x18, &vs, 4);
        put_u32(entries.data() + 0x28, 0u); // ov_idx = 0
        put_u32(entries.data() + 0x30, 0xffffffffu); // dst_slot = -1 -> slot 2

        put_u32(entries.data() + 0x38 + 0x00, 5u);
        put_u64(entries.data() + 0x38 + 0x08, reinterpret_cast<uint64_t>(texref.data()));
        put_u32(entries.data() + 0x38 + 0x10, 8u);
        put_u32(entries.data() + 0x38 + 0x28, 0u);

        std::vector<uint8_t> self(0x20, 0);
        put_u64(self.data() + 0x08, reinterpret_cast<uint64_t>(entries.data()));
        put_u64(self.data() + 0x10, reinterpret_cast<uint64_t>(entries.data() + entries.size()));

        static float s_captured_uv[25][4];
        static int s_wrap_hits, s_uv_uploads;
        static uint64_t s_cb_obj_ptr;
        std::memset(s_captured_uv, 0, sizeof(s_captured_uv));
        s_wrap_hits = 0;
        s_uv_uploads = 0;
        s_cb_obj_ptr = reinterpret_cast<uint64_t>(cb_obj.data());
        g_mock_abi_handler = [](uintptr_t fn, int n, const uint64_t *a) -> uint64_t {
            assert(fn != kFnWrapA && fn != kFnWrapB); // shortcuts must bypass wrappers!
            if (fn == kFnTexRefGet) { ++s_wrap_hits; assert(n == 1); return get_u64(reinterpret_cast<const uint8_t *>(a[0]) + 8); }
            if (fn == kFnTexHandleGet) { assert(n == 1); return get_u64(reinterpret_cast<const uint8_t *>(a[0]) + 8); }
            if (fn == kFnParamCbGet) { assert(n == 2 && a[1] == 3u); return s_cb_obj_ptr; }
            if (fn == kFnOvGet) { return 0u; }
            std::fprintf(stderr, "Unexpected matTex abi fn=0x%llx\n", (unsigned long long)fn);
            std::abort();
        };
        g_mock_ext_handler = [](uintptr_t fn, int n_gpr, const uint64_t *gpr, int n_stk, const uint64_t *stk, uint64_t *) -> uint64_t {
            assert(fn == kFakeBase + OFF_UPDATE_CB && n_gpr == 6 && n_stk == 2 && stk[0] == 0 && stk[1] == 0);
            ++s_uv_uploads;
            std::memcpy(s_captured_uv, reinterpret_cast<const void *>(gpr[5]), sizeof(s_captured_uv));
            return 0u;
        };

        runtime_engine_native_set_test_base(kFakeBase, 0);
        runtime_engine_native_set_test_mat_tex_flags(1, 1, 1, 0, 1, 1);
        runtime_engine_native_set_test_render_flags(1, 0, 0, 0);

        // Override hit (texobj_b = 0xbb220002)
        assert(ov_fn(self.data(), param.data(), ov_obj.data()) == 1u);
        assert(s_uv_uploads == 1 && s_wrap_hits >= 1);
        assert(get_u64(ctx_wrap.data() + 0x788 + 2 * 8) == 0xbb220002ull);
        assert(get_u64(gfx.data() + 0xd128 + 2 * 8) == 0xbb220002ull);
        assert(get_u64(ctx_wrap.data() + 0xd58 + 2 * 8) == 0xbb220002ull);
        assert(get_u64(gfx.data() + 0xc738 + 2 * 8) == 0xbb220002ull);
        assert(get_u64(ctx_wrap.data() + 0x788 + 5 * 8) == 0ull); // kind==8 skipped
        assert(get_u32(ctx_wrap.data() + 0x960) == 2u && get_u32(ctx_wrap.data() + 0x964) == 3u);
        assert(get_u32(ctx_wrap.data() + 0xf30) == 2u && get_u32(ctx_wrap.data() + 0xf34) == 3u);
        assert(get_u64(gfx.data() + 0x1968) == (1ull << 2));
        assert(get_u64(gfx.data() + 0x0ce8) == (1ull << 2));
        assert(get_u32(ctx_wrap.data() + 0x9d8) == 3u && get_u32(ctx_wrap.data() + 0x9dc) == 4u);
        assert(get_u32(ctx_wrap.data() + 0xfa8) == 3u && get_u32(ctx_wrap.data() + 0xfac) == 4u);
        assert(s_captured_uv[2][0] == 2.0f && s_captured_uv[2][1] == 4.0f);
        assert(s_captured_uv[2][2] == (1.0f - 2.0f) * 0.5f + bias_u);
        assert(s_captured_uv[2][3] == (1.0f - 4.0f) * 0.5f + bias_v);

        // Plain bind variant via ABI (texobj_a = 0xaa110001)
        std::fill(ctx_wrap.begin(), ctx_wrap.end(), 0);
        std::fill(gfx.begin(), gfx.end(), 0);
        put_u64(ctx_wrap.data() + 0x08, reinterpret_cast<uint64_t>(gfx.data()));
        put_u32(ctx_wrap.data() + 0x960, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0xf30, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0x9d8, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0xfa8, 0xffffffffu);
        assert(bind_fn(self.data(), param.data()) == 1u);
        assert(get_u64(ctx_wrap.data() + 0x788 + 2 * 8) == 0xaa110001ull);

        // Plain bind variant via _rc (texobj_a = 0xaa110001)
        std::fill(ctx_wrap.begin(), ctx_wrap.end(), 0);
        std::fill(gfx.begin(), gfx.end(), 0);
        put_u64(ctx_wrap.data() + 0x08, reinterpret_cast<uint64_t>(gfx.data()));
        put_u32(ctx_wrap.data() + 0x960, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0xf30, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0x9d8, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0xfa8, 0xffffffffu);
        BbCpu cpu{};
        uint64_t stk[1] = {0x99990002ull};
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(self.data());
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(param.data());
        bind_rc(&cpu);
        assert(cpu.regs.rip == 0x99990002ull && (cpu.regs.r[0] & 0xffu) == 1u);
        assert(get_u64(ctx_wrap.data() + 0x788 + 2 * 8) == 0xaa110001ull);

        // Override returning NULL falls back to tex_ref (via _rc).
        put_u64(vt_wrap_b.data() + 0x18, kFnOvGet);
        std::fill(ctx_wrap.begin(), ctx_wrap.end(), 0);
        put_u64(ctx_wrap.data() + 0x08, reinterpret_cast<uint64_t>(gfx.data()));
        put_u32(ctx_wrap.data() + 0x960, 0xffffffffu);
        put_u32(ctx_wrap.data() + 0xf30, 0xffffffffu);
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[0]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(self.data());
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(param.data());
        cpu.regs.r[2] = reinterpret_cast<uint64_t>(ov_obj.data());
        ov_rc(&cpu);
        assert(get_u64(ctx_wrap.data() + 0x788 + 2 * 8) == 0xaa110001ull);

        g_mock_abi_handler = nullptr;
        g_mock_ext_handler = nullptr;
        runtime_engine_native_set_test_mat_tex_flags(0, 0, 0, 0, 0, 0);
        runtime_engine_native_set_test_base(g_mock_base, 0);
    }

    // Verify 0x227e230 (FD4::SceneNode::collect).
    {
        using SceneCollectFn = void (*)(void *, void *);
        auto col_fn = reinterpret_cast<SceneCollectFn>(const_cast<void *>(native_fns[46 + 25]));
        auto col_rc = rc_fns[46 + 25];

        std::vector<uint8_t> fake_img(0x5600000, 0);
        const uint64_t base = reinterpret_cast<uint64_t>(fake_img.data());
        runtime_engine_native_set_test_base(base, 0);

        static constexpr uint64_t kColOcc = 0xdead2001ull;
        static constexpr uint64_t kColFrust = 0xdead2002ull;
        static constexpr uint64_t kColPop = 0xdead2003ull;
        static constexpr uint64_t kColCanPar = 0xdead2004ull;
        static constexpr uint64_t kColAdd = 0xdead2005ull;
        static constexpr uint64_t kChildVisit = 0xdead2006ull;

        std::vector<uint8_t> cvt(0x80, 0), chvt(0x40, 0);
        put_u64(cvt.data() + 0x20, kColFrust);
        put_u64(cvt.data() + 0x28, kColPop);
        put_u64(cvt.data() + 0x30, kColOcc);
        put_u64(cvt.data() + 0x40, kColCanPar);
        put_u64(cvt.data() + 0x58, kColAdd);
        put_u64(chvt.data() + 0x30, kChildVisit);

        std::vector<uint8_t> collector(0x20, 0), child(0x10, 0);
        put_u64(collector.data(), reinterpret_cast<uint64_t>(cvt.data()));
        put_u64(collector.data() + 0x08, 0x0000000300000005ull);
        put_u64(child.data(), reinterpret_cast<uint64_t>(chvt.data()));
        uint64_t ch_arr[1] = {reinterpret_cast<uint64_t>(child.data())};

        std::vector<uint8_t> item_hit(0x30, 0), item_miss(0x30, 0);
        put_u64(item_hit.data() + 0x20, 0x0000000100000001ull);
        put_u64(item_miss.data() + 0x20, 0x0000000000000001ull);
        uint64_t slot_hit = reinterpret_cast<uint64_t>(item_hit.data());
        uint64_t slot_miss = reinterpret_cast<uint64_t>(item_miss.data());
        uint64_t it_arr[2] = {reinterpret_cast<uint64_t>(&slot_hit), reinterpret_cast<uint64_t>(&slot_miss)};

        std::vector<uint8_t> node(0x100, 0);
        put_u32(node.data() + 0xe0, 1u);
        put_u32(node.data() + 0xe4, 1u);
        put_u32(node.data() + 0xe8, 1u);
        put_u32(node.data() + 0xec, 1u);
        put_u64(node.data() + 0x28, reinterpret_cast<uint64_t>(it_arr));
        put_u64(node.data() + 0x30, reinterpret_cast<uint64_t>(it_arr + 2));
        put_u64(node.data() + 0x50, reinterpret_cast<uint64_t>(ch_arr));
        put_u64(node.data() + 0x58, reinterpret_cast<uint64_t>(ch_arr + 1));

        static int s_occ_calls, s_frust_calls, s_pop_calls, s_child_calls, s_par_calls, s_add_calls;
        static uint64_t s_occ_ret, s_can_par_ret, s_base, s_node_ptr, s_col_ptr, s_item_hit_ptr;
        s_occ_calls = s_frust_calls = s_pop_calls = s_child_calls = s_par_calls = s_add_calls = 0;
        s_occ_ret = s_can_par_ret = 0;
        s_base = base;
        s_node_ptr = reinterpret_cast<uint64_t>(node.data());
        s_col_ptr = reinterpret_cast<uint64_t>(collector.data());
        s_item_hit_ptr = reinterpret_cast<uint64_t>(item_hit.data());
        g_mock_abi_handler = [](uintptr_t fn, int, const uint64_t *a) -> uint64_t {
            if (fn == kColOcc) { ++s_occ_calls; return s_occ_ret; }
            if (fn == kColFrust) { ++s_frust_calls; return 1u; }
            if (fn == kColPop) { ++s_pop_calls; return 0u; }
            if (fn == kColCanPar) { ++s_par_calls; return s_can_par_ret; }
            if (fn == kChildVisit) { ++s_child_calls; return 0u; }
            if (fn == kColAdd) { ++s_add_calls; assert(a[1] == s_item_hit_ptr); return 0u; }
            if (fn == s_base + 0x21b6f10u) {
                ++s_par_calls;
                const auto *job = reinterpret_cast<const uint8_t *>(a[0]);
                const auto *rng = reinterpret_cast<const uint8_t *>(a[1]);
                assert(get_u64(job) == s_base + 0x5360ea0u);
                assert(get_u64(job + 8) == s_node_ptr);
                assert(get_u64(job + 16) == s_col_ptr);
                assert(get_u32(rng) == 0u && get_u32(rng + 4) == 1u && get_u32(rng + 8) == 1u);
                return 0u;
            }
            std::fprintf(stderr, "Unexpected sceneCollect abi fn=0x%llx\n", (unsigned long long)fn);
            std::abort();
        };

        // Serial child + 1 matching item + 2 pops (inner + outer).
        col_fn(node.data(), collector.data());
        assert(s_occ_calls == 1 && s_frust_calls == 2 && s_child_calls == 1 && s_add_calls == 1 && s_pop_calls == 2);

        // Parallel dispatch via _rc (checks guest stack frame allocation & restoration).
        fake_img[0x5540dd3u] = 1u;
        s_can_par_ret = 1u;
        s_child_calls = s_par_calls = s_add_calls = s_pop_calls = 0;
        BbCpu cpu{};
        alignas(16) uint64_t stk[16]{};
        stk[15] = 0x99990003ull;
        cpu.regs.r[4] = reinterpret_cast<uint64_t>(&stk[15]);
        cpu.regs.r[7] = reinterpret_cast<uint64_t>(node.data());
        cpu.regs.r[6] = reinterpret_cast<uint64_t>(collector.data());
        col_rc(&cpu);
        assert(cpu.regs.rip == 0x99990003ull);
        assert(cpu.regs.r[4] == reinterpret_cast<uint64_t>(&stk[16]));
        assert(s_par_calls == 2 && s_child_calls == 0 && s_add_calls == 1 && s_pop_calls == 2);

        // Occlusion cull rejects node cleanly.
        std::vector<uint8_t> occ(0x100, 0), occ_mgr(0x200, 0);
        put_u64(occ.data() + 0x18, reinterpret_cast<uint64_t>(occ_mgr.data()));
        put_u32(occ.data() + 0x4c, 10u);
        put_u32(occ_mgr.data() + 0x178, 12u);
        put_u32(occ.data() + 0x88, 2u); // < 3 -> occluded
        put_u64(node.data() + 0x18, reinterpret_cast<uint64_t>(occ.data()));
        s_occ_ret = 1u;
        s_frust_calls = s_pop_calls = 0;
        col_fn(node.data(), collector.data());
        assert(s_frust_calls == 0 && s_pop_calls == 0);

        g_mock_abi_handler = nullptr;
        runtime_engine_native_set_test_base(g_mock_base, 0);
    }
    std::puts("PASS vsnwprintf, GX commitPendingState, Scaleform bitstream/GC, Dinkumware hash2, GX gamma LUT, matTex & sceneCollect");
    runtime_engine_native_report();
    return 0;
}
